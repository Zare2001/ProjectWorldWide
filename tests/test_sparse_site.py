"""The site half of the sparse upload path: the block top-k / 2-bit encoder, the
streaming delta writer, and the error-feedback residual across rounds that are
merged, refused, retried, lost in upload, or trained by a restarted process.

    python3 tests/test_sparse_site.py

Runs locally on CPU with no GPU, no WAN and no torchtitan. The "central node" is a
dict of tensors and a directory; what is under test is everything the site does.
"""

from __future__ import annotations

import math
import shutil
import sys
import tempfile
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from pww.titan.round_client import DELTA_MERGED_ROUND, DiLoCoRoundClient
except ModuleNotFoundError:
    # No torchtitan here: the round client only needs the trainer's type name.
    for name in [m for m in sys.modules if m.startswith("pww.titan")]:
        del sys.modules[name]
    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    stand_in = types.ModuleType("pww.titan.trainer")
    stand_in.FederatedTrainer = object
    sys.modules["pww.titan.trainer"] = stand_in
    from pww.titan.round_client import DELTA_MERGED_ROUND, DiLoCoRoundClient

from pww import fedproto as proto                                  # noqa: E402
from pww.delta import (                                            # noqa: E402
    BlobTransportError,
    ErrorFeedbackState,
    stream_gather_delta,
)
from pww.tensorio import TensorFile, TensorWriter                  # noqa: E402

PASSED, FAILED = [], []


def check(name: str):
    def decorator(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn

    return decorator


def raises(kind, fn) -> BaseException:
    try:
        fn()
    except kind as exc:
        return exc
    raise AssertionError(f"expected {kind.__name__}")


def encode(tensor: torch.Tensor, **kwargs):
    """Encode one tensor into its own file. Returns (decoded, residual, entry)."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "one.pww"
        with TensorWriter(path) as writer:
            residual = writer.add_sparseloco_2bit("w", tensor, **kwargs)
        with TensorFile(path) as handle:
            return handle.get("w", torch.float32), residual, dict(handle.spec("w"))


def reference_encode(tensor: torch.Tensor, block: int, k: int):
    """The encoder as first written -- whole tensor at once, two levels -- kept here
    as the oracle for what the chunked one must select and reconstruct."""
    flat = tensor.detach().to(torch.float32).reshape(-1)
    pad = (-flat.numel()) % block
    padded = torch.cat([flat, torch.zeros(pad)]) if pad else flat
    blocks = padded.view(-1, block)
    top_mags, top_idx = torch.topk(blocks.abs(), k=k, dim=1, sorted=False)
    top_vals = torch.gather(blocks, 1, top_idx)
    mid = top_mags.mean()
    hi_mask = top_mags >= mid
    hi = float(top_mags[hi_mask].mean()) if bool(hi_mask.any()) else float(mid)
    lo = float(top_mags[~hi_mask].mean()) if bool((~hi_mask).any()) else hi
    q = torch.where(hi_mask, hi, lo)
    q = torch.where(top_vals >= 0, q, -q)
    recon = torch.zeros_like(blocks).scatter_(1, top_idx, q)
    recon = recon.reshape(-1)[: flat.numel()].view(tensor.shape)
    return recon, tensor.to(torch.float32) - recon, lo, hi


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


@check("encoder: decoded + residual is the input, for every awkward shape and k")
def _():
    torch.manual_seed(0)
    cases = [
        ((64, 256), 256, 8),      # the default geometry
        ((5, 1031), 256, 8),      # numel not a multiple of block
        ((33, 100), 256, 5),      # k not a multiple of 4, short tail
        ((33, 100), 256, 6),
        ((33, 100), 256, 7),
        ((40, 64), 16, 16),       # k == block: every element is sent
        ((40, 64), 1, 1),         # the degenerate block
        ((2, 3, 400), 200, 9),    # 3-d, block not a power of two
        ((1, 1024), 256, 8),      # exactly min_numel
        ((1025, 1), 256, 8),      # one element past a block boundary
    ]
    for shape, block, k in cases:
        raw = torch.randn(shape) * 1e-3
        keep = raw.clone()
        decoded, residual, entry = encode(raw, block=block, k=k)
        assert torch.equal(raw, keep), "the input was modified without inplace=True"
        assert entry["quant"] == "sparseloco_2bit", (shape, entry)
        assert entry["shape"] == list(shape) and decoded.shape == raw.shape
        num_blocks = -(-raw.numel() // block)
        assert entry["packed_shape"] == [num_blocks, k + (k + 3) // 4], entry
        assert residual.dtype == torch.float32 and residual.shape == raw.shape
        assert torch.allclose(decoded + residual, raw, rtol=0, atol=1e-9), (shape, block, k)
        assert int((decoded != 0).sum()) <= num_blocks * k
        if k == block:
            assert int((decoded != 0).sum()) == raw.numel()


@check("encoder: the chunked walk selects and reconstructs what the one-shot encoder did")
def _():
    torch.manual_seed(1)
    for shape, block, k in [((64, 256), 256, 8), ((7, 999), 256, 8), ((50, 50), 32, 3)]:
        raw = torch.randn(shape) * 1e-3
        want_recon, want_res, want_lo, want_hi = reference_encode(raw, block, k)
        decoded, residual, entry = encode(raw, block=block, k=k)
        assert math.isclose(entry["lo"], want_lo, rel_tol=1e-6), (entry["lo"], want_lo)
        assert math.isclose(entry["hi"], want_hi, rel_tol=1e-6), (entry["hi"], want_hi)
        assert torch.equal(decoded != 0, want_recon != 0), "a different selection"
        assert torch.allclose(decoded, want_recon, rtol=1e-6, atol=0)
        assert torch.allclose(residual, want_res, rtol=0, atol=1e-9)


@check("encoder: the bytes written do not depend on the chunk size")
def _():
    torch.manual_seed(2)
    raw = torch.randn(37, 1000) * 1e-3          # 144 full blocks and a tail of 136
    with tempfile.TemporaryDirectory() as td:
        blobs, residuals = [], []
        # one block per chunk, three, a chunk boundary on the tail, everything at once
        for chunk in (1, 256 * 3, 256 * 144, 1 << 30):
            path = Path(td) / f"c{chunk}.pww"
            with TensorWriter(path) as writer:
                residuals.append(writer.add_sparseloco_2bit("w", raw, chunk_numel=chunk))
            blobs.append(path.read_bytes())
        assert all(blob == blobs[0] for blob in blobs), "chunk size changed the file"
        assert all(torch.equal(res, residuals[0]) for res in residuals)


@check("encoder: inplace writes the residual into the caller's float32 tensor and nowhere else")
def _():
    torch.manual_seed(3)
    raw = torch.randn(16, 300) * 1e-3
    _, want, _ = encode(raw)
    work = raw.clone()
    _, residual, _ = encode(work, inplace=True)
    assert residual.data_ptr() == work.data_ptr(), "inplace made a copy"
    assert torch.equal(residual, want)
    # Inputs that cannot be reused -- another dtype, a strided view -- are copied,
    # and then the caller's tensor is left alone.
    half = raw.to(torch.bfloat16)
    keep = half.clone()
    decoded, residual, _ = encode(half, inplace=True)
    assert torch.equal(half, keep) and residual.dtype == torch.float32
    assert torch.allclose(decoded + residual, half.to(torch.float32), rtol=0, atol=1e-9)
    view = raw.t()
    assert not view.is_contiguous()
    keep = view.clone()
    decoded, residual, _ = encode(view, inplace=True)
    assert torch.equal(view, keep)
    assert torch.allclose(decoded + residual, view, rtol=0, atol=1e-9)


@check("encoder: small tensors and every 1-d tensor go dense")
def _():
    torch.manual_seed(4)
    cases = {
        # No 0-d case: `TensorWriter.add` itself cannot store a 0-d tensor.
        "empty": torch.zeros(0, 7),
        "below": torch.randn(1023) * 1e-3,
        "below_2d": torch.randn(3, 341) * 1e-3,
        # A norm gain at d_model 5120: far above min_numel, and still not something
        # to send 3% of.
        "gain": torch.randn(5120) * 1e-4,
    }
    for name, raw in cases.items():
        decoded, residual, entry = encode(raw)
        assert "quant" not in entry and entry["dtype"] == "bfloat16", (name, entry)
        assert decoded.shape == raw.shape and residual.shape == raw.shape
        assert torch.equal(decoded, raw.to(torch.bfloat16).to(torch.float32)), name
        if raw.numel() < 1024:
            assert not residual.any(), name
        else:
            # Large enough that it used to be sparse: the residual is the bfloat16
            # rounding error, so decoded + residual is still the input.
            assert torch.equal(decoded + residual, raw), name
    # The same 1-d tensor goes through the sparse path when asked to.
    _, _, entry = encode(cases["gain"], dense_1d=False)
    assert entry["quant"] == "sparseloco_2bit"
    # A matrix at the threshold is sparse; one element fewer is dense.
    assert encode(torch.randn(4, 256) * 1e-3)[2].get("quant") == "sparseloco_2bit"
    assert "quant" not in encode(torch.randn(3, 341) * 1e-3)[2]


@check("encoder: a non-finite tensor is refused before anything is written or modified")
def _():
    torch.manual_seed(5)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "w.pww"
        writer = TensorWriter(path)
        good = torch.randn(8, 256) * 1e-3
        writer.add_sparseloco_2bit("first", good)
        offset = writer._offset
        for label, bad in (("nan", float("nan")), ("inf", float("inf")),
                           ("-inf", float("-inf"))):
            for shape in ((8, 256), (5, 1031), (100,)):      # sparse, tail, dense
                raw = torch.randn(shape) * 1e-3
                raw.view(-1)[raw.numel() - 3] = bad          # in the tail block if any
                keep = raw.clone()
                work = raw.clone()
                raises(ValueError, lambda: writer.add_sparseloco_2bit(
                    f"{label}{shape}", work, inplace=True, chunk_numel=512))
                assert torch.equal(work.nan_to_num(7.0, 8.0, 9.0),
                                   keep.nan_to_num(7.0, 8.0, 9.0)), "input was modified"
        assert writer._offset == offset and list(writer._entries) == ["first"]
        # The writer is still good for the next tensor.
        writer.add_sparseloco_2bit("second", good * 2)
        writer.close()
        with TensorFile(path) as handle:
            assert handle.keys == ("first", "second")
            for key in handle.keys:
                assert bool(torch.isfinite(handle.get(key, torch.float32)).all())
                assert math.isfinite(handle.spec(key)["lo"])
                assert math.isfinite(handle.spec(key)["hi"])


@check("encoder: bad geometry and a repeated key are errors")
def _():
    with tempfile.TemporaryDirectory() as td:
        writer = TensorWriter(Path(td) / "w.pww")
        raw = torch.randn(8, 256)
        for block, k in ((0, 1), (257, 8), (256, 0), (16, 17)):
            raises(ValueError, lambda: writer.add_sparseloco_2bit("w", raw, block=block, k=k))
        writer.add_sparseloco_2bit("w", raw)
        # Accepted silently, this left the first copy's bytes orphaned in the file.
        raises(ValueError, lambda: writer.add_sparseloco_2bit("w", raw))
        writer.abort()
        raises(RuntimeError, lambda: writer.add_sparseloco_2bit("v", raw))


@check("encoder: an all-zero tensor decodes to zeros and leaves a zero residual")
def _():
    for shape in ((8, 256), (5, 1031)):
        decoded, residual, entry = encode(torch.zeros(shape))
        assert entry["lo"] == 0.0 and entry["hi"] == 0.0
        assert not decoded.any() and not residual.any()


@check("encoder: rows that did not change are sent nothing, round after round")
def _():
    # A tenth of the rows are frozen. Every block still has to name k entries, and
    # with one pair of levels for the tensor those used to be sent as +lo each
    # round -- a quarter of the real update's norm written into weights that never
    # moved, and with error feedback off a steady drift.
    torch.manual_seed(6)
    rows, cols = 200, 1024
    frozen = slice(180, rows)
    residual = torch.zeros(rows, cols)
    total = torch.zeros(rows, cols)
    for _ in range(12):
        delta = torch.randn(rows, cols) * 1e-3
        delta[frozen] = 0.0
        decoded, residual, entry = encode(delta + residual)
        total += decoded
        assert entry["lo"] == 0.0 and entry["hi"] > 0.0, entry
        assert not decoded[frozen].any(), "an update was sent to frozen rows"
        assert not residual[frozen].any()
    assert float(total[:180].norm()) > 0.0


@check("encoder: an evenly scaled tensor still gets two levels")
def _():
    torch.manual_seed(7)
    _, _, entry = encode(torch.randn(64, 1024) * 1e-3)
    assert 0.0 < entry["lo"] < entry["hi"], entry


@check("error feedback: the residual stays bounded and nothing is lost over 60 rounds")
def _():
    # Three kinds of update a real parameter produces: noise, noise on a steady
    # drift, and a few rows a thousand times busier than the rest.
    rows, cols = 128, 1024
    steady = torch.randn(rows, cols, generator=torch.Generator().manual_seed(8)) * 3e-4
    busy = torch.full((rows, 1), 1e-3)
    busy[:2] = 1.0
    makers = {
        "noise": lambda g: torch.randn(rows, cols, generator=g) * 1e-3,
        "drift": lambda g: steady + torch.randn(rows, cols, generator=g) * 1e-3,
        "skewed": lambda g: torch.randn(rows, cols, generator=g) * 1e-3 * busy,
    }
    for name, make in makers.items():
        for stored in (torch.float32, torch.bfloat16):
            gen = torch.Generator().manual_seed(9)
            residual = torch.zeros(rows, cols)
            sent_total = torch.zeros(rows, cols)
            true_total = torch.zeros(rows, cols)
            ratios = []
            for _ in range(60):
                delta = make(gen)
                decoded, residual, _ = encode(delta + residual)
                # what the site keeps on disk between rounds
                residual = residual.to(stored).to(torch.float32)
                sent_total += decoded
                true_total += delta
                ratios.append(float(residual.norm() / delta.norm()))
            # It levels off (about 2.3x one round's delta for noise, 3.6x on a
            # drift) rather than growing with the round count.
            assert max(ratios) < 5.0, (name, max(ratios))
            assert max(ratios[40:]) < 1.05 * max(ratios[20:40]), (name, ratios[19::10])
            # Conservation: everything not yet sent is in the residual. Exact in
            # float32; bfloat16 storage costs a fraction of a percent.
            gap = float((sent_total + residual - true_total).norm() / true_total.norm())
            assert gap < (1e-5 if stored == torch.float32 else 1e-2), (name, stored, gap)


# ---------------------------------------------------------------------------
# stream_gather_delta
# ---------------------------------------------------------------------------


class Net(nn.Module):
    """A matrix big enough for the sparse path, one that is not, and a gain."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(24, 256))
        self.small = nn.Parameter(torch.zeros(4, 8))
        self.gain = nn.Parameter(torch.zeros(2048))


KEYS = ("gain", "small", "weight")
ATOL = {"gain": 1e-8, "weight": 1e-8, "small": 2e-5}
"""How closely sent + residual must give back what was encoded. `small` is below
min_numel: sent as bfloat16 with no residual, so its rounding error is not carried."""


def write_tensors(path: Path, tensors: dict, meta: dict | None = None,
                  dtype: torch.dtype = torch.float32) -> Path:
    with TensorWriter(path, meta=meta or {}) as writer:
        for key in sorted(tensors):
            writer.add(key, tensors[key].to(dtype))
    return path


def read_tensors(path: Path) -> dict:
    with TensorFile(path) as handle:
        return {key: handle.get(key, torch.float32) for key in handle.keys}


def random_update(seed: int, scale: float = 1e-3) -> dict:
    gen = torch.Generator().manual_seed(seed)
    return {key: torch.randn(param.shape, generator=gen) * scale
            for key, param in Net().named_parameters()}


def set_weights(model: nn.Module, values: dict) -> None:
    with torch.no_grad():
        for key, param in model.named_parameters():
            param.copy_(values[key])


@check("gather: dense and int8 deltas are what they were, and the model is not touched")
def _():
    torch.manual_seed(10)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = random_update(1, scale=0.02)
        update = random_update(2)
        local = {key: base[key] + update[key] for key in KEYS}
        reference = write_tensors(root / "ref.pww", base)
        before = reference.read_bytes()
        model = Net()
        set_weights(model, local)
        want = {key: local[key] - base[key] for key in KEYS}
        delta_sq = sum(float(want[key].double().pow(2).sum()) for key in KEYS)
        base_sq = sum(float(base[key].double().pow(2).sum()) for key in KEYS)

        for mode in (torch.float32, torch.bfloat16, "int8"):
            path, stats = stream_gather_delta(
                [model], reference, root / "delta.pww", base_round=3, cluster="c",
                tokens=11, dtype=mode)
            assert path == root / "delta.pww"
            with TensorFile(path) as handle:
                assert handle.meta["base_round"] == 3 and handle.meta["tokens"] == 11
                for key in KEYS:
                    got = handle.get(key, torch.float32)
                    if mode == torch.float32:
                        assert torch.equal(got, want[key]), key
                    elif mode == torch.bfloat16:
                        assert torch.equal(got, want[key].to(torch.bfloat16).float()), key
                    else:
                        assert torch.allclose(got, want[key], rtol=0,
                                              atol=float(want[key].abs().max()) / 100)
            assert math.isclose(stats["delta_norm"], delta_sq ** 0.5, rel_tol=1e-6)
            assert math.isclose(stats["param_norm"], base_sq ** 0.5, rel_tol=1e-6)
            assert math.isclose(stats["drift_ratio"], (delta_sq / base_sq) ** 0.5, rel_tol=1e-6)
            # Built in the reference tensor's storage, so check neither side moved.
            assert all(torch.equal(p.detach(), local[k]) for k, p in model.named_parameters())
            assert reference.read_bytes() == before

        # A rank that does not write still walks every parameter and reports nothing.
        path, stats = stream_gather_delta(
            [model], reference, "", base_round=0, cluster="", tokens=0, is_writer=False)
        assert path is None and stats["delta_norm"] == 0.0


@check("gather: sparse encode adds the committed residual and never replaces it")
def _():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = random_update(1, scale=0.02)
        update = random_update(2)
        carried = random_update(3, scale=5e-4)
        reference = write_tensors(root / "ref.pww", base)
        committed = write_tensors(root / "ef.pww", carried,
                                  meta={"kind": "error_feedback", "round": 4})
        committed_bytes = committed.read_bytes()
        model = Net()
        set_weights(model, {key: base[key] + update[key] for key in KEYS})

        path, _ = stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=5, cluster="c", tokens=1,
            dtype="sparseloco", ef_path=committed, ef_dtype=torch.float32)
        assert committed.read_bytes() == committed_bytes, "the committed residual moved"
        staged = root / "ef.pww.next"
        assert staged.is_file() and not (root / "ef.pww.pending").exists()
        with TensorFile(staged) as handle:
            assert handle.meta["round"] == 5 and handle.meta["cluster"] == "c"
            assert handle.meta["k"] == 8 and handle.meta["block"] == 256
        with TensorFile(path) as handle:
            assert handle.meta["dtype"] == "sparseloco_2bit"
            assert handle.spec("weight")["quant"] == "sparseloco_2bit"
            assert "quant" not in handle.spec("small") and "quant" not in handle.spec("gain")
        sent, residual = read_tensors(path), read_tensors(staged)
        for key in KEYS:
            diff = (base[key] + update[key]) - base[key]
            assert torch.allclose(sent[key] + residual[key], diff + carried[key],
                                  rtol=0, atol=ATOL[key]), key

        # Encoding the same round again -- a retry -- starts from the same committed
        # residual, so it is the same delta, not the residual applied twice.
        first = path.read_bytes()
        stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=5, cluster="c", tokens=1,
            dtype="sparseloco", ef_path=committed, ef_dtype=torch.float32)
        assert (root / "delta.pww").read_bytes() == first

        # Without a residual path nothing is staged at all.
        staged.unlink()
        stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=5, cluster="c", tokens=1,
            dtype="sparseloco")
        assert sorted(p.name for p in root.iterdir()) == ["delta.pww", "ef.pww", "ref.pww"]


@check("gather: block, k and the residual decay reach the encoder")
def _():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = random_update(1, scale=0.02)
        update = random_update(2)
        carried = random_update(3, scale=5e-4)
        reference = write_tensors(root / "ref.pww", base)
        model = Net()
        set_weights(model, {key: base[key] + update[key] for key in KEYS})
        # Residual from round 2, encoding round 5: three merges old, so beta cubed.
        committed = write_tensors(root / "ef.pww", carried,
                                  meta={"kind": "error_feedback", "round": 2})
        path, _ = stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=5, cluster="c", tokens=1,
            dtype="sparseloco", ef_path=committed, ef_beta=0.5, sparse_block=64,
            sparse_k=3, ef_dtype=torch.float32)
        with TensorFile(path) as handle:
            spec = handle.spec("weight")
            assert spec["block"] == 64 and spec["k"] == 3, spec
            assert spec["packed_shape"] == [24 * 256 // 64, 4], spec
        sent, residual = read_tensors(path), read_tensors(root / "ef.pww.next")
        for key in KEYS:
            diff = (base[key] + update[key]) - base[key]
            assert torch.allclose(sent[key] + residual[key], diff + 0.125 * carried[key],
                                  rtol=0, atol=ATOL[key]), key


@check("gather: a non-finite delta writes no sparse delta and no residual")
def _():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = random_update(1, scale=0.02)
        carried = random_update(3, scale=5e-4)
        reference = write_tensors(root / "ref.pww", base)
        committed = write_tensors(root / "ef.pww", carried,
                                  meta={"kind": "error_feedback", "round": 0})
        committed_bytes = committed.read_bytes()
        for bad_key in KEYS:                      # first, middle and last in the walk
            for bad in (float("nan"), float("inf")):
                local = {key: base[key] + 1e-3 for key in KEYS}
                local[bad_key] = local[bad_key].clone()
                local[bad_key].view(-1)[5] = bad
                model = Net()
                set_weights(model, local)
                path, stats = stream_gather_delta(
                    [model], reference, root / "delta.pww", base_round=1, cluster="c",
                    tokens=1, dtype="sparseloco", ef_path=committed)
                assert path is None
                assert not math.isfinite(stats["delta_norm"])
                assert sorted(p.name for p in root.iterdir()) == ["ef.pww", "ref.pww"], (
                    bad_key, sorted(p.name for p in root.iterdir()))
                assert committed.read_bytes() == committed_bytes

        # The next, healthy round encodes normally from the same residual.
        model = Net()
        set_weights(model, {key: base[key] + 1e-3 for key in KEYS})
        path, _ = stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=1, cluster="c", tokens=1,
            dtype="sparseloco", ef_path=committed)
        assert all(bool(torch.isfinite(t).all()) for t in read_tensors(path).values())
        assert all(bool(torch.isfinite(t).all())
                   for t in read_tensors(root / "ef.pww.next").values())


@check("gather: a residual that is non-finite or the wrong shape is ignored, not added")
def _():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = random_update(1, scale=0.02)
        update = random_update(2)
        reference = write_tensors(root / "ref.pww", base)
        model = Net()
        set_weights(model, {key: base[key] + update[key] for key in KEYS})
        carried = random_update(3, scale=5e-4)
        carried["weight"][3, 3] = float("nan")       # as a pre-fix round left it
        carried["gain"] = torch.ones(77)             # from another model
        committed = write_tensors(root / "ef.pww", carried,
                                  meta={"kind": "error_feedback", "round": 0})
        path, _ = stream_gather_delta(
            [model], reference, root / "delta.pww", base_round=1, cluster="c", tokens=1,
            dtype="sparseloco", ef_path=committed, ef_dtype=torch.float32)
        assert path is not None
        sent, residual = read_tensors(path), read_tensors(root / "ef.pww.next")
        good = random_update(3, scale=5e-4)
        for key in KEYS:
            diff = (base[key] + update[key]) - base[key]
            want = diff + good[key] if key == "small" else diff
            assert torch.allclose(sent[key] + residual[key], want, rtol=0, atol=ATOL[key]), key


# ---------------------------------------------------------------------------
# ErrorFeedbackState
# ---------------------------------------------------------------------------


def residual_file(path: Path, round_index: int, value: float = 1.0) -> Path:
    return write_tensors(path, {"w": torch.full((4,), value)},
                         meta={"kind": "error_feedback", "round": round_index})


def residual_value(path: Path) -> float | None:
    if not path.is_file():
        return None
    return float(read_tensors(path)["w"][0])


@check("residual state: a pending residual is promoted only for a delta that was merged")
def _():
    # (pending round, round now asked, central node's word) -> promoted?
    table = [
        (4, 5, 4, True),       # merged, says so
        (4, 5, 3, False),      # round 4 merged without this site
        (4, 5, -1, False),     # this site has never been merged
        (4, 9, 4, True),       # merged, then the site sat out four rounds
        (4, 9, 7, False),      # inconsistent with the file: not this delta
        (4, 4, 4, False),      # asked to train round 4 again: it did not merge
        (4, 4, None, False),
        (4, 3, None, False),   # the merge counter went backwards (restored server)
        (4, 5, None, True),    # no word: the counter moved on, taken as merged
    ]
    for pending_round, now, said, promoted in table:
        with tempfile.TemporaryDirectory() as td:
            state = ErrorFeedbackState(Path(td) / "ef.pww")
            residual_file(state.path, pending_round - 1, value=1.0)
            residual_file(state.pending, pending_round, value=2.0)
            carried = state.begin_round(now, said)
            case = (pending_round, now, said)
            assert not state.pending.exists(), case
            if promoted:
                assert carried == pending_round and residual_value(state.path) == 2.0, case
            elif now > pending_round - 1:
                # The earlier residual is still the right one to carry.
                assert carried == pending_round - 1 and residual_value(state.path) == 1.0, case
            else:
                assert carried is None and not state.path.exists(), case


@check("residual state: staged files never survive, and neither do stale or broken ones")
def _():
    with tempfile.TemporaryDirectory() as td:
        state = ErrorFeedbackState(Path(td) / "ef.pww", max_age=3)
        # Encoded but never uploaded -- the process died, or the upload failed.
        residual_file(state.staged, 6, value=9.0)
        (Path(td) / "ef.pww.next.tmp").write_bytes(b"half a file")
        residual_file(state.path, 5, value=1.0)
        assert state.begin_round(7) == 5
        assert sorted(p.name for p in Path(td).iterdir()) == ["ef.pww"]

        # mark_uploaded is what makes a staged residual a candidate; without a
        # staged file it does nothing.
        state.mark_uploaded()
        assert not state.pending.exists()
        residual_file(state.staged, 7, value=2.0)
        state.mark_uploaded()
        assert state.pending.is_file() and not state.staged.exists()
        # A second object -- a restarted process -- sees the same state.
        again = ErrorFeedbackState(Path(td) / "ef.pww", max_age=3)
        assert again.begin_round(8, 7) == 7 and residual_value(again.path) == 2.0

        # Three merges old is carried, four is not.
        assert again.begin_round(10, 7) == 7
        assert again.begin_round(11, 7) is None and not again.path.exists()
        # max_age 0 turns the limit off.
        residual_file(again.path, 7)
        assert ErrorFeedbackState(again.path, max_age=0).begin_round(500) == 7

        # Truncated or foreign files are dropped rather than raised on.
        again.path.write_bytes(b"not a tensor file")
        again.pending.write_bytes(b"PWWTSV2\0 nor is this")
        assert again.begin_round(12, 11) is None
        assert list(Path(td).iterdir()) == []
        write_tensors(again.path, {"w": torch.ones(2)}, meta={"kind": "error_feedback"})
        assert again.begin_round(12) is None and not again.path.exists()

        # discard_staged is safe with nothing there.
        again.discard_staged()


# ---------------------------------------------------------------------------
# The round client, against a central node reduced to a directory
# ---------------------------------------------------------------------------

RUN_ID = "run:7/x"          # characters a file name must not inherit
CLUSTER = "site-a"
STEPS, SEQ_LEN = 4, 8


class Store:
    """Stands in for the blob store client: a directory, and uploads that can fail."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.fail_put = False
        self.uploads: list[str] = []

    def get(self, name: str, path) -> int:
        shutil.copyfile(self.root / name, path)
        return Path(path).stat().st_size

    def put(self, name: str, path) -> int:
        if self.fail_put:
            raise BlobTransportError("upload refused")
        shutil.copyfile(path, self.root / name)
        self.uploads.append(name)
        return Path(path).stat().st_size


class Phase:
    """The part of `FederatedTrainer` the round client calls. One inner phase adds
    `update` to whatever global model was just loaded."""

    def __init__(self, dump: Path, **flower) -> None:
        self.trainer = types.SimpleNamespace(model_parts=[Net()])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(wire_dtype="sparseloco", **flower),
            darl=types.SimpleNamespace(cluster_id=CLUSTER, site=CLUSTER, token="",
                                       use_proxy=False),
            job=types.SimpleNamespace(dump_folder=str(dump)),
            training=types.SimpleNamespace(seq_len=SEQ_LEN),
        )
        self.inner_steps = STEPS
        self.update: dict = {}
        self.loss = 2.0

    def set_pending_tag(self, tag) -> None: ...
    def set_grad_accum(self, value) -> None: ...
    def set_token_lr_mult(self, *args) -> None: ...
    def decay_inner_momentum(self) -> None: ...
    def align_to_global_step(self, step) -> None: ...

    def dp_degree(self) -> int:
        return 1

    def _accum_steps(self) -> int:
        return 1

    def run_inner_phase(self) -> dict:
        with torch.no_grad():
            for key, param in self.trainer.model_parts[0].named_parameters():
                param.add_(self.update[key])
        return {"loss": self.loss, "steps": STEPS, "tokens": STEPS * SEQ_LEN,
                "exhausted": False, "tokens_per_s": 1.0, "blocks_committed": 1,
                "seconds": 1.0}


class Federation:
    """One site and the central node's side of the bookkeeping.

    `expected` is what the global model should have received from this site plus
    what the site should still be holding: the sum of the deltas of the rounds
    that were merged, and nothing from any round that was not.
    """

    def __init__(self, root: Path, *, tell: bool, **flower) -> None:
        self.root = root
        self.tell = tell                    # does the central node send the ack?
        self.flower = flower
        self.store = Store(root / "blobs")
        self.round = 0
        self.merged_round = -1
        self.global_model = random_update(100, scale=0.02)
        self.applied = {key: torch.zeros_like(t) for key, t in self.global_model.items()}
        self.expected = {key: torch.zeros_like(t) for key, t in self.global_model.items()}
        self.seed = 0
        self.client = self.start()
        self.publish()

    def start(self) -> DiLoCoRoundClient:
        """A site process starting: nothing carries over but the dump folder."""
        self.phase = Phase(self.root / "dump", **self.flower)
        self.client = DiLoCoRoundClient(self.phase)
        self.client._client_for = lambda config: self.store
        return self.client

    def publish(self) -> None:
        write_tensors(self.store.root / proto.global_blob(RUN_ID, self.round),
                      self.global_model, meta={"kind": "global", "round": self.round})

    def config(self) -> dict:
        config = {proto.ROUND: self.round, proto.RUN_ID: RUN_ID, proto.BLOB_URL: "x",
                  proto.GLOBAL_BLOB: proto.global_blob(RUN_ID, self.round)}
        if self.tell:
            config[DELTA_MERGED_ROUND] = self.merged_round
        return config

    def train(self, *, loss: float = 2.0, poison: bool = False):
        self.seed += 1
        self.last_update = random_update(self.seed)
        self.phase.update = {key: t.clone() for key, t in self.last_update.items()}
        if poison:
            self.phase.update["weight"][1, 1] = float("nan")
        self.phase.loss = loss
        return self.client.fit(self.config())

    def merge(self, *, include_site: bool) -> None:
        """The central node closes the round and the merge counter moves."""
        if include_site:
            name = proto.delta_blob(RUN_ID, self.round, CLUSTER)
            with TensorFile(self.store.root / name) as handle:
                assert handle.meta["base_round"] == self.round
                for key in self.global_model:
                    sent = handle.get(key, torch.float32)
                    self.global_model[key] = self.global_model[key] + sent
                    self.applied[key] += sent
                    self.expected[key] += self.last_update[key]
            self.merged_round = self.round
        self.round += 1
        self.publish()

    def staging(self) -> Path:
        return self.root / "dump" / "blob-staging"

    def residual_files(self) -> list[str]:
        return sorted(p.name for p in self.staging().iterdir() if "-ef-" in p.name)

    def error(self) -> float:
        """How far (applied + residual the site holds) is from `expected`, in units
        of one round's update. Settles the residual as the next round would."""
        state = self.client._error_feedback(RUN_ID)
        state.begin_round(self.round, self.merged_round if self.tell else None)
        held = read_tensors(state.path) if state.path.is_file() else {}
        gap = sum(float((self.applied[key] + held.get(key, 0.0) - self.expected[key])
                        .double().pow(2).sum()) for key in self.applied)
        unit = sum(float(t.double().pow(2).sum()) for t in random_update(1).values())
        return (gap / unit) ** 0.5


EXACT = 0.02
"""bfloat16 residual storage over a handful of rounds, in units of one update. A
round wrongly kept or wrongly dropped shows up as roughly 1."""


@check("rounds: merged round after round, the site's residual accounts for every update")
def _():
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=True)
        for _ in range(5):
            tokens, metrics = fed.train()
            assert tokens == STEPS * SEQ_LEN
            assert metrics[proto.DELTA_BLOB] == proto.delta_blob(RUN_ID, fed.round, CLUSTER)
            # Uploaded, not confirmed: pending beside the committed one, no more.
            files = fed.residual_files()
            assert files[-1].endswith(".pww.pending") and len(files) <= 2, files
            assert all("/" not in name and ":" not in name for name in files), files
            fed.merge(include_site=True)
        assert fed.error() < EXACT, fed.error()
        # Settled: one committed residual, named without the run id's ':' and '/'.
        assert fed.residual_files() == ["run-7-x-ef-site-a.pww"], fed.residual_files()


@check("rounds: a delta the merge left out leaves no trace in the residual")
def _():
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=True)
        fed.train(); fed.merge(include_site=True)
        # Uploaded and reported, but the round merged without this site: late, a
        # stale base round, refused as diverged. The site trains the next round
        # from the new global model; the lost round's residual must not follow it.
        fed.train(); fed.merge(include_site=False)
        fed.train(); fed.merge(include_site=False)
        fed.train(); fed.merge(include_site=True)
        assert fed.error() < EXACT, fed.error()


@check("rounds: a round trained twice is counted once")
def _():
    for tell in (True, False):
        with tempfile.TemporaryDirectory() as td:
            fed = Federation(Path(td), tell=tell)
            fed.train(); fed.merge(include_site=True)
            # The result never reached the merge and the same round is handed out
            # again; the retrained delta replaces the first.
            fed.train()
            fed.train(); fed.merge(include_site=True)
            fed.train(); fed.merge(include_site=True)
            assert fed.error() < EXACT, (tell, fed.error())


@check("rounds: a failed upload, then a restarted process, loses and repeats nothing")
def _():
    for tell in (True, False):
        with tempfile.TemporaryDirectory() as td:
            fed = Federation(Path(td), tell=tell)
            fed.train(); fed.merge(include_site=True)
            fed.train(); fed.merge(include_site=True)
            before = fed.residual_files()
            fed.store.fail_put = True
            raises(BlobTransportError, fed.train)
            # Nothing staged or pending from the round that was never uploaded,
            # and the pending residual of the round before was settled first.
            assert fed.residual_files() == ["run-7-x-ef-site-a.pww"], (before, fed.residual_files())
            fed.store.fail_put = False
            # The job dies with the error and is requeued; meanwhile the others
            # merge a round without it.
            fed.merge(include_site=False)
            fed.start()
            fed.train(); fed.merge(include_site=True)
            # Killed between the upload and the next poll, restarted: the pending
            # residual is on disk and is resolved from there.
            fed.train()
            fed.start()
            fed.merge(include_site=True)
            fed.train(); fed.merge(include_site=True)
            assert fed.error() < EXACT, (tell, fed.error())


@check("rounds: a diverged phase uploads nothing and cannot poison later rounds")
def _():
    for tell in (True, False):
        with tempfile.TemporaryDirectory() as td:
            fed = Federation(Path(td), tell=tell)
            fed.train(); fed.merge(include_site=True)
            uploads = len(fed.store.uploads)
            # Loss and weights both gone.
            tokens, metrics = fed.train(loss=float("nan"), poison=True)
            assert tokens == 0 and proto.DELTA_BLOB not in metrics
            fed.merge(include_site=False)
            # Weights gone while the reported loss still looks fine.
            tokens, metrics = fed.train(poison=True)
            assert tokens == 0 and proto.DELTA_BLOB not in metrics
            assert len(fed.store.uploads) == uploads
            assert not [p for p in fed.staging().iterdir() if "-delta-" in p.name]
            fed.merge(include_site=False)
            for _ in range(2):
                tokens, metrics = fed.train()
                assert tokens > 0
                name = metrics[proto.DELTA_BLOB]
                sent = read_tensors(fed.store.root / name)
                assert all(bool(torch.isfinite(t).all()) for t in sent.values())
                fed.merge(include_site=True)
            assert fed.error() < EXACT, (tell, fed.error())


@check("rounds: without the central node's word, a round merged without the site is miscounted")
def _():
    # The limit of inferring the answer from the merge counter, pinned down so it
    # is a known quantity: the site cannot tell "merged" from "merged without me".
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=False)
        fed.train(); fed.merge(include_site=True)
        fed.train(); fed.merge(include_site=False)
        fed.train(); fed.merge(include_site=True)
        assert fed.error() > 0.5, fed.error()


@check("rounds: a site back after a long absence starts without its old residual")
def _():
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=True, ef_max_age=3)
        fed.train(); fed.merge(include_site=True)
        fed.train(); fed.merge(include_site=True)
        for _ in range(5):
            fed.merge(include_site=False)
        fed.start()
        state = fed.client._error_feedback(RUN_ID)
        assert state.begin_round(fed.round, fed.merged_round) is None
        assert fed.residual_files() == []
        tokens, _ = fed.train()
        assert tokens > 0


@check("rounds: the sparse settings come from the site config and are checked at start")
def _():
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=True, sparse_block=64, sparse_k=3, ef_beta=0.5)
        _, metrics = fed.train()
        with TensorFile(fed.store.root / metrics[proto.DELTA_BLOB]) as handle:
            spec = handle.spec("weight")
            assert spec["block"] == 64 and spec["k"] == 3, spec
        state = fed.client._error_feedback(RUN_ID)
        with TensorFile(state.pending) as handle:
            assert handle.meta["beta"] == 0.5 and handle.meta["k"] == 3
    for bad in ({"sparse_block": 300}, {"sparse_block": 0}, {"sparse_k": 0},
                {"sparse_block": 16, "sparse_k": 17}, {"ef_beta": 1.5}, {"ef_beta": -0.1}):
        with tempfile.TemporaryDirectory() as td:
            raises(ValueError, lambda: DiLoCoRoundClient(Phase(Path(td), **bad)))


@check("rounds: a dense wire dtype leaves no residual files behind")
def _():
    with tempfile.TemporaryDirectory() as td:
        fed = Federation(Path(td), tell=True)
        fed.phase.job_config.flower.wire_dtype = "bfloat16"
        fed.client.wire_dtype = "bfloat16"
        tokens, metrics = fed.train()
        assert tokens > 0 and fed.residual_files() == []
        with TensorFile(fed.store.root / metrics[proto.DELTA_BLOB]) as handle:
            assert handle.meta["dtype"] == "bfloat16"


if __name__ == "__main__":
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)
