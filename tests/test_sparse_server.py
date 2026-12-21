"""CPU-only tests for the server side of sparse uploads: decode, validation, merge.

    python3 tests/test_sparse_server.py

Three layers:

  reading     `TensorFile` on `sparseloco_2bit` entries -- the dense result, the
              chunked accessors a merge (and a sparse downlink) is built on, and
              every way an index written by another machine can lie about the
              bytes behind it
  merge       `GlobalState.merge` fed sparse, int8 and mixed uploads, checked
              against a reference written out the long way; an upload that cannot
              be used costs that site its round and nobody else theirs
  durability  the properties of the dense merge that must survive: a server killed
              at any rename resumes on one round, a failed merge leaves nothing
              behind, sites following by delta hold the server's wire model

The files are assembled here byte by byte (`_write_file`), not by `TensorWriter`,
so a hostile index can be written as easily as an honest one and the checks do
not depend on the encoder they are meant to hold to account.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PASSED, FAILED = [], []
CHECK_TIMEOUT_S = 120


def check(name: str):
    def decorator(fn):
        import signal

        def on_timeout(signum, frame):
            raise TimeoutError(f"exceeded {CHECK_TIMEOUT_S}s")

        previous = signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(CHECK_TIMEOUT_S)
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        return fn

    return decorator


def expect_raises(exc_type, fn, *, contains: str = ""):
    try:
        fn()
    except exc_type as exc:
        if contains and contains not in str(exc):
            raise AssertionError(
                f"raised {exc_type.__name__} but message lacked {contains!r}: {exc}"
            ) from None
        return
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


from pww import fedproto as proto  # noqa: E402
from pww.central import globalstate as gs  # noqa: E402
from pww.central.globalstate import (  # noqa: E402
    Contribution,
    GlobalState,
    NonFiniteContribution,
)
from pww.tensorio import (  # noqa: E402
    TensorFile,
    TensorWriter,
    apply_delta_file,
    write_state_dict,
)

SENTINEL = b"PWWTSV2\0"


def scratch() -> tempfile.TemporaryDirectory:
    """A temp directory; on PWW_TEST_TMPDIR when set (a volume with O_DIRECT)."""
    base = os.environ.get("PWW_TEST_TMPDIR") or os.environ.get("PWW_SCRATCH")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()


# --- building files by hand --------------------------------------------------


def _write_file(path: Path, entries: list[tuple[str, dict, bytes]], *,
                meta: dict | None = None, footer: bytes | None = None,
                drop_data: int = 0) -> Path:
    """A pww-tensors-v2 file from (name, index entry, data) triples.

    `offsets` is filled in unless the entry already has one. `footer` replaces the
    JSON index outright; `drop_data` removes that many bytes from the end of the
    tensor data while the index still claims them.
    """
    data = bytearray()
    tensors: dict[str, dict] = {}
    for key, entry, raw in entries:
        while len(data) % 64:
            data.append(0)
        entry = dict(entry)
        entry.setdefault("offsets", [len(data), len(data) + len(raw)])
        data += raw
        tensors[key] = entry
    if drop_data:
        del data[len(data) - drop_data:]
    if footer is None:
        footer = json.dumps({"format": "pww-tensors-v2", "meta": meta or {},
                             "tensors": tensors}).encode()
    path.write_bytes(SENTINEL + bytes(data) + footer
                     + struct.pack("<Q", len(footer)) + SENTINEL)
    return path


def _dense(tensor: torch.Tensor, dtype: str = "float32") -> tuple[dict, bytes]:
    stored = tensor.to(getattr(torch, dtype)).contiguous()
    return ({"dtype": dtype, "shape": list(tensor.shape)},
            stored.view(torch.uint8).numpy().tobytes())


def _int8(tensor: torch.Tensor) -> tuple[dict, bytes]:
    scale = float(tensor.abs().max()) / 127.0 or 1.0
    codes = torch.clamp(torch.round(tensor / scale), -127, 127).to(torch.int8)
    return ({"dtype": "int8", "shape": list(tensor.shape), "quant": "int8_sym",
             "scale": scale}, codes.numpy().tobytes())


def _pack(tensor: torch.Tensor, block: int = 256, k: int = 8) -> tuple[dict, bytes]:
    """Block top-k + 2-bit packing of `tensor`, done the long way with numpy."""
    flat = tensor.reshape(-1).to(torch.float32).numpy()
    blocks = -(-flat.size // block)
    padded = np.zeros(blocks * block, dtype=np.float32)
    padded[:flat.size] = flat
    rows = padded.reshape(blocks, block)
    order = np.argsort(-np.abs(rows), axis=1, kind="stable")[:, :k]
    picked = np.take_along_axis(rows, order, axis=1)
    mags = np.abs(picked)
    code_bytes = (k + 3) // 4
    packed = np.zeros((blocks, k + code_bytes), dtype=np.uint8)
    lo = hi = 0.0
    if mags.max() > 0:
        mid = mags.mean()
        high = mags >= mid
        hi = float(mags[high].mean())
        lo = float(mags[~high].mean()) if (~high).any() else hi
        codes = ((picked >= 0).astype(np.uint8) << 1) | high.astype(np.uint8)
        packed[:, :k] = order.astype(np.uint8)
        for slot in range(k):
            packed[:, k + slot // 4] |= codes[:, slot] << (2 * (slot % 4))
    entry = {"dtype": "uint8", "shape": list(tensor.shape),
             "packed_shape": [blocks, k + code_bytes], "quant": "sparseloco_2bit",
             "block": block, "k": k, "lo": lo, "hi": hi}
    return entry, packed.tobytes()


def _unpack(entry: dict, raw: bytes) -> torch.Tensor:
    """The dense tensor a packed entry stands for, one entry at a time."""
    block, k = entry["block"], entry["k"]
    numel = int(np.prod(entry["shape"])) if entry["shape"] else 1
    out = np.zeros(numel, dtype=np.float32)
    row = k + (k + 3) // 4
    levels = np.array([-entry["lo"], -entry["hi"], entry["lo"], entry["hi"]],
                      dtype=np.float32)
    if entry["lo"] == 0.0 and entry["hi"] == 0.0:
        return torch.from_numpy(out).reshape(entry["shape"])
    for b in range(len(raw) // row):
        chunk = raw[b * row:(b + 1) * row]
        for slot in range(k):
            position = b * block + chunk[slot]
            code = (chunk[k + slot // 4] >> (2 * (slot % 4))) & 3
            if position < numel:
                out[position] = levels[code]
    return torch.from_numpy(out).reshape(entry["shape"])


SHAPES = {
    "emb.weight": (40, 64),       # 2560 = 10 whole blocks of 256
    "block.0.w": (33, 100),       # 3300: 12 blocks and a short one of 228
    "block.1.w": (7, 300),        # 2100
    "norm.scale": (64,),          # below any sparse threshold: sent dense
}


def _model(seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {key: (torch.ones(shape) if key.startswith("norm")
                  else torch.randn(shape, generator=g))
            for key, shape in SHAPES.items()}


def _update(seed: int, scale: float = 0.01) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {key: torch.randn(shape, generator=g) * scale for key, shape in SHAPES.items()}


def _entries(update: dict[str, torch.Tensor], kind: str = "sparse", *,
             block: int = 256, k: int = 8) -> list[tuple[str, dict, bytes]]:
    """Index entries and data for one site's upload, small tensors sent dense."""
    out = []
    for key, tensor in update.items():
        if tensor.numel() < 1024:
            entry, raw = _dense(tensor, "bfloat16")
        elif kind == "sparse":
            entry, raw = _pack(tensor, block, k)
        elif kind == "int8":
            entry, raw = _int8(tensor)
        else:
            entry, raw = _dense(tensor, kind)
        out.append((key, entry, raw))
    return out


def _decoded(entries: list[tuple[str, dict, bytes]]) -> dict[str, torch.Tensor]:
    """What the server must take each entry of an upload to mean, float32."""
    out = {}
    for key, entry, raw in entries:
        if entry.get("quant") == "sparseloco_2bit":
            out[key] = _unpack(entry, raw)
        else:
            stored = torch.frombuffer(bytearray(raw), dtype=getattr(torch, entry["dtype"]))
            value = stored.reshape(entry["shape"]).to(torch.float32)
            if entry.get("quant") == "int8_sym":
                value = value * entry["scale"]
            out[key] = value
    return out


def _state(root: Path, **options) -> GlobalState:
    write_state_dict(root / "init.pww", _model())
    state = GlobalState(root / "state", **options)
    state.initialise_from_file(root / "init.pww")
    return state


def _tensors(path: Path) -> dict[str, torch.Tensor]:
    with TensorFile(path) as handle:
        return {key: handle.get(key, torch.float32).clone() for key in handle.keys}


def _reference(w, v_prev, updates, shares, *, eta, beta, wd=0.0, max_outer_rel=0.0):
    """One outer step in float64, straight from its definition."""
    w_next, v_next = {}, {}
    for key, weight in w.items():
        w64 = weight.double()
        mean = sum(share * update[key].double() for share, update in zip(shares, updates))
        if max_outer_rel > 0.0:
            w_norm, d_norm = float(w64.norm()), float(mean.norm())
            if w_norm > 0.0 and d_norm > max_outer_rel * w_norm:
                mean = mean * (max_outer_rel * w_norm / d_norm)
        v = w64 + eta * mean
        previous = v_prev[key].double() if v_prev is not None else w64
        new = (1.0 + beta) * v - beta * previous
        if wd > 0.0 and weight.ndim >= 2:
            new, v = new * (1.0 - wd), v * (1.0 - wd)
        w_next[key], v_next[key] = new, v
    return w_next, v_next


def _close(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    """Equal to within float32 rounding of a few operations."""
    error = (got.double() - want.double()).abs()
    bound = 4.0e-6 * (1.0 + want.double().abs())
    assert bool((error <= bound).all()), \
        f"{what}: off by up to {float(error.max()):.3g}"


def _leftovers(state_dir: Path) -> list[str]:
    return sorted(p.name for p in state_dir.iterdir()
                  if p.name.endswith((".next", ".tmp", ".commit")))


def _contribution(name: str, path: Path, base_round: int = 0, weight: float = 1.0):
    return Contribution(name, path, weight=weight, tokens=1000, steps=100,
                        base_round=base_round)


# --- reading -----------------------------------------------------------------


@check("a sparse tensor decodes to what an entry-by-entry decoder gives")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        cases = []
        g = torch.Generator().manual_seed(1)
        for index, (shape, block, k) in enumerate([
                ((40, 64), 256, 8), ((33, 100), 256, 8), ((33, 100), 100, 5),
                ((3000,), 64, 1), ((5, 7, 90), 255, 13), ((1500,), 256, 256),
                ((256,), 256, 8), ((1,), 256, 8)]):
            tensor = torch.randn(shape, generator=g)
            entry, raw = _pack(tensor, block, k)
            cases.append((f"t{index}", entry, raw))
        cases.append(("zero", *_pack(torch.zeros(20, 100))))
        _write_file(root / "s.pww", cases)
        with TensorFile(root / "s.pww") as handle:
            for key, entry, raw in cases:
                want = _unpack(entry, raw)
                got = handle.get(key)
                assert got.dtype == torch.float32 and got.shape == want.shape, key
                assert torch.equal(got, want), key
                assert torch.equal(handle.get(key, torch.bfloat16), want.to(torch.bfloat16))
                assert handle.is_sparse(key)
                spec = handle.sparse_spec(key)
                assert (spec.numel, spec.block, spec.k) == (want.numel(), entry["block"], entry["k"])
                assert spec.blocks == entry["packed_shape"][0]
                assert handle.read_raw(key).shape == tuple(entry["packed_shape"])

                # The same non-zeros, a bounded number of blocks at a time.
                for max_blocks in (1, 3, 1 << 16):
                    rebuilt = torch.zeros(want.numel())
                    seen = 0
                    for indices, values in handle.sparse_chunks(key, max_blocks=max_blocks):
                        assert indices.dtype == torch.int64 and values.dtype == torch.float32
                        assert indices.numel() == values.numel() <= max_blocks * spec.k
                        assert indices.numel() == 0 or int(indices.max()) < want.numel()
                        rebuilt.index_add_(0, indices, values)
                        seen += indices.numel()
                    assert torch.equal(rebuilt.reshape(want.shape), want), (key, max_blocks)
                    assert seen <= spec.nnz

                    # ... and added into an accumulator that already holds something.
                    base = torch.full(want.shape, 0.5)
                    peak = handle.add_sparse_into(key, base, alpha=0.25,
                                                  max_blocks=max_blocks)
                    assert torch.allclose(base, 0.5 + 0.25 * want, atol=1e-7), key
                    assert abs(peak - float(want.abs().max())) <= 1e-12 or \
                        peak == max(entry["lo"], entry["hi"]), (key, peak)


@check("the server decodes exactly what the encoder says it sent")
def _():
    """The residual the encoder returns is `input - what a reader decodes`."""
    with scratch() as tmp:
        root = Path(tmp)
        update = _update(11)
        residual = {}
        with TensorWriter(root / "u.pww") as writer:
            for key, tensor in update.items():
                residual[key] = writer.add_sparseloco_2bit(key, tensor.clone())
        with TensorFile(root / "u.pww") as handle:
            assert any(handle.is_sparse(key) for key in handle.keys)
            for key, tensor in update.items():
                if not handle.is_sparse(key):
                    continue                 # sent whole, in the fallback dtype
                decoded = handle.get(key, torch.float32)
                assert torch.allclose(decoded + residual[key], tensor, atol=1e-7), key
                acc = torch.zeros(tensor.shape)
                handle.add_sparse_into(key, acc)
                assert torch.equal(acc, decoded), key


@check("entries in the padding of a short last block are dropped, not written past the end")
def _():
    """A last block with fewer than k non-zeros has zeros among its top k, and an
    encoder may pick the ones in the padding. They are not part of the tensor."""
    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _pack(torch.randn(300), 256, 8)          # last block: 44 real
        packed = bytearray(raw)
        packed[10:18] = bytes([0, 43, 44, 100, 200, 255, 1, 2])  # row 1 indices
        _write_file(root / "p.pww", [("t", entry, bytes(packed))])
        want = _unpack(entry, bytes(packed))
        with TensorFile(root / "p.pww") as handle:
            assert torch.equal(handle.get("t"), want)
            guard = torch.zeros(300)
            handle.add_sparse_into("t", guard)
            assert torch.equal(guard, want)
            total = sum(i.numel() for i, _ in handle.sparse_chunks("t"))
            assert total == 8 + 4, total                      # 4 of row 1 are real


@check("an index outside its block is refused when the data is read")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _pack(torch.randn(20, 100), 100, 4)
        packed = bytearray(raw)
        packed[5 * 5 + 2] = 100                               # block 5, third index
        _write_file(root / "o.pww", [("t", entry, bytes(packed))])
        with TensorFile(root / "o.pww") as handle:             # the index is fine
            expect_raises(ValueError, lambda: handle.get("t"), contains="outside its block")
            expect_raises(ValueError, lambda: list(handle.sparse_chunks("t")),
                          contains="outside its block")
            expect_raises(ValueError,
                          lambda: handle.add_sparse_into("t", torch.zeros(20, 100)),
                          contains="outside its block")


def _good_sparse() -> tuple[dict, bytes]:
    return _pack(torch.randn(33, 100, generator=torch.Generator().manual_seed(3)))


HOSTILE_ENTRIES = {
    # name: change made to an honest sparse entry
    "k of zero": {"k": 0},
    "k above the block": {"k": 257},
    "k not matching the packed rows": {"k": 4},
    "block of zero": {"block": 0},
    "block above 256": {"block": 512, "packed_shape": [7, 10]},
    "block as a float": {"block": 256.0},
    "block as a boolean": {"block": True},
    "block not matching the packed rows": {"block": 128},
    "packed_shape with more rows than the shape has blocks": {"packed_shape": [14, 10]},
    "packed_shape that is huge": {"packed_shape": [10**15, 10]},
    "packed_shape missing": {"packed_shape": None},
    "lo that is NaN": {"lo": float("nan")},
    "hi that is infinite": {"hi": float("inf")},
    "lo that is negative": {"lo": -0.01},
    "hi beyond float32": {"hi": 1e300},
    "hi as a string": {"hi": "0.01"},
    "lo missing": {"lo": None},
    "sparse data of another dtype": {"dtype": "float32"},
    "an unknown dtype": {"dtype": "float128"},
    "a shape that is not a list": {"shape": "33x100"},
    "a negative dimension": {"shape": [-33, -100]},
    "a shape claiming far more than is stored": {"shape": [10**9, 10**6]},
    "offsets past the end of the file": {"offsets": [0, 10**15]},
    "offsets before the start": {"offsets": [-130, 0]},
    "offsets reversed": {"offsets": [130, 0]},
    "offsets that are not integers": {"offsets": [0.0, 130.0]},
    "offsets missing": {"offsets": None},
}


@check("an index that contradicts itself or the file is refused before anything is read")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _good_sparse()
        _write_file(root / "good.pww", [("t", entry, raw)])
        TensorFile(root / "good.pww").close()
        for name, change in HOSTILE_ENTRIES.items():
            bad = dict(entry)
            for field, value in change.items():
                if value is None:
                    bad.pop(field, None)
                    if field == "offsets":
                        bad["offsets"] = "nowhere"
                else:
                    bad[field] = value
            _write_file(root / "bad.pww", [("t", bad, raw)])
            try:
                TensorFile(root / "bad.pww").close()
            except ValueError:
                continue
            raise AssertionError(f"accepted an index with {name}")

        # The same for dense and int8 entries.
        dense, dense_raw = _dense(torch.randn(4, 4))
        for name, change in {
            "fewer bytes than the shape": {"shape": [4, 5]},
            "more bytes than the shape": {"shape": [4, 3]},
            "a dtype of another width": {"dtype": "float64"},
            "an int8 step that is NaN": {"dtype": "int8", "shape": [64],
                                         "quant": "int8_sym", "scale": float("nan")},
            "an int8 step that is a string": {"dtype": "int8", "shape": [64],
                                              "quant": "int8_sym", "scale": "1"},
            "an int8 step that is missing": {"dtype": "int8", "shape": [64],
                                             "quant": "int8_sym"},
        }.items():
            _write_file(root / "bad.pww", [("t", {**dense, **change}, dense_raw)])
            try:
                TensorFile(root / "bad.pww").close()
            except ValueError:
                continue
            raise AssertionError(f"accepted a dense entry with {name}")

        # Data the index claims and the file does not hold.
        _write_file(root / "cut.pww", [("t", entry, raw)], drop_data=40)
        expect_raises(ValueError, lambda: TensorFile(root / "cut.pww"))
        whole = (root / "good.pww").read_bytes()
        (root / "cut2.pww").write_bytes(whole[:len(whole) // 2])
        expect_raises(ValueError, lambda: TensorFile(root / "cut2.pww"))

        # An index that is not an index at all.
        for name, footer in {
            "not JSON": b"\xff\xfe not json",
            "a list": b"[1, 2, 3]",
            "no table of tensors": b'{"format": "pww-tensors-v2"}',
            "tensors as a list": b'{"format": "pww-tensors-v2", "tensors": [1]}',
            "an entry that is a number": b'{"format": "pww-tensors-v2", "tensors": {"t": 5}}',
            "meta as a string": b'{"format": "pww-tensors-v2", "meta": "x", "tensors": {}}',
            "nesting deep enough to exhaust the parser": b"[" * 200000,
        }.items():
            _write_file(root / "bad.pww", [("t", entry, raw)], footer=footer)
            try:
                TensorFile(root / "bad.pww").close()
            except ValueError:
                continue
            raise AssertionError(f"accepted an index that is {name}")


@check("a hostile index cannot make the reader allocate what the file does not hold")
def _():
    """Offsets size the read buffer and shape sizes the result; both are checked
    against the bytes present, so a few hundred bytes cannot ask for terabytes."""
    import resource

    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _good_sparse()
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for change in ({"shape": [1 << 40], "packed_shape": [1 << 32, 10]},
                       {"offsets": [0, 1 << 44]},
                       {"shape": [1 << 20, 1 << 20]},
                       {"block": 1 << 30}):
            _write_file(root / "h.pww", [("t", {**entry, **change}, raw)])
            expect_raises(ValueError, lambda: TensorFile(root / "h.pww"))
        dense, dense_raw = _dense(torch.zeros(8))
        _write_file(root / "h.pww", [("t", {**dense, "shape": [1 << 38]}, dense_raw)])
        expect_raises(ValueError, lambda: TensorFile(root / "h.pww"))
        grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
        assert grown < 64 * 1024, f"peak memory grew by {grown} KiB"


@check("one open file can be read from several threads at once")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        g = torch.Generator().manual_seed(5)
        tensors = {f"t{i}": torch.randn(50, 200, generator=g) for i in range(12)}
        entries = []
        for i, (key, tensor) in enumerate(tensors.items()):
            entries.append((key, *(_pack(tensor) if i % 2 else _dense(tensor))))
        _write_file(root / "m.pww", entries)
        want = _decoded(entries)
        errors: list[str] = []
        with TensorFile(root / "m.pww") as handle:
            def reader(offset: int) -> None:
                keys = list(tensors)
                for step in range(300):
                    key = keys[(offset + step) % len(keys)]
                    if not torch.equal(handle.get(key, torch.float32), want[key]):
                        errors.append(key)
            threads = [threading.Thread(target=reader, args=(i,)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        assert not errors, sorted(set(errors))


# --- merge: numerics -----------------------------------------------------------


def _run_rounds(root: Path, kind_per_site: list[str], *, rounds: int, eta: float,
                beta: float, wd: float = 0.0, max_outer_rel: float = 0.0,
                options: dict | None = None, merge_options: dict | None = None,
                layouts: list[tuple[int, int]] | None = None) -> GlobalState:
    """Merge `rounds` rounds and hold each one to the float64 reference."""
    state = _state(root, **(options or {}))
    weights = [1000.0 + 500.0 * i for i in range(len(kind_per_site))]
    shares = [w / sum(weights) for w in weights]
    for index in range(rounds):
        w = _tensors(state.global_path)
        v_prev = (_tensors(state.momentum_path)
                  if state.momentum_path.is_file() and beta != 0.0 else None)
        held = _tensors(state.global_wire_path) if state.global_wire_path.is_file() else None
        if held is not None:
            os.link(state.global_wire_path, root / f"wire-{index}.pww")
        contributions, updates = [], []
        for site, kind in enumerate(kind_per_site):
            block, k = (layouts or [(256, 8)] * len(kind_per_site))[site]
            entries = _entries(_update(100 * index + site), kind, block=block, k=k)
            path = _write_file(root / f"d{index}-{site}.pww", entries,
                               meta={"base_round": index})
            updates.append(_decoded(entries))
            contributions.append(_contribution(f"site{site}", path, index, weights[site]))
        state.merge(contributions, server_learning_rate=eta, server_momentum=beta,
                    outer_wd_factor=wd, max_outer_rel=max_outer_rel,
                    max_weight_growth=1.0e3, **(merge_options or {}))
        assert state.round == index + 1 and not _leftovers(state.dir)
        want_w, want_v = _reference(w, v_prev, updates, shares, eta=eta, beta=beta,
                                    wd=wd, max_outer_rel=max_outer_rel)
        got_w, got_v = _tensors(state.global_path), _tensors(state.momentum_path)
        for key in SHAPES:
            _close(got_w[key], want_w[key], f"round {index + 1} global {key}")
            _close(got_v[key], want_v[key], f"round {index + 1} momentum {key}")

        if state.global_delta_wire and state.wire_dtype != state.storage_dtype:
            # What a site following by delta computes is the new wire file, bit
            # for bit, and the delta is what the int8 writer makes of the gap.
            wire = _tensors(state.global_wire_path)
            if held is not None:
                apply_delta_file(root / f"wire-{index}.pww", state.global_delta_path,
                                 root / "site.pww", dtype=state.wire_dtype)
                with TensorFile(root / "site.pww") as mine, \
                        TensorFile(state.global_wire_path) as fresh:
                    for key in fresh.keys:
                        assert mine.get(key).view(torch.int16).equal(
                            fresh.get(key).view(torch.int16)), (index, key)
                with TensorWriter(root / "expect.pww") as writer:
                    for key in SHAPES:
                        writer.add_quantized_int8(key, got_w[key] - held[key])
                with TensorFile(root / "expect.pww") as want, \
                        TensorFile(state.global_delta_path) as got:
                    for key in SHAPES:
                        assert want.spec(key).get("scale") == got.spec(key).get("scale"), key
                        assert torch.equal(want.read_raw(key), got.read_raw(key)), (index, key)
            for key in SHAPES:
                # bf16 keeps 8 bits: within a part in 128 of the float32 model.
                gap = (wire[key] - got_w[key]).abs().max()
                assert float(gap) <= 0.02 * (1.0 + float(got_w[key].abs().max())), key
    return state


STEPS = {
    "plain averaging": dict(eta=1.0, beta=0.0),
    "momentum and decay": dict(eta=0.7, beta=0.9, wd=1.0e-3),
    "clipped": dict(eta=1.0, beta=0.5, max_outer_rel=1.0e-3),
}
WIRE = dict(wire_dtype=torch.bfloat16, global_delta_wire=True)


@check("sparse uploads merge to the reference result, round after round")
def _():
    for name, step in STEPS.items():
        for options in ({}, WIRE):
            with scratch() as tmp:
                _run_rounds(Path(tmp), ["sparse", "sparse", "sparse"], rounds=3,
                            options=options, **step)


@check("dense int8 and bfloat16 uploads merge to the reference result")
def _():
    for name, step in STEPS.items():
        for kinds in (["int8", "int8"], ["bfloat16", "float32"]):
            with scratch() as tmp:
                _run_rounds(Path(tmp), kinds, rounds=3, options=WIRE, **step)


@check("a sparse site and an int8 site merge in the same round")
def _():
    with scratch() as tmp:
        _run_rounds(Path(tmp), ["sparse", "int8", "bfloat16"], rounds=2,
                    options=WIRE, **STEPS["momentum and decay"])


@check("sites with different k and block sizes merge in the same round")
def _():
    with scratch() as tmp:
        _run_rounds(Path(tmp), ["sparse", "sparse", "sparse"], rounds=2, options=WIRE,
                    layouts=[(256, 8), (100, 5), (64, 16)], **STEPS["plain averaging"])


@check("an upload that is sparse for some tensors and dense for others merges")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = _state(root)
        w = _tensors(state.global_path)
        update = _update(42)
        entries = [
            ("emb.weight", *_pack(update["emb.weight"])),
            ("block.0.w", *_int8(update["block.0.w"])),
            ("block.1.w", *_dense(update["block.1.w"], "bfloat16")),
            ("norm.scale", *_dense(update["norm.scale"], "float32")),
        ]
        _write_file(root / "d.pww", entries)
        state.merge([_contribution("a", root / "d.pww")],
                    server_learning_rate=1.0, server_momentum=0.0)
        want, _ = _reference(w, None, [_decoded(entries)], [1.0], eta=1.0, beta=0.0)
        got = _tensors(state.global_path)
        for key in SHAPES:
            _close(got[key], want[key], key)


@check("the result does not depend on worker count, memory budget or direct I/O")
def _():
    results = {}
    for name, merge_options in {
        "one worker": dict(workers=1, direct_io=False),
        "four workers": dict(workers=4, direct_io=False),
        "no memory to spare": dict(workers=3, memory_budget=1, direct_io=False),
        "direct": dict(workers=3, direct_io=True),
    }.items():
        with scratch() as tmp:
            state = _run_rounds(Path(tmp), ["sparse", "int8"], rounds=2, options=WIRE,
                                merge_options=merge_options, **STEPS["momentum and decay"])
            results[name] = {path.name: path.read_bytes() for path in (
                state.global_path, state.momentum_path, state.global_wire_path,
                state.global_delta_path)}
    first = results.pop("one worker")
    for name, other in results.items():
        for file_name, content in first.items():
            assert content == other[file_name], \
                f"{file_name} differs between one worker and {name}"


@check("without momentum the buffer is the model itself, and momentum resumes from it")
def _():
    """With beta = 0, v_next is w_next: momentum.pww is one more name for
    global.pww rather than a second copy. A later round with momentum must find
    v_prev = w there, which is what it would have had."""
    with scratch() as tmp:
        root = Path(tmp)
        state = _state(root)
        entries = _entries(_update(1))
        _write_file(root / "d0.pww", entries)
        state.merge([_contribution("a", root / "d0.pww")],
                    server_learning_rate=1.0, server_momentum=0.0)
        assert state.momentum_path.is_file()
        assert os.path.samefile(state.global_path, state.momentum_path)
        with TensorFile(state.momentum_path) as momentum:
            assert momentum.meta.get("round") == 1
        w = _tensors(state.global_path)

        entries = _entries(_update(2))
        _write_file(root / "d1.pww", entries)
        state.merge([_contribution("a", root / "d1.pww", 1)],
                    server_learning_rate=0.8, server_momentum=0.9)
        assert not os.path.samefile(state.global_path, state.momentum_path)
        want_w, want_v = _reference(w, w, [_decoded(entries)], [1.0], eta=0.8, beta=0.9)
        got_w, got_v = _tensors(state.global_path), _tensors(state.momentum_path)
        for key in SHAPES:
            _close(got_w[key], want_w[key], key)
            _close(got_v[key], want_v[key], key)

        # And back: the link replaces the buffer, it does not write through it.
        _write_file(root / "d2.pww", _entries(_update(3)))
        state.merge([_contribution("a", root / "d2.pww", 2)],
                    server_learning_rate=1.0, server_momentum=0.0)
        assert os.path.samefile(state.global_path, state.momentum_path)
        assert GlobalState(root / "state").round == 3


# --- merge: uploads that cannot be used ---------------------------------------


def _bad_uploads(root: Path) -> dict[str, Path]:
    """One file per way an upload can be unusable, each for round 0 of `_model`."""
    good = _entries(_update(900))
    by_key = {key: (entry, raw) for key, entry, raw in good}
    out: dict[str, Path] = {}

    def variant(name: str, key: str = "block.0.w", *, entry: dict | None = None,
                raw: bytes | None = None, drop: tuple[str, ...] = (),
                extra: list | None = None, **kwargs) -> None:
        entries = []
        for k, e, r in good:
            if k in drop:
                continue
            if k == key:
                e = {**e, **(entry or {})}
                r = raw if raw is not None else r
            entries.append((k, e, r))
        entries += extra or []
        out[name] = _write_file(root / f"bad-{len(out)}.pww", entries, **kwargs)

    variant("packed data cut short", drop_data=64, key="norm.scale")
    variant("k of zero", entry={"k": 0})
    variant("k above 256", entry={"k": 300})
    variant("block of zero", entry={"block": 0})
    variant("block above 256", entry={"block": 1024})
    variant("packed_shape inconsistent with shape, block and k",
            entry={"packed_shape": [12, 10]})
    variant("lo that is NaN", entry={"lo": float("nan")})
    variant("hi that is infinite", entry={"hi": float("inf")})
    variant("hi that is negative", entry={"hi": -1.0})
    variant("an index claiming terabytes", entry={"offsets": [0, 1 << 42]})
    variant("a tensor missing", drop=("block.1.w",))
    variant("a tensor the model does not have",
            extra=[("block.9.w", *_dense(torch.zeros(4, 4)))])
    variant("a tensor of another shape", key="emb.weight",
            entry=_pack(torch.zeros(64, 40))[0], raw=_pack(torch.zeros(64, 40))[1])
    variant("an index that is not JSON", footer=b"{ not json")

    out["a file that is not a tensor file"] = root / "garbage.pww"
    out["a file that is not a tensor file"].write_bytes(os.urandom(4096))
    out["an empty file"] = root / "empty.pww"
    out["an empty file"].write_bytes(b"")

    # Faults only the data shows: found while merging, not when opening.
    entry, raw = _pack(_update(900)["block.1.w"], 100, 4)
    packed = bytearray(raw)
    packed[len(packed) // 2 // 5 * 5] = 250
    variant("an index outside its block", key="block.1.w", entry=entry, raw=bytes(packed))
    nan = _update(900)["norm.scale"].clone()
    nan[3] = float("nan")
    variant("NaN in a dense tensor of a sparse upload", key="norm.scale",
            entry=_dense(nan, "bfloat16")[0], raw=_dense(nan, "bfloat16")[1])
    variant("levels far beyond the weights", entry={"lo": 1.0e20, "hi": 1.0e30})
    return out


@check("an unusable upload is refused alone and the other sites are merged")
def _():
    """Each of these used to raise out of the merge (or, for the last ones, was
    averaged in): the round was lost for every site, every round the upload came
    back. Now the site that sent it is left out and the round is the others'."""
    with scratch() as tmp:
        probe = Path(tmp)
        names = list(_bad_uploads(probe))
    for name in names:
        with scratch() as tmp:
            root = Path(tmp)
            state = _state(root, **WIRE)
            w = _tensors(state.global_path)
            bad = _bad_uploads(root)[name]
            good_entries = _entries(_update(5))
            good = _write_file(root / "good.pww", good_entries)
            other_entries = _entries(_update(6), "int8")
            other = _write_file(root / "other.pww", other_entries)
            seen = []

            def policy(merged):
                seen.append([item.cluster for item in merged])
                return 1.0, 0.0, 0.0

            try:
                state.merge(
                    [_contribution("good", good, weight=1.0),
                     _contribution("bad", bad, weight=5.0),
                     _contribution("other", other, weight=3.0)],
                    max_weight_growth=1.0e3, step_policy=policy)
            except Exception as exc:  # noqa: BLE001
                raise AssertionError(
                    f"{name}: the merge raised {type(exc).__name__}: {exc}") from None
            assert state.round == 1, name
            assert state.last_merged_clusters == ["good", "other"], \
                (name, state.last_merged_clusters)
            assert seen[-1] == ["good", "other"], (name, seen)
            assert "bad" not in state.clusters \
                or state.clusters["bad"].rounds_contributed == 0, name
            want, _ = _reference(w, None, [_decoded(good_entries), _decoded(other_entries)],
                                 [0.25, 0.75], eta=1.0, beta=0.0)
            got = _tensors(state.global_path)
            for key in SHAPES:
                _close(got[key], want[key], f"{name}: {key}")
            assert not _leftovers(state.dir), (name, _leftovers(state.dir))
            again = GlobalState(root / "state", **WIRE)
            assert again.round == 1 and again.total_tokens == 2000, name


@check("a round of nothing but unusable uploads leaves the model as it was")
def _():
    with scratch() as tmp:
        probe = Path(tmp)
        names = list(_bad_uploads(probe))
    for name in names:
        with scratch() as tmp:
            root = Path(tmp)
            state = _state(root, **WIRE)
            before = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
            bad = _bad_uploads(root)[name]
            try:
                state.merge([_contribution("bad", bad)], server_learning_rate=1.0,
                            server_momentum=0.0, max_weight_growth=1.0e3)
            except NonFiniteContribution:
                pass                         # what the strategy treats as "no merge"
            except Exception as exc:  # noqa: BLE001
                raise AssertionError(
                    f"{name}: raised {type(exc).__name__}, which ends the round "
                    f"with a traceback instead of a refusal: {exc}") from None
            else:
                raise AssertionError(f"{name}: merged")
            assert state.round == 0, name
            after = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
            assert after == before, (name, sorted(set(after) ^ set(before)))


@check("the strategy merges the usable sites of a round with a malformed upload")
def _():
    from pww.central.roundtypes import FitRes
    from pww.central.strategy import FedMom

    with scratch() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = _state(root)
        strategy = FedMom(state=state, blob_root=blobs, blob_url="http://vm:1",
                          run_id="t", keep_rounds=0, server_learning_rate=1.0,
                          server_momentum=0.0)

        def reply(cluster: str, entries, **change):
            name = proto.delta_blob("t", state.round, cluster)
            _write_file(blobs / name, entries, **change)
            return (None, FitRes(num_examples=1000, metrics={
                proto.CLUSTER: cluster, proto.DELTA_BLOB: name,
                proto.BASE_ROUND: state.round, proto.STEPS: 10}))

        entry, raw = _pack(_update(1)["emb.weight"])
        broken = [(k, ({**e, "k": 0} if k == "emb.weight" else e), r)
                  for k, e, r in _entries(_update(1))]
        merged, metrics = strategy.aggregate_fit(
            1, [reply("lumi", _entries(_update(2))), reply("rogue", broken)], [])
        assert merged is True and metrics["clusters_merged"] == 1, metrics
        assert state.round == 1 and state.last_merged_clusters == ["lumi"]

        # The rogue alone: no merge, no exception, and the run goes on.
        merged, _ = strategy.aggregate_fit(2, [reply("rogue", broken)], [])
        assert merged is False and state.round == 1
        merged, _ = strategy.aggregate_fit(3, [reply("lumi", _entries(_update(3)))], [])
        assert merged is True and state.round == 2


@check("each cluster is told the round of its own last merged delta")
def _():
    """The site commits its error feedback only for a delta the server merged.

    Merged: the round the delta was computed against. Left out (stale, refused,
    or never arrived): the value it had before. Kept across a server restart
    between the merge and the next instruction, and across a merge that a kill
    interrupted after its commit record.
    """
    from pww.central.roundtypes import FitRes
    from pww.central.strategy import FedMom

    class Client:
        def __init__(self, cid):
            self.cid = cid

    class Manager:
        def __init__(self, *names):
            self.clients = [Client(name) for name in names]

        def num_available(self):
            return len(self.clients)

        def sample(self, num_clients, min_num_clients=None):
            return self.clients[:num_clients]

    with scratch() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = _state(root)

        def strategy_over(current):
            return FedMom(state=current, blob_root=blobs, blob_url="http://vm:1",
                          run_id="t", keep_rounds=2, server_learning_rate=1.0,
                          server_momentum=0.0)

        def told(strategy, round_index):
            ins = strategy.configure_fit(round_index, Manager("lumi", "snellius", "new"))
            return {client.cid: one.config[proto.DELTA_MERGED_ROUND] for client, one in ins}

        def reply(cluster, entries, base_round):
            name = proto.delta_blob("t", base_round, cluster)
            _write_file(blobs / name, entries)
            return (None, FitRes(num_examples=1000, metrics={
                proto.CLUSTER: cluster, proto.DELTA_BLOB: name,
                proto.BASE_ROUND: base_round, proto.STEPS: 10}))

        strategy = strategy_over(state)
        strategy._publish_global(0)
        assert told(strategy, 1) == {"lumi": -1, "snellius": -1, "new": -1}

        # Round 0: both merged.
        strategy.aggregate_fit(1, [reply("lumi", _entries(_update(1)), 0),
                                   reply("snellius", _entries(_update(2)), 0)], [])
        assert state.round == 1
        assert told(strategy, 2) == {"lumi": 0, "snellius": 0, "new": -1}

        # Round 1: lumi merged; snellius sends an upload that is refused.
        broken = [(k, ({**e, "hi": float("nan")} if "hi" in e else e), r)
                  for k, e, r in _entries(_update(3))]
        strategy.aggregate_fit(2, [reply("lumi", _entries(_update(4)), 1),
                                   reply("snellius", broken, 1)], [])
        assert state.round == 2
        assert told(strategy, 3) == {"lumi": 1, "snellius": 0, "new": -1}

        # Round 2: lumi merged; snellius is stale (computed against round 1).
        strategy.aggregate_fit(3, [reply("lumi", _entries(_update(5)), 2),
                                   reply("snellius", _entries(_update(6)), 1)], [])
        assert state.round == 3
        assert told(strategy, 4) == {"lumi": 2, "snellius": 0, "new": -1}

        # Round 3: only snellius reports; lumi never arrives.
        strategy.aggregate_fit(4, [reply("snellius", _entries(_update(7)), 3)], [])
        assert told(strategy, 5) == {"lumi": 2, "snellius": 3, "new": -1}

        # A restart between the merge and the next instruction.
        restarted = strategy_over(GlobalState(root / "state"))
        assert told(restarted, 5) == {"lumi": 2, "snellius": 3, "new": -1}

        # A round with nothing mergeable moves nobody.
        restarted.aggregate_fit(5, [reply("lumi", broken, 4)], [])
        assert told(restarted, 6) == {"lumi": 2, "snellius": 3, "new": -1}

        # Killed after the commit record, before the files are in place: the
        # restarted server finishes the merge and reports it as merged.
        state = restarted.state
        real_replace, calls = os.replace, [0]

        def dying_replace(src, dst):
            if str(src).endswith(".next"):
                raise KeyboardInterrupt("killed")
            return real_replace(src, dst)

        _write_file(root / "k.pww", _entries(_update(8)))
        gs.os.replace = dying_replace
        try:
            state.merge([_contribution("lumi", root / "k.pww", 4)],
                        server_learning_rate=1.0, server_momentum=0.0)
        except KeyboardInterrupt:
            pass
        finally:
            gs.os.replace = real_replace
        resumed = strategy_over(GlobalState(root / "state"))
        assert resumed.state.round == 5
        assert told(resumed, 7) == {"lumi": 4, "snellius": 3, "new": -1}


@check("a level of zero decodes to zeros without emptying the tensor")
def _():
    """An encoder may send lo == 0 with hi > 0: the low codes are exact zeros and
    the high ones are not. Only lo == hi == 0 is an all-zero tensor."""
    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _pack(torch.randn(5, 300))
        entry = {**entry, "lo": 0.0}
        _write_file(root / "z.pww", [("t", entry, raw)])
        want = _unpack(entry, raw)
        assert int((want != 0).sum()) > 0 and float(want.abs().max()) == \
            float(torch.tensor(entry["hi"], dtype=torch.float32))
        with TensorFile(root / "z.pww") as handle:
            assert torch.equal(handle.get("t"), want)
            acc = torch.zeros(5, 300)
            assert handle.add_sparse_into("t", acc) == entry["hi"]
            assert torch.equal(acc, want)
            rebuilt = torch.zeros(1500)
            for indices, values in handle.sparse_chunks("t"):
                rebuilt.index_add_(0, indices, values)
            assert torch.equal(rebuilt.reshape(5, 300), want)


@check("a block that repeats an index adds the repeats; nothing else moves")
def _():
    """No encoder writes one, and a site gains nothing by it that a larger `hi`
    would not give; the point is that the decode stays inside the block."""
    with scratch() as tmp:
        root = Path(tmp)
        entry, raw = _pack(torch.randn(2, 256), 256, 8)
        packed = bytearray(raw)
        packed[0:8] = bytes([7] * 8)
        packed[8:10] = bytes([0xFF, 0xFF])                 # eight times +hi
        _write_file(root / "r.pww", [("t", entry, bytes(packed))])
        with TensorFile(root / "r.pww") as handle:
            got = handle.get("t").reshape(-1)
        assert abs(float(got[7]) - 8 * entry["hi"]) < 1e-5
        assert int((got[:256] != 0).sum()) == 1 and int((got[256:] != 0).sum()) == 8


# --- durability -----------------------------------------------------------------


@check("a server killed at any rename of a sparse merge resumes on one round")
def _():
    files = ("global.pww", "momentum.pww", "global-wire.pww", "global-delta-wire.pww")
    for beta in (0.0, 0.9):
        for crash_after in (None, 0, 1, 2, 3, 4):
            with scratch() as tmp:
                root = Path(tmp)
                state = _state(root, **WIRE)
                for index in range(2):                     # reach steady state
                    _write_file(root / f"w{index}.pww", _entries(_update(index)))
                    state.merge([_contribution("a", root / f"w{index}.pww", index)],
                                server_learning_rate=0.7, server_momentum=beta)
                before = {name: _tensors(state.dir / name) for name in files}

                # What the finished round must be, from an undisturbed copy.
                import shutil
                shutil.copytree(state.dir, root / "twin")
                _write_file(root / "d.pww", _entries(_update(50)))
                twin = GlobalState(root / "twin", **WIRE)
                twin.merge([_contribution("a", root / "d.pww", 2)],
                           server_learning_rate=0.7, server_momentum=beta)
                after = {name: _tensors(root / "twin" / name) for name in files}

                real_replace, calls = os.replace, [0]

                def dying_replace(src, dst):
                    if str(src).endswith(".next") or str(src).endswith(gs.COMMIT_NAME):
                        if calls[0] == crash_after:
                            raise KeyboardInterrupt("killed")
                        calls[0] += 1
                    return real_replace(src, dst)

                gs.os.replace = dying_replace
                try:
                    state.merge([_contribution("a", root / "d.pww", 2)],
                                server_learning_rate=0.7, server_momentum=beta)
                except KeyboardInterrupt:
                    pass
                finally:
                    gs.os.replace = real_replace
                again = GlobalState(root / "state", **WIRE)
                assert again.round == 3, (beta, crash_after, again.round)
                assert not _leftovers(again.dir), (beta, crash_after)
                for name in files:
                    got = _tensors(again.dir / name)
                    for key in SHAPES:
                        assert torch.equal(got[key], after[name][key]), \
                            (beta, crash_after, name, key)
                assert any(not torch.equal(before["global.pww"][key],
                                           after["global.pww"][key]) for key in SHAPES)


@check("a merge that fails while writing leaves no file behind and costs nothing")
def _():
    """A write error part-way (a full disk) on any of the four files, or a worker
    failing: the staged files are removed, the round is unchanged, and the same
    uploads merge once the cause is gone."""
    for victim in ("global.pww", "momentum.pww", "global-wire.pww",
                   "global-delta-wire.pww", "close"):
        with scratch() as tmp:
            root = Path(tmp)
            state = _state(root, **WIRE)
            _write_file(root / "d0.pww", _entries(_update(1)))
            state.merge([_contribution("a", root / "d0.pww")],
                        server_learning_rate=0.7, server_momentum=0.9)
            before = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
            _write_file(root / "d1.pww", _entries(_update(2)))

            real_add, real_close = TensorWriter.add, TensorWriter.close
            count = [0]

            def failing_add(self, key, tensor, **kw):
                if self.path.name.startswith(victim):
                    count[0] += 1
                    if count[0] == 2:
                        raise OSError(28, "No space left on device")
                return real_add(self, key, tensor, **kw)

            def failing_close(self):
                if victim == "close" and self.path.name.startswith("global-wire"):
                    raise OSError(28, "No space left on device")
                return real_close(self)

            TensorWriter.add, TensorWriter.close = failing_add, failing_close
            try:
                expect_raises(OSError, lambda: state.merge(
                    [_contribution("a", root / "d1.pww", 1)],
                    server_learning_rate=0.7, server_momentum=0.9, workers=3))
            finally:
                TensorWriter.add, TensorWriter.close = real_add, real_close
            assert not _leftovers(state.dir), (victim, _leftovers(state.dir))
            after = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
            assert after == before, victim
            assert not [t.name for t in threading.enumerate()
                        if t.name.startswith(("pww-merge", "pww-write"))], victim

            # As the round loop does after a failed merge, then the retry.
            state._recover()
            state._load_meta()
            assert state.round == 1
            state.merge([_contribution("a", root / "d1.pww", 1)],
                        server_learning_rate=0.7, server_momentum=0.9)
            assert state.round == 2 and not _leftovers(state.dir)


@check("a merged tensor that turns non-finite aborts the round with nothing changed")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        big = {key: torch.full(shape, 3.0e38) for key, shape in SHAPES.items()}
        write_state_dict(root / "init.pww", big)
        state = GlobalState(root / "state", **WIRE)
        state.initialise_from_file(root / "init.pww")
        before = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
        update = {key: torch.full(shape, 3.0e38) for key, shape in SHAPES.items()}
        _write_file(root / "d.pww", [(k, *_dense(t)) for k, t in update.items()])
        expect_raises(NonFiniteContribution, lambda: state.merge(
            [_contribution("a", root / "d.pww")],
            server_learning_rate=1.0, server_momentum=0.0), contains="non-finite")
        after = {p.name: p.read_bytes() for p in state.dir.iterdir() if p.is_file()}
        assert after == before and state.round == 0


@check("sites following sparse rounds by int8 delta hold the server's wire model")
def _():
    """Sixty rounds of sparse uploads with outer weight decay: a site that applies
    each global delta and one that downloads the model agree bit for bit."""
    import shutil

    with scratch() as tmp:
        root = Path(tmp)
        state = _state(root, **WIRE)
        site = root / "site.pww"
        shutil.copyfile(state.global_wire_path, site)
        for index in range(60):
            paths = []
            for s in range(2):
                paths.append(_write_file(root / f"d{s}.pww",
                                         _entries(_update(1000 + 2 * index + s))))
            state.merge([_contribution(f"s{s}", paths[s], index) for s in range(2)],
                        server_learning_rate=0.9, server_momentum=0.5,
                        outer_wd_factor=1.0e-3)
            apply_delta_file(site, state.global_delta_path, root / "next.pww",
                             dtype=torch.bfloat16)
            os.replace(root / "next.pww", site)
            with TensorFile(site) as mine, TensorFile(state.global_wire_path) as fresh:
                for key in fresh.keys:
                    assert torch.equal(mine.get(key), fresh.get(key)), (index, key)


@check("the direct writer produces the bytes a plain file would")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        try:
            direct = gs._DirectFile(root / "direct.bin")
        except OSError:
            print("        (skipped: no O_DIRECT on this volume)")
            return
        g = torch.Generator().manual_seed(9)
        pieces = [os.urandom(n) for n in (8, 1, 4095, 4096, 4097, 70000, 0, 63)]
        big = torch.randint(0, 255, (40 << 20,), generator=g, dtype=torch.uint8)
        pieces.insert(3, big.numpy().data)                    # spans several buffers
        expected = bytearray()
        for index, piece in enumerate(pieces):
            direct.write(piece)
            expected += bytes(piece)
            if index == 5:
                direct.flush()                                # a flush mid-stream
        direct.flush()
        os.fsync(direct.fileno())
        direct.close()
        assert (root / "direct.bin").read_bytes() == bytes(expected)


def main() -> int:
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print()
        for name, exc in FAILED:
            print(f"FAILED  {name}")
            print(f"        {type(exc).__name__}: {exc}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
