"""CPU-only tests for the device-resident reference of sparse rounds.

    python3 tests/test_sparse_device.py

Four layers:

  arithmetic  a round applied to shards (`sparsedevice.DeviceShards`) against
              `sparseround.RoundUpdate.apply` on the whole tensor and against the
              same round written out one float32 operation at a time in numpy,
              for 1 to 40 shards; the outer step likewise; the digest of the
              shards against the digest of the tensor
  one site    the delta taken against the device reference is the bytes the file
              path writes, error feedback included; snapshots; what makes the
              mode refuse
  sites       the real `DiLoCoRoundClient` and the real `PWWFedMom`, joined by a
              directory: 220 rounds of device sites, file sites and the central
              node bit for bit; restarts, a joiner, a site that misses rounds, a
              perturbed device state found and rebuilt; outer momentum
              replicated on the sites
  ranks       the same code on real distributed tensors over 2, 3 and 8 gloo
              processes: uneven rows, ranks with no rows of a small tensor, the
              round client's broadcasts and the workers' loop
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from pww.titan import round_client as rc
except ModuleNotFoundError:
    for name in [m for m in sys.modules if m.startswith("pww.titan")]:
        del sys.modules[name]
    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    stand_in = types.ModuleType("pww.titan.trainer")
    stand_in.FederatedTrainer = object
    sys.modules["pww.titan.trainer"] = stand_in
    from pww.titan import round_client as rc

from pww import blobhash  # noqa: E402
from pww import delta as pww_delta  # noqa: E402
from pww import fedproto as proto  # noqa: E402
from pww import sparsedevice as sd  # noqa: E402
from pww import sparseround as sr  # noqa: E402
from pww.central import blobstore  # noqa: E402
from pww.central.globalstate import GlobalState  # noqa: E402
from pww.central.roundtypes import FitRes  # noqa: E402
from pww.central.strategy import FedMom  # noqa: E402
from pww.tensorio import TensorFile, TensorWriter, write_state_dict  # noqa: E402

DiLoCoRoundClient = rc.DiLoCoRoundClient

PASSED, FAILED, SKIPPED = [], [], []
CHECK_TIMEOUT_S = 600
TOKEN = "sparse-device-token"
RANK_WORKER = "--rank-worker"
RANK_DONE = "rank-finished-every-check"


class Skip(Exception):
    """A check that cannot run here."""


def check(name: str):
    def decorator(fn):
        import signal

        if RANK_WORKER in sys.argv:
            return fn
        only = os.environ.get("PWW_TEST_ONLY")
        if only and only not in name:
            return fn

        def on_timeout(signum, frame):
            raise TimeoutError(f"exceeded {CHECK_TIMEOUT_S}s")

        previous = signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(CHECK_TIMEOUT_S)
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}", flush=True)
        except Skip as exc:
            SKIPPED.append(name)
            print(f"  SKIP  {name}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
            if os.environ.get("PWW_TEST_TRACE"):
                import traceback

                traceback.print_exc()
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


def scratch() -> tempfile.TemporaryDirectory:
    base = os.environ.get("PWW_TEST_TMPDIR") or os.environ.get("PWW_SCRATCH")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()


# --- a small model, uploads for it, and ranks that hold rows of it ----------------

# A tensor whose size is not a multiple of the block and whose rows do not divide
# by any rank count used here, one that does, one too small to be sparse, a 1-d
# one, and one with fewer rows than an 8-rank job has ranks.
SHAPES = {"emb.weight": (37, 71), "mlp.weight": (48, 64), "small.weight": (10, 10),
          "norm.weight": (64,), "tiny.weight": (3, 400)}


def initial_model(seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    model = {}
    for key, shape in SHAPES.items():
        magnitude = torch.exp(torch.empty(shape).uniform_(-4.6, 0.0, generator=gen))
        sign = torch.where(torch.rand(shape, generator=gen) < 0.5, -1.0, 1.0)
        model[key] = magnitude * sign
    return model


def write_upload(path: Path, seed: int, base_round: int, *, scale: float = 3e-4,
                 block: int = 256, k: int = 8,
                 like: dict[str, torch.Tensor] | None = None) -> Path:
    gen = torch.Generator().manual_seed(seed)
    with TensorWriter(path, meta={"kind": "delta", "base_round": base_round}) as writer:
        for key, shape in SHAPES.items():
            update = torch.randn(shape, generator=gen) * scale
            if like is not None:
                update = update * like[key].abs()
            writer.add_sparseloco_2bit(key, update, block=block, k=k)
    return path


def read_model(path: Path) -> dict[str, torch.Tensor]:
    with TensorFile(path) as handle:
        return {key: handle.get(key, torch.float32) for key in handle.keys}


def same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    """Bit for bit, which `torch.equal` is not: it takes -0.0 for 0.0."""
    return set(a) == set(b) and all(
        a[k].shape == b[k].shape
        and torch.equal(a[k].contiguous().view(torch.int32), b[k].contiguous().view(torch.int32))
        for k in a)


def bits(a: torch.Tensor) -> torch.Tensor:
    return a.contiguous().view(-1).view(torch.int32)


class _Mesh:
    def __init__(self, parts: int, mine: int):
        self.parts, self.mine = parts, mine

    def size(self, dim: int) -> int:
        return self.parts

    def get_local_rank(self, dim: int) -> int:
        return self.mine


class _Split:
    def __init__(self, dim: int = 0):
        self.dim = dim


class RowsOf:
    """One rank's part of a parameter split along its first dimension in equal
    chunks, as FSDP2 hands it out: what `sparseround.shard_span` looks at."""

    def __init__(self, full: torch.Tensor, parts: int, mine: int, *, split: int = 0):
        self.shape = full.shape
        chunk = -(-full.shape[0] // parts)
        start = min(full.shape[0], chunk * mine)
        self._local = full[start:start + chunk].clone()
        self.placements = (_Split(split),)
        self.device_mesh = _Mesh(parts, mine)
        self.dtype = full.dtype

    def to_local(self) -> torch.Tensor:
        return self._local


def ranks_of(model: dict[str, torch.Tensor], parts: int, **kwargs) -> list[sd.DeviceShards]:
    return [sd.DeviceShards(
        sorted((key, RowsOf(value, parts, mine)) for key, value in model.items()), **kwargs)
        for mine in range(parts)]


def joined(ranks: list[sd.DeviceShards], *, momentum: bool = False
           ) -> dict[str, torch.Tensor]:
    """The whole tensors the ranks hold between them."""
    return {key: torch.cat([(r.momentum if momentum else r.reference)[key] for r in ranks])
            .view(SHAPES[key]) for key in SHAPES}


def joined_digests(ranks: list[sd.DeviceShards]) -> dict[str, int]:
    return {key: sum(r.digests[key] for r in ranks) & sr._MASK for key in SHAPES}


def make_round(directory: Path, number: int, *, prev: str = "", block: int = 256,
               k: int = 8, scales: dict | None = None, outer: sr.OuterStep | None = None,
               like: dict | None = None, clusters=("lumi", "snellius", "ucl")):
    sites, files = [], {}
    for position, cluster in enumerate(clusters):
        path = write_upload(directory / f"r{number}-{cluster}.pww", number * 100 + position,
                            number - 1, block=block, k=k, like=like)
        files[cluster] = path
        sites.append({"cluster": cluster, "weight": [0.5, 0.3, 0.2][position],
                      "digest": sr.upload_digest(path), "size": path.stat().st_size})
    manifest = sr.build_manifest(round_index=number, instance="inst", prev=prev,
                                 sites=sites, scales=scales, outer=outer)
    return manifest, files


# --- arithmetic ------------------------------------------------------------------


def numpy_round(model: dict[str, np.ndarray], manifest: dict, files: dict[str, Path]) -> None:
    """The entries of one round, one float32 operation per line, in place."""
    eta = (manifest.get("outer") or {}).get("eta", 1.0)
    for site in manifest["sites"]:
        with TensorFile(files[site["cluster"]]) as upload:
            for key, tensor in model.items():
                scale = np.float32(site["weight"])
                factor = manifest["scales"].get(key, 1.0)
                if factor != 1.0:
                    scale = np.float32(scale * np.float32(factor))
                if eta != 1.0:
                    scale = np.float32(scale * np.float32(eta))
                flat = tensor.reshape(-1)
                if not upload.is_sparse(key):
                    update = upload.get(key, torch.float32).numpy().reshape(-1)
                    for j in range(flat.size):
                        flat[j] = np.float32(flat[j] + np.float32(update[j] * scale))
                    continue
                spec = upload.sparse_spec(key)
                rows = upload.read_raw(key).numpy()
                levels = np.array([-spec.lo, -spec.hi, spec.lo, spec.hi], dtype=np.float32)
                terms = [np.float32(level * scale) for level in levels]
                for slot in range(spec.k):
                    for row in range(spec.blocks):
                        j = row * spec.block + int(rows[row, slot])
                        if j >= flat.size:
                            continue
                        code = (int(rows[row, spec.k + slot // 4]) >> (2 * (slot % 4))) & 3
                        flat[j] = np.float32(flat[j] + terms[code])


def numpy_outer(ahead: np.ndarray, behind: np.ndarray | None, outer: dict, ndim: int):
    """The dense half of an outer step, one float32 operation per line. Returns
    (model, look-ahead iterate or None)."""
    beta, decay = outer["beta"], np.float32(outer["decay"])
    shrink = outer["decay"] != 1.0 and ndim >= 2
    if beta == 0.0:
        return (np.float32(ahead * decay) if shrink else ahead), None
    raised = np.float32(ahead * np.float32(1.0 + beta))
    lowered = np.float32(behind * np.float32(beta))
    model = np.float32(raised - lowered)
    if shrink:
        return np.float32(model * decay), np.float32(ahead * decay)
    return model, ahead


@check("a round applied to shards is RoundUpdate.apply on the tensor, bits and digest")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        base = initial_model()
        write_state_dict(tmp / "base.pww", base)
        for parts in (1, 2, 3, 8, 40):
            for block, k in ((256, 8), (100, 6), (7, 3)):
                ranks = ranks_of(base, parts)
                for one in ranks:
                    one.load_base(str(tmp / "base.pww"), 0, "inst")
                assert same(joined(ranks), base)
                whole = {key: value.clone() for key, value in base.items()}
                digests = {key: sr.tensor_digest(value) for key, value in whole.items()}
                assert joined_digests(ranks) == digests
                for number in range(1, 4):
                    manifest, files = make_round(
                        tmp, number, block=block, k=k, like=base,
                        scales={"mlp.weight": 0.37} if number == 2 else None)
                    for one in ranks:
                        one.apply(manifest, files)
                    with sr.RoundUpdate(manifest, files) as update:
                        for key in whole:
                            change = update.apply(key, whole[key].reshape(-1), digest=True)
                            digests[key] = (digests[key] + change) & sr._MASK
                    assert same(joined(ranks), whole), (parts, block, number)
                    assert joined_digests(ranks) == digests, (parts, block, number)
                    assert all(one.verify() == "" for one in ranks)
                    assert all(one.round == number for one in ranks)
                # Ranks beyond the rows of a tensor hold nothing of it.
                if parts == 8:
                    assert [one.counts["tiny.weight"] for one in ranks] == [400] * 3 + [0] * 5


@check("shards follow a round written out in numpy, one float32 operation at a time")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        base = initial_model(3)
        write_state_dict(tmp / "base.pww", base)
        ranks = ranks_of(base, 3)
        for one in ranks:
            one.load_base(str(tmp / "base.pww"), 0, "inst")
        reference = {key: value.numpy().copy() for key, value in base.items()}
        for number in range(1, 4):
            manifest, files = make_round(tmp, number, like=base, block=64, k=4,
                                         scales={"emb.weight": 0.5})
            numpy_round(reference, manifest, files)
            for one in ranks:
                one.apply(manifest, files)
        assert same(joined(ranks), {k: torch.from_numpy(v) for k, v in reference.items()})


@check("an index repeated inside a block lands on shards as it does on the tensor")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        shape = (37, 71)
        gen = torch.Generator().manual_seed(5)
        # Values next to which the two terms do not commute in float32.
        base = {"w": torch.randn(shape, generator=gen) * 1e-2}
        write_state_dict(tmp / "base.pww", base)
        upload = tmp / "up.pww"
        block, k = 64, 4
        blocks = -(-shape[0] * shape[1] // block)
        rows = torch.zeros((blocks, k + 1), dtype=torch.uint8)
        rows[:, :k] = torch.randint(0, block, (blocks, k), generator=gen).to(torch.uint8)
        rows[::2, 1] = rows[::2, 0]
        rows[::3, 3] = rows[::3, 0]
        rows[:, k] = torch.randint(0, 256, (blocks,), generator=gen).to(torch.uint8)
        writer = TensorWriter(upload, meta={"kind": "delta"})
        writer._handle.write(rows.numpy().tobytes())
        writer._entries["w"] = {
            "dtype": "uint8", "shape": list(shape), "packed_shape": list(rows.shape),
            "offsets": [0, rows.numel()], "quant": "sparseloco_2bit", "block": block,
            "k": k, "lo": 0.011, "hi": 0.3}
        writer._offset = rows.numel()
        writer.close()
        manifest = sr.build_manifest(
            round_index=1, instance="inst", prev="",
            sites=[{"cluster": "a", "weight": 0.61, "digest": sr.upload_digest(upload),
                    "size": upload.stat().st_size}])
        whole = base["w"].clone()
        with sr.RoundUpdate(manifest, {"a": upload}) as update:
            change = update.apply("w", whole.reshape(-1), digest=True)
        for parts in (1, 2, 5):
            ranks = [sd.DeviceShards([("w", RowsOf(base["w"], parts, mine))])
                     for mine in range(parts)]
            for one in ranks:
                one.load_base(str(tmp / "base.pww"), 0, "inst")
                one.apply(manifest, {"a": upload})
            got = torch.cat([one.reference["w"] for one in ranks]).view(shape)
            assert torch.equal(bits(got), bits(whole)), parts
            assert sum(one.digests["w"] for one in ranks) & sr._MASK == (
                sr.tensor_digest(base["w"]) + change) & sr._MASK
        # The order is the documented one, slot by slot, and it matters here:
        # with the slots taken last to first the bits differ somewhere, or this
        # check would pass whatever order a device used.
        scale = np.float32(0.61)
        terms = [np.float32(np.float32(level) * scale) for level in (-0.011, -0.3, 0.011, 0.3)]
        packed = rows.numpy()

        def by_slots(order) -> np.ndarray:
            flat = base["w"].numpy().copy().reshape(-1)
            for slot in order:
                for row in range(blocks):
                    j = row * block + int(packed[row, slot])
                    if j < flat.size:
                        code = (int(packed[row, k]) >> (2 * slot)) & 3
                        flat[j] = np.float32(flat[j] + terms[code])
            return flat

        assert torch.equal(bits(torch.from_numpy(by_slots(range(k)))), bits(whole))
        assert not torch.equal(bits(torch.from_numpy(by_slots(reversed(range(k))))),
                               bits(whole)), "the repeats do not show the order"


@check("the outer step on shards is the central node's function and the numpy one")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        base = initial_model(1)
        write_state_dict(tmp / "base.pww", base)
        steps = [None, sr.OuterStep(0.7, 0.9), sr.OuterStep(0.7, 0.9, 1 - 3e-4),
                 sr.OuterStep(1.0, 0.5), None, sr.OuterStep(0.8, 0.0, 1 - 1e-3),
                 sr.OuterStep(0.9, 0.95, 1 - 1e-4), sr.OuterStep(0.9, 0.95)]
        for parts in (1, 3, 8):
            ranks = ranks_of(base, parts, outer=True)
            for one in ranks:
                one.load_base(str(tmp / "base.pww"), 0, "inst")
            whole = {key: value.clone().reshape(-1) for key, value in base.items()}
            ahead: dict[str, torch.Tensor | None] = {key: None for key in base}
            model_np = {key: value.numpy().copy() for key, value in base.items()}
            ahead_np: dict[str, np.ndarray | None] = {key: None for key in base}
            digests = {key: sr.tensor_digest(value) for key, value in whole.items()}
            for number, step in enumerate(steps, start=1):
                manifest, files = make_round(tmp, number, like=base, outer=step,
                                             scales={"mlp.weight": 0.41})
                assert (manifest["arithmetic"] == 2) == (step is not None)
                for one in ranks:
                    one.apply(manifest, files)
                # The central node's side: `advance_state` on the whole tensor.
                with sr.RoundUpdate(manifest, files) as update:
                    for key in whole:
                        whole[key], ahead[key], trail = sr.advance_state(
                            [update], key, whole[key], ahead[key],
                            ndim=len(SHAPES[key]), digest=digests[key])
                        digests[key] = trail[-1][0]
                        if ahead[key] is not None:
                            assert trail[-1][1] == sr.tensor_digest(ahead[key])
                # And one operation at a time.
                before = {key: value.copy() for key, value in model_np.items()}
                numpy_round(model_np, manifest, files)
                for key in model_np:
                    if step is None:
                        ahead_np[key] = None
                        continue
                    behind = ahead_np[key] if ahead_np[key] is not None else before[key]
                    model_np[key], ahead_np[key] = numpy_outer(
                        model_np[key], behind, manifest["outer"], len(SHAPES[key]))
                held = joined(ranks)
                for key in whole:
                    assert torch.equal(bits(held[key]), bits(whole[key])), (parts, number, key)
                    assert torch.equal(bits(held[key]),
                                       bits(torch.from_numpy(model_np[key]))), (number, key)
                tied = step is None or step.beta == 0.0
                assert all((one.momentum is None) == tied for one in ranks), number
                if not tied:
                    held_ahead = joined(ranks, momentum=True)
                    for key in whole:
                        assert torch.equal(bits(held_ahead[key]), bits(ahead[key])), key
                        assert torch.equal(bits(held_ahead[key]),
                                           bits(torch.from_numpy(ahead_np[key])))
                    assert all(sum(one.momentum_digests[key] for one in ranks) & sr._MASK
                               == sr.tensor_digest(ahead[key]) for key in whole)
                assert joined_digests(ranks) == digests, (parts, number)
                assert all(one.verify() == "" for one in ranks)
        # A site that does not keep the state refuses the round before touching
        # anything, and holds nothing afterwards.
        plain = ranks_of(base, 2)
        for one in plain:
            one.load_base(str(tmp / "base.pww"), 0, "inst")
        manifest, files = make_round(tmp, 1, like=base, outer=sr.OuterStep(0.7, 0.9))
        expect_raises(sr.SparseRoundError, lambda: plain[0].apply(manifest, files),
                      contains="outer step")
        assert plain[0].round is None


@check("the outer step's arithmetic is two rounded operations, not one fused")
def _():
    # Operands for which fl(fl(a * c) - fl(b * d)) and a fused evaluation differ:
    # if `outer_dense_` were ever written with `add(alpha=)` on a build that
    # contracts it, this is where it would show.
    gen = torch.Generator().manual_seed(11)
    ahead = torch.randn(1 << 16, generator=gen)
    behind = ahead + torch.randn(1 << 16, generator=gen) * 1e-4
    step = sr.OuterStep(0.7, 0.9)
    up, down = np.float32(1.9), np.float32(0.9)
    two_ops = np.float32(np.float32(ahead.numpy() * up) - np.float32(behind.numpy() * down))
    fused = (ahead.double() * float(up) - behind.double() * float(down)).float()
    model, iterate = sr.outer_dense_(ahead.clone(), behind.clone(), step, 2, chunk=1000)
    assert torch.equal(bits(model), bits(torch.from_numpy(two_ops)))
    assert not torch.equal(bits(model), bits(fused)), "the operands show no difference"
    assert torch.equal(bits(iterate), bits(ahead))
    # 1-d tensors are not decayed, others are, model and iterate alike.
    decayed = sr.OuterStep(0.7, 0.9, 0.999)
    m1, v1 = sr.outer_dense_(ahead.clone(), behind.clone(), decayed, 1)
    assert torch.equal(bits(m1), bits(model)) and torch.equal(bits(v1), bits(ahead))
    m2, v2 = sr.outer_dense_(ahead.clone(), behind.clone(), decayed, 2)
    assert torch.equal(bits(m2), bits(torch.from_numpy(np.float32(two_ops * np.float32(0.999)))))
    assert torch.equal(bits(v2), bits(ahead * torch.tensor(0.999)))


@check("a manifest with an outer step is checked like everything else in it")
def _():
    site = [{"cluster": "a", "weight": 1.0, "digest": "d", "size": 1}]
    plain = sr.build_manifest(round_index=3, instance="i", prev="", sites=site,
                              outer=sr.OuterStep())
    assert plain["arithmetic"] == 1 and "outer" not in plain
    assert sr.encode_manifest(plain) == sr.encode_manifest(
        sr.build_manifest(round_index=3, instance="i", prev="", sites=site))
    good = sr.build_manifest(round_index=3, instance="i", prev="", sites=site,
                             outer=sr.OuterStep(0.7, 0.9, 0.999, extra={"note": 1}))
    assert good["arithmetic"] == 2 and good["outer"]["note"] == 1
    assert sr.OuterStep.from_manifest(good).extra == {"note": 1}
    for change, text in (
            ({"outer": {**good["outer"], "form": "other"}}, "form"),
            ({"outer": {**good["outer"], "eta": float("nan")}}, "step size"),
            ({"outer": {**good["outer"], "eta": 0.0}}, "step size"),
            ({"outer": {**good["outer"], "beta": 1.0}}, "momentum"),
            ({"outer": {**good["outer"], "beta": float("nan")}}, "momentum"),
            ({"outer": {**good["outer"], "decay": 0.2}}, "decay"),
            ({"arithmetic": 1}, "go together"),
            ({"outer": None}, "go together"),
            ({"arithmetic": 3}, "arithmetic version")):
        bad = {**good, **change}
        if bad.get("outer") is None:
            bad.pop("outer", None)
        expect_raises(sr.SparseRoundError, lambda: sr.check_manifest(bad), contains=text)
    # A reference kept as a file does not follow such a round, and says so.
    with scratch() as tmp:
        tmp = Path(tmp)
        write_state_dict(tmp / "base.pww", initial_model())
        reference = sr.SiteReference(tmp, "ref")
        reference.adopt(tmp / "base.pww", 0, "inst")
        manifest, files = make_round(tmp, 1, outer=sr.OuterStep(0.7, 0.9))
        expect_raises(sr.SparseRoundError, lambda: reference.apply(manifest, files),
                      contains="outer step")
        assert reference.load() and reference.round == 0


@check("the start-up check passes here and reports a device that computes otherwise")
def _():
    assert sd.self_check(torch.device("cpu")) == ""
    real = sr.outer_dense_

    def fused(v_next, v_prev, step, ndim, **kwargs):
        if v_next.numel() and step.beta and getattr(fused, "armed", False):
            # What a build that contracts `a * c - b * d` would return.
            out = (v_next.double() * 1.9 - v_prev.double() * 0.9).float()
            return out, v_next
        fused.armed = True
        return real(v_next, v_prev, step, ndim, **kwargs)

    sr.outer_dense_ = fused
    try:
        assert "outer step" in sd.self_check(torch.device("cpu"))
    finally:
        sr.outer_dense_ = real
    real_digest = sd.shard_digest
    sd.shard_digest = lambda flat, offset: real_digest(flat, offset) ^ 1
    try:
        assert "digest" in sd.self_check(torch.device("cpu"))
    finally:
        sd.shard_digest = real_digest
    holder = sd.DeviceHolder()
    assert holder.self_check(torch.device("cpu")) == "" and holder.checked == {"cpu": ""}


@check("a placement or a budget the mode cannot serve is refused with the reason")
def _():
    base = initial_model()
    named = sorted(base.items())
    needed = 4 * sum(v.numel() for v in base.values())
    assert sd.DeviceShards(named).needed_bytes() == needed
    assert sd.DeviceShards(named, outer=True).needed_bytes() == 2 * needed
    sd.DeviceShards(named, budget_bytes=needed)
    expect_raises(sd.DeviceUnsupported,
                  lambda: sd.DeviceShards(named, budget_bytes=needed - 1),
                  contains="sparse_device_budget_gib")
    expect_raises(sd.DeviceUnsupported,
                  lambda: sd.DeviceShards(named, outer=True, budget_bytes=needed),
                  contains="outer-step iterate")
    # Split along another dimension than the first: `shard_span` does not know it.
    odd = [("emb.weight", RowsOf(base["emb.weight"], 2, 0, split=1))]
    expect_raises(sd.DeviceUnsupported, lambda: sd.DeviceShards(odd), contains="first")
    expect_raises(sd.DeviceUnsupported, lambda: sd.DeviceShards([]), contains="no parameters")


# --- one site: the delta, snapshots ------------------------------------------------


class Leaf(nn.Module):
    def __init__(self, value: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(value.clone())


class Net(nn.Module):
    """A module whose parameters are exactly `SHAPES`, by name."""

    def __init__(self, values: dict[str, torch.Tensor] | None = None):
        super().__init__()
        values = values or initial_model()
        for key in SHAPES:
            setattr(self, key.split(".")[0], Leaf(values[key]))


def drift(model: nn.Module, seed: int, amount: float = 5e-3) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, param in sorted(model.named_parameters()):
            noise = torch.randn(param.shape, generator=gen)
            param.add_(noise * param.abs() * amount)


@check("the delta against the device reference is the bytes the file path writes")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        base = initial_model(2)
        # An entry the phase will leave untouched, and one it returns to exactly:
        # the sign of a zero difference must be the file path's.
        write_state_dict(tmp / "base.pww", base)
        for wire in ("sparseloco", "int8", torch.bfloat16, torch.float32):
            model = Net(base)
            shards = sd.DeviceShards(list(pww_delta._named_parameters([model])))
            shards.load_base(str(tmp / "base.pww"), 4, "inst")
            identity = {"run": "r|i", "cluster": "c"}
            carried = None
            for number in range(3):
                shards.load_params(list(pww_delta._named_parameters([model])))
                assert same({k: p.detach() for k, p in model.named_parameters()}, base)
                drift(model, 100 + number)
                with torch.no_grad():
                    model.emb.weight[0, :5] = base["emb.weight"][0, :5]
                common = dict(base_round=4 + number, cluster="c", tokens=10, dtype=wire,
                              sparse_block=64, sparse_k=4, ef_meta=identity,
                              ef_max_ratio=64.0, ef_outlier_factor=10.0)
                paths = {}
                stats = {}
                for kind in ("file", "device"):
                    ef = tmp / f"{kind}-ef.pww"
                    if carried is not None:
                        shutil.copyfile(carried, ef)
                    paths[kind], stats[kind] = pww_delta.stream_gather_delta(
                        [model], tmp / "base.pww", tmp / f"{kind}-delta.pww",
                        ef_path=ef if wire == "sparseloco" else None,
                        device_reference=shards if kind == "device" else None, **common)
                assert paths["file"].read_bytes() == paths["device"].read_bytes(), (wire, number)
                for key in ("delta_norm", "ef_norm", "ef_carried_norm"):
                    assert stats["file"].get(key) == stats["device"].get(key), (wire, key)
                # The reference norm is summed per shard: equal up to rounding.
                assert abs(stats["file"]["param_norm"] - stats["device"]["param_norm"]) \
                    <= 1e-6 * stats["file"]["param_norm"]
                if wire == "sparseloco":
                    staged = {kind: Path(str(tmp / f"{kind}-ef.pww") + ".next")
                              for kind in paths}
                    assert staged["file"].read_bytes() == staged["device"].read_bytes()
                    carried = tmp / "carried-ef.pww"
                    shutil.copyfile(staged["file"], carried)
                    if number:
                        assert stats["device"]["ef_carried_norm"] > 0.0
                # Taking the delta changed neither the parameters nor the reference.
                assert shards.verify() == ""
            # A non-finite phase is refused on both paths alike.
            with torch.no_grad():
                model.mlp.weight[3, 3] = float("nan")
            for reference in (None, shards):
                written, _ = pww_delta.stream_gather_delta(
                    [model], tmp / "base.pww", tmp / "nan.pww", base_round=9, cluster="c",
                    tokens=1, dtype=wire, device_reference=reference)
                assert written is None and not (tmp / "nan.pww").exists()


@check("a snapshot brings a rank's shards back to the bit; a damaged one is refused")
def _():
    with scratch() as tmp:
        tmp = Path(tmp)
        base = initial_model(4)
        write_state_dict(tmp / "base.pww", base)
        ranks = ranks_of(base, 3, outer=True)
        for one in ranks:
            one.load_base(str(tmp / "base.pww"), 0, "inst")
        for number, step in enumerate([None, sr.OuterStep(0.7, 0.9)], start=1):
            manifest, files = make_round(tmp, number, like=base, outer=step)
            for one in ranks:
                one.apply(manifest, files)
            for mine, one in enumerate(ranks):
                one.start_snapshot(str(tmp), "site", mine, 3)
                one.join_snapshot()
                assert one.snapshot_error == ""
            fresh = ranks_of(base, 3, outer=True)
            for mine, one in enumerate(fresh):
                one.load_snapshot(str(tmp), "site", mine, 3)
                assert one.round == number and one.instance == "inst"
                assert one.digests == ranks[mine].digests
                assert one.momentum_digests == ranks[mine].momentum_digests
            assert same(joined(fresh), joined(ranks))
            if step is not None:
                assert same(joined(fresh, momentum=True), joined(ranks, momentum=True))
        # Another rank's file, another layout, a site that no longer keeps the
        # outer state, and a flipped bit are all refused.
        other = ranks_of(base, 3, outer=True)[0]
        shutil.copyfile(tmp / "site-snap-r1of3.pww", tmp / "swap-snap-r0of3.pww")
        expect_raises(sr.SparseRoundError, lambda: other.load_snapshot(str(tmp), "swap", 0, 3))
        expect_raises(Exception, lambda: other.load_snapshot(str(tmp), "site", 0, 4))
        expect_raises(sr.SparseRoundError,
                      lambda: ranks_of(base, 3)[0].load_snapshot(str(tmp), "site", 0, 3),
                      contains="outer-step")
        path = tmp / "site-snap-r0of3.pww"
        raw = bytearray(path.read_bytes())
        raw[8 + 4 * 100 + 1] ^= 0x10
        path.write_bytes(raw)
        expect_raises(sr.SparseRoundError, lambda: other.load_snapshot(str(tmp), "site", 0, 3),
                      contains="digest")
        assert other.round is None


# --- sites: the round client and the central node, joined by a directory ------------


class FakeFederated:
    """The part of `FederatedTrainer` the round client calls. A phase moves every
    weight by a small random amount of its own size."""

    def __init__(self, cluster: str, dump: Path, seed: int, *, wire: str = "sparseloco",
                 device: bool = False, outer: bool = False, budget_gib: float = 0.0,
                 snapshot_every: int = 0, verify_every: int = 0, model: nn.Module | None = None,
                 part_of=None, leave: Path | None = None, group=None):
        model = model or Net()
        # `part_of(key, full tensor)`: this rank's rows of it, for a model whose
        # parameters are distributed; `leave`: where each rank leaves what it
        # trained from and what it scored, for rank 0 to put together.
        self.part_of = part_of
        self.dump_dir = leave
        self.group = group
        self.trainer = types.SimpleNamespace(model_parts=[model])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(
                wire_dtype=wire, sparse_device=device, sparse_device_outer=outer,
                sparse_device_budget_gib=budget_gib,
                sparse_device_snapshot_every=snapshot_every,
                sparse_device_verify_every=verify_every),
            darl=types.SimpleNamespace(cluster_id=cluster, site=cluster, token=TOKEN,
                                       use_proxy=False),
            job=types.SimpleNamespace(dump_folder=str(dump)),
            training=types.SimpleNamespace(seq_len=8),
        )
        self.gen = torch.Generator().manual_seed(seed)
        self.inner_steps = 4
        self.tokens = 64 + seed
        self.phases = 0
        self.evaluated = 0
        self.scored: list[dict[str, torch.Tensor]] = []
        self.trained_from: dict[str, torch.Tensor] = {}

    def set_pending_tag(self, tag) -> None:
        pass

    def set_grad_accum(self, value: int) -> None:
        pass

    def set_token_lr_mult(self, *args) -> None:
        pass

    def decay_inner_momentum(self) -> None:
        pass

    def align_to_global_step(self, step: int) -> None:
        pass

    def dp_degree(self) -> int:
        return 1

    def _accum_steps(self) -> int:
        return 1

    def live(self) -> dict[str, torch.Tensor]:
        """The parameters as this process holds them: whole, or this rank's rows."""
        return {pww_delta.canonical_param_key(key):
                (param.to_local() if hasattr(param, "to_local") else param).detach().clone()
                for key, param in self.trainer.model_parts[0].named_parameters()}

    def _leave(self, what: str, count: int) -> None:
        if self.dump_dir is not None:
            import torch.distributed as dist

            torch.save(self.live(), self.dump_dir / f"{what}{count}-rank{dist.get_rank()}.pt")

    def run_inner_phase(self) -> dict:
        self.trained_from = self.live()
        self._leave("phase", self.phases)
        with torch.no_grad():
            for key, param in sorted(self.trainer.model_parts[0].named_parameters()):
                noise = torch.randn(param.shape, generator=self.gen)
                if self.part_of is not None:
                    local = param.to_local()
                    local.add_(self.part_of(key, noise) * local.abs() * 5e-3)
                else:
                    param.add_(noise * param.abs() * 5e-3)
        self.phases += 1
        return {"loss": 2.0, "steps": self.inner_steps, "tokens": self.tokens,
                "exhausted": False, "tokens_per_s": 100.0, "blocks_committed": 1,
                "seconds": 1.0, "lr": 1e-3}

    def validate(self) -> tuple[float, int]:
        self._leave("scored", self.evaluated)
        self.evaluated += 1
        self.scored.append(self.live())
        return 2.0, 100


class DirectoryBlobs:
    """Stands in for `BlobClient`: the blob store's directory, read and written
    directly, with the digest record the store keeps for an upload."""

    def __init__(self, root: Path):
        self.root = root
        self.gets: list[tuple[str, int]] = []

    def get(self, name: str, path) -> int:
        source = self.root / name
        if not source.is_file():
            raise RuntimeError(f"GET {name}: not in the blob store")
        staging = Path(str(path) + ".dl")
        shutil.copyfile(source, staging)
        os.replace(staging, path)
        self.gets.append((name, source.stat().st_size))
        return source.stat().st_size

    def put(self, name: str, path) -> int:
        staging = self.root / f".{name}.up"
        shutil.copyfile(path, staging)
        os.replace(staging, self.root / name)
        stat = (self.root / name).stat()
        blobstore.write_sidecar(self.root, name, stat, blobhash.manifest_of(self.root / name))
        return stat.st_size


class Peer:
    def __init__(self, cid: str):
        self.cid = cid


class Manager:
    def __init__(self, names):
        self.clients = [Peer(name) for name in names]

    def num_available(self) -> int:
        return len(self.clients)

    def sample(self, num_clients, min_num_clients=None):
        return self.clients[:num_clients]


class Federation:
    """A central node and its sites in one process, rounds driven by hand."""

    def __init__(self, root: Path, sites: dict[str, dict], *, compact_every: int = 4,
                 keep: int = 8, replicated: bool = False):
        self.root = root
        self.blobs = root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.compact_every, self.keep, self.replicated = compact_every, keep, replicated
        self.state = self._state()
        self.strategy = self._strategy()
        self.sites: dict[str, types.SimpleNamespace] = {}
        for name, options in sites.items():
            self.add_site(name, **options)
        self.attempt = 0
        self.strategy.start()

    def _state(self) -> GlobalState:
        extra = {"replicated_outer": True} if self.replicated else {}
        return GlobalState(self.root / "state", wire_dtype=torch.bfloat16,
                           global_delta_wire=True, sparse_rounds=True,
                           sparse_compact_every=self.compact_every, **extra)

    def _strategy(self) -> FedMom:
        return FedMom(state=self.state, blob_root=self.blobs, blob_url="http://vm:1",
                      run_id="t", keep_rounds=1, sparse_keep_rounds=self.keep,
                      server_learning_rate=1.0, server_momentum=0.0,
                      solo_full_step=False)

    def restart_server(self) -> None:
        self.state.sparse.wait()
        self.state = self._state()
        self.strategy = self._strategy()
        self.strategy.start()

    def add_site(self, name: str, **options):
        seed = options.pop("seed", len(self.sites) + 1)
        fed = FakeFederated(name, self.root / f"site-{name}", seed=seed, **options)
        client = DiLoCoRoundClient(fed, control_group=fed.group)
        store = DirectoryBlobs(self.blobs)
        client._client_for = lambda config, _store=store: _store
        client.set_run_identity(f"t:{self.state.instance_id}")
        self.sites[name] = types.SimpleNamespace(
            fed=fed, client=client, store=store, name=name, options=dict(options, seed=seed))
        return self.sites[name]

    def restart_site(self, name: str):
        """A new process for the site: nothing in memory, the dump folder as it was."""
        old = self.sites.pop(name)
        old.client._staging_lock.release()
        site = self.add_site(name, **old.options)
        site.fed.gen = old.fed.gen
        self.sites = {key: self.sites[key] for key in sorted(self.sites)}
        return site

    def held(self, name: str) -> dict[str, torch.Tensor]:
        """The reference a site holds now: its file, or what is on its device."""
        client = self.sites[name].client
        if client._cached_global.endswith(sd.DEVICE_SUFFIX):
            shards = client._device_holder.shards
            if self.sites[name].fed.part_of is not None:
                return {}                  # one rank's rows: see the ranks' dumps
            return {key: shards.reference[key].view(SHAPES[key]).clone() for key in SHAPES}
        return read_model(client._staging_dir() / client._cached_global)

    def held_momentum(self, name: str) -> dict[str, torch.Tensor] | None:
        """The outer step's look-ahead iterate on a site's device, if it has one."""
        client = self.sites[name].client
        shards = client._device_holder.shards
        if not client._cached_global.endswith(sd.DEVICE_SUFFIX) or shards.momentum is None \
                or self.sites[name].fed.part_of is not None:
            return None
        return {key: shards.momentum[key].view(SHAPES[key]).clone() for key in SHAPES}

    def on_device(self, name: str) -> bool:
        return self.sites[name].client._cached_global.endswith(sd.DEVICE_SUFFIX)

    def server_state(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
        """(model, look-ahead iterate or None) of the current round: the base
        with the log applied by the central node's own function."""
        state = self.state
        updates = state.sparse.open_updates()
        try:
            with state.open_global() as base:
                momentum = (TensorFile(state.momentum_path)
                            if getattr(state.sparse, "base_momentum", False) else None)
                model, ahead = {}, {}
                for key in base.keys:
                    w = base.get(key, torch.float32).contiguous().reshape(-1)
                    v = (momentum.get(key, torch.float32).contiguous().reshape(-1)
                         if momentum is not None else None)
                    w, v, _ = sr.advance_state(updates, key, w, v, ndim=len(SHAPES[key]))
                    model[key] = w.view(SHAPES[key])
                    if v is not None:
                        ahead[key] = v.view(SHAPES[key])
                if momentum is not None:
                    momentum.close()
                return model, (ahead or None)
        finally:
            for update in updates:
                update.close()

    def server_model(self) -> dict[str, torch.Tensor]:
        return self.server_state()[0]

    def round(self, names=None, *, lose=(), eta: float = 1.0, beta: float = 0.0,
              evaluate: bool = False, before_merge=None) -> dict:
        self.attempt += 1
        names = list(self.sites) if names is None else list(names)
        self.strategy.server_learning_rate = eta
        self.strategy.server_momentum = beta
        before = self.state.round
        instructions = self.strategy.configure_fit(self.attempt, Manager(names))
        configs, results, held, failures = {}, [], {}, []
        ahead: dict[str, dict | None] = {}
        for peer, ins in instructions:
            site = self.sites[peer.cid]
            config = dict(ins.config)
            configs[peer.cid] = config
            site.store.gets.clear()
            try:
                if evaluate:
                    site.client.evaluate(config)
                tokens, metrics = site.client.fit(config)
            except Exception as exc:                               # noqa: BLE001
                failures.append(RuntimeError(f"{peer.cid}: {exc}"))
                continue
            held[peer.cid] = self.held(peer.cid)
            ahead[peer.cid] = self.held_momentum(peer.cid)
            metrics = json.loads(json.dumps(metrics))
            if peer.cid not in lose:
                results.append((None, FitRes(num_examples=tokens, metrics=metrics)))
        if before_merge is not None:
            before_merge()
        merged, metrics = self.strategy.aggregate_fit(self.attempt, results, failures)
        return {"merged": merged, "configs": configs, "held": held, "before": before,
                "metrics": metrics, "failures": failures, "ahead": ahead,
                "gets": {name: list(self.sites[name].store.gets) for name in names}}


def fetched(info: dict, name: str) -> str:
    """How a site reached the round, from what it downloaded."""
    names = [blob for blob, _ in info["gets"][name]]
    kinds = []
    if any("-global-r" in blob for blob in names):
        kinds.append("base")
    if any("-smomentum-r" in blob for blob in names):
        kinds.append("momentum")
    if any("-sround-" in blob for blob in names):
        kinds.append("sparse")
    if any("-gdelta-" in blob for blob in names):
        kinds.append("delta")
    return "+".join(kinds) or "none"


def model_bytes() -> int:
    return 4 * sum(int(np.prod(shape)) for shape in SHAPES.values())


def staging_bytes(site) -> int:
    """Bytes of model-sized files in a site's staging directory, the
    error-feedback residual (2 bytes a parameter, not the reference's) aside."""
    return sum(entry.stat().st_size for entry in site.client._staging_dir().iterdir()
               if entry.is_file() and "-ef-" not in entry.name
               and entry.stat().st_size >= model_bytes() // 2)


@check("device sites, a file site and the central node hold the same bits for 220 rounds")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {"lumi": {"device": True, "verify_every": 7},
                                     "snellius": {"device": True},
                                     "ucl": {}}, compact_every=5)
        info = fed.round(["lumi"])                    # the seed round
        assert info["merged"] and fed.state.round == 1
        checked = 0
        for number in range(2, 222):
            before = fed.state.round
            info = fed.round(evaluate=number % 9 == 0)
            assert info["merged"] and fed.state.round == before + 1, (number, info["failures"])
            assert fed.state.sparse.active, number
            first = info["held"]["ucl"]
            for name, model in info["held"].items():
                assert same(model, first), (number, name)
            if number > 3:
                assert fed.on_device("lumi") and fed.on_device("snellius")
                assert not fed.on_device("ucl")
                for name in fed.sites:
                    assert fetched(info, name) == "sparse", (number, name, info["gets"][name])
                    # What a site trained from is its reference, in its parameters.
                    assert same(fed.sites[name].fed.trained_from, first), (number, name)
                # A device site keeps nothing model-sized on disk; the file site
                # keeps its float32 copy.
                assert staging_bytes(fed.sites["lumi"]) == 0, number
                assert staging_bytes(fed.sites["ucl"]) >= model_bytes()
            fed.state.sparse.wait()
            if before in fed.state.sparse.digests:
                want = sr.model_digest({k: sr.tensor_digest(v) for k, v in first.items()})
                assert fed.state.sparse.digests[before] == want, number
                checked += 1
            if number % 55 == 0:
                fed.restart_server()
        final = fed.server_model()
        last = fed.round(evaluate=True)
        for name in fed.sites:
            assert same(last["held"][name], final), name
            # The evaluation scored the global model, the fit trained from it.
            assert same(fed.sites[name].fed.scored[-1], final), name
        assert checked > 60, checked
        assert not fed.state.sparse.resync
        for name in ("lumi", "snellius"):
            client = fed.sites[name].client
            assert client._device_holder.shards.verify() == ""
            assert client._device_failures == 0


@check("a restarted device site rebuilds from the central node, or from its snapshot")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {"lumi": {"device": True},
                                     "snellius": {"device": True, "snapshot_every": 3},
                                     "ucl": {}}, compact_every=4)
        fed.round(["lumi"])
        for _ in range(9):
            assert fed.round()["merged"]
        snaps = sorted(p.name for p in fed.sites["snellius"].client._staging_dir().glob("*-snap-*"))
        assert snaps == ["t-sref-snellius-snap-r0of1.pww"], snaps
        assert not list(fed.sites["lumi"].client._staging_dir().glob("*-snap-*"))
        # Both processes end. One has nothing: the base and the rounds after it
        # come from the central node. The other finds its snapshot, at most two
        # rounds old, and needs the rounds since.
        fed.restart_site("lumi")
        fed.restart_site("snellius")
        want = fed.server_model()
        info = fed.round()
        assert info["merged"], info["failures"]
        assert fetched(info, "lumi") == "base+sparse", info["gets"]["lumi"]
        assert fetched(info, "snellius") == "sparse", info["gets"]["snellius"]
        for name in fed.sites:
            assert same(info["held"][name], want), name
            assert same(fed.sites[name].fed.trained_from, want), name
        assert fed.on_device("lumi") and fed.on_device("snellius")
        # A snapshot of another run, or one that lost a rank's file, is not used.
        for _ in range(4):
            assert fed.round()["merged"]
        site = fed.restart_site("snellius")
        snapshot = site.client._staging_dir() / "t-sref-snellius-snap-r0of1.pww"
        raw = bytearray(snapshot.read_bytes())
        raw[8 + 4 * 33] ^= 0x01
        snapshot.write_bytes(raw)
        want = fed.server_model()
        info = fed.round()
        assert info["merged"] and fetched(info, "snellius") == "base+sparse", info["gets"]
        assert same(info["held"]["snellius"], want)
        assert not fed.state.sparse.resync


@check("a site that joins, misses rounds or is far behind reaches the same bits")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {"lumi": {"device": True}, "snellius": {"device": True}},
                         compact_every=4, keep=6)
        fed.round(["lumi"])
        for _ in range(6):
            assert fed.round()["merged"]
        # A joiner: the base and the rounds after it, each rank reading its rows
        # of the base, which is then deleted.
        fed.add_site("ucl", device=True)
        want = fed.server_model()
        info = fed.round()
        assert fed.on_device("ucl") and same(info["held"]["ucl"], want)
        assert fetched(info, "ucl") in ("base+sparse", "base"), info["gets"]["ucl"]
        assert staging_bytes(fed.sites["ucl"]) == 0
        want = fed.server_model()
        info = fed.round()
        assert fetched(info, "ucl") == "sparse" and same(info["held"]["ucl"], want)
        # Two rounds missed: caught up from the log, on the device.
        for _ in range(2):
            assert fed.round(["lumi", "ucl"])["merged"]
        want = fed.server_model()
        info = fed.round()
        assert fetched(info, "snellius") == "sparse", info["gets"]["snellius"]
        assert same(info["held"]["snellius"], want)
        # Further behind than the log goes back: the base again.
        for _ in range(9):
            assert fed.round(["lumi", "ucl"])["merged"]
        want = fed.server_model()
        info = fed.round()
        assert fetched(info, "snellius") == "base+sparse", info["gets"]["snellius"]
        assert same(info["held"]["snellius"], want)
        assert all(same(info["held"][name], want) for name in fed.sites)
        assert not fed.state.sparse.resync


@check("a perturbed device reference is found and rebuilt, by the site or the central node")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {"lumi": {"device": True, "verify_every": 1},
                                     "snellius": {"device": True}, "ucl": {}},
                         compact_every=3)
        fed.round(["lumi"])
        for _ in range(5):
            assert fed.round()["merged"]
        # One bit on the device of a site that recomputes its digest every
        # round: the next round finds it before training, rebuilds from the base
        # and trains from the right model.
        shards = fed.sites["lumi"].client._device_holder.shards
        shards.reference["mlp.weight"].view(torch.int32)[77] ^= 1 << 9
        want = fed.server_model()
        info = fed.round()
        assert info["merged"] and not info["failures"]
        assert fetched(info, "lumi") == "base+sparse", info["gets"]["lumi"]
        assert same(info["held"]["lumi"], want)
        assert not fed.state.sparse.resync
        # A site that digests only what a round changed does not see such a bit
        # itself. Its next rounds are applied to the damaged values, the delta
        # it uploads is against them, and what it reports is the digest it
        # believes. That is the limit of the cheap check, shown here: ...
        shards = fed.sites["snellius"].client._device_holder.shards
        shards.reference["emb.weight"].view(torch.int32)[5] ^= 1 << 3
        info = fed.round()
        assert not same(info["held"]["snellius"], info["held"]["ucl"])
        assert not fed.state.sparse.resync
        # ... and an entry a round writes carries the damage into the digest:
        # the central node sees a site that trained from another model, leaves
        # its upload out and tells it to rebuild.
        with torch.no_grad():
            shards.digests["emb.weight"] = (shards.digests["emb.weight"] + 12345) & sr._MASK
        rejected = False
        for _ in range(4):
            before = fed.state.round
            info = fed.round()
            fed.state.sparse.wait()
            rejected = rejected or "snellius" not in fed.state.last_merged_clusters
            if fetched(info, "snellius") == "base+sparse":
                break
        else:
            raise AssertionError("the site was never told to rebuild")
        assert rejected
        want = fed.server_model()
        info = fed.round()
        assert all(same(info["held"][name], want) for name in fed.sites)
        assert fed.sites["snellius"].client._device_holder.shards.verify() == ""


@check("a job that cannot hold the reference on its devices keeps the file path")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {
            "lumi": {"device": True, "budget_gib": 1e-9},     # a budget of one byte
            "snellius": {"device": True}}, compact_every=4)
        fed.round(["lumi"])
        for _ in range(5):
            want = fed.server_model()
            info = fed.round()
            assert info["merged"] and not info["failures"]
            assert same(info["held"]["lumi"], want) and same(info["held"]["snellius"], want)
        assert not fed.on_device("lumi") and fed.on_device("snellius")
        client = fed.sites["lumi"].client
        assert client._device_enabled is False and client._device is None
        assert staging_bytes(fed.sites["lumi"]) >= model_bytes()
        # A device that keeps failing is given up after three rounds; every one
        # of those rounds still trains, from the full model.
        client = fed.sites["snellius"].client
        real = sd.DeviceShards.apply

        def broken(self, manifest, files):
            raise RuntimeError("device lost")

        sd.DeviceShards.apply = broken
        try:
            for _ in range(rc.DiLoCoRoundClient.DEVICE_STRIKES + 2):
                want = fed.server_model()
                info = fed.round()
                assert info["merged"], info["failures"]
                assert same(fed.sites["snellius"].fed.trained_from, want)
        finally:
            sd.DeviceShards.apply = real
        assert client._device_enabled is False
        assert not fed.on_device("snellius")
        assert not fed.state.sparse.resync


def float64_step(model, ahead, manifest, files, shapes) -> dict[str, np.ndarray]:
    """The Nesterov step of a manifest as its formula, in float64."""
    outer = manifest.get("outer") or {"eta": 1.0, "beta": 0.0, "decay": 1.0}
    out = {}
    for key, w in model.items():
        mean = np.zeros(w.numel(), dtype=np.float64)
        for site in manifest["sites"]:
            with TensorFile(files[site["cluster"]]) as upload:
                mean += site["weight"] * upload.get(key, torch.float32).double().numpy().reshape(-1)
        mean *= manifest["scales"].get(key, 1.0)
        v_prev = (ahead[key] if ahead is not None else w).double().numpy().reshape(-1)
        v_next = w.double().numpy().reshape(-1) + outer["eta"] * mean
        w_next = (1.0 + outer["beta"]) * v_next - outer["beta"] * v_prev
        if len(shapes[key]) >= 2:
            w_next = w_next * outer["decay"]
        out[key] = w_next
    return out


@check("outer momentum is replicated on device sites for 230 rounds, bit for bit")
def _():
    with scratch() as tmp:
        options = {"device": True, "outer": True}
        fed = Federation(Path(tmp), {"lumi": dict(options, verify_every=11),
                                     "snellius": dict(options, snapshot_every=4),
                                     "ucl": dict(options)},
                         compact_every=5, replicated=True)
        fed.strategy.outer_weight_decay = 0.0
        fed.round(["lumi"])
        checked = with_momentum = formula = 0
        for number in range(2, 232):
            # Momentum for most rounds; plain averaging and a bare step size in
            # between, so the iterate is dropped and taken up again.
            eta, beta = (1.0, 0.0) if number % 23 == 0 else \
                ((0.8, 0.0) if number % 31 == 0 else (0.7, 0.9))
            want_model, want_ahead = fed.server_state()
            before = fed.state.round
            info = fed.round(eta=eta, beta=beta, evaluate=number % 13 == 0)
            assert info["merged"] and fed.state.round == before + 1, (number, info["failures"])
            assert fed.state.sparse.active, number
            for name in fed.sites:
                assert same(info["held"][name], want_model), (number, name)
                assert same(fed.sites[name].fed.trained_from, want_model), (number, name)
                if want_ahead is None:
                    assert info["ahead"][name] is None, (number, name)
                else:
                    assert same(info["ahead"][name], want_ahead), (number, name)
                if number > 3:
                    # Nothing dense came down, whatever the outer step was.
                    assert fetched(info, name) == "sparse", (number, name, info["gets"][name])
            with_momentum += want_ahead is not None
            manifest = fed.state.sparse.rounds[before + 1][0]
            assert (manifest.get("outer") is None) == (eta == 1.0 and beta == 0.0)
            if number % 40 == 5:
                # The recorded round is the outer step the dense merge takes,
                # up to float32 rounding.
                files = {site["cluster"]: fed.state.sparse.upload_path(before + 1, site["cluster"])
                         for site in manifest["sites"]}
                expected = float64_step(want_model, want_ahead, manifest, files, SHAPES)
                after = fed.server_model()
                for key in SHAPES:
                    got = after[key].double().numpy().reshape(-1)
                    error = np.abs(got - expected[key]).max() / np.abs(expected[key]).max()
                    assert error < 1e-6, (number, key, error)
                formula += 1
            fed.state.sparse.wait()
            if before in fed.state.sparse.digests:
                digests = {k: sr.tensor_digest(v) for k, v in want_model.items()}
                assert fed.state.sparse.digests[before] == sr.model_digest(digests), number
                if want_ahead is not None:
                    assert fed.state.sparse.state_digests[before] == sr.state_digest(
                        digests, {k: sr.tensor_digest(v) for k, v in want_ahead.items()})
                else:
                    assert before not in fed.state.sparse.state_digests
                checked += 1
            if number % 47 == 0:
                fed.restart_server()
                assert fed.state.sparse.base_momentum == (
                    fed.state.momentum_path.is_file()), number
            if number % 61 == 0:
                # A site process ends: one comes back from its snapshot, one
                # from the base and its iterate.
                fed.restart_site("snellius")
                fed.restart_site("ucl")
                want_model, want_ahead = fed.server_state()
                info = fed.round(eta=0.7, beta=0.9)
                assert info["merged"], info["failures"]
                assert fetched(info, "snellius") == "sparse", info["gets"]["snellius"]
                assert fetched(info, "ucl") in ("base+momentum+sparse", "base+sparse",
                                                "base+momentum", "base"), info["gets"]["ucl"]
                for name in fed.sites:
                    assert same(info["held"][name], want_model), (number, name)
                    if want_ahead is not None:
                        assert same(info["ahead"][name], want_ahead), (number, name)
        assert checked > 60 and with_momentum > 180 and formula >= 5
        assert not fed.state.sparse.resync
        for site in fed.sites.values():
            assert site.client._device_failures == 0
            assert site.client._device_holder.shards.verify() == ""
            # On disk: nothing of the model, but for the site that was asked to
            # keep a snapshot -- one file, the model and the iterate.
            on_disk = staging_bytes(site)
            if site.name == "snellius":
                assert model_bytes() <= on_disk < 2 * model_bytes() + 8192, on_disk
            else:
                assert on_disk == 0, (site.name, on_disk)


@check("under momentum: a joiner, a site that misses rounds, a perturbed iterate")
def _():
    with scratch() as tmp:
        options = {"device": True, "outer": True}
        fed = Federation(Path(tmp), {"lumi": dict(options), "snellius": dict(options)},
                         compact_every=4, keep=6, replicated=True)
        fed.round(["lumi"])
        step = {"eta": 0.7, "beta": 0.9}

        def agree(info, names=None) -> None:
            for name in names or fed.sites:
                assert same(info["held"][name], info["want"][0]), name
                if info["want"][1] is not None:
                    assert same(info["ahead"][name], info["want"][1]), name

        def go(names=None) -> dict:
            want = fed.server_state()
            info = fed.round(names, **step)
            assert info["merged"], info["failures"]
            info["want"] = want
            return info

        for _ in range(6):
            agree(go())
        # A joiner: the base and its iterate, each rank its rows of both, and
        # the round it is in is recorded like the others.
        fed.add_site("ucl", **options)
        info = go()
        agree(info)
        assert fed.on_device("ucl")
        assert fetched(info, "ucl").startswith("base+momentum"), info["gets"]["ucl"]
        assert fed.state.sparse.rounds[fed.state.round][0]["arithmetic"] == 2
        assert staging_bytes(fed.sites["ucl"]) == 0
        info = go()
        agree(info)
        assert fetched(info, "ucl") == "sparse", info["gets"]["ucl"]
        # Rounds missed: replayed from the site's own state, iterate included.
        for _ in range(3):
            agree(go(["lumi", "ucl"]), ["lumi", "ucl"])
        info = go()
        assert fetched(info, "snellius") == "sparse", info["gets"]["snellius"]
        agree(info)
        # Too many missed: the base and its iterate, then the log.
        for _ in range(9):
            agree(go(["lumi", "ucl"]), ["lumi", "ucl"])
        info = go()
        assert fetched(info, "snellius") == "base+momentum+sparse", info["gets"]["snellius"]
        agree(info)
        # One bit of the iterate on one site. Every entry of a momentum round
        # is digested again on the device, so the next result carries it: the
        # central node leaves that upload out and has the site rebuild.
        shards = fed.sites["ucl"].client._device_holder.shards
        shards.momentum["mlp.weight"].view(torch.int32)[11] ^= 1 << 5
        left_out = rebuilt = False
        for _ in range(5):
            info = go()
            fed.state.sparse.wait()
            left_out = left_out or "ucl" not in fed.state.last_merged_clusters
            if "base" in fetched(info, "ucl"):
                rebuilt = True
                break
        assert left_out and rebuilt
        agree(info)
        agree(go())
        assert not fed.state.sparse.resync


@check("sites that do not keep the outer state: momentum rounds are merged densely")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), {"lumi": {"device": True, "outer": True},
                                     "snellius": {"device": True},       # no outer state
                                     "ucl": {}},                         # a file
                         compact_every=4, replicated=True)
        fed.round(["lumi"])
        kinds = []
        for eta, beta in [(1.0, 0.0)] * 3 + [(0.7, 0.9)] * 3 + [(1.0, 0.0)] * 3:
            info = fed.round(eta=eta, beta=beta)
            assert info["merged"], info["failures"]
            first = info["held"]["ucl"]
            assert all(same(info["held"][name], first) for name in fed.sites)
            kinds.append((beta, fed.state.sparse.active))
        # Plain rounds were recorded, momentum rounds were not.
        assert all(active == (beta == 0.0) for beta, active in kinds), kinds
        # With only the site that keeps the state in a round, it is recorded.
        info = fed.round(["lumi"], eta=0.7, beta=0.9)
        assert info["merged"] and fed.state.sparse.active
        assert fed.state.sparse.rounds[fed.state.round][0]["arithmetic"] == 2
        # The others now cannot follow the log: they are given the full model,
        # and the round they are in is merged densely, from the replayed pair.
        want_model, want_ahead = fed.server_state()
        assert want_ahead is not None
        uploads_round = fed.state.round
        files = {name: Path(tmp) / f"kept-{name}.pww" for name in fed.sites}

        def keep_uploads() -> None:
            for name, path in files.items():
                shutil.copyfile(fed.blobs / proto.delta_blob("t", uploads_round, name), path)

        info = fed.round(eta=0.7, beta=0.9, before_merge=keep_uploads)
        assert info["merged"] and not fed.state.sparse.active
        for name in fed.sites:
            assert same(fed.sites[name].fed.trained_from, want_model), name
        total = sum(fed.sites[name].fed.tokens for name in fed.sites)
        manifest = {"sites": [{"cluster": name, "weight": fed.sites[name].fed.tokens / total}
                              for name in fed.sites], "scales": {},
                    "outer": {"eta": 0.7, "beta": 0.9, "decay": 1.0}}
        expected = float64_step(want_model, want_ahead, manifest, files, SHAPES)
        merged = read_model(fed.state.global_path)
        for key in SHAPES:
            got = merged[key].double().numpy().reshape(-1)
            error = np.abs(got - expected[key]).max() / np.abs(expected[key]).max()
            assert error < 1e-5, (key, error)
            # With the iterate forgotten (v = w) the step would be far from this.
            wrong = float64_step(want_model, None, manifest, files, SHAPES)
            assert np.abs(wrong[key] - expected[key]).max() > 100 * np.abs(
                got - expected[key]).max(), key


class Killed(BaseException):
    pass


@check("a central node killed while folding a log with momentum keeps the pair")
def _():
    with scratch() as tmp:
        options = {"device": True, "outer": True}
        fed = Federation(Path(tmp), {"lumi": dict(options), "snellius": dict(options)},
                         compact_every=0, replicated=True)
        fed.round(["lumi"])
        for _ in range(4):
            assert fed.round(eta=0.7, beta=0.9)["merged"]
        fed.state.sparse.compact(wait=True)                # a base with an iterate
        for _ in range(3):
            assert fed.round(eta=0.7, beta=0.9)["merged"]
        want_model, want_ahead = fed.server_state()
        assert want_ahead is not None and fed.state.sparse.base_momentum
        real = os.replace
        kills = 0
        for stop_at in range(1, 12):
            calls = [0]

            def replace(src, dst, _stop=stop_at):
                calls[0] += 1
                if calls[0] == _stop:
                    raise Killed()
                return real(src, dst)

            os.replace = replace
            try:
                fed.state.sparse.compact(wait=True)
                finished = True
            except Killed:
                finished = False
                kills += 1
            finally:
                os.replace = real
            # A new process over whatever is on disk.
            fed.state = fed._state()
            fed.strategy = fed._strategy()
            fed.strategy.start()
            model, ahead = fed.server_state()
            assert same(model, want_model) and ahead is not None and same(ahead, want_ahead), \
                (stop_at, finished)
            if finished:
                break
        assert kills >= 3, kills
        assert fed.state.sparse.base_round == fed.state.round
        # And the sites go on from it.
        info = fed.round(eta=0.7, beta=0.9)
        assert info["merged"], info["failures"]
        for name in fed.sites:
            assert same(info["held"][name], want_model)
            assert same(info["ahead"][name], want_ahead)
        # A central node started without the flag reads the state as what it
        # is: the pair is kept, the log is replayed as a pair, and only new
        # rounds with an outer step are no longer recorded.
        assert fed.round(eta=0.7, beta=0.9)["merged"]
        want_model, want_ahead = fed.server_state()
        fed.replicated = False
        fed.state.sparse.wait()
        fed.state = fed._state()
        fed.strategy = fed._strategy()
        fed.strategy.start()
        assert not fed.state.sparse.replicated and fed.state.sparse.base_momentum
        model, ahead = fed.server_state()
        assert same(model, want_model) and same(ahead, want_ahead)
        info = fed.round(eta=0.7, beta=0.9)
        assert info["merged"] and not fed.state.sparse.active       # merged densely
        for name in fed.sites:
            assert same(fed.sites[name].fed.trained_from, want_model)
        fed.replicated = True
        fed.state = fed._state()
        fed.strategy = fed._strategy()
        fed.strategy.start()
        # With the flag back, the log starts from a dense round that had
        # momentum: its iterate is the base's, the sites download it once and
        # hold the pair again.
        kinds = []
        for _ in range(3):
            want_model, want_ahead = fed.server_state() if fed.state.sparse.active \
                else (None, None)
            info = fed.round(eta=0.7, beta=0.9)
            assert info["merged"], info["failures"]
            kinds.append(fetched(info, "lumi"))
            if want_model is not None:
                assert want_ahead is not None
                for name in fed.sites:
                    assert same(info["held"][name], want_model), name
                    assert same(info["ahead"][name], want_ahead), name
        assert fed.state.sparse.active and fed.state.sparse.momentum_entry
        assert any("momentum" in kind for kind in kinds), kinds
        assert kinds[-1] == "sparse", kinds


# --- ranks: real distributed tensors over gloo ---------------------------------------


def distributed_net(mesh, values: dict[str, torch.Tensor] | None = None) -> nn.Module:
    """`Net` with every parameter a distributed tensor split along its first
    dimension over `mesh`, as FSDP2 leaves a model."""
    from torch.distributed.tensor import Shard, distribute_tensor

    model = Net(values)
    for module in model.modules():
        for key, param in list(module._parameters.items()):
            if param is not None:
                module._parameters[key] = nn.Parameter(
                    distribute_tensor(param.detach().clone(), mesh, [Shard(0)]))
    return model


def rows_by_torch(mesh):
    """This rank's rows of a whole tensor, cut by torch's own split: what the
    layout this code derives for itself is checked against."""
    from torch.distributed.tensor import Shard, distribute_tensor

    def part(key: str, full: torch.Tensor) -> torch.Tensor:
        return distribute_tensor(full.clone(), mesh, [Shard(0)]).to_local()

    return part


def prepare_rounds(directory: Path, rounds: int) -> None:
    """A base, `rounds` rounds for it, and the state after each, computed on
    the whole tensors by the central node's function."""
    base = initial_model(6)
    write_state_dict(directory / "base.pww", base)
    whole = {key: value.clone().reshape(-1) for key, value in base.items()}
    ahead: dict[str, torch.Tensor | None] = {key: None for key in base}
    prev = ""
    for number in range(1, rounds + 1):
        step = None if number in (1, 4) else sr.OuterStep(0.7, 0.9, 1 - 2e-4)
        manifest, files = make_round(directory, number, like=base, outer=step, prev=prev,
                                     scales={"mlp.weight": 0.5} if number == 2 else None)
        raw = sr.encode_manifest(manifest)
        prev = sr.manifest_id(raw)
        (directory / f"r{number}.json").write_bytes(raw)
        with sr.RoundUpdate(manifest, files) as update:
            for key in whole:
                whole[key], ahead[key], _ = sr.advance_state(
                    [update], key, whole[key], ahead[key], ndim=len(SHAPES[key]))
        write_state_dict(directory / f"model-r{number}.pww",
                         {key: value.view(SHAPES[key]) for key, value in whole.items()})
        if ahead["emb.weight"] is not None:
            write_state_dict(directory / f"ahead-r{number}.pww",
                             {key: value.view(SHAPES[key]) for key, value in ahead.items()})


SHARD_ROUNDS = 5


def shards_worker(rank: int, world: int, directory: Path) -> None:
    """One rank of a job that follows rounds on its shards of real distributed
    tensors, sets its parameters from them and takes a delta against them."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,))
    part = rows_by_torch(mesh)
    model = distributed_net(mesh)
    parts = [model]
    named = list(pww_delta._named_parameters(parts))
    holder = sd.DeviceHolder()

    def run(plan: list[dict]) -> list[dict]:
        reports = sd.run_plan(holder, parts, plan)
        assert all(r["ok"] for r in reports), [r["error"] for r in reports if not r["ok"]]
        assert [r["rank"] for r in reports] == list(range(world))
        return reports

    reference = sd.DeviceReference(directory, "site", run, outer=True)
    assert reference.setup() == "", reference.setup()
    assert reference.info["ranks"] == world
    shards = holder.shards
    # Uneven rows, and with eight ranks, ranks that hold nothing of a tensor.
    for key, param in named:
        assert shards.counts[key] == param.to_local().numel(), key
    if world == 8:
        assert (shards.counts["tiny.weight"] == 0) == (rank >= 3)
        assert (shards.counts["small.weight"] == 0) == (rank >= 5)

    def check_state(number: int) -> None:
        want = read_model(directory / (f"model-r{number}.pww" if number else "base.pww"))
        ahead_file = directory / f"ahead-r{number}.pww"
        ahead = read_model(ahead_file) if ahead_file.is_file() else None
        # The digests, summed over the ranks, are those of the whole tensors.
        assert reference.round == number
        assert reference.digests == {k: sr.tensor_digest(v) for k, v in want.items()}, number
        assert (reference.momentum is None) == (ahead is None), number
        if ahead is not None:
            assert reference.momentum == {k: sr.tensor_digest(v) for k, v in ahead.items()}
        for key in SHAPES:
            # This rank's rows, as torch's own split cuts them out of the whole.
            assert torch.equal(bits(shards.reference[key]), bits(part(key, want[key]))), \
                (number, key, rank)
            if ahead is not None:
                assert torch.equal(bits(shards.momentum[key]), bits(part(key, ahead[key])))
        # The live parameters, set from the shards: gathered, the whole model.
        shards.load_params(named)
        for key, param in named:
            assert torch.equal(bits(param.full_tensor().detach()), bits(want[key])), (number, key)

    reference.adopt(directory / "base.pww", 0, "inst")
    check_state(0)
    for number in range(1, SHARD_ROUNDS + 1):
        manifest = sr.parse_manifest((directory / f"r{number}.json").read_bytes())
        files = {site["cluster"]: directory / f"r{number}-{site['cluster']}.pww"
                 for site in manifest["sites"]}
        reference.apply(manifest, files, raw=(directory / f"r{number}.json").read_bytes(),
                        verify=rank == 0)
        check_state(number)
        if number in (2, 5):
            # A phase, then the delta: against the shards and against the file
            # of the same round. Rank 0 writes both; they are the same bytes.
            gen = torch.Generator().manual_seed(900 + number)
            with torch.no_grad():
                for key, param in named:
                    noise = torch.randn(param.shape, generator=gen)
                    local = param.to_local()
                    local.add_(part(key, noise) * local.abs() * 5e-3)
            written = {}
            for kind in ("file", "device"):
                ef = directory / f"{kind}-ef-{world}.pww"
                written[kind] = pww_delta.stream_gather_delta(
                    parts, directory / f"model-r{number}.pww",
                    directory / f"{kind}-delta-{world}-r{number}.pww",
                    base_round=number, cluster="c", tokens=5, dtype="sparseloco",
                    sparse_block=64, sparse_k=4, ef_path=ef, ef_meta={"run": "r"},
                    is_writer=rank == 0,
                    device_reference=shards if kind == "device" else None)
            if rank == 0:
                assert written["file"][0].read_bytes() == written["device"][0].read_bytes()
                staged = [Path(str(directory / f"{kind}-ef-{world}.pww") + ".next")
                          for kind in ("file", "device")]
                assert staged[0].read_bytes() == staged[1].read_bytes()
                for kind, path in zip(("file", "device"), staged):
                    os.replace(path, directory / f"{kind}-ef-{world}.pww")
                assert written["file"][1]["delta_norm"] == written["device"][1]["delta_norm"]
                assert written["device"][1]["delta_norm"] > 0.0
            # Every rank got the same reference norm from the exchange.
            want_norm = sum(float(v.double().square().sum()) for v in read_model(
                directory / f"model-r{number}.pww").values()) ** 0.5
            assert abs(written["device"][1]["param_norm"] - want_norm) <= 1e-5 * want_norm
    # A snapshot per rank, read back by a new holder: the same state.
    shards.write_snapshot(str(directory), "site", rank, world)
    kept = dict(reference.digests), dict(reference.momentum)
    again = sd.DeviceReference(directory, "site", run, outer=True, snapshot_every=1)
    assert again.setup() == "" and again.load()
    assert (again.round, again.digests, again.momentum) == (SHARD_ROUNDS, *kept)
    shards = holder.shards
    check_state_ref = read_model(directory / f"model-r{SHARD_ROUNDS}.pww")
    for key in SHAPES:
        assert torch.equal(bits(shards.reference[key]), bits(part(key, check_state_ref[key])))
    # A round that does not follow, on every rank: all report it, none is left
    # waiting, and nobody keeps a mixture.
    manifest = sr.parse_manifest((directory / "r2.json").read_bytes())
    files = {site["cluster"]: str(directory / f"r2-{site['cluster']}.pww")
             for site in manifest["sites"]}
    reports = sd.run_plan(holder, parts, [{
        "op": "round", "manifest": (directory / "r2.json").read_text(), "files": files}])
    assert len(reports) == world and not any(r["ok"] for r in reports)
    assert holder.shards.round is None
    # Parameters every rank holds whole are not a layout this mode takes: the
    # ranks' parts do not tile the tensors, and rank 0 says so.
    plain = sd.DeviceReference(
        directory, "plain", lambda plan: sd.run_plan(sd.DeviceHolder(), [Net()], plan))
    problem = plain.setup()
    assert ("do not tile" in problem) if world > 1 else problem == "", problem
    dist.barrier()


def client_worker(rank: int, world: int, directory: Path) -> None:
    """One rank of a site that runs the real round client: rank 0 holds the
    client, a second site and the central node; the others run the worker loop."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cpu", (world,))
    # A group of rank 0 alone, for the second site, which is one process.
    alone = dist.new_group(ranks=[0])
    dumps = directory / "dumps"
    dumps.mkdir(exist_ok=True)
    multi = {"device": True, "outer": True, "snapshot_every": 3, "verify_every": 2,
             "part_of": rows_by_torch(mesh), "leave": dumps, "seed": 1}
    if rank != 0:
        fed = FakeFederated("multi", directory / "unused", model=distributed_net(mesh), **multi)
        rc.run_worker_loop(fed)
        return
    try:
        _client_leader(world, directory, mesh, alone, dumps, multi)
    except BaseException:
        # Let the other ranks go, or the job ends in their timeout.
        rc.broadcast_stop()
        raise


def _client_leader(world: int, directory: Path, mesh, alone, dumps: Path, multi: dict) -> None:
    federation = Federation(directory, {}, compact_every=3, replicated=True)
    federation.add_site("multi", model=distributed_net(mesh), **multi)
    federation.add_site("solo", device=True, outer=True, group=alone, seed=2)
    client = federation.sites["multi"].client
    wanted: list[tuple[dict, dict | None] | None] = []
    scored: list[dict] = []

    def go(names=None, *, eta=0.7, beta=0.9, evaluate=False, sound=True) -> dict:
        state = federation.server_state()
        if names is None or "multi" in names:
            if evaluate:
                scored.append(state[0])
            wanted.append(state)
        info = federation.round(names, eta=eta, beta=beta, evaluate=evaluate)
        assert info["merged"], info["failures"]
        if sound and (names is None or "multi" in names) \
                and client._cached_global.endswith(sd.DEVICE_SUFFIX):
            # All ranks' shards, through their digests.
            assert client._device.digests == {
                k: sr.tensor_digest(v) for k, v in state[0].items()}
            assert (client._device.momentum is None) == (state[1] is None)
            if state[1] is not None:
                assert client._device.momentum == {
                    k: sr.tensor_digest(v) for k, v in state[1].items()}
        return info

    info = federation.round(["solo"])                  # the seed round
    assert info["merged"], info["failures"]
    go()
    kinds = []
    for number in range(8):
        plain = number == 5
        info = go(eta=1.0 if plain else 0.7, beta=0.0 if plain else 0.9,
                  evaluate=number in (2, 6))
        kinds.append(fetched(info, "multi"))
        assert federation.state.sparse.active, number
    assert kinds[2:] == ["sparse"] * 6, kinds
    assert client._device.info["ranks"] == world and client._device_failures == 0
    # One bit of the iterate on rank 0's device: the central node finds the
    # site's digest wrong and has every rank rebuild from the base.
    holder = client._device_holder
    holder.shards.momentum["mlp.weight"].view(torch.int32)[3] ^= 1 << 4
    rebuilt = False
    for _ in range(5):
        info = go(sound=False)
        federation.state.sparse.wait()
        if "base" in fetched(info, "multi"):
            rebuilt = True
            break
        wanted[-1] = None                  # trained from the damaged state
    assert rebuilt
    # The snapshots the ranks wrote of the damaged state went with it.
    for _ in range(4):
        go()
    # The round client of the site starts again with nothing in memory. The
    # ranks kept their snapshots: the rounds since are all it downloads.
    federation.restart_site("multi")
    client = federation.sites["multi"].client
    # The other ranks' processes went on; rank 0's counters go on with them.
    federation.sites["multi"].fed.phases = len(wanted)
    federation.sites["multi"].fed.evaluated = len(scored)
    info = go()
    assert fetched(info, "multi") == "sparse", info["gets"]["multi"]
    go(evaluate=True)
    assert not federation.state.sparse.resync
    client.stop_workers()

    # What every rank trained from and scored, put together: the central
    # node's model of that round, to the bit, on every rank.
    def assembled(what: str, count: int) -> dict[str, torch.Tensor]:
        pieces = [torch.load(dumps / f"{what}{count}-rank{r}.pt") for r in range(world)]
        return {key: torch.cat([piece[key] for piece in pieces]) for key in SHAPES}

    compared = 0
    for count, state in enumerate(wanted):
        if state is not None:
            assert same(assembled("phase", count), state[0]), count
            compared += 1
    assert compared >= 12, compared
    assert len(scored) == 3 and federation.sites["multi"].fed.evaluated == 3
    for count, model in enumerate(scored):
        assert same(assembled("scored", count), model), count


WORKERS = {"shards": shards_worker, "client": client_worker}


def rank_main(argv: list[str]) -> int:
    scenario, rank, world, port, directory = argv[0], int(argv[1]), int(argv[2]), \
        int(argv[3]), Path(argv[4])
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    WORKERS[scenario](rank, world, directory)
    dist.destroy_process_group()
    # Looked for by the parent: a rank that left early without an error is not
    # a rank that passed.
    print(f"{RANK_DONE} {scenario} {rank}/{world}", flush=True)
    return 0


def free_port() -> int:
    """A port of the range this work may use, on the loopback interface."""
    import random
    import socket

    for port in random.sample(range(29800, 29900), 100):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise Skip("no free port in 29800-29899")


def run_ranks(scenario: str, world: int) -> None:
    try:
        import torch.distributed.tensor  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"torch.distributed.tensor is not available ({exc})") from exc
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with scratch() as tmp:
        if scenario == "shards":
            prepare_rounds(Path(tmp), SHARD_ROUNDS)
        port = free_port()
        procs = [
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), RANK_WORKER, scenario,
                 str(rank), str(world), str(port), tmp],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for rank in range(world)
        ]
        outputs = []
        try:
            for proc in procs:
                out, _ = proc.communicate(timeout=420)
                outputs.append(out)
        except subprocess.TimeoutExpired:
            for proc in procs:
                proc.kill()
            raise AssertionError(
                f"{world}-rank job hung: a collective was not matched") from None
        for rank, (proc, out) in enumerate(zip(procs, outputs)):
            assert proc.returncode == 0, f"rank {rank}/{world} failed:\n{out[-3000:]}"
            assert f"{RANK_DONE} {scenario} {rank}/{world}" in out, \
                f"rank {rank}/{world} ended early:\n{out[-3000:]}"


@check("real distributed tensors, 2 ranks: rounds, outer steps, parameters, delta, snapshot")
def _():
    run_ranks("shards", 2)


@check("real distributed tensors, 3 ranks (uneven rows): the same")
def _():
    run_ranks("shards", 3)


@check("real distributed tensors, 8 ranks (ranks with no rows of a tensor): the same")
def _():
    run_ranks("shards", 8)


@check("the round client and its workers over 2 ranks: momentum rounds, rebuild, restart")
def _():
    run_ranks("client", 2)


@check("the round client and its workers over 3 ranks (uneven rows): the same")
def _():
    run_ranks("client", 3)


@check("the round client and its workers over 8 ranks (ranks with no rows): the same")
def _():
    run_ranks("client", 8)


def main() -> int:
    skipped = f", {len(SKIPPED)} skipped" if SKIPPED else ""
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed{skipped}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    if RANK_WORKER in sys.argv:
        sys.exit(rank_main(sys.argv[sys.argv.index(RANK_WORKER) + 1:]))
    sys.exit(main())
