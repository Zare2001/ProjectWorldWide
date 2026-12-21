"""CPU-only tests for sparse rounds: the log-structured global state and the sites
that follow it.

    python3 tests/test_sparse_rounds.py

Four layers:

  arithmetic  `sparseround.RoundUpdate.apply` against the same round written out
              one float32 operation at a time in numpy; the digest against plain
              integers; what bfloat16 would have done to the same updates
  server      `GlobalState` with `sparse_rounds=True`: a round is its manifest, the
              model is base + log, a kill at any file operation resumes on one
              round, compaction runs beside rounds and survives a kill, dense
              rounds before and after
  sites       the real `DiLoCoRoundClient` and the real `PWWFedMom`, joined by a
              directory instead of HTTP: 200+ rounds with three sites checked
              bit for bit against the central node, a site that joins, one that
              misses rounds, one running the code from before sparse rounds, one
              whose copy is damaged
  end to end  the same over HTTP with the real blob store and round endpoint
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from pww.titan.round_client import DiLoCoRoundClient
except ModuleNotFoundError:
    for name in [m for m in sys.modules if m.startswith("pww.titan")]:
        del sys.modules[name]
    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    stand_in = types.ModuleType("pww.titan.trainer")
    stand_in.FederatedTrainer = object
    sys.modules["pww.titan.trainer"] = stand_in
    from pww.titan.round_client import DiLoCoRoundClient

from pww import blobhash  # noqa: E402
from pww import fedproto as proto  # noqa: E402
from pww import sparseround as sr  # noqa: E402
from pww.central import blobstore  # noqa: E402
from pww.central import sparselog  # noqa: E402
from pww.central.globalstate import Contribution, GlobalState  # noqa: E402
from pww.central.roundtypes import FitRes  # noqa: E402
from pww.central.strategy import FedMom  # noqa: E402
from pww.tensorio import TensorFile, TensorWriter, write_state_dict  # noqa: E402

PASSED, FAILED, SKIPPED = [], [], []
CHECK_TIMEOUT_S = 300
TOKEN = "sparse-rounds-token"
# A checkout from before sparse rounds existed, whose round client is run
# unmodified against this tree's central node.
BASELINE = Path(os.environ.get(
    "PWW_BASELINE_TREE", "/data/thomasistriplet/zpalanciya/pww-sparse-baseline"))


class Skip(Exception):
    """A check that cannot run here."""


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
            print(f"  PASS  {name}", flush=True)
        except Skip as exc:
            SKIPPED.append(name)
            print(f"  SKIP  {name}: {exc}", flush=True)
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}", flush=True)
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


# --- a small model and uploads for it ------------------------------------------

# One tensor whose size is not a multiple of the block (a short last block), one
# that is, one too small to be sparse and one 1-d: the four kinds an upload holds.
SHAPES = {"emb.weight": (37, 71), "mlp.weight": (48, 64), "small.weight": (10, 10),
          "norm.weight": (64,)}


def initial_model(seed: int = 0) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    model = {}
    for key, shape in SHAPES.items():
        # Magnitudes from 1e-2 to 1, both signs, as trained weights have.
        magnitude = torch.exp(torch.empty(shape).uniform_(-4.6, 0.0, generator=gen))
        sign = torch.where(torch.rand(shape, generator=gen) < 0.5, -1.0, 1.0)
        model[key] = magnitude * sign
    return model


def write_upload(path: Path, seed: int, base_round: int, *, scale: float = 3e-4,
                 block: int = 256, k: int = 8,
                 like: dict[str, torch.Tensor] | None = None) -> Path:
    """An upload as a site writes it: block top-k of a random update."""
    gen = torch.Generator().manual_seed(seed)
    with TensorWriter(path, meta={"kind": "delta", "base_round": base_round}) as writer:
        for key, shape in SHAPES.items():
            update = torch.randn(shape, generator=gen) * scale
            if like is not None:
                update = update * like[key].abs()
            writer.add_sparseloco_2bit(key, update, block=block, k=k)
    return path


def contributions(directory: Path, base_round: int, clusters=("lumi", "snellius", "ucl"),
                  **kwargs) -> list[Contribution]:
    out = []
    for position, cluster in enumerate(clusters):
        path = write_upload(directory / f"up-r{base_round}-{cluster}.pww",
                            seed=base_round * 100 + position, base_round=base_round,
                            **kwargs)
        out.append(Contribution(cluster, path, weight=1000.0 + 37 * position,
                                tokens=1000 + 37 * position, steps=10,
                                base_round=base_round))
    return out


def new_state(root: Path, *, model=None, sparse: bool = True, compact_every: int = 0,
              **kwargs) -> GlobalState:
    seed = root / "seed.pww"
    if not seed.is_file():
        write_state_dict(seed, model or initial_model())
    kwargs.setdefault("wire_dtype", torch.bfloat16)
    kwargs.setdefault("global_delta_wire", True)
    state = GlobalState(root / "state", sparse_rounds=sparse,
                        sparse_compact_every=compact_every, **kwargs)
    if not state.initialised:
        state.initialise_from_file(seed)
    return state


def reopen(root: Path, **kwargs) -> GlobalState:
    kwargs.setdefault("wire_dtype", torch.bfloat16)
    kwargs.setdefault("global_delta_wire", True)
    return GlobalState(root / "state", sparse_rounds=True,
                       sparse_compact_every=kwargs.pop("compact_every", 0), **kwargs)


def server_model(state: GlobalState) -> dict[str, torch.Tensor]:
    """The global model of the current round: the base with the log applied."""
    updates = state.sparse.open_updates()
    try:
        with state.open_global() as base:
            out = {}
            for key in base.keys:
                tensor = base.get(key, torch.float32).contiguous()
                for update in updates:
                    update.apply(key, tensor.reshape(-1))
                out[key] = tensor
            return out
    finally:
        for update in updates:
            update.close()


def read_model(path: Path) -> dict[str, torch.Tensor]:
    with TensorFile(path) as handle:
        return {key: handle.get(key, torch.float32) for key in handle.keys}


def same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    """Bit for bit, which `torch.equal` is not: it takes -0.0 for 0.0."""
    return set(a) == set(b) and all(
        a[k].shape == b[k].shape
        and torch.equal(a[k].contiguous().view(torch.int32), b[k].contiguous().view(torch.int32))
        for k in a)


def digest_of(model: dict[str, torch.Tensor]) -> str:
    return sr.model_digest({key: sr.tensor_digest(value) for key, value in model.items()})


def manifest_of_round(state: GlobalState, number: int) -> dict:
    return state.sparse.rounds[number][0]


def plain(step: dict | None = None) -> dict:
    return {"server_learning_rate": 1.0, "server_momentum": 0.0, **(step or {})}


# --- arithmetic ------------------------------------------------------------------


def numpy_round(model: dict[str, np.ndarray], manifest: dict, files: dict[str, Path]) -> None:
    """One sparse round, one float32 operation per line, in place."""
    for site in manifest["sites"]:
        weight = np.float32(site["weight"])
        with TensorFile(files[site["cluster"]]) as upload:
            for key, tensor in model.items():
                factor = manifest["scales"].get(key, 1.0)
                scale = weight if factor == 1.0 else np.float32(weight * np.float32(factor))
                flat = tensor.reshape(-1)
                if not upload.is_sparse(key):
                    update = upload.get(key, torch.float32).numpy().reshape(-1)
                    for j in range(flat.size):
                        term = np.float32(update[j] * scale)
                        flat[j] = np.float32(flat[j] + term)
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


def bits_equal(a: np.ndarray, b: torch.Tensor) -> bool:
    return bool((a.view(np.int32) == b.numpy().view(np.int32)).all())


@check("a round applied by RoundUpdate is the same bits as one written out in numpy")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        model = initial_model()
        torch_model = {key: value.clone() for key, value in model.items()}
        numpy_model = {key: value.clone().numpy() for key, value in model.items()}
        overlaps = 0
        for number in range(1, 13):
            clusters = ["b", "a", "c"] if number % 2 else ["z", "y"]
            sites, files = [], {}
            for position, cluster in enumerate(clusters):
                # Other block sizes and k as well: the arithmetic must not care.
                block, k = [(256, 8), (128, 5), (64, 3)][number % 3]
                path = write_upload(root / f"r{number}-{cluster}.pww", number * 10 + position,
                                    number - 1, block=block, k=k, like=model)
                files[cluster] = path
                sites.append({"cluster": cluster, "weight": (1.0 + position) / 6.0,
                              "digest": sr.upload_digest(path),
                              "size": path.stat().st_size})
            scales = {"mlp.weight": 0.37} if number % 4 == 0 else {}
            manifest = sr.build_manifest(round_index=number, instance="i", prev="",
                                         sites=sites, scales=scales)
            assert [s["cluster"] for s in manifest["sites"]] == sorted(clusters)
            with sr.RoundUpdate(manifest, files, verify=True) as update:
                seen: dict[str, torch.Tensor] = {}
                for key, tensor in torch_model.items():
                    counts = torch.zeros(tensor.numel(), dtype=torch.int64)
                    for index in update.touched(key, tensor.numel()):
                        counts.index_add_(0, index, torch.ones_like(index))
                    seen[key] = counts
                    before = sr.tensor_digest(tensor)
                    change = update.apply(key, tensor.reshape(-1), digest=True)
                    assert (before + change) % (1 << 64) == sr.tensor_digest(tensor), key
                overlaps += int((seen["emb.weight"] > 1).sum())
            numpy_round(numpy_model, manifest, files)
            for key in model:
                assert bits_equal(numpy_model[key], torch_model[key]), (number, key)
        # Entries several sites sent in one round were part of what was compared.
        assert overlaps > 20, overlaps


@check("an index repeated inside a block is applied in slot order, identically everywhere")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        numel, block, k = 1024, 256, 8
        gen = torch.Generator().manual_seed(3)
        rows = torch.randint(0, 256, (4, k + 2), dtype=torch.uint8, generator=gen)
        rows[:, 1] = rows[:, 0]            # twice the same entry in every block
        rows[:, 5] = rows[:, 0]            # and a third time
        path = root / "repeat.pww"
        with TensorWriter(path, meta={"kind": "delta"}) as writer:
            writer.add("t", rows, extra={"quant": "sparseloco_2bit", "block": block,
                                         "k": k, "lo": 1.5e-3, "hi": 4.0e-3})
            writer._entries["t"]["packed_shape"] = list(rows.shape)
            writer._entries["t"]["shape"] = [numel]
        manifest = sr.build_manifest(
            round_index=1, instance="i", prev="",
            sites=[{"cluster": "a", "weight": 0.731, "digest": sr.upload_digest(path),
                    "size": path.stat().st_size}])
        start = torch.randn(numel, generator=gen)
        ours = start.clone()
        theirs = {"t": start.clone().numpy()}
        results = []
        for threads in (1, 4):
            torch.set_num_threads(threads)
            tensor = start.clone()
            with sr.RoundUpdate(manifest, {"a": path}) as update:
                update.apply("t", tensor)
            results.append(tensor)
        torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
        with sr.RoundUpdate(manifest, {"a": path}) as update:
            update.apply("t", ours, max_blocks=1)     # one block per step, too
        numpy_round(theirs, manifest, {"a": path})
        assert bits_equal(theirs["t"], ours)
        assert same({"t": results[0]}, {"t": ours}) and same({"t": results[1]}, {"t": ours})
        # The repeats did add up: three terms landed on one entry.
        j = int(rows[0, 0])
        assert float(ours[j]) != float(start[j])


@check("the digest is the documented sum, and follows a round without a full pass")
def _():
    def mix(value: int) -> int:
        z = sr._signed(value * sr._K1)
        z ^= z >> 32
        z = sr._signed(z * sr._K2)
        z ^= z >> 29
        z = sr._signed(z * sr._K3)
        return z | 1

    gen = torch.Generator().manual_seed(1)
    for numel in (0, 1, 255, 256, 257, 5000):
        tensor = torch.randn(numel, generator=gen)
        want = 0
        for j, pattern in enumerate(tensor.view(torch.int32).tolist()):
            want += mix((j & 255) + (1 << 40)) * mix(j >> 8) * pattern
        assert sr.tensor_digest(tensor) == want % (1 << 64), numel
        assert sr.tensor_digest(tensor, chunk_rows=3) == want % (1 << 64), numel
    # One changed entry, a swap of two entries, a sign of zero: all show.
    tensor = torch.randn(4096, generator=gen)
    base = sr.tensor_digest(tensor)
    for change in (lambda t: t.__setitem__(17, t[17] + 1e-7),
                   lambda t: t.__setitem__(slice(1000, 1002), t[1000:1002].flip(0)),
                   lambda t: t.__setitem__(4095, -0.0)):
        other = tensor.clone()
        other[4095] = 0.0
        reference = sr.tensor_digest(other)
        change(other)
        assert sr.tensor_digest(other) != reference
    assert sr.model_digest({"a": 1, "b": 2}) != sr.model_digest({"a": 2, "b": 1})
    assert base == sr.tensor_digest(tensor.view(64, 64))


@check("bfloat16 would round an averaged sparse update away; float32 keeps it")
def _():
    """The hazard measured on realistic magnitudes: weights 1e-2..1, an update of
    1e-4..1e-3 of the weight it lands on."""
    gen = torch.Generator().manual_seed(11)
    n = 1 << 18
    weights = torch.exp(torch.empty(n).uniform_(-4.6, 0.0, generator=gen))
    weights *= torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    relative = torch.exp(torch.empty(n).uniform_(-9.2, -6.9, generator=gen))     # 1e-4..1e-3
    update = weights.abs() * relative * torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)

    held16 = weights.to(torch.bfloat16)
    naive = (held16.to(torch.float32) + update).to(torch.bfloat16)
    lost16 = float((naive == held16).float().mean())
    kept32 = float(((weights + update) != weights).float().mean())
    # More than nine in ten updates leave a bfloat16 weight exactly where it was
    # (the rest move it by a whole step, 4 to 80 times too far); every one moves a
    # float32 weight.
    assert lost16 > 0.90, lost16
    assert kept32 == 1.0, kept32
    exact = weights.double() + update.double()
    error32 = float(((weights + update).double() - exact).norm() / update.double().norm())
    error16 = float((naive.double() - held16.double() - update.double()).norm()
                    / update.double().norm())
    assert error32 < 1e-3, error32
    assert error16 > 0.9, error16
    print(f"        bf16 in place: {lost16:.1%} of updates lost outright, error "
          f"{error16:.2f} of the update norm; float32: error {error32:.1e}")


@check("twenty sparse rounds reach a site's copy whole; a bfloat16 copy would have lost them")
def _():
    """Fails with a reference kept in bfloat16 and updated in place."""
    with scratch() as tmp:
        root = Path(tmp)
        model = initial_model()
        write_state_dict(root / "base.pww", {k: v.to(torch.bfloat16) for k, v in model.items()})
        start = read_model(root / "base.pww")
        reference = sr.SiteReference(root, "copy")
        reference.adopt(root / "base.pww", 0, "i")
        with TensorFile(reference.path) as held:
            assert all(held.spec(key)["dtype"] == "float32" for key in held.keys)
        exact = {key: value.double() for key, value in start.items()}
        naive = {key: value.to(torch.bfloat16) for key, value in start.items()}
        prev = ""
        for number in range(1, 21):
            path = write_upload(root / f"u{number}.pww", number, number - 1, like=start)
            manifest = sr.build_manifest(
                round_index=number, instance="i", prev=prev,
                sites=[{"cluster": "a", "weight": 1.0, "digest": sr.upload_digest(path),
                        "size": path.stat().st_size}])
            raw = sr.encode_manifest(manifest)
            reference.apply(manifest, {"a": path}, raw=raw)
            prev = sr.manifest_id(raw)
            with TensorFile(path) as upload:
                for key in exact:
                    delta = upload.get(key, torch.float32)
                    exact[key] += delta.double()
                    naive[key] = (naive[key].to(torch.float32) + delta).to(torch.bfloat16)
        got = read_model(reference.path)
        for key in ("emb.weight", "mlp.weight"):
            moved = (exact[key] - start[key].double()).norm()
            ours = (got[key].double() - exact[key]).norm() / moved
            bf16 = (naive[key].double() - exact[key]).norm() / moved
            assert float(ours) < 1e-4, (key, float(ours))
            assert float(bf16) > 0.5, (key, float(bf16))
        assert reference.verify()


# --- manifests -------------------------------------------------------------------


def good_manifest() -> dict:
    return sr.build_manifest(
        round_index=4, instance="i", prev="p",
        sites=[{"cluster": "a", "weight": 0.25, "digest": "s2-26-" + "0" * 32, "size": 10},
               {"cluster": "b", "weight": 0.75, "digest": "s2-26-" + "1" * 32, "size": 12}],
        scales={"mlp.weight": 0.5})


@check("a manifest that lies about anything the arithmetic uses is refused")
def _():
    sr.parse_manifest(sr.encode_manifest(good_manifest()))

    def broken(change) -> bytes:
        manifest = json.loads(sr.encode_manifest(good_manifest()))
        change(manifest)
        return json.dumps(manifest).encode()

    cases = {
        "format": lambda m: m.__setitem__("format", "pww-sparse-round-v0"),
        "arithmetic": lambda m: m.__setitem__("arithmetic", sr.ARITHMETIC + 1),
        "round as text": lambda m: m.__setitem__("round", "4"),
        "round and base": lambda m: m.__setitem__("base_round", 2),
        "negative round": lambda m: (m.__setitem__("round", 0), m.__setitem__("base_round", -1)),
        "no sites": lambda m: m.__setitem__("sites", []),
        "sites not a list": lambda m: m.__setitem__("sites", {"a": 1}),
        "unsorted": lambda m: m["sites"].reverse(),
        "repeated": lambda m: m["sites"].__setitem__(1, dict(m["sites"][0])),
        "nan weight": lambda m: m["sites"][0].__setitem__("weight", float("nan")),
        "infinite weight": lambda m: m["sites"][0].__setitem__("weight", float("inf")),
        "negative weight": lambda m: m["sites"][0].__setitem__("weight", -0.25),
        "zero weight": lambda m: m["sites"][0].__setitem__("weight", 0),
        "weight above one": lambda m: m["sites"][0].__setitem__("weight", 1.5),
        "boolean weight": lambda m: m["sites"][0].__setitem__("weight", True),
        "weight too large for a float": lambda m: m["sites"][0].__setitem__("weight", 10 ** 400),
        "factor too large for a float": lambda m: m["scales"].__setitem__("mlp.weight", 10 ** 400),
        "path in a name": lambda m: m["sites"][0].__setitem__("cluster", "../../etc"),
        "no digest": lambda m: m["sites"][0].pop("digest"),
        "negative size": lambda m: m["sites"][0].__setitem__("size", -1),
        "factor above one": lambda m: m["scales"].__setitem__("mlp.weight", 7.0),
        "zero factor": lambda m: m["scales"].__setitem__("mlp.weight", 0.0),
        "nan factor": lambda m: m["scales"].__setitem__("mlp.weight", float("nan")),
        "factors not a table": lambda m: m.__setitem__("scales", [0.5]),
        "no instance": lambda m: m.pop("instance"),
    }
    for name, change in cases.items():
        expect_raises(sr.SparseRoundError, lambda c=change: sr.parse_manifest(broken(c)))
    for raw in (b"", b"not json", b"[]", b"{}", b"\xff\xfe", b"[" * 100000):
        expect_raises(sr.SparseRoundError, lambda r=raw: sr.parse_manifest(r))


@check("a site refuses a round that is not the next one, of another run, or with other bytes")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        write_state_dict(root / "base.pww", initial_model())
        reference = sr.SiteReference(root, "copy")
        reference.adopt(root / "base.pww", 3, "run-1")
        before = read_model(reference.path)
        path = write_upload(root / "u.pww", 1, 3)

        def manifest(**change):
            fields = dict(round_index=4, instance="run-1", prev="")
            fields.update(change)
            return sr.build_manifest(sites=[{
                "cluster": "a", "weight": 1.0, "digest": sr.upload_digest(path),
                "size": path.stat().st_size}], **fields)

        expect_raises(sr.SparseRoundError,
                      lambda: reference.apply(manifest(round_index=5), {"a": path}),
                      contains="does not follow")
        expect_raises(sr.SparseRoundError,
                      lambda: reference.apply(manifest(instance="run-2"), {"a": path}),
                      contains="another run")
        expect_raises(sr.SparseRoundError, lambda: reference.apply(manifest(), {}),
                      contains="no upload")
        # Same size, one byte different: the digest in the manifest catches it.
        other = root / "other.pww"
        data = bytearray(path.read_bytes())
        data[100] ^= 0x40
        other.write_bytes(bytes(data))
        expect_raises(sr.SparseRoundError, lambda: reference.apply(manifest(), {"a": other}),
                      contains="digest")
        # An upload for a different model.
        wrong = root / "wrong.pww"
        with TensorWriter(wrong) as writer:
            for key, shape in SHAPES.items():
                writer.add_sparseloco_2bit(key, torch.zeros(shape[0] + 1, *shape[1:]))
        bad = sr.build_manifest(round_index=4, instance="run-1", prev="", sites=[{
            "cluster": "a", "weight": 1.0, "digest": sr.upload_digest(wrong),
            "size": wrong.stat().st_size}])
        expect_raises(sr.SparseRoundError, lambda: reference.apply(bad, {"a": wrong}),
                      contains="shape")
        # None of that touched the copy, and it is not marked as interrupted.
        assert same(before, read_model(reference.path))
        assert sr.SiteReference(root, "copy").load()
        reference.apply(manifest(), {"a": path})
        assert reference.round == 4 and reference.verify()
        # The round after must name this one as its predecessor.
        follow = sr.build_manifest(round_index=5, instance="run-1", prev="somethingelse", sites=[{
            "cluster": "a", "weight": 1.0, "digest": sr.upload_digest(path),
            "size": path.stat().st_size}])
        expect_raises(sr.SparseRoundError, lambda: reference.apply(follow, {"a": path}),
                      contains="predecessor")


@check("a copy interrupted while a round was being applied is not used again")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        write_state_dict(root / "base.pww", initial_model())
        reference = sr.SiteReference(root, "copy")
        reference.adopt(root / "base.pww", 0, "i")
        path = write_upload(root / "u.pww", 1, 0)
        manifest = sr.build_manifest(round_index=1, instance="i", prev="", sites=[{
            "cluster": "a", "weight": 1.0, "digest": sr.upload_digest(path),
            "size": path.stat().st_size}])
        real = sr.RoundUpdate.apply_file
        calls = [0]

        def dying(self, key, *args, **kwargs):
            calls[0] += 1
            if calls[0] == 3:
                raise KeyboardInterrupt("killed")
            return real(self, key, *args, **kwargs)

        sr.RoundUpdate.apply_file = dying
        try:
            expect_raises(KeyboardInterrupt,
                          lambda: reference.apply(manifest, {"a": path}, workers=1))
        finally:
            sr.RoundUpdate.apply_file = real
        # Two tensors are of round 1 and two of round 0: nothing to trust.
        again = sr.SiteReference(root, "copy")
        assert again.load() is False and again.round is None


# --- server ------------------------------------------------------------------------


@check("a sparse round writes a manifest and nothing proportional to the model")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root)
        files_before = {p.name: p.stat().st_ino for p in (root / "state").iterdir()}
        model_bytes = state.global_path.stat().st_size
        # What the sites hold after initialisation is the bfloat16 wire copy.
        expected = read_model(state.global_wire_path)
        for number in range(1, 6):
            given = contributions(root, number - 1, like=expected)
            assert state.merge(given, **plain()) == number
            manifest = manifest_of_round(state, number)
            assert [s["cluster"] for s in manifest["sites"]] == ["lumi", "snellius", "ucl"]
            total = sum(c.weight for c in given)
            for site, item in zip(manifest["sites"], given):
                assert site["weight"] == item.weight / total
                assert site["digest"] == sr.upload_digest(item.path)
            files = {c.cluster: c.path for c in given}
            with sr.RoundUpdate(manifest, files) as update:
                for key, tensor in expected.items():
                    update.apply(key, tensor.reshape(-1))
            assert same(server_model(state), expected), number
        assert state.sparse.active and state.sparse.base_round == 0
        # The base is the file the sites held, by name: not a byte was rewritten.
        wire_inode = files_before["global-wire.pww"]
        assert state.global_path.stat().st_ino == wire_inode
        log = root / "state" / "sparse-log"
        written = sum(p.stat().st_size for p in log.iterdir() if p.suffix == ".json")
        assert written < model_bytes / 2 and written < 64 * 1024, written
        # The uploads are links to what the sites sent, not copies.
        for entry in log.glob("r5-*.pww"):
            assert entry.stat().st_nlink == 2, entry
        # Copies of a model the sites no longer hold are gone.
        assert not state.global_wire_path.exists() and not state.momentum_path.exists()
        assert not state.global_delta_path.exists()
        # Reopened: the same round, the same model.
        again = reopen(root)
        assert again.round == 5 and again.sparse.active and sorted(again.sparse.rounds) == [1, 2, 3, 4, 5]
        assert same(server_model(again), expected)
        assert again.sparse.last_id == state.sparse.last_id


@check("plain averaging is the same model whether it is recorded or merged densely")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        (root / "a").mkdir()
        (root / "b").mkdir()
        model = initial_model()
        # float32 sites on both sides, so the two start from identical values.
        recorded = new_state(root / "a", model=model, wire_dtype=None, global_delta_wire=False)
        merged = new_state(root / "b", model=model, sparse=False, wire_dtype=None,
                           global_delta_wire=False)
        for number in range(1, 5):
            given = contributions(root, number - 1, like=model)
            recorded.merge(given, **plain(), max_weight_growth=1e3)
            merged.merge(given, **plain(), max_weight_growth=1e3)
        assert recorded.sparse.active and not merged.sparse.active
        a, b = server_model(recorded), read_model(merged.global_path)
        for key in a:
            # The dense merge sums the sites first and adds once; a sparse round adds
            # site by site. One rounding apart at most.
            spacing = torch.finfo(torch.float32).eps * b[key].abs().clamp_min(1e-30)
            assert bool(((a[key] - b[key]).abs() <= 4 * spacing).all()), key
        assert recorded.global_step == merged.global_step
        assert recorded.total_tokens == merged.total_tokens
        assert {k: v.to_dict() for k, v in recorded.clusters.items()} == \
               {k: v.to_dict() for k, v in merged.clusters.items()}


@check("the outer clip of a sparse round is a factor in its manifest")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root, wire_dtype=None, global_delta_wire=False)
        base = read_model(state.global_path)
        # No norms are known before the first merge: that one is dense.
        state.merge(contributions(root, 0, like=base), **plain(), max_outer_rel=10.0)
        assert not state.sparse.active and state.sparse.stats
        given = contributions(root, 1, scale=3e-2)
        state.merge(given, **plain(), max_outer_rel=1e-3)
        assert state.sparse.active and state.last_clipped_tensors > 0
        manifest = manifest_of_round(state, 2)
        files = {c.cluster: c.path for c in given}
        for key, factor in manifest["scales"].items():
            assert 0.0 < factor < 1.0
            # The factor brings the averaged update to the bound, as a dense merge would.
            total = torch.zeros(SHAPES[key])
            for site in manifest["sites"]:
                with TensorFile(files[site["cluster"]]) as upload:
                    total += upload.get(key, torch.float32) * site["weight"]
            w_norm = state.sparse.stats[key][0]
            assert abs(float(total.norm()) * factor - 1e-3 * w_norm) < 1e-6 * w_norm, key
        assert len(manifest["scales"]) == state.last_clipped_tensors


@check("an upload that cannot be used costs that site its sparse round, nobody else theirs")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root)
        held = read_model(state.global_wire_path)
        good = contributions(root, 0, like=held)

        def patched(name: str, change) -> Path:
            """`good[0]`'s file with its index edited."""
            source = Path(good[0].path).read_bytes()
            length = int.from_bytes(source[-16:-8], "little")
            footer = json.loads(source[-16 - length:-16])
            change(footer["tensors"])
            raw = json.dumps(footer, separators=(",", ":")).encode()
            path = root / name
            path.write_bytes(source[:-16 - length] + raw + len(raw).to_bytes(8, "little")
                             + source[-8:])
            return path

        nan_level = patched("nan.pww", lambda t: t["emb.weight"].__setitem__("hi", float("nan")))
        huge = patched("huge.pww", lambda t: t["mlp.weight"].__setitem__("hi", 5.0e4))
        rogue = [Contribution("rogue1", nan_level, weight=1000.0, tokens=1000, steps=10, base_round=0),
                 Contribution("rogue2", huge, weight=1000.0, tokens=1000, steps=10, base_round=0)]
        state.merge(good + rogue, **plain(), max_weight_growth=1e3)
        assert state.round == 1 and state.sparse.active
        assert state.last_merged_clusters == ["lumi", "snellius", "ucl"]
        manifest = manifest_of_round(state, 1)
        assert [s["cluster"] for s in manifest["sites"]] == ["lumi", "snellius", "ucl"]
        assert abs(sum(s["weight"] for s in manifest["sites"]) - 1.0) < 1e-12
        assert "rogue1" not in state.clusters or state.clusters["rogue1"].rounds_contributed == 0
        # An index outside its block, with a block shorter than 256.
        short = write_upload(root / "short.pww", 5, 1, block=128, k=4)
        data = bytearray(short.read_bytes())
        with TensorFile(short) as handle:
            start = handle._data_start + handle.spec("mlp.weight")["offsets"][0]
        data[start] = 200
        short.write_bytes(bytes(data))
        given = contributions(root, 1, like=held)
        given.append(Contribution("rogue3", short, weight=1000.0, tokens=1000, steps=10,
                                  base_round=1))
        state.merge(given, **plain())
        assert state.round == 2 and state.last_merged_clusters == ["lumi", "snellius", "ucl"]
        # An upload in another format is no error. While everything it sends dense
        # is small (as here) the round is still a sparse one, applied whole for
        # that site; a model-sized dense tensor makes the round an ordinary merge.
        dense = root / "dense.pww"
        with TensorWriter(dense, meta={"base_round": 2}) as writer:
            for key, shape in SHAPES.items():
                writer.add(key, (torch.randn(shape) * 1e-4).to(torch.bfloat16))
        before = server_model(state)
        given = contributions(root, 2, like=held) + [
            Contribution("dense", dense, weight=500.0, tokens=500, steps=1, base_round=2)]
        state.merge(given, **plain())
        assert state.round == 3 and state.sparse.active
        expected = {key: value.clone() for key, value in before.items()}
        with sr.RoundUpdate(manifest_of_round(state, 3), {c.cluster: c.path for c in given}) as update:
            for key, tensor in expected.items():
                update.apply(key, tensor.reshape(-1))
        assert same(server_model(state), expected)
        assert not same(before, expected)
        limit = sr.DENSE_NUMEL_MAX
        sr.DENSE_NUMEL_MAX = 1000
        try:
            given = contributions(root, 3, like=held) + [
                Contribution("dense", dense, weight=500.0, tokens=500, steps=1, base_round=3)]
            state.merge(given, **plain())
        finally:
            sr.DENSE_NUMEL_MAX = limit
        assert state.round == 4 and not state.sparse.active
        assert sorted(state.last_merged_clusters) == ["dense", "lumi", "snellius", "ucl"]


def kill_points(prepare, run, *, patch=("replace", "link", "unlink", "fsync")):
    """Call `prepare()` then `run()` once for every file operation `run` makes,
    killing it at that one.

    Yields (operation, index) after each killed attempt; stops after the first
    attempt that completes.
    """
    for name in patch:
        index = 0
        while True:
            prepare()
            real = getattr(os, name)
            calls = [0]

            def dying(*args, _real=real, **kwargs):
                calls[0] += 1
                if calls[0] == index + 1:
                    raise KeyboardInterrupt(f"killed at {name} #{index}")
                return _real(*args, **kwargs)

            setattr(os, name, dying)
            killed = False
            try:
                run()
            except KeyboardInterrupt:
                killed = True
            finally:
                setattr(os, name, real)
            if not killed:
                break
            yield name, index
            index += 1


@check("a server killed at any file operation of a sparse round resumes on one round")
def _():
    """Including the first sparse round after a dense one, which also makes the
    wire copy the base."""
    with scratch() as tmp:
        root = Path(tmp)
        # The run nobody interrupts.
        clean = root / "clean"
        clean.mkdir()
        state = new_state(clean)
        models = {0: read_model(state.global_wire_path)}
        metas = {}
        for number in (1, 2):
            state.merge(contributions(clean, number - 1), **plain())
            models[number] = server_model(state)
            metas[number] = state._counters_payload()
        tried = 0
        for first in (1, 2):                       # round 1 adopts the wire copy
            box = {"count": 0}

            def prepare():
                box["count"] += 1
                work = root / f"k{first}-{box['count']}"
                work.mkdir()
                state = new_state(work)
                for number in range(1, first):
                    state.merge(contributions(work, number - 1), **plain())
                box["state"], box["work"] = state, work
                box["given"] = contributions(work, first - 1)

            def attempt():
                # Only the round under test is exposed to the kill.
                box["state"].merge(box["given"], **plain())

            for operation, index in kill_points(prepare, attempt):
                tried += 1
                work = box["work"]
                state = reopen(work)
                assert state.round in (first - 1, first), (operation, index, state.round)
                if state.round == first - 1 and first == 1 and not state.sparse.active:
                    got = read_model(state.publish_path)
                else:
                    got = server_model(state)
                assert same(got, models[state.round]), (operation, index, state.round)
                leftovers = [p.name for p in (work / "state").iterdir()
                             if p.name.endswith((".tmp", ".adopt", ".compact"))]
                assert not leftovers, (operation, index, leftovers)
                # And it goes on: the same uploads again if the round was lost.
                for number in range(state.round + 1, 3):
                    state.merge(contributions(work, number - 1), **plain())
                assert same(server_model(state), models[2]), (operation, index)
                counters = state._counters_payload()
                for field_name in ("round", "global_step", "total_tokens", "clusters"):
                    assert counters[field_name] == metas[2][field_name], (operation, index, field_name)
                shutil.rmtree(work, ignore_errors=True)
        assert tried >= 12, tried


@check("a sparse round that fails in a running server is finished or dropped, never half kept")
def _():
    """The round loop calls `httpround._resync` after a merge raised; the server
    goes on without a restart."""
    from pww.central.httpround import _resync

    with scratch() as tmp:
        root = Path(tmp)
        clean = root / "clean"
        clean.mkdir()
        state = new_state(clean)
        for number in (1, 2, 3):
            state.merge(contributions(clean, number - 1), **plain())
        want = server_model(state)
        failures = 0
        for fail_at in range(6):
            work = root / f"w{fail_at}"
            work.mkdir()
            state = new_state(work)
            state.merge(contributions(work, 0), **plain())
            given = contributions(work, 1)
            real, calls = os.replace, [0]

            def failing(src, dst, _real=real):
                calls[0] += 1
                if calls[0] == fail_at + 1:
                    raise OSError(28, "No space left on device")
                return _real(src, dst)

            os.replace = failing
            try:
                state.merge(given, **plain())
                failed = False
            except OSError:
                failed = True
            finally:
                os.replace = real
            # (A rename that only keeps a spare copy of meta.json may fail
            # without failing the round.)
            failures += failed
            if failed:
                _resync(types.SimpleNamespace(state=state))
            assert state.round in (1, 2), (fail_at, state.round)
            assert sorted(state.sparse.rounds) == list(range(1, state.round + 1)), fail_at
            for number in range(state.round + 1, 4):
                state.merge(contributions(work, number - 1), **plain())
            assert same(server_model(state), want), fail_at
            assert same(server_model(reopen(work)), want), fail_at
        assert failures >= 2, failures


@check("compaction folds the log into a new base and leaves the model unchanged")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root)
        for number in range(1, 6):
            state.merge(contributions(root, number - 1), **plain())
        before = server_model(state)
        published: list[int] = []
        state.sparse.on_compacted = published.append
        assert state.sparse.compact(wait=True) is True
        assert state.sparse.base_round == 5 and not state.sparse.rounds
        assert published == [5]
        assert same(read_model(state.global_path), before)
        with TensorFile(state.global_path) as base:
            assert base.meta["round"] == 5
            assert all(base.spec(key)["dtype"] == "float32" for key in base.keys)
        assert not list((root / "state" / "sparse-log").glob("r*"))
        # The digest of every round folded in, and of the base they started from.
        assert sorted(state.sparse.digests) == [0, 1, 2, 3, 4, 5]
        assert state.sparse.digests[5] == digest_of(before)
        # Rounds go on from the new base, and a reopened server agrees.
        state.merge(contributions(root, 5), **plain())
        after = server_model(state)
        again = reopen(root)
        assert again.round == 6 and again.sparse.base_round == 5
        assert same(server_model(again), after)
        assert again.sparse.digests[5] == state.sparse.digests[5]
        # With the base's digests on record the next fold does not read them again.
        calls = [0]
        real = sr.tensor_digest

        def counting(*args, **kwargs):
            calls[0] += 1
            return real(*args, **kwargs)

        sparselog.sparseround.tensor_digest = counting
        try:
            again.sparse.compact(wait=True)
        finally:
            sparselog.sparseround.tensor_digest = real
        # Only the tensors a site sends dense are digested whole, by the round itself.
        assert calls[0] <= 2 * 2 * 3, calls[0]
        assert again.sparse.digests[6] == digest_of(after)


@check("a server killed at any point of a compaction keeps its model")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        box = {"count": 0}

        def prepare():
            box["count"] += 1
            work = root / f"c{box['count']}"
            work.mkdir()
            state = new_state(work)
            for number in range(1, 5):
                state.merge(contributions(work, number - 1), **plain())
            box["state"], box["work"], box["model"] = state, work, server_model(state)

        def attempt():
            box["state"].sparse.compact(wait=True)

        tried = 0
        promoted = 0
        for operation, index in kill_points(prepare, attempt):
            tried += 1
            work = box["work"]
            state = reopen(work)
            assert state.round == 4, (operation, index)
            assert same(server_model(state), box["model"]), (operation, index)
            assert state.sparse.base_round in (0, 4)
            promoted += state.sparse.base_round == 4
            assert not (work / "state" / "global.pww.compact").exists()
            assert not list((work / "state").glob("*.tmp"))
            # The log on disk is exactly the rounds after the base.
            names = sorted(p.name for p in (work / "state" / "sparse-log").glob("r*.json"))
            assert names == [f"r{n}.json" for n in range(state.sparse.base_round + 1, 5)]
            state.merge(contributions(work, 4), **plain())
            state.sparse.compact(wait=True)
            assert state.sparse.base_round == 5
            shutil.rmtree(work, ignore_errors=True)
        assert tried >= 6 and promoted >= 1, (tried, promoted)
        # Killed while a tensor is being folded: a partial file, removed at restart.
        work = root / "mid"
        work.mkdir()
        state = new_state(work)
        for number in range(1, 4):
            state.merge(contributions(work, number - 1), **plain())
        model = server_model(state)
        real = TensorWriter.add
        calls = [0]

        def dying(self, key, tensor, **kwargs):
            if self.path.name.endswith(".compact"):
                calls[0] += 1
                if calls[0] == 3:
                    raise KeyboardInterrupt("killed")
            return real(self, key, tensor, **kwargs)

        TensorWriter.add = dying
        try:
            expect_raises(KeyboardInterrupt, lambda: state.sparse.compact(wait=True))
        finally:
            TensorWriter.add = real
        state = reopen(work)
        assert state.round == 3 and state.sparse.base_round == 0
        assert same(server_model(state), model)
        assert not list((work / "state").glob("global.pww.compact*"))


@check("rounds are recorded while a compaction is running, and it keeps them")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root, compact_every=3)
        gate, entered = threading.Event(), threading.Event()
        real = sr.RoundUpdate._apply_stretch

        def slow(self, *args, **kwargs):
            if threading.current_thread().name.startswith("pww-fold"):
                entered.set()
                assert gate.wait(60), "the compaction was never released"
            return real(self, *args, **kwargs)

        sr.RoundUpdate._apply_stretch = slow
        try:
            for number in range(1, 4):
                state.merge(contributions(root, number - 1), **plain())
            # The third round made a compaction due, and it is now held mid-fold.
            assert entered.wait(30) and state.sparse.compacting
            durations = []
            for number in range(4, 7):
                started = time.monotonic()
                state.merge(contributions(root, number - 1), **plain())
                durations.append(time.monotonic() - started)
                assert state.sparse.compacting, "the round waited for the compaction"
            assert state.round == 6 and state.sparse.base_round == 0
            expected = server_model(state)
            gate.set()
            assert state.sparse.wait(60)
        finally:
            gate.set()
            sr.RoundUpdate._apply_stretch = real
        # It folded what it started with; the rounds recorded meanwhile are the log.
        assert state.sparse.base_round == 3 and sorted(state.sparse.rounds) == [4, 5, 6]
        assert same(server_model(state), expected)
        assert max(durations) < 5.0, durations
        again = reopen(root)
        assert again.sparse.base_round == 3 and same(server_model(again), expected)


@check("a dense round stops a compaction and starts from the replayed model")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root, compact_every=2)
        gate, entered = threading.Event(), threading.Event()
        real = sr.RoundUpdate._apply_stretch

        def slow(self, *args, **kwargs):
            if threading.current_thread().name.startswith("pww-fold"):
                entered.set()
                gate.wait(5)
            return real(self, *args, **kwargs)

        sr.RoundUpdate._apply_stretch = slow
        try:
            for number in range(1, 3):
                state.merge(contributions(root, number - 1), **plain())
            assert entered.wait(30)
            before = server_model(state)
            given = contributions(root, 2)
            state.merge(given, server_learning_rate=0.7, server_momentum=0.9)
        finally:
            gate.set()
            sr.RoundUpdate._apply_stretch = real
        assert not state.sparse.active and not state.sparse.compacting
        assert not (root / "state" / "global.pww.compact").exists()
        # v_prev was the model after the last sparse round, so with
        # w = (1 + beta) (w0 + eta d) - beta w0 the step is (1 + beta) eta d.
        total = sum(c.weight for c in given)
        got = read_model(state.global_path)
        for key in before:
            mean = torch.zeros(SHAPES[key], dtype=torch.float64)
            for item in given:
                with TensorFile(item.path) as upload:
                    mean += upload.get(key, torch.float32).double() * (item.weight / total)
            want = before[key].double() + 1.9 * 0.7 * mean
            assert float((got[key].double() - want).abs().max()) < 1e-6, key


@check("sparse, dense and sparse again: the sites' model is the published one throughout")
def _():
    """What a site holds, computed the way a site computes it, against what the
    central node would hand a site that joins."""
    with scratch() as tmp:
        root = Path(tmp)
        state = new_state(root)
        site = read_model(state.global_wire_path)           # round 0: the wire copy
        from pww.tensorio import apply_delta_file

        def sparse_round(number: int) -> None:
            nonlocal site
            given = contributions(root, number - 1)
            state.merge(given, **plain())
            assert state.sparse.active
            with sr.RoundUpdate(manifest_of_round(state, number),
                                {c.cluster: c.path for c in given}) as update:
                for key, tensor in site.items():
                    update.apply(key, tensor.reshape(-1))
            assert same(server_model(state), site), number

        def dense_round(number: int) -> None:
            nonlocal site
            held = root / "held.pww"
            write_state_dict(held, site)
            state.merge(contributions(root, number - 1),
                        server_learning_rate=0.7, server_momentum=0.9)
            assert not state.sparse.active and state.sparse.base_round == number
            # A site follows a dense round by the int8 delta, whatever it held.
            apply_delta_file(held, state.global_delta_path, root / "next.pww",
                             dtype=torch.bfloat16)
            site = read_model(root / "next.pww")
            assert same(site, read_model(state.publish_path)), number
            assert state.publish_path == state.global_wire_path

        for number in (1, 2, 3):
            sparse_round(number)
        dense_round(4)
        dense_round(5)
        momentum_before = read_model(state.momentum_path)
        sparse_round(6)
        # The base of the new log is the wire copy of round 5, not the float32 master.
        assert state.sparse.base_round == 5 and state.sparse.since == 6
        sparse_round(7)
        state.sparse.compact(wait=True)
        sparse_round(8)
        dense_round(9)
        assert momentum_before and state.momentum_path.is_file()
        sparse_round(10)
        again = reopen(root)
        assert again.round == 10 and same(server_model(again), site)


# --- sites: the real round client and strategy, joined by a directory --------------


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(37, 71)
        self.mlp = nn.Linear(64, 48, bias=False)
        self.small = nn.Linear(10, 10, bias=False)
        self.norm = nn.LayerNorm(64, bias=False)


class FakeFederated:
    """The part of `FederatedTrainer` the round client calls. A phase moves every
    weight by a small random amount of its own size."""

    def __init__(self, cluster: str, dump: Path, seed: int, *, wire: str = "sparseloco"):
        torch.manual_seed(1234)                      # every site builds the same model
        model = Net()
        with torch.no_grad():
            for key, param in model.named_parameters():
                param.copy_(initial_model()[key])
        self.trainer = types.SimpleNamespace(model_parts=[model])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(wire_dtype=wire),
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
        return {key: param.detach().clone()
                for key, param in self.trainer.model_parts[0].named_parameters()}

    def run_inner_phase(self) -> dict:
        with torch.no_grad():
            for param in self.trainer.model_parts[0].parameters():
                noise = torch.randn(param.shape, generator=self.gen)
                param.add_(noise * param.abs() * 5e-3)
        self.phases += 1
        return {"loss": 2.0, "steps": self.inner_steps, "tokens": self.tokens,
                "exhausted": False, "tokens_per_s": 100.0, "blocks_committed": 1,
                "seconds": 1.0, "lr": 1e-3}

    def validate(self) -> tuple[float, int]:
        self.evaluated += 1
        return 2.0, 100


class DirectoryBlobs:
    """Stands in for `BlobClient`: the blob store's directory, read and written
    directly, with the digest record the store keeps for an upload."""

    def __init__(self, root: Path):
        self.root = root
        self.gets: list[tuple[str, int]] = []
        self.missing: list[str] = []

    def get(self, name: str, path) -> int:
        source = self.root / name
        if not source.is_file():
            self.missing.append(name)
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


class OldClient(DiLoCoRoundClient):
    """A site running the code from before sparse rounds: it knows the full model
    and the int8 global delta, reports nothing new and keeps nothing."""

    def _fetch_sparse(self, config, staging, target_round):
        return None

    def _sparse_metrics(self, metrics) -> None:
        return None

    def _drop_own_uploads(self, config, staging, target_round) -> None:
        return None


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

    def __init__(self, root: Path, names, *, old=(), compact_every: int = 4,
                 keep: int = 8, sparse: bool = True, wire: str = "sparseloco"):
        self.root = root
        self.blobs = root / "blobs"
        self.blobs.mkdir(parents=True, exist_ok=True)
        self.wire = wire
        self.compact_every = compact_every
        self.sparse = sparse
        self.keep = keep
        self.state = self._state()
        self.strategy = self._strategy()
        self.sites: dict[str, types.SimpleNamespace] = {}
        self.old = set(old)
        for name in names:
            self.add_site(name)
        self.attempt = 0
        self.strategy.start()

    def _state(self) -> GlobalState:
        return GlobalState(self.root / "state", wire_dtype=torch.bfloat16,
                           global_delta_wire=True, sparse_rounds=self.sparse,
                           sparse_compact_every=self.compact_every)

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

    def add_site(self, name: str, *, old: bool = False, kind=None):
        fed = FakeFederated(name, self.root / f"site-{name}", seed=len(self.sites) + 1,
                            wire=self.wire)
        if kind is None:
            kind = OldClient if (old or name in self.old) else DiLoCoRoundClient
        client = kind(fed)
        store = DirectoryBlobs(self.blobs)
        client._client_for = lambda config, _store=store: _store
        if hasattr(client, "set_run_identity"):
            client.set_run_identity(f"t|{self.state.instance_id}")
        self.sites[name] = types.SimpleNamespace(
            fed=fed, client=client, store=store, name=name,
            old=not issubclass(kind, DiLoCoRoundClient) or kind is OldClient)
        return self.sites[name]

    def held(self, name: str) -> dict[str, torch.Tensor]:
        """The model file a site last trained from."""
        client = self.sites[name].client
        return read_model(client._staging_dir() / client._cached_global)

    def published(self) -> dict[str, torch.Tensor]:
        """What a site with nothing gets from the store for the current round."""
        current = self.state.round
        if not self.state.sparse.active:
            return read_model(self.blobs / proto.global_blob("t", current))
        config = self.strategy._round_config(0)
        assert config[proto.SPARSE_ROUND] == current, config
        with scratch() as tmp:
            reference = sr.SiteReference(tmp, "joiner")
            store = DirectoryBlobs(self.blobs)
            sr.sync_reference(
                reference, target_round=current, base_round=config[proto.SPARSE_BASE],
                log_from=config[proto.SPARSE_LOG_FROM], instance=config[proto.SPARSE_INSTANCE],
                fetch=store.get, base_blob=proto.global_blob("t", config[proto.SPARSE_BASE]),
                manifest_blob=lambda n: proto.sparse_manifest_blob("t", n),
                upload_blob=lambda n, c: proto.sparse_upload_blob("t", n, c), workdir=tmp)
            return read_model(reference.path)

    def round(self, names=None, *, lose=(), eta: float = 1.0, beta: float = 0.0,
              tamper=None) -> dict:
        """One training round with `names` (default: every site). `lose`: sites
        that train and upload but whose result never reaches the central node."""
        self.attempt += 1
        names = list(self.sites) if names is None else list(names)
        self.strategy.server_learning_rate = eta
        self.strategy.server_momentum = beta
        before = self.state.round
        instructions = self.strategy.configure_fit(self.attempt, Manager(names))
        configs, results, held, failures = {}, [], {}, []
        for peer, ins in instructions:
            site = self.sites[peer.cid]
            config = dict(ins.config)
            if site.old:
                config = {k: v for k, v in config.items() if not k.startswith("pww_sparse")}
            configs[peer.cid] = config
            if tamper is not None:
                tamper(peer.cid, config)
            site.store.gets.clear()
            try:
                tokens, metrics = site.client.fit(config)
            except Exception as exc:                               # noqa: BLE001
                # As the HTTP client does: report the failure, name the cluster.
                failures.append(RuntimeError(f"{peer.cid}: {exc}"))
                continue
            held[peer.cid] = self.held(peer.cid)
            # As the HTTP client carries them: scalars only.
            metrics = json.loads(json.dumps(metrics))
            if peer.cid not in lose:
                results.append((None, FitRes(num_examples=tokens, metrics=metrics)))
        merged, metrics = self.strategy.aggregate_fit(self.attempt, results, failures)
        return {"merged": merged, "configs": configs, "held": held, "before": before,
                "metrics": metrics, "failures": failures,
                "gets": {name: list(self.sites[name].store.gets) for name in names}}


def sparse_kind(info: dict, name: str) -> str:
    """How a site reached the round: by 'sparse' rounds, a 'base' download or the
    'full' model, from what it fetched."""
    names = [blob for blob, _ in info["gets"][name]]
    if any("-sround-" in blob for blob in names):
        return "base+sparse" if any("-global-r" in blob for blob in names) else "sparse"
    if any("-global-r" in blob for blob in names):
        return "full"
    if any("-gdelta-" in blob for blob in names):
        return "delta"
    return "none"


@check("three sites and the central node hold the same bits for 220 rounds")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius", "ucl"], compact_every=5)
        info = fed.round(["lumi"])                    # the seed round
        assert info["merged"] and fed.state.round == 1
        own_bytes = other_bytes = 0
        shared_entries = 0
        checked_digests = 0
        for number in range(2, 222):
            before = fed.state.round
            info = fed.round()
            assert info["merged"] and fed.state.round == before + 1, number
            assert fed.state.sparse.active, number
            # Every site trained from exactly the model of the round before...
            want = digest_of(next(iter(info["held"].values())))
            for name, model in info["held"].items():
                assert same(model, next(iter(info["held"].values()))), (number, name)
            # ...which is the central node's: its own digest of that round, once
            # a compaction has computed it, is the one the sites reported.
            fed.state.sparse.wait()
            if before in fed.state.sparse.digests:
                assert fed.state.sparse.digests[before] == want, number
                checked_digests += 1
            manifest = manifest_of_round(fed.state, before + 1) \
                if before + 1 in fed.state.sparse.rounds else None
            if manifest is not None:
                with sr.RoundUpdate(manifest, {
                        s["cluster"]: fed.state.sparse.upload_path(before + 1, s["cluster"])
                        for s in manifest["sites"]}) as update:
                    counts = torch.zeros(37 * 71, dtype=torch.int64)
                    for index in update.touched("emb.weight", 37 * 71):
                        counts.index_add_(0, index, torch.ones_like(index))
                    shared_entries += int((counts > 1).sum())
            if number > 3:
                for name in fed.sites:
                    kinds = sparse_kind(info, name)
                    assert kinds == "sparse", (number, name, info["gets"][name])
                    for blob, size in info["gets"][name]:
                        if blob.endswith(".pww"):
                            assert f"-{name}.pww" not in blob, (name, blob)
                            other_bytes += size
            if number % 55 == 0:
                # A restart of the central node in between changes nothing.
                fed.restart_server()
                assert same(fed.published(), server_model(fed.state))
        # What a joining site would be handed is what the sites hold after the
        # next fetch; compare the central node's model with a fourth site's.
        final = server_model(fed.state)
        assert same(fed.published(), final)
        last = fed.round()
        for name in fed.sites:
            assert same(last["held"][name], final), name
        assert shared_entries > 200, shared_entries
        assert checked_digests > 60, checked_digests
        # No site was ever found to have reported another digest than the
        # central node computed for that round, then or later.
        assert not fed.state.sparse.resync
        assert fed.state.sparse.base_round > 200
        for site in fed.sites.values():
            assert site.fed.phases >= 220
        # A full check of one site's file against its running digests.
        client = fed.sites["ucl"].client
        assert client._sparse_reference.verify()


@check("what the manifest says of a cluster is what the central node tells it")
def _():
    """A site commits the residual of an upload only if that upload was merged.
    It hears so per cluster (`pww_delta_merged_round`); with sparse rounds it can
    also read it in the manifest. The two must never disagree, and a site applies
    its own upload once: from the manifest, like everybody else's."""
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius", "ucl"], compact_every=0)
        fed.round(["lumi"])
        fed.round()
        errors: list[str] = []
        import logging

        class Catch(logging.Handler):
            def emit(self, record):
                if record.levelno >= logging.ERROR:
                    errors.append(record.getMessage())

        handler = Catch()
        logging.getLogger("pww.titan.round_client").addHandler(handler)
        try:
            for number in range(8):
                lose = ("snellius",) if number in (2, 5) else ()
                names = ["lumi", "ucl"] if number == 4 else None
                before = fed.state.round
                info = fed.round(names, lose=lose)
                assert fed.state.round == before + 1
                manifest = manifest_of_round(fed.state, before + 1)
                listed = {site["cluster"] for site in manifest["sites"]}
                expected = set(names or fed.sites) - set(lose)
                assert listed == expected, (number, listed)
                for name, record in fed.state.clusters.items():
                    assert (name in listed) == (record.last_merged_base_round == before), \
                        (number, name)
                # What each site was told at the start of this round is what the
                # manifest of the round before said.
                if before in fed.state.sparse.rounds:
                    previous = {s["cluster"] for s in manifest_of_round(fed.state, before)["sites"]}
                    for name, config in info["configs"].items():
                        told = config[proto.DELTA_MERGED_ROUND]
                        assert (told == before - 1) == (name in previous), (number, name, told)
                # A merged site applied its own upload from disk and did not
                # download it; a site that was left out has nothing of its own in
                # the round and still ends on the same model.
                for name in info["gets"]:
                    assert not any(f"-{name}.pww" in blob for blob, _ in info["gets"][name])
                models = list(info["held"].values())
                assert all(same(model, models[0]) for model in models)
                # The residual on disk follows the same signal.
                for name, site in fed.sites.items():
                    feedback = site.client._last_feedback
                    if feedback is not None and name in (names or fed.sites) and number > 0:
                        committed = feedback.round_of(feedback.path)
                        merged_round = fed.state.clusters[name].last_merged_base_round
                        if committed is not None:
                            assert committed <= merged_round, (number, name, committed)
        finally:
            logging.getLogger("pww.titan.round_client").removeHandler(handler)
        assert not errors, errors
        assert same(fed.published(), server_model(fed.state))


@check("a site that joins mid-log downloads the base and the rounds after it")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius"], compact_every=4)
        fed.round(["lumi"])
        for _ in range(6):
            fed.round()
        fed.state.sparse.wait()
        # Mid-log: the base is behind the current round.
        assert fed.state.sparse.base_round == 5 and fed.state.round == 7
        fed.round()
        fed.state.sparse.wait()
        assert fed.state.sparse.base_round == 5 and sorted(fed.state.sparse.rounds) == [6, 7, 8]
        want = server_model(fed.state)
        fed.add_site("ucl")
        info = fed.round()
        fetched = [blob for blob, _ in info["gets"]["ucl"]]
        assert fetched[0] == proto.global_blob("t", 5), fetched
        assert [b for b in fetched if b.endswith(".json")] == [
            proto.sparse_manifest_blob("t", n) for n in (6, 7, 8)]
        assert same(info["held"]["ucl"], want) and same(info["held"]["lumi"], want)
        reference = fed.sites["ucl"].client._sparse_reference
        assert reference.verify() and reference.digest() == digest_of(want)
        # It was merged in its first round, and reports the digest like the others.
        assert "ucl" in fed.state.last_merged_clusters
        # Its second round is an ordinary one: no model, only the others' uploads.
        info = fed.round()
        assert sparse_kind(info, "ucl") == "sparse"
        assert same(info["held"]["ucl"], info["held"]["lumi"])


@check("a site that misses rounds catches up from the log, or from the base when too far behind")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius", "ucl"], compact_every=3, keep=5)
        fed.round(["lumi"])
        fed.round()
        fed.round()
        # ucl sits out three rounds, during which the base moves past where it is.
        for _ in range(3):
            fed.round(["lumi", "snellius"])
        fed.state.sparse.wait()
        assert fed.state.sparse.base_round > 3
        info = fed.round()
        assert sparse_kind(info, "ucl") == "sparse", info["gets"]["ucl"]
        manifests = [b for b, _ in info["gets"]["ucl"] if b.endswith(".json")]
        assert len(manifests) == 4, manifests
        assert same(info["held"]["ucl"], info["held"]["lumi"])
        # ...and then ten, more than the store keeps: the base and what follows it.
        for _ in range(10):
            fed.round(["lumi", "snellius"])
        fed.state.sparse.wait()
        info = fed.round()
        assert sparse_kind(info, "ucl") == "base+sparse", info["gets"]["ucl"]
        assert same(info["held"]["ucl"], info["held"]["lumi"])
        assert info["merged"] and "ucl" in fed.state.last_merged_clusters
        # The store holds no more than it promised.
        kept = sorted(int(p.name.split("-sround-r")[1].split(".")[0])
                      for p in fed.blobs.glob("t-sround-r*.json"))
        assert len(kept) <= 5 + 3 and kept[-1] == fed.state.round, kept
        globals_kept = list(fed.blobs.glob("t-global-r*.pww"))
        assert len(globals_kept) <= 3, globals_kept


@check("rounds with momentum in between: every site follows, old and new alike")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius", "old"], old=("old",),
                         compact_every=0)
        fed.round(["lumi"])
        kinds = []
        plan = [(1.0, 0.0)] * 3 + [(0.7, 0.9)] * 2 + [(1.0, 0.0)] * 3 + [(0.7, 0.9)] + [(1.0, 0.0)] * 2
        for eta, beta in plan:
            before_active = fed.state.sparse.active
            info = fed.round(eta=eta, beta=beta)
            assert info["merged"]
            # All three trained from one model: the one the store publishes.
            models = info["held"]
            assert same(models["lumi"], models["snellius"]), (eta, beta)
            assert same(models["lumi"], models["old"]), (eta, beta)
            kinds.append((before_active, sparse_kind(info, "lumi"), sparse_kind(info, "old")))
            assert fed.state.sparse.active == (beta == 0.0)
            assert same(fed.published(), server_model(fed.state)
                        if fed.state.sparse.active else
                        read_model(fed.blobs / proto.global_blob("t", fed.state.round)))
        # The new site took sparse rounds whenever the model was held that way and
        # the int8 delta after a dense round; the old one a full model or the delta.
        assert ("sparse" in {k[1] for k in kinds}) and ("delta" in {k[1] for k in kinds})
        for active, new_kind, old_kind in kinds[1:]:
            if active:
                assert new_kind in ("sparse", "none"), kinds
                assert old_kind == "full", kinds
            else:
                assert new_kind == "delta" and old_kind == "delta", kinds
        # While the model was held as base + log the old site made the central
        # node fold the log every round, which is the price of serving it.
        final = fed.round()
        assert same(final["held"]["old"], final["held"]["lumi"])


@check("a site running the old code is served a full model every sparse round")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "old"], old=("old",), compact_every=0)
        fed.round(["lumi"])
        for number in range(6):
            before = fed.state.round
            info = fed.round()
            assert info["merged"] and fed.state.sparse.active
            assert proto.SPARSE_ROUND not in info["configs"]["old"]
            assert proto.REF_DIGEST not in fed.sites["old"].client.__dict__
            if number:
                # The model it downloaded is the float32 one, whole, under the old name.
                assert [b for b, _ in info["gets"]["old"]] == [proto.global_blob("t", before)]
                with TensorFile(fed.blobs / proto.global_blob("t", before)) as model:
                    assert model.spec("emb.weight")["dtype"] == "float32"
                assert sparse_kind(info, "lumi") in ("sparse", "none")
            assert same(info["held"]["old"], info["held"]["lumi"]), number
            # Its upload was merged with the other's.
            assert fed.state.last_merged_clusters == ["lumi", "old"]
        assert "old" not in fed.state.sparse.capable and "lumi" in fed.state.sparse.capable
        # Without it nothing is folded and no full model is published.
        folded = fed.state.sparse.base_round
        for _ in range(3):
            fed.round(["lumi"])
        assert fed.state.sparse.base_round == folded
        assert not (fed.blobs / proto.global_blob("t", fed.state.round)).exists()


def baseline_client():
    """`DiLoCoRoundClient` as the baseline tree defines it, loaded beside this
    tree's under another package name."""
    import importlib

    source = BASELINE / "src" / "pww"
    if not (source / "titan" / "round_client.py").is_file():
        raise Skip(f"no baseline tree at {BASELINE} (set PWW_BASELINE_TREE)")
    name = "pww_baseline"
    if name not in sys.modules:
        for module, directory in ((name, source), (f"{name}.titan", source / "titan")):
            package = types.ModuleType(module)
            package.__path__ = [str(directory)]
            package.__package__ = module
            sys.modules[module] = package
        trainer = types.ModuleType(f"{name}.titan.trainer")
        trainer.FederatedTrainer = object
        sys.modules[f"{name}.titan.trainer"] = trainer
    module = importlib.import_module(f"{name}.titan.round_client")
    assert str(BASELINE) in module.__file__, module.__file__
    assert not hasattr(module.DiLoCoRoundClient, "_fetch_sparse")
    return module.DiLoCoRoundClient


@check("the round client from before sparse rounds, unmodified, follows this central node")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius"], compact_every=0)
        fed.round(["lumi"])
        fed.round()
        fed.add_site("before", kind=baseline_client())
        assert fed.sites["before"].old
        kinds = set()
        plan = [(1.0, 0.0)] * 4 + [(0.7, 0.9)] * 2 + [(1.0, 0.0)] * 3
        for eta, beta in plan:
            before = fed.state.round
            info = fed.round(eta=eta, beta=beta)
            assert info["merged"] and fed.state.round == before + 1, (eta, beta)
            assert not info["failures"], info["failures"]
            assert same(info["held"]["before"], info["held"]["lumi"]), (eta, beta)
            assert same(info["held"]["snellius"], info["held"]["lumi"]), (eta, beta)
            assert sorted(fed.state.last_merged_clusters) == ["before", "lumi", "snellius"]
            assert fed.state.sparse.active == (beta == 0.0)
            kinds.add((sparse_kind(info, "before"), sparse_kind(info, "lumi")))
        # It took a full model while the others took sparse rounds, and the int8
        # delta with them after a round with momentum.
        assert ("full", "sparse") in kinds and ("delta", "delta") in kinds, kinds
        assert "before" not in fed.state.sparse.capable


@check("a new site against a central node without sparse rounds works as before")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius"], sparse=False)
        fed.round(["lumi"])
        for _ in range(4):
            info = fed.round()
            assert info["merged"] and not fed.state.sparse.active
            assert proto.SPARSE not in info["configs"]["lumi"]
            assert same(info["held"]["lumi"], info["held"]["snellius"])
        assert sparse_kind(info, "lumi") == "delta"
        # Nothing of its own uploads is left behind in the staging directory.
        staging = fed.sites["lumi"].client._staging_dir()
        assert not list(staging.glob("t-delta-*")), list(staging.iterdir())
        assert not (Path(tmp) / "state" / "sparse-log").exists()
        meta = json.loads((Path(tmp) / "state" / "meta.json").read_text())
        assert "sparse" not in meta


@check("a damaged copy is found by its digest and rebuilt from the base, by itself")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius", "ucl"], compact_every=2)
        fed.round(["lumi"])
        for _ in range(4):
            fed.round()
        client = fed.sites["ucl"].client
        # A stretch of the file is overwritten behind the site's back.
        reference = client._sparse_reference
        with TensorFile(reference.path) as handle:
            start = handle._data_start + handle.spec("mlp.weight")["offsets"][0]
        with open(reference.path, "r+b") as raw:
            raw.seek(start)
            raw.write(np.full(48 * 64, 0.5, dtype=np.float32).tobytes())
        before = fed.state.round
        info = fed.round()
        # The site trained from the damaged copy: its digest gave it away and its
        # upload was left out of the merge.
        assert not same(info["held"]["ucl"], info["held"]["lumi"])
        assert info["merged"] and fed.state.round == before + 1
        assert fed.state.last_merged_clusters == ["lumi", "snellius"]
        assert fed.state.clusters["ucl"].last_merged_base_round < before
        # With its next round it is told to start over, and does.
        info = fed.round()
        assert info["configs"]["ucl"].get(proto.SPARSE_RESYNC) == "1"
        assert proto.SPARSE_RESYNC not in info["configs"]["lumi"]
        assert sparse_kind(info, "ucl") == "base+sparse", info["gets"]["ucl"]
        assert same(info["held"]["ucl"], info["held"]["lumi"])
        assert fed.state.last_merged_clusters == ["lumi", "snellius", "ucl"], (
            fed.state.last_merged_clusters, info["merged"], info["failures"])
        assert client._sparse_reference.verify()
        info = fed.round()
        assert proto.SPARSE_RESYNC not in info["configs"]["ucl"]
        assert sparse_kind(info, "ucl") == "sparse"

        # The other way round: the central node has computed the digest of the
        # current round and announces it; a site whose copy was damaged since
        # finds, once it has applied the round, that its own digest is another,
        # and starts over before it trains.
        fed.state.sparse.compact(wait=True)
        announced_round = fed.state.round
        with TensorFile(client._sparse_reference.path) as handle:
            start = handle._data_start + handle.spec("emb.weight")["offsets"][0]
        with open(client._sparse_reference.path, "r+b") as raw:
            raw.seek(start)
            raw.write(np.full(37 * 71, -3.0, dtype=np.float32).tobytes())
        client._cached_round = -1                                # as after a restart
        info = fed.round()
        assert info["configs"]["ucl"][proto.SPARSE_DIGEST].startswith(f"{announced_round}:")
        assert proto.SPARSE_RESYNC not in info["configs"]["ucl"]
        # The base is the announced round here, so the base is all it needs.
        assert sparse_kind(info, "ucl") in ("full", "base+sparse"), info["gets"]["ucl"]
        assert same(info["held"]["ucl"], info["held"]["lumi"])
        assert fed.state.last_merged_clusters == ["lumi", "snellius", "ucl"]
        assert client._sparse_reference.verify()


@check("sites that disagree and a central node that has not looked yet: it looks")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius"], compact_every=0)
        fed.round(["lumi"])
        for _ in range(3):
            fed.round()
        assert fed.state.round not in fed.state.sparse.digests       # nothing folded yet
        client = fed.sites["snellius"].client
        with TensorFile(client._sparse_reference.path) as handle:
            start = handle._data_start + handle.spec("emb.weight")["offsets"][0]
        with open(client._sparse_reference.path, "r+b") as raw:
            raw.seek(start)
            raw.write(np.full(256, 7.0, dtype=np.float32).tobytes())
        before = fed.state.round
        info = fed.round()
        assert info["merged"] and fed.state.last_merged_clusters == ["lumi"]
        assert before in fed.state.sparse.digests
        info = fed.round()
        assert info["configs"]["snellius"].get(proto.SPARSE_RESYNC) == "1"
        assert same(info["held"]["snellius"], info["held"]["lumi"])


@check("a hostile manifest or upload in the store costs a site a download, not its model")
def _():
    with scratch() as tmp:
        fed = Federation(Path(tmp), ["lumi", "snellius"], compact_every=0)
        fed.round(["lumi"])
        for _ in range(3):
            fed.round()
        current = fed.state.round
        want = server_model(fed.state)

        def with_damage(damage):
            """Round `current` reached by a site at `current - 1`, with the store
            tampered with first."""
            saved = {p.name: p.read_bytes() for p in fed.blobs.glob("t-sround-*")}
            site = Path(tempfile.mkdtemp(dir=tmp))
            store = DirectoryBlobs(fed.blobs)
            config = fed.strategy._round_config(0)
            reference = sr.SiteReference(site, "copy")
            arguments = dict(
                base_round=config[proto.SPARSE_BASE],
                log_from=config[proto.SPARSE_LOG_FROM], instance=config[proto.SPARSE_INSTANCE],
                fetch=store.get, base_blob=proto.global_blob("t", config[proto.SPARSE_BASE]),
                manifest_blob=lambda n: proto.sparse_manifest_blob("t", n),
                upload_blob=lambda n, c: proto.sparse_upload_blob("t", n, c), workdir=site)
            sr.sync_reference(reference, target_round=current - 1, **arguments)
            held = read_model(reference.path)
            damage()
            try:
                outcome = sr.sync_reference(reference, target_round=current, **arguments)
            except Exception as exc:                      # noqa: BLE001
                outcome = exc
            finally:
                for name, data in saved.items():
                    (fed.blobs / name).write_bytes(data)
            return outcome, reference, held

        manifest_name = fed.blobs / proto.sparse_manifest_blob("t", current)
        upload_name = fed.blobs / proto.sparse_upload_blob("t", current, "lumi")
        honest = json.loads(manifest_name.read_text())

        def rewrite(change):
            def damage():
                manifest = json.loads(json.dumps(honest))
                change(manifest)
                manifest_name.write_text(json.dumps(manifest))
            return damage

        def flip_upload():
            data = bytearray(upload_name.read_bytes())
            data[64] ^= 0xFF
            upload_name.write_bytes(bytes(data))

        damages = {
            "weights changed": rewrite(lambda m: m["sites"][0].__setitem__("weight", 0.999)),
            "another round": rewrite(lambda m: (m.__setitem__("round", current + 1),
                                                m.__setitem__("base_round", current))),
            "another run": rewrite(lambda m: m.__setitem__("instance", "someoneelse")),
            "a site dropped": rewrite(lambda m: m["sites"].pop()),
            "not a manifest": lambda: manifest_name.write_bytes(b"\x00" * 100),
            "upload bytes changed": flip_upload,
            "upload truncated": lambda: upload_name.write_bytes(upload_name.read_bytes()[:500]),
            "upload missing": lambda: upload_name.unlink(),
        }
        for name, damage in damages.items():
            outcome, reference, held = with_damage(damage)
            if name in ("weights changed", "a site dropped"):
                # Internally consistent, so it is applied: only a digest can tell.
                # The copy then differs from the central node's, which is what the
                # digest in the next round's result is for (previous checks).
                assert isinstance(outcome, dict), (name, outcome)
                assert not same(read_model(reference.path), want), name
                continue
            # Everything else is refused; the copy is never left half-applied
            # under a record that says it is whole.
            assert isinstance(outcome, Exception), (name, outcome)
            check_again = sr.SiteReference(reference.path.parent, "copy")
            if check_again.load():
                assert check_again.verify(), name
                assert same(read_model(check_again.path), held), name
        # In the round client such a failure falls back to the full model. That is
        # not published while every site follows sparse rounds, so the round fails
        # for that site alone -- and the central node, told so, publishes it next.
        info = fed.round(tamper=lambda cid, config: config.__setitem__(
            proto.SPARSE_INSTANCE, "someoneelse") if cid == "snellius" else None)
        assert [str(f).split(":")[0] for f in info["failures"]] == ["snellius"]
        assert info["merged"] and fed.state.last_merged_clusters == ["lumi"]
        assert "snellius" not in fed.state.sparse.capable
        info = fed.round()
        assert not info["failures"] and same(info["held"]["snellius"], info["held"]["lumi"])
        assert fed.state.last_merged_clusters == ["lumi", "snellius"]
        info = fed.round()
        assert sparse_kind(info, "snellius") == "sparse" and "snellius" in fed.state.sparse.capable


@check("touched entries copied into live parameters equal a full reload, shard by shard")
def _():
    """The in-place update of the model in memory, on CPU stand-ins for the
    shards of a distributed tensor."""

    class Mesh:
        def __init__(self, parts: int, mine: int):
            self.parts, self.mine = parts, mine

        def size(self, dim: int = 0) -> int:
            return self.parts

        def get_local_rank(self, dim: int = 0) -> int:
            return self.mine

    class Shard:
        def __init__(self, dim: int):
            self.dim = dim

    class Replicate:
        pass

    class Distributed:
        """What `shard_span` reads of a DTensor: shape, placements, mesh, local."""

        def __init__(self, full: torch.Tensor, parts: int, mine: int, replicate: bool = False):
            self.shape = full.shape
            self.device_mesh = Mesh(parts, mine)
            self.placements = (Replicate(),) if replicate else (Shard(0),)
            self.local = full.clone() if replicate else torch.chunk(full, parts, dim=0)[mine].clone() \
                if mine < len(torch.chunk(full, parts, dim=0)) else full[:0].clone()

        def to_local(self) -> torch.Tensor:
            return self.local

    with scratch() as tmp:
        root = Path(tmp)
        model = initial_model()
        write_state_dict(root / "base.pww", model)
        reference = sr.SiteReference(root, "copy")
        reference.adopt(root / "base.pww", 0, "i")
        before = read_model(reference.path)
        manifests, prev = [], ""
        for number in (1, 2):
            files, sites = {}, []
            for position, cluster in enumerate(("a", "b")):
                path = write_upload(root / f"u{number}{cluster}.pww", number * 7 + position, number - 1)
                files[cluster] = path
                sites.append({"cluster": cluster, "weight": 0.5, "digest": sr.upload_digest(path),
                              "size": path.stat().st_size})
            manifest = sr.build_manifest(round_index=number, instance="i", prev=prev, sites=sites)
            raw = sr.encode_manifest(manifest)
            reference.apply(manifest, files, raw=raw)
            prev = sr.manifest_id(raw)
            manifests.append((manifest, files))
        after = read_model(reference.path)
        updates = [sr.RoundUpdate(m, f) for m, f in manifests]
        try:
            for dtype in (torch.float32, torch.bfloat16):
                # Plain tensors: a single-process model.
                plain_params = {key: value.to(dtype) for key, value in before.items()}
                with TensorFile(reference.path) as source:
                    written, whole = sr.apply_rounds_to_params(
                        list(plain_params.items()), updates, source)
                assert not whole
                for key in after:
                    assert torch.equal(plain_params[key], after[key].to(dtype)), (dtype, key)
                total = sum(value.numel() for value in before.values())
                changed = sum(int((before[k] != after[k]).sum()) for k in after)
                assert changed <= written < total, (changed, written, total)
                # Three ranks, the embedding and the matrix split along their rows.
                for parts in (3, 5):
                    ranks = [{key: Distributed(value.to(dtype), parts, rank,
                                               replicate=(value.dim() < 2))
                              for key, value in before.items()} for rank in range(parts)]
                    for rank in ranks:
                        with TensorFile(reference.path) as source:
                            _, whole = sr.apply_rounds_to_params(list(rank.items()), updates, source)
                        assert not whole
                    for key in after:
                        if before[key].dim() < 2:
                            got = ranks[1][key].local
                        else:
                            got = torch.cat([rank[key].local for rank in ranks], dim=0)
                        assert torch.equal(got, after[key].to(dtype)), (dtype, parts, key)
            # Applied twice: nothing changes. A layout it does not know: handed back.
            params = {key: value.clone() for key, value in after.items()}
            with TensorFile(reference.path) as source:
                sr.apply_rounds_to_params(list(params.items()), updates, source)
                odd = Distributed(before["emb.weight"], 3, 1)
                odd.placements = (Shard(1),)
                _, whole = sr.apply_rounds_to_params([("emb.weight", odd)], updates, source)
            assert same(params, after) and whole == ["emb.weight"]
        finally:
            for update in updates:
                update.close()


# --- end to end over HTTP ----------------------------------------------------------


def free_port() -> int:
    """A free port in the range these tests are allowed to use."""
    for port in range(29800, 29900):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 29800-29899")


@check("over HTTP: seed, sparse rounds with evaluation, and both sites on the server's bits")
def _():
    from pww.central.blobstore import BlobStore, make_server
    from pww.central.httpround import serve
    from pww.http_round_client import run_http_client

    with scratch() as tmp:
        root = Path(tmp)
        blob_root = root / "blobs"
        blob_port = free_port()
        blob_httpd = make_server(BlobStore(blob_root), host="127.0.0.1", port=blob_port,
                                 token=TOKEN)
        threading.Thread(target=blob_httpd.serve_forever, daemon=True).start()
        round_port = free_port()
        state = GlobalState(root / "global", wire_dtype=torch.bfloat16,
                            global_delta_wire=True, sparse_rounds=True,
                            sparse_compact_every=3)
        strategy = FedMom(
            state=state, blob_root=blob_root, blob_url=f"http://127.0.0.1:{blob_port}",
            run_id="e2e", server_learning_rate=1.0, server_momentum=0.0,
            solo_full_step=False, min_fit_clients=2, min_evaluate_clients=2,
            min_available_clients=2,
            evaluate_metrics_aggregation_fn=lambda items: {"eval_loss": 2.0})
        merges: list[tuple[int, bool, list[str]]] = []
        inner = strategy._aggregate_blob

        def recording(server_round, results, metrics):
            out = inner(server_round, results, metrics)
            merges.append((state.round, state.sparse.active, sorted(strategy._merged_clusters)))
            return out

        strategy._aggregate_blob = recording
        rounds = 7
        server = threading.Thread(
            target=serve, daemon=True, args=(strategy,),
            kwargs=dict(host="127.0.0.1", port=round_port, token=TOKEN, num_rounds=rounds,
                        round_timeout=60.0, min_clients=2))
        server.start()
        feds = {name: FakeFederated(name, root / name, seed=position + 1)
                for position, name in enumerate(("site-a", "site-b"))}
        clients: dict[str, DiLoCoRoundClient] = {}
        errors: list[BaseException] = []

        def site(name: str) -> None:
            try:
                clients[name] = DiLoCoRoundClient(feds[name])
                run_http_client(clients[name], url=f"http://127.0.0.1:{round_port}",
                                cluster_id=name, ranks=1, token=TOKEN)
            except BaseException as exc:                           # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=site, args=(name,), daemon=True) for name in feds]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 200
        for thread in threads + [server]:
            thread.join(timeout=max(0.1, deadline - time.monotonic()))
        blob_httpd.shutdown()
        blob_httpd.server_close()
        assert not errors, f"a site failed: {errors!r}"
        assert not any(t.is_alive() for t in threads + [server]), "the run did not finish"
        state.sparse.wait()
        assert state.round == rounds, merges
        # Round 1 seeds (one site, dense state), the rest are sparse rounds of two.
        assert all(active for _, active, _ in merges), merges
        assert [m[2] for m in merges[1:]] == [["site-a", "site-b"]] * (rounds - 1), merges
        # The last evaluation loaded the final model: both sites hold the central
        # node's bits, in the file and in the model in memory.
        final = server_model(state)
        for name, client in clients.items():
            held = read_model(client._staging_dir() / client._cached_global)
            assert client._cached_round == rounds, (name, client._cached_round)
            assert same(held, final), name
            live = feds[name].live()
            assert same({k: v for k, v in live.items()}, final), name
            assert feds[name].evaluated == rounds
        assert state.sparse.digests, "no compaction ran"
        newest = max(state.sparse.digests)
        assert state.sparse.digests[newest] == digest_of(
            final if newest == rounds else server_model(state)) or newest < rounds
        # Sparse rounds moved over the store's own HTTP paths with its digests.
        assert any(p.name.startswith("e2e-sround-r") for p in blob_root.iterdir())


def main() -> int:
    skipped = f", {len(SKIPPED)} skipped" if SKIPPED else ""
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed{skipped}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
