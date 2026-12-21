"""Site-side fault checks for the delta upload path, from the end-to-end campaign.

    python3 tests/test_sparse_faults.py

Each check is one defect that campaign measured on a multi-round federation, reduced
to the smallest thing that shows it: whose error-feedback residual a file is, a
residual that must not grow without bound, a non-finite tensor that was encoded as
"no change", the seeding site holding a model the server does not, two processes in
one staging directory, and a result the central node did not accept.

No GPU, no torchtitan and no network: the round client runs against a directory
standing in for the blob store.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from pww.titan import round_client as rc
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
    from pww.titan import round_client as rc

import pww.http_round_client as hrc                                # noqa: E402
from pww import fedproto as proto                                  # noqa: E402
from pww.central.globalstate import GlobalState                    # noqa: E402
from pww.delta import (                                            # noqa: E402
    EF_PENDING_SUFFIX,
    EF_STAGED_SUFFIX,
    BlobTransportError,
    ErrorFeedbackState,
    ef_identity,
    stream_gather_delta,
)
from pww.tensorio import TensorFile, TensorWriter, write_state_dict  # noqa: E402

PASSED, FAILED = [], []
TMP_ROOT = os.environ.get("PWW_TEST_TMPDIR") or None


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


def scratch() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(dir=TMP_ROOT)


class Net(nn.Module):
    """Two tensors on the sparse path, one small one that goes dense."""

    def __init__(self, rows: int = 16):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(rows, 256))
        self.v = nn.Parameter(torch.zeros(5, 300))
        self.g = nn.Parameter(torch.zeros(40))


def zero_reference(net: nn.Module, path: Path) -> Path:
    write_state_dict(path, {k: torch.zeros_like(v) for k, v in net.state_dict().items()})
    return path


def set_delta(net: nn.Module, scale: float, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in net.parameters():
            param.copy_(torch.randn(param.shape, generator=g) * scale)


def read(path: Path) -> dict[str, torch.Tensor]:
    with TensorFile(path) as handle:
        return {k: handle.get(k, torch.float32).clone() for k in handle.keys}


def meta_of(path: Path) -> dict:
    with TensorFile(path) as handle:
        return dict(handle.meta)


def identity_for(net, **changes) -> dict:
    base = dict(run="pww|aaaa", cluster="site-a", block=256, k=8)
    base.update(changes)
    return ef_identity([net], **base)


def one_round(net, ref, out_dir: Path, base_round: int, ef: Path, **kwargs):
    """Gather one sparse delta and count it as merged (staged -> committed)."""
    out = out_dir / f"delta-r{base_round}.pww"
    path, stats = stream_gather_delta(
        [net], ref, out, base_round=base_round, cluster="site-a", tokens=1,
        dtype="sparseloco", ef_path=ef, **kwargs)
    staged = ef.with_suffix(ef.suffix + EF_STAGED_SUFFIX)
    if staged.is_file():
        os.replace(staged, ef)
    return path, stats


# ---------------------------------------------------------------------------
# Whose residual is it
# ---------------------------------------------------------------------------

@check("identity: a residual is stamped with run, cluster, model and encoding")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        ident = identity_for(net)
        one_round(net, ref, td, 3, td / "ef.pww", ef_meta=ident)
        meta = meta_of(td / "ef.pww")
        for key, value in ident.items():
            assert meta.get(key) == value, (key, meta.get(key), value)
        assert meta["round"] == 3 and meta["kind"] == "error_feedback"
        assert set(ident) >= {"run", "cluster", "model", "block", "k", "format", "ef_dtype"}
        state = ErrorFeedbackState(td / "ef.pww", identity=ident)
        assert state.begin_round(4) == 3, "its own residual must be carried"


@check("identity: another run's, cluster's, model's or encoding's residual is deleted, not added")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        mine = identity_for(net)
        others = {
            "run": identity_for(net, run="pww|bbbb"),          # new run, same run id
            "cluster": identity_for(net, cluster="site-b"),
        }
        for what, theirs in others.items():
            ef = td / f"ef-{what}.pww"
            one_round(net, ref, td, 3, ef, ef_meta=theirs)
            state = ErrorFeedbackState(ef, identity=mine)
            assert state.foreign(ef), what
            assert state.begin_round(4) is None, f"{what}: a foreign residual was accepted"
            assert not ef.exists(), f"{what}: the foreign residual was left in place"
        # A file from before residuals were stamped says nothing about itself.
        legacy = td / "ef-legacy.pww"
        one_round(net, ref, td, 3, legacy)
        assert ErrorFeedbackState(legacy, identity=mine).begin_round(4) is None
        assert not legacy.exists()
        # And one that is pending counts as not merged, whatever the server says.
        ef = td / "ef-pending.pww"
        one_round(net, ref, td, 2, ef, ef_meta=mine)                       # committed, ours
        stream_gather_delta([net], ref, td / "d.pww", base_round=3, cluster="x", tokens=1,
                            dtype="sparseloco", ef_path=ef, ef_meta=others["run"])
        state = ErrorFeedbackState(ef, identity=mine)
        os.replace(state.staged, state.pending)
        assert state.begin_round(4, merged_round=3) == 2, "kept the committed one"
        assert not state.pending.exists() and meta_of(ef)["round"] == 2


@check("identity: an unknown run instance is not another run, and the model hash does not gate")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        known, unknown = identity_for(net, run="pww|aaaa"), identity_for(net, run="pww|")
        # Stamped before the instance was known, read after -- and the reverse.
        for label, stamped, reader in (("late", unknown, known), ("early", known, unknown)):
            ef = td / f"ef-{label}.pww"
            one_round(net, ref, td, 3, ef, ef_meta=stamped)
            state = ErrorFeedbackState(ef, identity=reader)
            assert state.foreign(ef) == "", (label, state.foreign(ef))
            assert state.begin_round(4) == 3, label
        # Another run id is another run whatever the instance.
        ef = td / "ef-other.pww"
        one_round(net, ref, td, 3, ef, ef_meta=identity_for(net, run="other|"))
        assert ErrorFeedbackState(ef, identity=known).begin_round(4) is None
        # A model hash that reads differently (the live parameter list is not
        # guaranteed to read the same at every round start) does not discard a
        # residual: tensors of another shape are refused where they are added.
        ef = td / "ef-model.pww"
        one_round(net, ref, td, 3, ef, ef_meta=identity_for(Net(rows=17)))
        state = ErrorFeedbackState(ef, identity=known)
        assert state.foreign(ef) == "" and state.begin_round(4) == 3
        # Nor do k and block: the residual is a dense remainder, valid for any k.
        for label, other in (("k", identity_for(net, k=64)), ("block", identity_for(net, block=128))):
            ef = td / f"ef-{label}.pww"
            one_round(net, ref, td, 3, ef, ef_meta=other)
            state = ErrorFeedbackState(ef, identity=known)
            assert state.foreign(ef) == "" and state.begin_round(4) == 3, label
        assert {"model", "k", "block"} <= ErrorFeedbackState.ADVISORY


@check("residual state: the reason a pending residual is dropped is in the log line")
def _():
    import logging
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        mine = identity_for(net)
        lines: list[str] = []

        class Catch(logging.Handler):
            def emit(self, record):
                lines.append(record.getMessage())

        handler = Catch()
        logging.getLogger("pww").addHandler(handler)
        try:
            cases = {
                "says this cluster's last merged delta is of round 1":
                    dict(meta=mine, base=4, merged=1),
                "is being trained again": dict(meta=mine, base=3, merged=None),
                "its cluster is 'site-b'": dict(meta=identity_for(net, cluster="site-b"),
                                                base=4, merged=3),
            }
            for want, case in cases.items():
                ef = td / f"ef-{len(lines)}.pww"
                stream_gather_delta([net], ref, td / "d.pww", base_round=3, cluster="x",
                                    tokens=1, dtype="sparseloco", ef_path=ef,
                                    ef_meta=case["meta"])
                state = ErrorFeedbackState(ef, identity=mine)
                os.replace(state.staged, state.pending)
                lines.clear()
                state.begin_round(case["base"], merged_round=case["merged"])
                assert not state.pending.exists() and not state.path.exists()
                assert any("was not merged" in line and want in line for line in lines), (want, lines)
        finally:
            logging.getLogger("pww").removeHandler(handler)


@check("identity: the model hash sees names and full shapes, and nothing that broadcasts passes")
def _():
    net = Net()
    same = identity_for(Net())
    assert identity_for(net)["model"] == same["model"]

    class Renamed(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(16, 256))
            self.v = nn.Parameter(torch.zeros(5, 300))
            self.h = nn.Parameter(torch.zeros(40))

    class Broadcastable(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1, 256))
            self.v = nn.Parameter(torch.zeros(5, 300))
            self.g = nn.Parameter(torch.zeros(40))

    assert identity_for(Renamed())["model"] != same["model"]
    assert identity_for(Broadcastable())["model"] != same["model"]


@check("residual: a file whose data is cut short is ignored, not a crash every round")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        ef = td / "ef.pww"
        one_round(net, ref, td, 1, ef)
        # A whole footer that points at tensor data the file does not have.
        raw = ef.read_bytes()
        length = int.from_bytes(raw[-16:-8], "little")
        footer = json.loads(raw[-16 - length:-16])
        for entry in footer["tensors"].values():
            size = entry["offsets"][1] - entry["offsets"][0]
            entry["offsets"] = [len(raw) + 4096, len(raw) + 4096 + size]
        body = json.dumps(footer, separators=(",", ":")).encode()
        ef.write_bytes(raw[:-16 - length] + body + len(body).to_bytes(8, "little") + raw[-8:])
        if ErrorFeedbackState.round_of(ef) is None:
            # A reader that checks offsets when it opens the file: then the file is
            # dropped where the round starts, which is the same outcome earlier.
            assert ErrorFeedbackState(ef).begin_round(2) is None and not ef.exists()
        set_delta(net, 0.01, 2)
        path, _ = one_round(net, ref, td, 2, ef)
        assert path is not None and path.is_file()
        fresh = Net()
        set_delta(fresh, 0.01, 2)
        clean_dir = td / "clean"
        clean_dir.mkdir()
        clean, _ = one_round(fresh, ref, clean_dir, 2, clean_dir / "ef.pww")
        got, want = read(path), read(clean)
        assert all(torch.equal(got[k], want[k]) for k in want), "an unreadable residual was added"


@check("residual: a committed file damaged during the phase costs its residual, not the round")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        ef = td / "ef.pww"
        one_round(net, ref, td, 1, ef)
        ef.write_bytes(ef.read_bytes()[: ef.stat().st_size // 2])      # cut in half
        set_delta(net, 0.01, 2)
        path, _ = one_round(net, ref, td, 2, ef)
        assert path is not None and path.is_file()
        assert meta_of(ef)["round"] == 2, "this round's own residual should be there"


# ---------------------------------------------------------------------------
# Bounding the residual
# ---------------------------------------------------------------------------

BOUNDS = dict(ef_max_ratio=64.0, ef_outlier_factor=10.0)


@check("bound: in a healthy run the bounds never fire and not one byte differs")
def _():
    with scratch() as td:
        td = Path(td)
        ref = zero_reference(Net(), td / "ref.pww")
        files = {}
        for label, kwargs in (("off", {}), ("on", BOUNDS)):
            net = Net()
            where = td / label
            where.mkdir()
            ef = where / "ef.pww"
            fired = 0
            for r in range(14):
                # Delta norms that fall 4x over the run and jump 2.5x once, as after
                # a restart with a fresh optimiser.
                scale = 0.02 * (0.9 ** r) * (2.5 if r == 9 else 1.0)
                set_delta(net, scale, 100 + r)
                path, stats = one_round(net, ref, where, r, ef, **kwargs)
                fired += int(stats.get("ef_outlier", 0)) + int(stats.get("ef_capped", 0))
                files[(label, r)] = path.read_bytes()
            assert fired == 0, f"{label}: a bound fired in a healthy run"
            norms = meta_of(ef)["delta_norms"]
            assert len(norms) == 8, norms
        for r in range(14):
            assert files[("off", r)] == files[("on", r)], f"round {r} differs with the bounds on"


@check("bound: a round 100x the usual norm is uploaded once and not banked")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        ef = td / "ef.pww"
        for r in range(5):
            set_delta(net, 0.01, r)
            one_round(net, ref, td, r, ef, **BOUNDS)
        history = meta_of(ef)["delta_norms"]
        usual = sorted(history)[len(history) // 2]
        set_delta(net, 1.0, 50)                                   # the diverged phase
        path, stats = one_round(net, ref, td, 5, ef, **BOUNDS)
        assert path is not None and path.is_file(), "the delta itself is still the server's call"
        assert stats.get("ef_outlier") == 1.0 and stats["ef_norm"] == 0.0
        meta = meta_of(ef)
        assert meta["outlier_round"] == 5 and meta["delta_norms"] == history, meta
        with TensorFile(ef) as handle:
            assert len(handle.keys) == 0, "the outlier's remainder was banked"
        # The next round carries nothing of it: what it sends is a normal delta's size.
        set_delta(net, 0.01, 6)
        path, stats = one_round(net, ref, td, 6, ef, **BOUNDS)
        sent = sum(float(t.pow(2).sum()) for t in read(path).values()) ** 0.5
        assert sent < 3 * usual, (sent, usual)
        assert not stats.get("ef_outlier")
        assert len(meta_of(ef)["delta_norms"]) == len(history) + 1, "the bad round entered the history"

        # Without the bound the same history re-sends the bad round for a long time.
        net2, where = Net(), td / "unbounded"
        where.mkdir()
        ef2 = where / "ef.pww"
        for r in range(5):
            set_delta(net2, 0.01, r)
            one_round(net2, ref, where, r, ef2)
        set_delta(net2, 1.0, 50)
        one_round(net2, ref, where, 5, ef2)
        set_delta(net2, 0.01, 6)
        path2, _ = one_round(net2, ref, where, 6, ef2)
        sent2 = sum(float(t.pow(2).sum()) for t in read(path2).values()) ** 0.5
        assert sent2 > 10 * sent, (sent2, sent)


@check("bound: a residual far larger than any recent delta is scaled down before it is added")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        ef = td / "ef.pww"
        for r in range(4):
            set_delta(net, 0.01, r)
            one_round(net, ref, td, r, ef, **BOUNDS)
        meta = meta_of(ef)
        usual = sorted(meta["delta_norms"])[len(meta["delta_norms"]) // 2]
        # The same file with every value a million times larger (damaged, but finite).
        big = {k: v * 1.0e6 for k, v in read(ef).items()}
        norm = sum(float(t.pow(2).sum()) for t in big.values()) ** 0.5
        with TensorWriter(ef, meta={**meta, "norm": norm}) as writer:
            for key in sorted(big):
                writer.add(key, big[key].to(torch.bfloat16))
        set_delta(net, 0.01, 9)
        path, stats = one_round(net, ref, td, 4, ef, **BOUNDS)
        assert stats.get("ef_capped") == 1.0
        assert abs(stats["ef_carried_norm"] - 64.0 * usual) < 0.02 * 64.0 * usual, stats
        new_norm = meta_of(ef)["norm"]
        assert new_norm < 70.0 * usual, (new_norm, usual)


@check("bound: fewer than three known norms and neither bound does anything")
def _():
    with scratch() as td:
        td = Path(td)
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        ef = td / "ef.pww"
        set_delta(net, 0.01, 0)
        one_round(net, ref, td, 0, ef, **BOUNDS)
        set_delta(net, 5.0, 1)                         # huge, but nothing to compare with
        _, stats = one_round(net, ref, td, 1, ef, **BOUNDS)
        assert not stats.get("ef_outlier") and not stats.get("ef_capped")
        with TensorFile(ef) as handle:
            assert len(handle.keys) == 3


# ---------------------------------------------------------------------------
# Non-finite tensors
# ---------------------------------------------------------------------------

@check("int8 encoder: a NaN or Inf is refused, not written as zeros")
def _():
    with scratch() as td:
        for size in (4096, 100):                       # quantised, and the dense fallback
            for bad in (float("nan"), float("inf"), float("-inf")):
                tensor = torch.randn(size) * 0.01
                tensor[size // 3] = bad
                path = Path(td) / f"x-{size}.pww"
                writer = TensorWriter(path)
                raises(ValueError, lambda: writer.add_quantized_int8("w", tensor))
                writer.abort()
        good = torch.randn(4096) * 0.01
        with TensorWriter(Path(td) / "ok.pww") as writer:
            back = writer.add_quantized_int8("w", good)
        assert float((back - good).abs().max()) <= float(good.abs().max()) / 127 + 1e-9
        with TensorWriter(Path(td) / "zero.pww") as writer:
            assert float(writer.add_quantized_int8("w", torch.zeros(4096)).abs().max()) == 0.0


@check("gather: a non-finite delta writes nothing in int8 and bfloat16 either")
def _():
    with scratch() as td:
        td = Path(td)
        for dtype in ("int8", torch.bfloat16, "sparseloco"):
            net = Net()
            ref = zero_reference(net, td / "ref.pww")
            set_delta(net, 0.01, 1)
            with torch.no_grad():
                net.w.view(-1)[77] = float("nan")
            out = td / f"delta-{dtype}.pww"
            path, stats = stream_gather_delta([net], ref, out, base_round=1, cluster="a",
                                              tokens=1, dtype=dtype, ef_path=td / "ef.pww")
            assert path is None and not out.exists(), dtype
            assert not list(td.glob("*.tmp")), f"{dtype}: a partial file was left"
            assert stats["delta_norm"] != stats["delta_norm"], "the drift stat should say NaN"


# ---------------------------------------------------------------------------
# The round client
# ---------------------------------------------------------------------------

SEQ_LEN, STEPS = 8, 2


class FakeBlob:
    """A directory standing in for the blob store."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.puts: list[str] = []
        self.fail_put = False

    def put(self, name, path):
        if self.fail_put:
            raise BlobTransportError(f"upload of {name} failed (injected)")
        shutil.copyfile(path, self.root / name)
        self.puts.append(str(name))
        return Path(path).stat().st_size

    def get(self, name, path):
        shutil.copyfile(self.root / name, path)
        return Path(path).stat().st_size


class FakeFederated:
    """The part of FederatedTrainer the round client calls."""

    def __init__(self, cluster: str, dump: Path, wire: str, **flower):
        torch.manual_seed(7)
        self.model = nn.Sequential(nn.Linear(64, 40), nn.Linear(40, 30))
        self.trainer = types.SimpleNamespace(model_parts=[self.model])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(wire_dtype=wire, **flower),
            darl=types.SimpleNamespace(cluster_id=cluster, site=cluster, token="t",
                                       use_proxy=False),
            job=types.SimpleNamespace(dump_folder=str(dump)),
            training=types.SimpleNamespace(seq_len=SEQ_LEN),
        )
        self.inner_steps = STEPS
        self.poison: float | None = None
        self.loss = 2.0
        self.step_scale = 0.01
        self.last_delta: dict[str, torch.Tensor] = {}

    def set_pending_tag(self, tag): pass
    def set_grad_accum(self, value): pass
    def set_token_lr_mult(self, *args): pass
    def decay_inner_momentum(self): pass
    def align_to_global_step(self, step): pass
    def dp_degree(self): return 1
    def _accum_steps(self): return 1

    def run_inner_phase(self) -> dict:
        with torch.no_grad():
            self.last_delta = {}
            for name, param in self.model.named_parameters():
                step = torch.randn(param.shape) * self.step_scale
                before = param.detach().clone()
                param.add_(step)
                self.last_delta[name] = param.detach() - before
            if self.poison is not None:
                self.model[0].weight.view(-1)[5] = self.poison
        return {"loss": self.loss, "steps": STEPS, "tokens": STEPS * SEQ_LEN,
                "exhausted": False, "tokens_per_s": 1.0, "blocks_committed": 0,
                "seconds": 1.0, "lr": 1e-3}

    def validate(self):
        return 1.0, 10


def make_client(root: Path, cluster: str, wire: str, blob: FakeBlob, **flower):
    federated = FakeFederated(cluster, root / cluster, wire, **flower)
    client = rc.DiLoCoRoundClient(federated)
    client._client_for = lambda config: blob
    return client, federated


def seed_config() -> dict:
    return {proto.ROUND: 0, proto.RUN_ID: "t", proto.BLOB_URL: "x", proto.NEED_INIT: "1",
            proto.INIT_BLOB: proto.init_blob("t")}


def round_config(index: int, **extra) -> dict:
    return {proto.ROUND: index, proto.RUN_ID: "t", proto.BLOB_URL: "x",
            proto.GLOBAL_BLOB: proto.global_blob("t", index), **extra}


@check("seeding site: holds the server's bfloat16 wire model of round 0, bit for bit, and still does after the first global delta")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        client, federated = make_client(td, "seed", "int8", blob)
        tokens, metrics = client.fit(seed_config())
        assert tokens > 0 and metrics[proto.UPLOADED_INIT] == "1"
        staging = Path(federated.job_config.job.dump_folder) / "blob-staging"

        # The central node adopts the seed and merges the seeder's own delta.
        state = GlobalState(td / "state", storage_dtype=torch.float32,
                            wire_dtype=torch.bfloat16, global_delta_wire=True)
        state.initialise_from_file(blob.root / proto.init_blob("t"))
        held = staging / client._cached_global
        assert client._cached_round == 0 and held.is_file()
        want, got = read(state.global_wire_path), read(held)
        assert all(torch.equal(got[k], want[k]) for k in want), "round 0 differs from the wire file"
        with TensorFile(held) as handle:
            assert all(handle.spec(k)["dtype"] == "bfloat16" for k in handle.keys)
        seed = read(blob.root / proto.init_blob("t"))
        assert any(not torch.equal(seed[k], want[k]) for k in want), \
            "the float32 seed happens to equal its bfloat16 rounding; the check proves nothing"
        assert not (staging / proto.init_blob("t")).exists(), "the float32 seed was kept"

        from pww.central.globalstate import Contribution
        delta_name = metrics[proto.DELTA_BLOB]
        state.merge([Contribution(cluster="seed", path=blob.root / delta_name, weight=1.0,
                                  tokens=tokens, steps=STEPS, base_round=0, blob=delta_name)],
                    server_learning_rate=1.0, server_momentum=0.0)
        shutil.copyfile(state.global_wire_path, blob.root / proto.global_blob("t", 1))
        shutil.copyfile(state.global_delta_path, blob.root / proto.global_delta_blob("t", 1))
        fetched = client._fetch_global(round_config(
            1, **{proto.GLOBAL_DELTA_BLOB: proto.global_delta_blob("t", 1),
                  proto.GLOBAL_DELTA_FROM: 0}))
        assert fetched.name == proto.global_blob("t", 1)
        want, got = read(state.global_wire_path), read(fetched)
        worst = max(float((got[k] - want[k]).abs().max()) for k in want)
        assert worst == 0.0, f"after one global delta the seeder is off by up to {worst}"
        client.stop_workers()


@check("int8 site: a NaN weight with a finite loss uploads nothing and reports 0 tokens")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        client, federated = make_client(td, "a", "int8", blob)
        client.fit(seed_config())
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 1))
        before = list(blob.puts)
        federated.poison = float("nan")
        tokens, metrics = client.fit(round_config(1))
        assert tokens == 0 and proto.DELTA_BLOB not in metrics, metrics
        assert blob.puts == before, "a delta was uploaded"
        staging = Path(federated.job_config.job.dump_folder) / "blob-staging"
        assert not list(staging.glob("*delta*")), list(staging.glob("*delta*"))
        # The next round is an ordinary one.
        federated.poison = None
        tokens, metrics = client.fit(round_config(1))
        assert tokens > 0 and metrics[proto.DELTA_BLOB] in blob.puts
        client.stop_workers()


@check("sparse site: a failed upload leaves no delta and no residual in staging")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        client, federated = make_client(td, "a", "sparseloco", blob)
        client.fit(seed_config())
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 1))
        blob.fail_put = True
        raises(BlobTransportError, lambda: client.fit(round_config(1)))
        staging = Path(federated.job_config.job.dump_folder) / "blob-staging"
        left = sorted(p.name for p in staging.iterdir())
        assert not [n for n in left if "delta" in n or n.endswith(EF_STAGED_SUFFIX)], left
        client.stop_workers()


@check("sparse site: a result the central node does not accept leaves the previous residual in force")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        client, federated = make_client(td, "a", "sparseloco", blob)
        client.fit(seed_config())                                   # round 0, uploaded
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 1))
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 2))
        state = client._last_feedback
        assert state.pending.is_file()
        client.fit(round_config(1, **{rc.DELTA_MERGED_ROUND: 0}))   # round 0 was merged
        committed = state.path.read_bytes()
        assert meta_of(state.path)["round"] == 0 and meta_of(state.pending)["round"] == 1
        client.result_not_accepted(2)                                # round 1 arrived late
        assert not state.pending.exists()
        # A central node that says nothing would have had the site promote it: the
        # merge counter moved, because the round merged without this site.
        client.fit(round_config(2))
        assert state.path.read_bytes() == committed or meta_of(state.path)["round"] == 0
        assert meta_of(state.pending)["round"] == 2
        client.stop_workers()


@check("sparse site: the residual of a previous run in the same dump folder is not picked up")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        client, federated = make_client(td, "a", "sparseloco", blob)
        client.set_run_identity("t:run-one")
        client.fit(seed_config())
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 1))
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 2))
        client.fit(round_config(1, **{rc.DELTA_MERGED_ROUND: 0}))
        client.fit(round_config(2, **{rc.DELTA_MERGED_ROUND: 1}))
        state = client._last_feedback
        assert meta_of(state.path)["round"] == 1 and "run-one" in meta_of(state.path)["run"]
        client.stop_workers()

        # Same folder, same run id and cluster id, a later round -- but another run.
        again, _ = make_client(td, "a", "sparseloco", blob)
        again.set_run_identity("t:run-two")
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 3))
        again.fit(round_config(3, **{rc.DELTA_MERGED_ROUND: 2}))
        assert not state.path.exists(), "the old run's committed residual survived"
        assert "run-two" in meta_of(again._last_feedback.pending)["run"]
        # The run named by the round config instead of GET /run is the same run.
        shutil.copyfile(blob.root / proto.init_blob("t"), blob.root / proto.global_blob("t", 4))
        again.fit(round_config(4, **{rc.DELTA_MERGED_ROUND: 3, rc.RUN_INSTANCE: "run-two"}))
        assert meta_of(again._last_feedback.path)["round"] == 3, "same run, residual dropped"
        again.stop_workers()

        # The central node naming the run in the round config does the same job.
        third, _ = make_client(td, "a", "sparseloco", blob)
        third.fit(round_config(3, **{rc.RUN_INSTANCE: "run-three"}))
        assert "run-three" in meta_of(third._last_feedback.pending)["run"]
        third.stop_workers()


@check("sparse site: a run instance learned in a later round does not cost the residual (pre-seeded server, sparse rounds from round 2)")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        seed = FakeFederated("seed", td / "seed", "int8")
        write_state_dict(blob.root / proto.global_blob("t", 0),
                         {k: v.detach() for k, v in seed.model.named_parameters()})
        for n in (1, 2, 3):
            shutil.copyfile(blob.root / proto.global_blob("t", 0), blob.root / proto.global_blob("t", n))
        # The site's one GET /run did not get through; the first two rounds are
        # dense and carry no instance, the third names it (as sparse rounds do).
        client, federated = make_client(td, "a", "sparseloco", blob)
        client.set_run_identity("")
        client.fit(round_config(0, **{rc.DELTA_MERGED_ROUND: -1}))
        state = client._last_feedback
        client.evaluate(round_config(1))                       # an evaluation between fits
        client.fit(round_config(1, **{rc.DELTA_MERGED_ROUND: 0}))
        assert meta_of(state.path)["round"] == 0, "round 0 was merged; its residual must be kept"
        client.evaluate(round_config(2))
        client.fit(round_config(2, **{rc.DELTA_MERGED_ROUND: 1,
                                      proto.SPARSE_INSTANCE: "8cc4e1793169"}))
        assert state.path.is_file() and meta_of(state.path)["round"] == 1, \
            "the residual of round 1 was dropped when the instance became known"
        client.fit(round_config(3, **{rc.DELTA_MERGED_ROUND: 2}))   # a dense round again
        assert meta_of(state.path)["round"] == 2
        assert meta_of(state.pending)["run"] == "t|8cc4e1793169", "the instance did not stick"
        client.stop_workers()


@check("upload: a link slower than one block per timeout is slow, not timed out")
def _():
    import http.client
    import socket as socketlib
    import pww.delta as delta
    from pww.central.blobstore import BlobStore, make_server

    def free_port() -> int:
        for port in range(29620, 29640):
            with socketlib.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", port))
                    return port
                except OSError:
                    continue
        raise RuntimeError("no free port in 29620-29639")

    class SlowSocket:
        """Sends at a fixed rate; one sendall that needs longer than the socket's
        timeout raises, as a real socket does (the timeout bounds the whole call)."""
        rate = 8 * (1 << 20)                          # bytes per second

        def __init__(self, sock):
            self._sock = sock

        def __getattr__(self, name):
            return getattr(self._sock, name)

        def sendall(self, data):
            need = len(data) / self.rate
            limit = self._sock.gettimeout()
            if limit is not None and need > limit:
                time.sleep(limit)
                raise TimeoutError("timed out")
            time.sleep(need)
            return self._sock.sendall(data)

    class SlowConnection(http.client.HTTPConnection):
        def connect(self):
            super().connect()
            self.sock = SlowSocket(self.sock)

    with scratch() as td:
        td = Path(td)
        port = free_port()
        httpd = make_server(BlobStore(td / "store"), host="127.0.0.1", port=port, token="t")
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        source = td / "delta.pww"
        source.write_bytes(os.urandom(6 << 20))       # 6 MiB: 0.75 s at this rate
        client = delta.BlobClient(f"http://127.0.0.1:{port}", token="t", retries=1, budget=1.0)
        client._connection = lambda timeout: SlowConnection("127.0.0.1", port, timeout=timeout)
        saved = delta.ACK_TIMEOUT_S
        delta.ACK_TIMEOUT_S = 0.3                     # a 4 MiB block needs 0.5 s
        try:
            assert client.put("x.pww", source) == source.stat().st_size
        finally:
            delta.ACK_TIMEOUT_S = saved
            httpd.shutdown()
        assert (td / "store" / "x.pww").read_bytes() == source.read_bytes()
        assert delta.SEND_SLICE / SlowSocket.rate < 0.3 < delta.NET_BLOCK / SlowSocket.rate


@check("round loop: an unaccepted fit result reaches the client; an accepted one does not")
def _():
    calls: list[str] = []

    class Session:
        replies = [True, False]

        def __init__(self, *args, **kwargs):
            self.polls = 0

        def join(self, ranks): pass
        def start_heartbeat(self, ranks): pass
        def run_identity(self): return "t:abc"

        def poll(self):
            self.polls += 1
            return {"action": "fit", "round": self.polls, "config": {}} if self.polls <= 2 \
                else {"action": "stop"}

        def report(self, server_round, kind, payload):
            return Session.replies[server_round - 1]

    class Client:
        def set_run_identity(self, identity): calls.append(f"identity {identity}")
        def fit(self, config): return 5, {}
        def result_not_accepted(self, server_round): calls.append(f"rejected {server_round}")

    real = hrc.HttpRoundClient
    hrc.HttpRoundClient = Session
    try:
        hrc.run_http_client(Client(), url="http://x", cluster_id="a", ranks=1)
    finally:
        hrc.HttpRoundClient = real
    assert calls == ["identity t:abc", "rejected 2"], calls

    # And the real session reads the reply instead of dropping it.
    session = real("http://127.0.0.1:1", "a")
    for reply, want in (({"ok": True, "accepted": False}, False),
                        ({"ok": True, "accepted": True}, True), ({}, True)):
        session._post = lambda route, message, budget=None, _r=reply: _r
        assert session.report(3, "fit", {"status": "ok"}) is want, reply


# ---------------------------------------------------------------------------
# One process per staging directory
# ---------------------------------------------------------------------------

def other_process() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])


@check("staging lock: a second process is refused at once while the owner lives on this host")
def _():
    with scratch() as td:
        td = Path(td)
        owner = other_process()
        try:
            (td / rc.StagingLock.NAME).write_text(json.dumps(
                {"token": "theirs", "pid": owner.pid, "host": socket.gethostname(),
                 "cluster": "site-b"}))
            started = time.monotonic()
            exc = raises(rc.StagingBusy, lambda: rc.StagingLock(td, "site-a").acquire())
            assert time.monotonic() - started < 2.0, "it should not wait for a live local owner"
            assert str(owner.pid) in str(exc) and "site-b" in str(exc) and "dump_folder" in str(exc)
            assert json.loads((td / rc.StagingLock.NAME).read_text())["token"] == "theirs"
        finally:
            owner.kill()
            owner.wait()
        # The owner is gone: the same call now takes the directory over.
        lock = rc.StagingLock(td, "site-a").acquire()
        lock.check()
        lock.release()
        assert not (td / rc.StagingLock.NAME).exists()


@check("staging lock: an owner on another host is waited out only if its lock goes stale")
def _():
    with scratch() as td:
        td = Path(td)
        path = td / rc.StagingLock.NAME
        record = {"token": "theirs", "pid": 1, "host": "another-node", "cluster": "site-b"}
        # Stale: not refreshed for longer than stale_s -> taken over.
        path.write_text(json.dumps(record))
        os.utime(path, (time.time() - 30, time.time() - 30))
        lock = rc.StagingLock(td, "site-a", beat_s=0.2, stale_s=1.0).acquire()
        lock.check()
        lock.release()
        # Kept fresh by a live job elsewhere -> refused after the wait.
        path.write_text(json.dumps(record))
        stop = threading.Event()

        def refresh():
            while not stop.wait(0.1):
                os.utime(path)

        thread = threading.Thread(target=refresh, daemon=True)
        thread.start()
        try:
            exc = raises(rc.StagingBusy,
                         lambda: rc.StagingLock(td, "site-a", beat_s=0.2, stale_s=1.0).acquire())
            assert "another-node" in str(exc)
        finally:
            stop.set()
            thread.join()
        # Refreshed for a while and then not (the other job ended) -> taken over.
        path.write_text(json.dumps(record))
        lock = rc.StagingLock(td, "site-a", beat_s=0.2, stale_s=1.0).acquire()
        lock.release()


@check("staging lock: an owner that lost the directory stops before writing into it")
def _():
    with scratch() as td:
        td = Path(td)
        first = rc.StagingLock(td, "site-a", beat_s=0.2, stale_s=1.0).acquire()
        first.check()
        time.sleep(0.5)
        assert time.time() - (td / rc.StagingLock.NAME).stat().st_mtime < 0.45, "not refreshed"
        second = rc.StagingLock(td, "site-b")            # same pid: an earlier client's lock
        second.acquire()
        exc = raises(rc.StagingBusy, first.check)
        assert "site-b" in str(exc)
        second.check()
        first.release()                                   # must not remove the new owner's lock
        assert (td / rc.StagingLock.NAME).exists()
        second.release()


@check("round client: two jobs given one dump folder -- the second fails at start-up")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        owner = other_process()
        staging = td / "shared" / "blob-staging"
        staging.mkdir(parents=True)
        try:
            (staging / rc.StagingLock.NAME).write_text(json.dumps(
                {"token": "theirs", "pid": owner.pid, "host": socket.gethostname(),
                 "cluster": "site-b"}))
            federated = FakeFederated("site-a", td / "shared", "sparseloco")
            raises(rc.StagingBusy, lambda: rc.DiLoCoRoundClient(federated))
            assert sorted(p.name for p in staging.iterdir()) == [rc.StagingLock.NAME]
        finally:
            owner.kill()
            owner.wait()
        # A client whose directory is taken from under it refuses its next round.
        client, federated = make_client(td, "site-c", "int8", blob)
        lock_path = Path(federated.job_config.job.dump_folder) / "blob-staging" / rc.StagingLock.NAME
        lock_path.write_text(json.dumps({"token": "x", "pid": 1, "host": "elsewhere",
                                         "cluster": "site-d"}))
        raises(rc.StagingBusy, lambda: client.fit(seed_config()))
        assert not blob.puts


# ---------------------------------------------------------------------------
# Upload format announced per round: k schedule and dense warm-up
# ---------------------------------------------------------------------------

def global_blobs(blob: FakeBlob, upto: int) -> None:
    """The same model published as every round's global: what a site trains from."""
    seed = FakeFederated("seed", blob.root.parent / "seed-model", "int8")
    write_state_dict(blob.root / proto.global_blob("t", 0),
                     {k: v.detach() for k, v in seed.model.named_parameters()})
    for n in range(1, upto + 1):
        shutil.copyfile(blob.root / proto.global_blob("t", 0), blob.root / proto.global_blob("t", n))


def upload_of(blob: FakeBlob, cluster: str, base_round: int) -> Path:
    return blob.root / proto.delta_blob("t", base_round, cluster)


def k_of(path: Path) -> set[int]:
    with TensorFile(path) as handle:
        return {int(handle.spec(k)["k"]) for k in handle.keys
                if handle.spec(k).get("quant") == "sparseloco_2bit"}


@check("k schedule: parsed and validated at start-up, and looked up by tokens")
def _():
    steps = proto.parse_k_schedule("0:64, 250000000:32,500000000:16,7.5e8:8")
    assert steps == [(0, 64), (250_000_000, 32), (500_000_000, 16), (750_000_000, 8)]
    assert [proto.scheduled_k(steps, t) for t in (0, 249_999_999, 250_000_000, 10**12)] \
        == [64, 64, 32, 8]
    assert proto.parse_k_schedule("") == [] and proto.scheduled_k([], 5) is None
    for bad in ("0:0", "0:257", "0:64,0:32", "100:64", "0:64,500:32,400:16", "64", "0:x", "-5:8"):
        raises(ValueError, lambda bad=bad: proto.parse_k_schedule(bad))
    assert proto.parse_k_schedule("0:128", block=128) == [(0, 128)]
    raises(ValueError, lambda: proto.parse_k_schedule("0:129", block=128))


@check("central node: announces k and the dense warm-up from the token count, in every fit config")
def _():
    from pww.central.strategy import FedMom

    class Manager:
        def num_available(self): return 2
        def sample(self, num_clients, min_num_clients=None):
            return [types.SimpleNamespace(cid=c) for c in ("a", "b")][:num_clients]

    with scratch() as td:
        td = Path(td)
        net = FakeFederated("seed", td / "seed", "int8")
        write_state_dict(td / "seed.pww", {k: v.detach() for k, v in net.model.named_parameters()})

        def strategy(tag, **kwargs):
            state = GlobalState(td / f"state-{tag}", storage_dtype=torch.float32)
            state.initialise_from_file(td / "seed.pww")
            (td / f"blobs-{tag}").mkdir()
            return FedMom(state=state, blob_root=td / f"blobs-{tag}", blob_url="http://x",
                          run_id="t", min_fit_clients=2, min_available_clients=2, **kwargs)

        plain = strategy("plain")
        for _, ins in plain.configure_fit(1, Manager()):
            assert proto.SPARSE_K not in ins.config and proto.WIRE_DTYPE not in ins.config

        both = strategy("both", sparse_k_schedule="0:64,1000:32,2000:8", sparse_after_tokens=1500)
        seen = []
        for tokens in (0, 999, 1000, 1499, 1500, 2000, 10**9):
            both.state.total_tokens = tokens
            configs = [ins.config for _, ins in both.configure_fit(1, Manager())]
            assert len(configs) == 2 and all(
                c.get(proto.SPARSE_K) == configs[0].get(proto.SPARSE_K) for c in configs)
            seen.append((configs[0].get(proto.SPARSE_K), configs[0].get(proto.WIRE_DTYPE)))
        assert seen == [(64, "int8"), (64, "int8"), (32, "int8"), (32, "int8"),
                        (32, None), (8, None), (8, None)], seen
        # A resumed server (token count from the durable state) says the same.
        again = strategy("both2", sparse_k_schedule="0:64,1000:32,2000:8")
        again.state.total_tokens = 1200
        assert again.configure_fit(1, Manager())[0][1].config[proto.SPARSE_K] == 32
        raises(ValueError, lambda: strategy("bad", sparse_k_schedule="0:300"))


@check("k schedule at a site: k changes between rounds, nothing is lost and no residual is dropped")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        global_blobs(blob, 6)
        client, federated = make_client(td, "a", "sparseloco", blob)      # own sparse_k: 8
        intended = {}
        ks = [64, 64, 32, 16, 8, 8]
        for base, k in enumerate(ks):
            client.fit(round_config(base, **{rc.DELTA_MERGED_ROUND: base - 1, rc.SPARSE_K: k}))
            for name, step in federated.last_delta.items():
                intended[name] = intended.get(name, 0) + step.double()
            assert k_of(upload_of(blob, "a", base)) == {k}, (base, k_of(upload_of(blob, "a", base)))
            state = client._last_feedback
            if base:
                assert meta_of(state.path)["round"] == base - 1, f"round {base - 1}'s residual was dropped"
            assert meta_of(state.pending)["k"] == k
        sent = {}
        for base in range(len(ks)):
            for name, tensor in read(upload_of(blob, "a", base)).items():
                sent[name] = sent.get(name, 0) + tensor.double()
        left = read(client._last_feedback.pending)
        for name, total in intended.items():
            gap = float((total - sent[name] - left[name].double()).norm() / total.norm())
            assert gap < 2e-2, (name, gap)        # bfloat16 rounding of residual and small tensors
        # Without an announcement the site's own k is used, with the same residual.
        client.fit(round_config(6, **{rc.DELTA_MERGED_ROUND: 5}))
        assert k_of(upload_of(blob, "a", 6)) == {8}
        assert meta_of(client._last_feedback.path)["round"] == 5
        # An announcement that cannot be used is ignored, not obeyed.
        shutil.copyfile(blob.root / proto.global_blob("t", 0), blob.root / proto.global_blob("t", 7))
        client.fit(round_config(7, **{rc.DELTA_MERGED_ROUND: 6, rc.SPARSE_K: 999}))
        assert k_of(upload_of(blob, "a", 7)) == {8}
        client.stop_workers()


@check("k schedule at a site: a process restarted mid-schedule uploads the announced k and keeps its residual")
def _():
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        global_blobs(blob, 3)
        client, _ = make_client(td, "a", "sparseloco", blob)
        client.set_run_identity("t:one")
        client.fit(round_config(0, **{rc.DELTA_MERGED_ROUND: -1, rc.SPARSE_K: 64}))
        client.fit(round_config(1, **{rc.DELTA_MERGED_ROUND: 0, rc.SPARSE_K: 64}))
        pending = client._last_feedback.pending.read_bytes()
        client.stop_workers()

        again, _ = make_client(td, "a", "sparseloco", blob)                 # configured k: 8
        again.set_run_identity("t:one")
        again.fit(round_config(2, **{rc.DELTA_MERGED_ROUND: 1, rc.SPARSE_K: 32}))
        state = again._last_feedback
        assert state.path.read_bytes() == pending, "the residual of round 1 was not carried over the restart"
        assert k_of(upload_of(blob, "a", 2)) == {32}
        again.stop_workers()


@check("central node: uploads with different k and block in one round merge to their plain mean")
def _():
    from pww.central.globalstate import Contribution
    with scratch() as td:
        td = Path(td)
        torch.manual_seed(3)
        model = {"w": torch.randn(40, 256) * 0.1, "v": torch.randn(9, 300) * 0.1, "g": torch.randn(50)}
        write_state_dict(td / "seed.pww", model)
        state = GlobalState(td / "state", storage_dtype=torch.float32)
        state.initialise_from_file(td / "seed.pww")
        items, decoded = [], []
        for index, (block, k) in enumerate([(256, 64), (256, 8), (128, 16), (100, 3)]):
            path = td / f"up{index}.pww"
            with TensorWriter(path, meta={"kind": "delta", "base_round": 0}) as writer:
                for key in sorted(model):
                    writer.add_sparseloco_2bit(key, torch.randn_like(model[key]) * 0.01, block=block, k=k)
            decoded.append(read(path))
            items.append(Contribution(cluster=f"s{index}", path=path, weight=1.0, tokens=1,
                                      steps=1, base_round=0, blob=path.name))
        state.merge(items, server_learning_rate=1.0, server_momentum=0.0)
        assert sorted(state.last_merged_clusters) == ["s0", "s1", "s2", "s3"]
        got = read(state.global_path)
        for key, start in model.items():
            want = start + sum(d[key] for d in decoded) / len(decoded)
            assert float((got[key] - want).abs().max()) < 1e-6, key


@check("sparse rounds: a log whose uploads change k applies to the same bits on the central node and at a site")
def _():
    from pww import sparseround as sr
    from pww.central.globalstate import Contribution

    def bits(a, b):
        return all(torch.equal(a[k].contiguous().view(torch.int32),
                               b[k].contiguous().view(torch.int32)) for k in a)

    with scratch() as td:
        td = Path(td)
        torch.manual_seed(5)
        model = {"emb.weight": torch.randn(64, 256) * 0.5, "mlp.weight": torch.randn(30, 300) * 0.5,
                 "norm.weight": torch.randn(48)}
        write_state_dict(td / "seed.pww", model)
        state = GlobalState(td / "state", storage_dtype=torch.float32, wire_dtype=torch.bfloat16,
                            global_delta_wire=True, sparse_rounds=True)
        state.initialise_from_file(td / "seed.pww")
        reference = sr.SiteReference(td / "site", "copy")
        (td / "site").mkdir()
        reference.adopt(state.global_wire_path, 0, state.instance_id)
        schedule = [(64, 64), (64, 32), (32, 16), (8, 8), (8, 64)]     # per round: site a's k, site b's k
        for number, pair in enumerate(schedule, start=1):
            items = []
            for cluster, k in zip(("a", "b"), pair):
                path = td / f"up-r{number}-{cluster}.pww"
                with TensorWriter(path, meta={"kind": "delta", "base_round": number - 1}) as writer:
                    for key in model:
                        writer.add_sparseloco_2bit(key, torch.randn_like(model[key]) * 1e-3,
                                                   block=256, k=k)
                items.append(Contribution(cluster=cluster, path=path, weight=100.0 + number,
                                          tokens=100, steps=1, base_round=number - 1,
                                          blob=path.name))
            assert state.merge(items, server_learning_rate=1.0, server_momentum=0.0) == number
            assert state.sparse.active, "the round was not recorded as a sparse round"
            manifest, raw = state.sparse.rounds[number]
            reference.apply(manifest, {c.cluster: c.path for c in items}, raw=raw)
        updates = state.sparse.open_updates()
        try:
            with state.open_global() as base:
                server = {}
                for key in base.keys:
                    tensor = base.get(key, torch.float32).contiguous()
                    for update in updates:
                        update.apply(key, tensor.reshape(-1))
                    server[key] = tensor
        finally:
            for update in updates:
                update.close()
        assert reference.round == len(schedule)
        assert bits(server, read(reference.path)), "site copy and central model differ after k changes"
        assert reference.verify()


@check("dense warm-up: int8 uploads while announced, then sparse from an empty residual, with nothing reported as not merged")
def _():
    import logging
    with scratch() as td:
        td = Path(td)
        blob = FakeBlob(td / "blobs")
        global_blobs(blob, 5)
        client, federated = make_client(td, "a", "sparseloco", blob)
        staging = Path(federated.job_config.job.dump_folder) / "blob-staging"
        # A residual an earlier sparse run left in this folder must not come back later.
        stale = client._error_feedback("t")
        net = Net()
        ref = zero_reference(net, td / "ref.pww")
        set_delta(net, 0.01, 1)
        one_round(net, ref, td, 0, stale.path)
        assert stale.path.is_file()

        lines: list[str] = []

        class Catch(logging.Handler):
            def emit(self, record):
                lines.append(record.getMessage())

        handler = Catch()
        logging.getLogger("pww").addHandler(handler)
        try:
            for base in (0, 1, 2):
                tokens, metrics = client.fit(round_config(
                    base, **{rc.DELTA_MERGED_ROUND: base - 1, rc.SPARSE_WIRE_DTYPE: "int8"}))
                assert tokens > 0
                assert meta_of(upload_of(blob, "a", base))["dtype"] == "int8_sym"
                assert not list(staging.glob("*-ef-*")), sorted(p.name for p in staging.iterdir())
            # The announcement is gone: sparse, with nothing carried in.
            client.fit(round_config(3, **{rc.DELTA_MERGED_ROUND: 2}))
            first = upload_of(blob, "a", 3)
            assert meta_of(first)["dtype"] == "sparseloco_2bit" and k_of(first) == {8}
            state = client._last_feedback
            assert not state.path.exists() and meta_of(state.pending)["round"] == 3
            plain_dir = td / "plain"
            plain_dir.mkdir()
            sent = sum(float(t.pow(2).sum()) for t in read(first).values()) ** 0.5
            fresh = sum(float(t.pow(2).sum()) for t in federated.last_delta.values()) ** 0.5
            assert sent < fresh, "the first sparse upload carried more than this round's delta"
            client.fit(round_config(4, **{rc.DELTA_MERGED_ROUND: 3}))
            assert meta_of(state.path)["round"] == 3
        finally:
            logging.getLogger("pww").removeHandler(handler)
        assert not [line for line in lines if "not merged" in line or "discarding" in line], lines
        # A site that uploads int8 by its own setting ignores nothing and changes nothing.
        other, _ = make_client(td, "b", "int8", blob)
        other.fit(round_config(0, **{rc.SPARSE_K: 64, rc.SPARSE_WIRE_DTYPE: "int8"}))
        assert meta_of(upload_of(blob, "b", 0))["dtype"] == "int8_sym"
        client.stop_workers()
        other.stop_workers()


def main() -> int:
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
