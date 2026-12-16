"""Regression unit tests for the audit fixes across DARL, Central/FedMom,
BlobStore/Delta, HTTP round protocol, TensorIO, Titan params, and Planner.

    python3 tests/test_audit_fixes.py

Runs locally on CPU with no GPU, no WAN, and no external VM.
"""

from __future__ import annotations

import http.server
import logging
import socketserver
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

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


from pww import fedproto as proto  # noqa: E402
from pww.central.blobstore import BlobStore, make_server as make_blob_server  # noqa: E402
from pww.central.globalstate import (  # noqa: E402
    Contribution,
    GlobalState,
    NonFiniteContribution,
)
from pww.central.httpround import RoundState  # noqa: E402
from pww.central.strategy import FedMom  # noqa: E402
from pww.darl.client import LeaseClient, LeaseSession, Span  # noqa: E402
from pww.darl.server import Coordinator, make_server as make_darl_server  # noqa: E402
from pww.darl.space import BlockSpace  # noqa: E402
from pww.darl.table import LeaseTable  # noqa: E402
from pww.delta import (  # noqa: E402
    BlobClient,
    BlobTransportError,
    stream_apply_global,
    stream_gather_delta,
    stream_write_full,
)
from pww.plan import submit as submit_mod  # noqa: E402
from pww.plan.emit import Submission  # noqa: E402
from pww.tensorio import TensorFile, TensorWriter  # noqa: E402
from pww.titan.params import ParameterCodec  # noqa: E402


# ---------------------------------------------------------------------------
# 1. DARL multi-epoch advance_epoch, release journal replay, steal guard
# ---------------------------------------------------------------------------


@check("DARL HTTP: LeaseClient.advance_epoch() uses POST and advances to epoch 1")
def _():
    space = BlockSpace(num_samples=32, block_size=32, seed=7)
    with tempfile.TemporaryDirectory() as td:
        coord = Coordinator(
            LeaseTable(space.num_blocks, digest=space.digest(0), max_epochs=2),
            state_dir=td,
        )
        httpd = make_darl_server(coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        port = httpd.server_address[1]
        try:
            client = LeaseClient(f"http://127.0.0.1:{port}", cluster_id="gh200", retries=1)
            client.register(space, ranks=1, epoch=0)
            acq = client.acquire(1)
            assert acq.status == "granted" and len(acq.spans) == 1, acq
            client.commit(acq.spans[0].lease_id, acq.spans[0].end)

            # Call POST /advance directly (previously sent GET and returned 404).
            reply = client.advance_epoch()
            assert reply == {"advanced": True, "epoch": 1}, reply
            acq2 = client.acquire(1)
            assert acq2.status == "granted" and acq2.epoch == 1, acq2
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


@check("DARL journal: release(count_attempt=False) survives coordinator restart")
def _():
    space = BlockSpace(num_samples=64, block_size=32, seed=11)
    with tempfile.TemporaryDirectory() as td:
        coord = Coordinator(
            LeaseTable(space.num_blocks, digest=space.digest(0), max_attempts=2),
            state_dir=td,
        )
        coord.register({"cluster": "gh200", "digest": space.digest(0), "incarnation": "inc1"})
        grant = coord.acquire({"cluster": "gh200", "blocks": 1})
        lease_id = grant["leases"][0]["lease_id"]
        # Snapshot with the active lease, then journal the blameless release.
        coord.save_snapshot(force=True)
        coord.release({
            "cluster": "gh200",
            "lease": lease_id,
            "incarnation": "inc1",
            "count_attempt": False,
        })
        if coord._journal is not None:
            coord._journal.close()

        reloaded = Coordinator.load(td)
        assert reloaded is not None
        if reloaded._journal is not None:
            reloaded._journal.close()
        # No block should have been charged an attempt or quarantined
        assert reloaded.table._attempts == {}, reloaded.table._attempts
        assert reloaded.table.quarantined == 0


@check("DARL client: steal below consumed watermark logs an error and clamps end")
def _():
    space = BlockSpace(num_samples=64, block_size=32, seed=13)
    client = LeaseClient("http://127.0.0.1:1", cluster_id="gh200", retries=1)
    client.register = lambda *a, **kw: {"epoch": 0, "num_blocks": space.num_blocks}  # type: ignore[method-assign]
    session = LeaseSession(client, space, blocks_per_phase=2, heartbeat=False)
    session.spans["L1"] = Span(
        lease_id="L1", epoch=0, start=0, end=10, ttl=60.0, deadline=1e12, consumed=6,
    )

    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    from pww.logging_utils import get_logger

    logger = get_logger()
    handler = Capture(level=logging.ERROR)
    logger.addHandler(handler)
    try:
        session._apply({"epoch": 0, "leases": {"L1": {"valid": True, "end": 4}}})
    finally:
        logger.removeHandler(handler)

    assert session.spans["L1"].end == 6, session.spans["L1"].end
    assert any("below the consumed watermark" in r.getMessage() for r in records), records


# ---------------------------------------------------------------------------
# 2. GlobalState & Strategy: NaN guards, stale filtering, multi-run prune, resume
# ---------------------------------------------------------------------------


def _write_pww(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    with TensorWriter(path) as w:
        for k, v in tensors.items():
            w.add(k, v)
    return path


@check("GlobalState.merge rejects NaN delta without poisoning global or momentum")
def _():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        state = GlobalState(td_path / "state")
        init_path = _write_pww(td_path / "init.pww", {"w": torch.ones(4, dtype=torch.float32)})
        state.initialise_from_file(init_path)

        # Round 1: valid merge establishes momentum.pww
        good1 = _write_pww(td_path / "good1.pww", {"w": torch.full((4,), 0.5)})
        r1 = state.merge(
            [Contribution("gh200", good1, weight=100, tokens=100, steps=10, base_round=0)],
            server_learning_rate=0.7,
            server_momentum=0.9,
        )
        assert r1 == 1
        with state.open_global() as tf:
            w_after_r1 = tf.get("w", torch.float32).clone()
        with TensorFile(state.momentum_path) as tf:
            m_after_r1 = tf.get("w", torch.float32).clone()

        # Round 2: all-NaN delta must raise and leave global + momentum untouched
        nan_blob = _write_pww(td_path / "nan.pww", {"w": torch.tensor([1.0, float("nan"), 0.0, 0.0])})
        raised = False
        try:
            state.merge(
                [Contribution("bad", nan_blob, weight=100, tokens=100, steps=10, base_round=1)],
                server_learning_rate=0.7,
                server_momentum=0.9,
            )
        except NonFiniteContribution:
            raised = True
        assert raised, "expected NonFiniteContribution"
        assert state.round == 1
        with state.open_global() as tf:
            assert torch.equal(tf.get("w", torch.float32), w_after_r1)
        with TensorFile(state.momentum_path) as tf:
            assert torch.equal(tf.get("w", torch.float32), m_after_r1)

        # Round 2 retry: 1 healthy + 1 NaN -> merges healthy only and records only healthy cluster
        good2 = _write_pww(td_path / "good2.pww", {"w": torch.full((4,), 0.25)})
        r2 = state.merge(
            [
                Contribution("gh200", good2, weight=100, tokens=100, steps=10, base_round=1),
                Contribution("bad", nan_blob, weight=100, tokens=100, steps=10, base_round=1),
            ],
            server_learning_rate=0.7,
            server_momentum=0.9,
        )
        assert r2 == 2
        assert state.last_merged_clusters == ["gh200"], state.last_merged_clusters
        with state.open_global() as tf:
            assert torch.isfinite(tf.get("w", torch.float32)).all()


@check("FedMom blob: solo eta=1.0 on 1 fresh + 1 stale, accurate merged_clusters, multi-run prune, resume republish")
def _():
    from flwr.common import Code, FitRes, Parameters, Status

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        state_dir = td_path / "state"
        blob_root = td_path / "blobs"
        blob_root.mkdir()

        # Pre-seed an unrelated run's blob in the shared blob_root
        foreign_blob = blob_root / "other-run-global-r0.pww"
        foreign_blob.write_bytes(b"foreign-run-data")

        strat = FedMom(
            server_learning_rate=0.5,
            server_momentum=0.0,
            solo_full_step=True,
            transport=proto.TRANSPORT_BLOB,
            state=GlobalState(state_dir),
            blob_root=str(blob_root),
            blob_url="http://127.0.0.1:29512",
            run_id="runA",
            keep_rounds=1,
        )
        # Seed round 0
        init_blob = proto.init_blob("runA")
        _write_pww(blob_root / init_blob, {"w": torch.zeros(4, dtype=torch.float32)})
        strat.state.initialise_from_file(blob_root / init_blob)
        strat._publish_global(0)

        # Round 1: one fresh (base_round=0) + one stale (base_round=99)
        fresh_name = proto.delta_blob("runA", 0, "gh200")
        stale_name = proto.delta_blob("runA", 99, "stale_site")
        _write_pww(blob_root / fresh_name, {"w": torch.full((4,), 2.0)})
        _write_pww(blob_root / stale_name, {"w": torch.full((4,), 999.0)})

        def make_res(cluster, blob_name, base_round):
            return (
                None,
                FitRes(
                    status=Status(code=Code.OK, message=""),
                    parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                    num_examples=100,
                    metrics={
                        proto.CLUSTER: cluster,
                        proto.DELTA_BLOB: blob_name,
                        proto.BASE_ROUND: base_round,
                        proto.STEPS: 10,
                    },
                ),
            )

        _, metrics = strat.aggregate_fit(
            1,
            [make_res("gh200", fresh_name, 0), make_res("stale_site", stale_name, 99)],
            [],
        )
        assert metrics["clusters_merged"] == 1, metrics
        assert strat._merged_clusters == ["gh200"], strat._merged_clusters
        # Solo fresh contributor with solo_full_step=True and beta=0.0 -> eta=1.0 -> w = 0 + 1.0*2.0 = 2.0
        with strat.state.open_global() as tf:
            assert torch.allclose(tf.get("w", torch.float32), torch.full((4,), 2.0))
        # Foreign run blob MUST survive _prune()
        assert foreign_blob.is_file(), "foreign run blob was deleted by _prune()"

        # Simulate crash between state.merge() and _publish_global(): delete global-r1.pww
        g1 = blob_root / proto.global_blob("runA", 1)
        g1.unlink()
        assert not g1.exists()

        # Resume strategy: initialize_parameters() must republish global-r1.pww
        resumed = FedMom(
            server_learning_rate=0.5,
            server_momentum=0.0,
            transport=proto.TRANSPORT_BLOB,
            state=GlobalState(state_dir),
            blob_root=str(blob_root),
            blob_url="http://127.0.0.1:29512",
            run_id="runA",
        )
        resumed.initialize_parameters(None)
        assert g1.is_file(), "resumed strategy did not republish global-r1.pww"


@check("FedMom clears _last_local_eval when a fit round returns 0 results")
def _():
    strat = FedMom(qsr_h0=100, transport=proto.TRANSPORT_INLINE)
    strat._last_local_eval = (5.0, 2)
    strat.aggregate_fit(1, [], [])
    assert strat._last_local_eval is None


# ---------------------------------------------------------------------------
# 3. HTTP round protocol kind check
# ---------------------------------------------------------------------------


@check("HTTP round protocol rejects late fit payload during evaluate phase")
def _():
    rs = RoundState()
    rs.open(server_round=3, kind="evaluate", config={}, clusters=["gh200"])
    # Late fit reply for same server_round=3 must be rejected
    accepted_fit = rs.submit("gh200", 3, {"kind": "fit", "status": "ok", "num_examples": 10000})
    assert not accepted_fit, "late fit was wrongly accepted during evaluate"
    assert "gh200" not in rs.results
    # Matching evaluate reply must be accepted
    accepted_eval = rs.submit("gh200", 3, {"kind": "evaluate", "status": "ok", "loss": 4.2, "num_examples": 512})
    assert accepted_eval
    assert rs.results["gh200"]["loss"] == 4.2


# ---------------------------------------------------------------------------
# 4. BlobStore & BlobClient: truncated download rejected, activation-ckpt keys stripped
# ---------------------------------------------------------------------------


@check("BlobClient.get rejects truncated HTTP response instead of saving corrupt file")
def _():
    class TruncatingHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"short-body")

    server = socketserver.TCPServer(("127.0.0.1", 0), TruncatingHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            client = BlobClient(f"http://127.0.0.1:{port}", retries=1, timeout=5)
            target = Path(td) / "global.pww"
            failed = False
            try:
                client.get("global.pww", target)
            except BlobTransportError:
                failed = True
            assert failed, "BlobClient.get silently accepted a truncated download"
            assert not target.exists(), "truncated target file was moved into place"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)


@check("delta._named_parameters strips _checkpoint_wrapped_module. for heterogeneous AC")
def _():
    class FakeACWrapper(nn.Module):
        def __init__(self, mod: nn.Module):
            super().__init__()
            self._checkpoint_wrapped_module = mod

    class PlainModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(4, 4, bias=False)

    class WrappedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = FakeACWrapper(nn.Linear(4, 4, bias=False))

    plain = PlainModel()
    wrapped = WrappedModel()
    with torch.no_grad():
        plain.layer.weight.fill_(1.5)
        wrapped.layer._checkpoint_wrapped_module.weight.fill_(2.5)

    with tempfile.TemporaryDirectory() as td:
        ref = Path(td) / "ref.pww"
        delta_path = Path(td) / "delta.pww"
        stream_write_full([plain], ref)
        # Wrapped model must match plain reference keys on both apply and gather
        stream_gather_delta([wrapped], ref, delta_path, base_round=0, cluster="gh200", tokens=64)
        with TensorFile(delta_path) as tf:
            assert tf.keys == ("layer.weight",), tf.keys
            assert torch.allclose(tf.get("layer.weight", torch.float32), torch.ones(4, 4))
        stream_apply_global([wrapped], ref)
        assert torch.allclose(wrapped.layer._checkpoint_wrapped_module.weight, torch.full((4, 4), 1.5))


@check("BlobStore GET works cleanly with open-first fstat path")
def _():
    with tempfile.TemporaryDirectory() as td:
        store = BlobStore(Path(td) / "blobs")
        httpd = make_blob_server(store, host="127.0.0.1", port=0, token="secret")
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        port = httpd.server_address[1]
        try:
            client = BlobClient(f"http://127.0.0.1:{port}", token="secret", retries=1)
            src = Path(td) / "src.bin"
            dst = Path(td) / "dst.bin"
            payload = b"pww-blob-payload" * 1024
            src.write_bytes(payload)
            client.put("test-blob.pww", src)
            n = client.get("test-blob.pww", dst)
            assert n == len(payload)
            assert dst.read_bytes() == payload
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2)


# ---------------------------------------------------------------------------
# 5. ParameterCodec, TensorIO, Planner submit
# ---------------------------------------------------------------------------


@check("ParameterCodec.decode with wire_dtype=bfloat16 preserves incoming float16 arrays")
def _():
    state = {"w": torch.tensor([1.0, -2.5, 3.25, 0.5], dtype=torch.float32)}
    codec = ParameterCodec(
        keys=("w",), shapes=((4,),), dtypes=(torch.float32,), wire_dtype="bfloat16", numel=4,
    )
    # Simulate an incoming float16 numpy array (not uint16 bfloat16 bit-view)
    f16_arr = np.array([1.0, -2.5, 3.25, 0.5], dtype=np.float16)
    decoded = codec.decode([f16_arr])
    assert torch.allclose(decoded["w"], state["w"], atol=1e-3), decoded["w"]


@check("TensorWriter.__exit__ cleans up staging files if close() fails")
def _():
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "out.pww"
        w = TensorWriter(target)
        w.add("x", torch.ones(4))

        def failing_close():
            raise OSError("simulated ENOSPC")

        w.close = failing_close  # type: ignore[method-assign]
        raised = False
        try:
            with w:
                pass
        except OSError:
            raised = True
        assert raised
        assert not target.with_suffix(".pww.data").exists()
        assert not target.with_suffix(".pww.tmp").exists()


@check("plan.submit.can_run_here refuses (central) on non-central HPC login nodes")
def _():
    central = Submission(
        site="(central)", lane_id="(central)", order=-1.0, begin_s=0.0,
        args_verbatim="", command="true", comment="",
    )
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "scripts" / "central_node" / "start_central_services.sh"
        script.parent.mkdir(parents=True)
        script.write_text("#!/bin/sh\ntrue\n")
        ok_lumi, reason = submit_mod.can_run_here(central, root=td, site="lumi")
        assert not ok_lumi, "central submission wrongly allowed on lumi"
        assert "not central" in reason
        ok_central, reason2 = submit_mod.can_run_here(central, root=td, site="central")
        assert ok_central, reason2


@check("GlobalState(wire_dtype=bfloat16) publishes half-size bf16 wire file while keeping fp32 master")
def _():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        state = GlobalState(td_path / "state", storage_dtype=torch.float32, wire_dtype=torch.bfloat16)
        init_path = _write_pww(td_path / "init.pww", {"w": torch.randn(4096, dtype=torch.float32)})
        state.initialise_from_file(init_path)
        assert state.publish_path == state.global_wire_path
        assert state.global_wire_path.stat().st_size < state.global_path.stat().st_size * 0.6

        d_path = _write_pww(td_path / "d.pww", {"w": torch.full((4096,), 0.1, dtype=torch.bfloat16)})
        state.merge([Contribution("gh200", d_path, weight=100, tokens=100, steps=10, base_round=0)])
        with TensorFile(state.global_path) as tf_fp32, TensorFile(state.publish_path) as tf_bf16:
            assert tf_fp32.spec("w")["dtype"] == "float32"
            assert tf_bf16.spec("w")["dtype"] == "bfloat16"
            assert torch.allclose(tf_fp32.get("w"), tf_bf16.get("w", torch.float32), atol=2e-2)


@check("Step 2 int8 quantized delta upload + int8 global-delta download round-trip accurately")
def _():
    from pww.tensorio import apply_delta_file

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        state = GlobalState(
            td_path / "state",
            storage_dtype=torch.float32,
            wire_dtype=torch.bfloat16,
            global_delta_wire=True,
        )
        torch.manual_seed(0)
        w0 = torch.randn(4096, dtype=torch.float32) * 0.02
        norm0 = torch.ones(64, dtype=torch.float32)
        init_path = _write_pww(td_path / "init.pww", {"weight": w0, "norm": norm0})
        state.initialise_from_file(init_path)

        # Client uploads int8-quantized delta (4096-el matrix quantized, 64-el norm kept bf16)
        delta_w = torch.randn(4096, dtype=torch.float32) * 1e-3
        delta_n = torch.full((64,), 5e-4, dtype=torch.float32)
        client_delta = td_path / "client_delta.pww"
        with TensorWriter(client_delta) as tw:
            tw.add_quantized_int8("weight", delta_w)
            tw.add_quantized_int8("norm", delta_n)

        # Verify int8 matrix is ~2x smaller than bf16 and dequantizes accurately
        with TensorFile(client_delta) as tf:
            assert tf.spec("weight")["dtype"] == "int8"
            assert tf.spec("weight")["quant"] == "int8_sym"
            assert tf.spec("norm")["dtype"] == "bfloat16"
            assert torch.allclose(tf.get("weight", torch.float32), delta_w, atol=5e-5)

        # Server merges and emits global-delta-wire.pww (int8_sym)
        r1 = state.merge(
            [Contribution("gh200", client_delta, weight=100, tokens=100, steps=10, base_round=0)],
            server_learning_rate=1.0,
            server_momentum=0.0,
        )
        assert r1 == 1
        assert state.global_delta_path.is_file()
        assert state.global_delta_path.stat().st_size < state.global_wire_path.stat().st_size * 0.65

        # Client reconstructs global-r1 locally from init + global-delta-wire.pww
        reconstructed = td_path / "reconstructed.pww"
        apply_delta_file(init_path, state.global_delta_path, reconstructed, dtype=torch.bfloat16)
        with TensorFile(reconstructed) as tf_rec, TensorFile(state.global_wire_path) as tf_srv:
            assert torch.allclose(
                tf_rec.get("weight", torch.float32),
                tf_srv.get("weight", torch.float32),
                atol=5e-4,
            )
            assert torch.allclose(
                tf_rec.get("norm", torch.float32),
                tf_srv.get("norm", torch.float32),
                atol=5e-3,
            )


@check("Step 3 SparseLoCo 2-bit Top-k: ~50x compression, exact error-feedback conservation, and GlobalState merge")
def _():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        torch.manual_seed(42)
        w0 = torch.randn(256, 256, dtype=torch.float32) * 0.02  # 65,536 params
        norm0 = torch.ones(64, dtype=torch.float32)

        # Verify ~50x compression ratio vs bf16 and exact residual conservation
        raw_delta = torch.randn(256, 256, dtype=torch.float32) * 1e-3
        raw_norm = torch.full((64,), 2e-4, dtype=torch.float32)

        bf16_path = _write_pww(
            td_path / "bf16.pww",
            {"w": raw_delta.to(torch.bfloat16), "n": raw_norm.to(torch.bfloat16)},
        )
        sparse_path = td_path / "sparse.pww"
        with TensorWriter(sparse_path) as tw:
            res_w = tw.add_sparseloco_2bit("w", raw_delta, block=256, k=8)
            res_n = tw.add_sparseloco_2bit("n", raw_norm, block=256, k=8)

        ratio = bf16_path.stat().st_size / sparse_path.stat().st_size
        assert ratio > 35.0, f"expected >35x compression vs bf16, got {ratio:.1f}x"

        with TensorFile(sparse_path) as tf:
            assert tf.spec("w")["quant"] == "sparseloco_2bit"
            assert tf.spec("w")["shape"] == [256, 256]
            assert tf.spec("n")["dtype"] == "bfloat16"
            dec_w = tf.get("w", torch.float32)
            # Conservation: decoded + residual == raw_delta exactly
            assert torch.allclose(dec_w + res_w, raw_delta, atol=1e-6)
            assert torch.allclose(res_n, torch.zeros_like(raw_norm))
            # Density is exactly 8/256 = 3.125%
            nnz = int((dec_w != 0).sum())
            assert nnz == (65536 // 256) * 8, nnz

        # Multi-round error feedback + GlobalState.merge() integration
        state = GlobalState(td_path / "state", storage_dtype=torch.float32, wire_dtype=torch.bfloat16)
        init_path = _write_pww(td_path / "init.pww", {"w": w0, "n": norm0})
        state.initialise_from_file(init_path)

        # Feed sparse delta directly into GlobalState.merge() (transparent decode!)
        r1 = state.merge(
            [Contribution("gh200", sparse_path, weight=100, tokens=100, steps=10, base_round=0)],
            server_learning_rate=1.0,
            server_momentum=0.0,
        )
        assert r1 == 1
        with state.open_global() as tf:
            assert torch.allclose(tf.get("w", torch.float32), w0 + dec_w, atol=1e-5)

        # Also test non-block-aligned tensor shape (e.g. 1030 elements)
        odd = torch.randn(1030, dtype=torch.float32) * 1e-2
        odd_path = td_path / "odd.pww"
        with TensorWriter(odd_path) as tw:
            res_odd = tw.add_sparseloco_2bit("odd", odd, block=256, k=8)
        with TensorFile(odd_path) as tf:
            dec_odd = tf.get("odd", torch.float32)
            assert dec_odd.shape == (1030,)
            assert torch.allclose(dec_odd + res_odd, odd, atol=1e-6)


@check("Tracker adapter supports trackio, wandb, and both backends with graceful kwarg filtering")
def _():
    import types
    from pww.tracker import init_tracker, resolve_tracker

    assert resolve_tracker(enable_wandb=True) == "wandb"
    assert resolve_tracker(enable_trackio=True) == "trackio"
    assert resolve_tracker(enable_wandb=True, enable_trackio=True) == "both"
    assert resolve_tracker("trackio") == "trackio"
    assert resolve_tracker("none") == "none"

    logged: dict[str, list] = {"wandb": [], "trackio": []}
    finished: list[str] = []

    class FakeRun:
        def __init__(self, kind):
            self.kind = kind

        def log(self, payload, step=None):
            logged[self.kind].append((dict(payload), step))

        def finish(self):
            finished.append(self.kind)

    fake_wandb = types.ModuleType("wandb")
    fake_wandb.init = lambda project=None, entity=None, name=None, config=None: FakeRun("wandb")
    fake_wandb.define_metric = lambda *a, **kw: None

    fake_trackio = types.ModuleType("trackio")
    trackio_init_calls = []

    def fake_trackio_init(project=None, name=None, config=None, space_id=None, server_url=None):
        trackio_init_calls.append((project, name, space_id, server_url))
        return FakeRun("trackio")

    fake_trackio.init = fake_trackio_init

    old_w, old_t = sys.modules.get("wandb"), sys.modules.get("trackio")
    sys.modules["wandb"] = fake_wandb
    sys.modules["trackio"] = fake_trackio
    try:
        run = init_tracker(
            backend="both",
            project="pww-test",
            name="agg-1",
            config={"lr": 3e-4},
            server_url="http://127.0.0.1:7860",
        )
        assert run is not None
        assert run.backends == ["wandb", "trackio"], run.backends
        assert trackio_init_calls == [("pww-test", "agg-1", None, "http://127.0.0.1:7860")]
        run.log({"train/loss": 4.2, "train/cum_tokens": 1024}, step=10)
        run.finish()
        assert logged["wandb"] == [({"train/loss": 4.2, "train/cum_tokens": 1024}, 10)]
        assert logged["trackio"] == [({"train/loss": 4.2, "train/cum_tokens": 1024}, 10)]
        assert finished == ["wandb", "trackio"]
    finally:
        if old_w is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = old_w
        if old_t is None:
            sys.modules.pop("trackio", None)
        else:
            sys.modules["trackio"] = old_t


# ---------------------------------------------------------------------------
# 6. Convergence & stability fixes (#1 solo_momentum + warmup, #2 outer clip, #3 inner AdamW)
# ---------------------------------------------------------------------------


@check("Fix #1: solo_momentum=0.0 eliminates 1.9x round-1 overshoot and 10x multi-round amplification")
def _():
    from flwr.common import Code, FitRes, Parameters, Status, ndarrays_to_parameters
    from pww.central.strategy import FedMom

    # Blob transport: 3 consecutive solo rounds with delta=+0.2 each
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        init_path = _write_pww(root / "init.pww", {"w": torch.full((16,), 1.0, dtype=torch.float32)})
        state.initialise_from_file(init_path)
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="solo",
            server_learning_rate=0.7, server_momentum=0.9,
            solo_full_step=True, solo_momentum=0.0,
        )
        for r in range(3):
            dname = proto.delta_blob("solo", r, "gh200")
            _write_pww(blobs / dname, {"w": torch.full((16,), 0.2, dtype=torch.float32)})
            res = FitRes(
                status=Status(code=Code.OK, message=""),
                parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                num_examples=1000,
                metrics={proto.CLUSTER: "gh200", proto.DELTA_BLOB: dname, proto.BASE_ROUND: r, proto.STEPS: 10},
            )
            strategy.aggregate_fit(r + 1, [(None, res)], [])
            with state.open_global() as tf, TensorFile(state.momentum_path) as mf:
                expected = 1.0 + 0.2 * (r + 1)
                got = tf.get("w", torch.float32)
                mom = mf.get("w", torch.float32)
                assert torch.allclose(got, torch.full_like(got, expected), atol=1e-5), (r, got[0], expected)
                # Momentum buffer tracks v_next cleanly so joining sites see no stale v_prev
                assert torch.allclose(mom, got, atol=1e-5)

    # Inline transport: verify same exact adoption (no 1.9x overshoot)
    s_inline = FedMom(
        transport=proto.TRANSPORT_INLINE,
        initial_parameters=ndarrays_to_parameters([np.ones((8,), dtype=np.float32)]),
        server_learning_rate=0.7, server_momentum=0.9,
        solo_full_step=True, solo_momentum=0.0,
    )
    s_inline._global_fp32 = [np.ones((8,), dtype=np.float32)]
    res1 = FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=ndarrays_to_parameters([np.full((8,), 1.2, dtype=np.float32)]),
        num_examples=1000,
        metrics={proto.CLUSTER: "gh200", proto.STEPS: 10},
    )
    s_inline.aggregate_fit(1, [(None, res1)], [])
    assert np.allclose(s_inline._global_fp32[0], 1.2, atol=1e-5), s_inline._global_fp32[0]


@check("Fix #1b: momentum_warmup_rounds runs beta=0 for first N merges then activates Nesterov")
def _():
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        init_path = _write_pww(root / "init.pww", {"w": torch.zeros(8, dtype=torch.float32)})
        state.initialise_from_file(init_path)
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="warm",
            server_learning_rate=0.5, server_momentum=0.9,
            momentum_warmup_rounds=2,
        )
        observed = []
        for r in range(3):
            results = []
            for cid in ("a", "b"):
                dname = proto.delta_blob("warm", r, cid)
                _write_pww(blobs / dname, {"w": torch.full((8,), 1.0, dtype=torch.float32)})
                results.append((None, FitRes(
                    status=Status(code=Code.OK, message=""),
                    parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                    num_examples=500,
                    metrics={proto.CLUSTER: cid, proto.DELTA_BLOB: dname, proto.BASE_ROUND: r, proto.STEPS: 5},
                )))
            strategy.aggregate_fit(r + 1, results, [])
            with state.open_global() as tf:
                observed.append(float(tf.get("w", torch.float32)[0]))

        # Round 1 (merge 0 < 2): beta=0 -> 0 + 0.5*1 = 0.5
        # Round 2 (merge 1 < 2): beta=0 -> 0.5 + 0.5*1 = 1.0 (v_prev stored = 1.0)
        # Round 3 (merge 2 >= 2): beta=0.9 -> v_next = 1.0 + 0.5*1 = 1.5; w_next = 1.5 + 0.9*(1.5 - 1.0) = 1.95
        assert abs(observed[0] - 0.5) < 1e-5, observed
        assert abs(observed[1] - 1.0) < 1e-5, observed
        assert abs(observed[2] - 1.95) < 1e-5, observed


@check("Fix #2: max_outer_rel clips runaway per-tensor outer delta while preserving normal & zero-init tensors")
def _():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        state = GlobalState(root / "state")
        w_big = torch.full((16,), 1.0, dtype=torch.float32)       # ||w|| = 4.0
        w_small = torch.full((16,), 1.0, dtype=torch.float32)     # ||w|| = 4.0
        w_zero = torch.zeros(16, dtype=torch.float32)             # ||w|| = 0.0
        init_path = _write_pww(root / "init.pww", {"big": w_big, "small": w_small, "zero": w_zero})
        state.initialise_from_file(init_path)

        # big delta has norm 12.0 (= 3.0 * ||w||), should clip to 0.5 * 4.0 = 2.0 (element = 0.5)
        # small delta has norm 0.4 (= 0.1 * ||w||), untouched
        # zero tensor delta untouched because w_norm == 0
        d_path = _write_pww(root / "d.pww", {
            "big": torch.full((16,), 3.0, dtype=torch.float32),
            "small": torch.full((16,), 0.1, dtype=torch.float32),
            "zero": torch.full((16,), 0.25, dtype=torch.float32),
        })
        state.merge(
            [Contribution("gh200", d_path, weight=100, tokens=100, steps=10, base_round=0)],
            server_learning_rate=1.0, server_momentum=0.0, max_outer_rel=0.5,
        )
        assert state.last_clipped_tensors == 1, state.last_clipped_tensors
        with state.open_global() as tf:
            assert torch.allclose(tf.get("big", torch.float32), torch.full((16,), 1.5), atol=1e-5)
            assert torch.allclose(tf.get("small", torch.float32), torch.full((16,), 1.1), atol=1e-5)
            assert torch.allclose(tf.get("zero", torch.float32), torch.full((16,), 0.25), atol=1e-5)


@check("Fix #3: FederatedTrainer.decay_inner_momentum decays AdamW exp_avg and preserves exp_avg_sq")
def _():
    import types
    from pww.titan.trainer import FederatedTrainer

    param = torch.nn.Parameter(torch.randn(8, 8))
    opt = torch.optim.AdamW([param], lr=1e-3)
    # Populate AdamW state with one real step
    loss = (param ** 2).sum()
    loss.backward()
    opt.step()

    exp_avg_before = opt.state[param]["exp_avg"].clone()
    exp_avg_sq_before = opt.state[param]["exp_avg_sq"].clone()

    fake_trainer = types.SimpleNamespace(
        job_config=types.SimpleNamespace(
            flower=types.SimpleNamespace(inner_momentum_decay=0.5, rejoin_warmup_steps=0),
        ),
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
        step=0,
    )
    ft = FederatedTrainer(fake_trainer, inner_steps=5)
    n = ft.decay_inner_momentum()
    assert n == 1, n
    assert torch.allclose(opt.state[param]["exp_avg"], exp_avg_before * 0.5, atol=1e-7)
    assert torch.allclose(opt.state[param]["exp_avg_sq"], exp_avg_sq_before, atol=1e-9)

    # factor=0.0 zeroes exp_avg while still preserving exp_avg_sq
    ft.decay_inner_momentum(0.0)
    assert torch.allclose(opt.state[param]["exp_avg"], torch.zeros_like(exp_avg_before))
    assert torch.allclose(opt.state[param]["exp_avg_sq"], exp_avg_sq_before, atol=1e-9)

    # factor=1.0 is a no-op
    assert ft.decay_inner_momentum(1.0) == 0


@check("Fix #3b: rejoin_warmup_steps ramps LR linearly for cold optimizer at global_step > 0")
def _():
    import types
    from pww.titan.trainer import FederatedTrainer

    param = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([param], lr=1.0e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    seen_lrs: list[float] = []

    def fake_train_step(_it):
        seen_lrs.append(float(opt.param_groups[0]["lr"]))
        param.grad = torch.ones_like(param)
        opt.step()
        sched.step()

    fake_trainer = types.SimpleNamespace(
        job_config=types.SimpleNamespace(
            training=types.SimpleNamespace(steps=100),
            metrics=types.SimpleNamespace(log_freq=100),
            darl=types.SimpleNamespace(commit_policy="consumption"),
            flower=types.SimpleNamespace(inner_momentum_decay=1.0, rejoin_warmup_steps=4),
        ),
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched]),
        checkpointer=types.SimpleNamespace(save=lambda *a, **kw: None, _should_save=lambda *a, **kw: False),
        gc_handler=types.SimpleNamespace(run=lambda *a, **kw: None),
        dataloader=None,
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
        train_step=fake_train_step,
        step=50,
        ntokens_seen=0,
    )
    ft = FederatedTrainer(fake_trainer, inner_steps=5)
    ft._started = True  # skip checkpointer.load/hooks
    ft._cluster_total = lambda v: v  # type: ignore[method-assign]
    ft._hardware_metrics = lambda *a, **kw: {}  # type: ignore[method-assign]
    ft.run_inner_phase()

    expected = [0.25e-3, 0.50e-3, 0.75e-3, 1.00e-3, 1.00e-3]
    assert len(seen_lrs) == 5, seen_lrs
    for got, want in zip(seen_lrs, expected):
        assert abs(got - want) < 1e-9, (seen_lrs, expected)


@check("Fix #4: decoupled outer weight decay applies exact (1-wd*H*lr)^R under beta=0.9 and skips 1D tensors")
def _():
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        # 2D matrix (should decay) + 1D RMSNorm scale (must NOT decay)
        init_path = _write_pww(root / "init.pww", {
            "weight": torch.ones((4, 4), dtype=torch.float32),
            "norm": torch.ones((4,), dtype=torch.float32),
        })
        state.initialise_from_file(init_path)
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="owd",
            server_learning_rate=0.7, server_momentum=0.9,
            solo_full_step=False, outer_weight_decay=0.1,
        )
        # 10 rounds of zero gradient (pure weight decay check!) at H=100, lr=3e-4 -> factor = 0.003/round
        for r in range(10):
            results = []
            for cid in ("a", "b"):
                dname = proto.delta_blob("owd", r, cid)
                _write_pww(blobs / dname, {
                    "weight": torch.zeros((4, 4), dtype=torch.float32),
                    "norm": torch.zeros((4,), dtype=torch.float32),
                })
                results.append((None, FitRes(
                    status=Status(code=Code.OK, message=""),
                    parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                    num_examples=1000,
                    metrics={
                        proto.CLUSTER: cid, proto.DELTA_BLOB: dname,
                        proto.BASE_ROUND: r, proto.STEPS: 100, "lr": 3e-4,
                    },
                )))
            strategy.aggregate_fit(r + 1, results, [])

        expected_2d = (1.0 - 0.1 * 100 * 3e-4) ** 10   # 0.97040... (NOT 0.9033 from 7x compounding!)
        with state.open_global() as tf, TensorFile(state.momentum_path) as mf:
            w2d = tf.get("weight", torch.float32)
            w1d = tf.get("norm", torch.float32)
            v2d = mf.get("weight", torch.float32)
            assert torch.allclose(w2d, torch.full_like(w2d, expected_2d), atol=1e-5), (w2d[0, 0], expected_2d)
            assert torch.allclose(v2d, torch.full_like(v2d, expected_2d), atol=1e-5), (v2d[0, 0], expected_2d)
            assert torch.allclose(w1d, torch.ones_like(w1d), atol=1e-6), w1d


@check("Fix #4c: no outer weight decay on a solo round; multi-contributor rounds still decay")
def _():
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.strategy import FedMom

    def result(r, cid):
        dname = proto.delta_blob("solo", r, cid)
        _write_pww(blobs / dname, {"weight": torch.zeros((4, 4), dtype=torch.float32)})
        return (None, FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
            num_examples=1000,
            metrics={proto.CLUSTER: cid, proto.DELTA_BLOB: dname,
                     proto.BASE_ROUND: r, proto.STEPS: 100, "lr": 3e-4},
        ))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(_write_pww(
            root / "init.pww", {"weight": torch.ones((4, 4), dtype=torch.float32)}))
        # Defaults as the v2-28b config runs them: solo_full_step on, solo_momentum 0.
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="solo",
            server_learning_rate=0.7, server_momentum=0.9, outer_weight_decay=0.1,
        )
        # Round 1 seeds _lr_last (decay needs a known lr), with two sites.
        strategy.aggregate_fit(1, [result(0, "a"), result(0, "b")], [])
        with state.open_global() as tf:
            after_multi = float(tf.get("weight", torch.float32)[0, 0])
        assert after_multi < 1.0, after_multi          # multi-site round decays

        # Five solo rounds of zero delta: the weights must not move at all.
        for r in range(1, 6):
            strategy.aggregate_fit(r + 1, [result(r, "a")], [])
        with state.open_global() as tf:
            after_solo = float(tf.get("weight", torch.float32)[0, 0])
        assert abs(after_solo - after_multi) < 1e-6, (after_multi, after_solo)

        # And a two-site round afterwards decays again.
        strategy.aggregate_fit(7, [result(6, "a"), result(6, "b")], [])
        with state.open_global() as tf:
            assert float(tf.get("weight", torch.float32)[0, 0]) < after_solo - 1e-6


@check("Fix #4b:_apply_exclude_1d_weight_decay isolates 1D RMSNorm/bias params and preserves LR schedule")
def _():
    import types
    from pww.titan.train import _apply_exclude_1d_weight_decay

    w2d = torch.nn.Parameter(torch.ones(4, 4))
    w1d = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([w2d, w1d], lr=1e-2, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.5 if s >= 1 else 1.0)
    fake_trainer = types.SimpleNamespace(
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched]),
    )
    n = _apply_exclude_1d_weight_decay(fake_trainer)
    assert n == 1, n
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0

    # Zero-gradient step: 2D decays, 1D stays 1.0, scheduler scales both groups identically
    w2d.grad = torch.zeros_like(w2d)
    w1d.grad = torch.zeros_like(w1d)
    opt.step()
    sched.step()
    assert float(w2d[0, 0]) < 1.0, w2d[0, 0]
    assert abs(float(w1d[0]) - 1.0) < 1e-7, w1d[0]
    assert abs(opt.param_groups[0]["lr"] - 5e-3) < 1e-9
    assert abs(opt.param_groups[1]["lr"] - 5e-3) < 1e-9


@check("Fix #4c: v2 aggregator YAML configs parse cleanly through central.server.build_parser")
def _():
    from pww.central.server import build_parser
    from pww.config import apply_config_file

    repo = Path(__file__).resolve().parents[1]
    for name in ("central_aggregator_twosite_v2.yaml", "central_aggregator_dclt_v2.yaml"):
        cfg_path = repo / "configs" / name
        args = apply_config_file(build_parser(), argv=["--config", str(cfg_path)])
        assert args.transport == "blob"
        assert args.protocol == "http"
        assert args.global_wire_dtype == "int8_delta"
        assert args.solo_momentum == 0.0
        assert args.momentum_warmup_rounds == 3
        assert args.max_outer_rel == 0.5
        assert args.outer_weight_decay == 0.1
        assert args.dynamic_balance is True
        assert args.balance_max == 12
        assert args.min_site_batch == 64
        assert args.target_tokens == 0
        assert args.tracker == "trackio"


@check("Dynamic per-round grad_accum balancing adapts to live sites (GH200 + Frontier + solo) and updates loss_fn")
def _():
    import types
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.httpround import HttpClientManager, RoundState
    from pww.central.strategy import FedMom
    from pww.titan.trainer import FederatedTrainer
    from torchtitan.components.loss import RescaleAccumulatedLoss

    repo = Path(__file__).resolve().parents[1]
    reg = repo / "configs" / "site_throughput.env"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        init_path = _write_pww(root / "init.pww", {"w": torch.ones((4, 4))})
        state.initialise_from_file(init_path)

        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="dyn",
            dynamic_balance=True, balance_max=8, throughput_registry=reg,
        )
        # Verify priors loaded Frontier & GH200 from site_throughput.env
        assert "frontier" in strategy._site_step_priors
        assert "gh200" in strategy._site_step_priors

        # 1. Solo GH200 -> accum=1 (no unnecessary accumulation while solo)
        mgr1 = HttpClientManager()
        mgr1.touch("gh200")
        ins1 = strategy.configure_fit(1, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE), mgr1)
        assert len(ins1) == 1 and ins1[0][1].config[proto.GRAD_ACCUM] == 1

        # 2. Snellius joins GH200 -> GH200 (~0.166s) vs Snellius (~0.356s) -> GH200=2x, Snellius=1x
        mgr_sn = HttpClientManager()
        mgr_sn.touch("gh200")
        mgr_sn.touch("snellius")
        ins_sn = strategy.configure_fit(2, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE), mgr_sn)
        by_sn = {p.cid: fi.config for p, fi in ins_sn}
        assert by_sn["snellius"][proto.GRAD_ACCUM] == 1, by_sn
        assert by_sn["gh200"][proto.GRAD_ACCUM] == 2, by_sn

        # 3. Frontier joins GH200 -> GH200 (~0.166s) vs Frontier (~1.609s) -> capped at balance_max=8
        mgr2 = HttpClientManager()
        mgr2.touch("gh200")
        mgr2.touch("frontier")
        ins2 = strategy.configure_fit(3, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE), mgr2)
        by_cid = {p.cid: fi.config for p, fi in ins2}
        assert by_cid["frontier"][proto.GRAD_ACCUM] == 1, by_cid
        assert by_cid["gh200"][proto.GRAD_ACCUM] == 8, by_cid

        # 4. RoundState serves distinct per-cluster configs cleanly
        rs = RoundState()
        rs.open(3, "fit", by_cid["gh200"], ["gh200", "frontier"], per_cluster_configs=by_cid)
        assert rs.configs["gh200"][proto.GRAD_ACCUM] == 8
        assert rs.configs["frontier"][proto.GRAD_ACCUM] == 1

        # 5. Live measurement updates step_s normalized by previous grad_accum
        res_gh = FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
            num_examples=1000,
            metrics={proto.CLUSTER: "gh200", proto.STEPS: 100, "seconds": 320.0, proto.GRAD_ACCUM: 8},
        )
        res_fr = FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
            num_examples=1000,
            metrics={proto.CLUSTER: "frontier", proto.STEPS: 100, "seconds": 160.0, proto.GRAD_ACCUM: 1},
        )
        strategy._observe_fit_results([(types.SimpleNamespace(cid="gh200"), res_gh),
                                       (types.SimpleNamespace(cid="frontier"), res_fr)])
        # gh200 base_step_s = (320/100)/8 = 0.40s, frontier = 1.60s -> ratio = 4x
        ins3 = strategy.configure_fit(4, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE), mgr2)
        by_cid3 = {p.cid: fi.config for p, fi in ins3}
        assert by_cid3["gh200"][proto.GRAD_ACCUM] == 4, by_cid3
        assert by_cid3["frontier"][proto.GRAD_ACCUM] == 1, by_cid3

    # 6. FederatedTrainer.set_grad_accum updates both trainer & RescaleAccumulatedLoss
    loss_fn = RescaleAccumulatedLoss(lambda x, y: x.sum(), 1)
    fake_trainer = types.SimpleNamespace(
        job_config=types.SimpleNamespace(),
        gradient_accumulation_steps=1,
        loss_fn=loss_fn,
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
    )
    ft = FederatedTrainer(fake_trainer, inner_steps=5)
    assert ft.set_grad_accum(6) == 6
    assert fake_trainer.gradient_accumulation_steps == 6
    assert loss_fn.accumulation_steps == 6
    assert abs(float(loss_fn(torch.tensor([12.0]), None)) - 2.0) < 1e-6


@check("Mixed torch.compile (_orig_mod.) and eager/AC sites emit identical canonical tensor keys")
def _():
    import torch.nn as nn
    from pww.delta import _named_parameters, canonical_param_key
    from pww.titan.params import keys_to_load, owned_tensors, unloaded_keys

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.w(x)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleDict({"0": TinyBlock(), "1": TinyBlock()})

    eager = TinyModel()
    compiled = TinyModel()
    # Mirror TorchTitan's per-block torch.compile + selective AC wrapping.
    compiled.layers["0"] = torch.compile(compiled.layers["0"])
    compiled.layers["1"] = torch.compile(compiled.layers["1"])

    assert canonical_param_key("layers.0._orig_mod._checkpoint_wrapped_module.w.weight") == "layers.0.w.weight"
    eager_blob_keys = [k for k, _ in _named_parameters([eager])]
    comp_blob_keys = [k for k, _ in _named_parameters([compiled])]
    assert eager_blob_keys == comp_blob_keys == ["layers.0.w.weight", "layers.1.w.weight"], (
        eager_blob_keys,
        comp_blob_keys,
    )
    assert set(owned_tensors(eager)) == set(owned_tensors(compiled))
    assert keys_to_load(eager) == keys_to_load(compiled) == ["layers.0.w.weight", "layers.1.w.weight"]
    assert unloaded_keys(compiled, set(eager_blob_keys)) == []
    assert unloaded_keys(eager, set(comp_blob_keys)) == []


@check("HTTP server stops cleanly after final merge+eval when all clusters report EXHAUSTED=True")
def _():
    import time, types
    from flwr.common import FitRes, Parameters, Status, Code
    from pww.central.globalstate import GlobalState
    from pww.central.httpround import HttpClientManager, RoundState, run_rounds
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        init_path = _write_pww(root / "init.pww", {"w": torch.ones((4, 4))})
        state.initialise_from_file(init_path)

        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="exh",
        )
        # Case 1: Only 1 of 2 exhausted -> all_exhausted must be False
        ok = Status(code=Code.OK, message="")
        p_empty = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
        r_a = FitRes(status=ok, parameters=p_empty, num_examples=0, metrics={proto.CLUSTER: "a", proto.EXHAUSTED: True})
        r_b = FitRes(status=ok, parameters=p_empty, num_examples=0, metrics={proto.CLUSTER: "b", proto.EXHAUSTED: False})
        strategy.aggregate_fit(1, [(types.SimpleNamespace(cid="a"), r_a), (types.SimpleNamespace(cid="b"), r_b)], [])
        assert strategy.all_exhausted is False

        # Case 2: All exhausted, but with a failure -> all_exhausted must be False
        strategy.aggregate_fit(2, [(types.SimpleNamespace(cid="a"), r_a)], [RuntimeError("timeout")])
        assert strategy.all_exhausted is False

        # Case 3: run_rounds stops after round 1 (out of 5) once all live clusters report EXHAUSTED=True
        mgr = HttpClientManager()
        mgr.touch("a")
        rs = RoundState()
        rounds_seen = []

        def fake_driver():
            # Wait for round 1 fit, reply exhausted=True, then reply evaluate
            for _ in range(200):
                with rs.lock:
                    if rs.server_round == 1 and rs.kind == "fit":
                        rounds_seen.append((rs.server_round, rs.kind))
                        rs.results["a"] = {
                            "num_examples": 0,
                            "metrics": {proto.CLUSTER: "a", proto.EXHAUSTED: True},
                        }
                        rs.lock.notify_all()
                        break
                time.sleep(0.01)
            for _ in range(200):
                with rs.lock:
                    if rs.server_round == 1 and rs.kind == "evaluate":
                        rounds_seen.append((rs.server_round, rs.kind))
                        rs.results["a"] = {"loss": 4.5, "num_examples": 100, "metrics": {proto.CLUSTER: "a"}}
                        rs.lock.notify_all()
                        break
                time.sleep(0.01)

        t = threading.Thread(target=fake_driver, daemon=True)
        t.start()
        run_rounds(strategy, mgr, rs, num_rounds=5, round_timeout=5.0, min_clients=1)
        t.join(timeout=2.0)
        assert strategy.all_exhausted is True
        assert rs.finished is True
        assert rounds_seen == [(1, "fit"), (1, "evaluate")], rounds_seen


@check("Validation dataloader rewinds before every validate() call for centralized and DCLT evals")
def _():
    import types
    from torch.utils.data import IterableDataset
    from torchdata.stateful_dataloader import StatefulDataLoader
    from pww.titan.trainer import reset_validation_dataloader
    from pww.titan.wandb_metrics import install_metric_hooks

    class DummyHFDataset(IterableDataset):
        def __init__(self):
            self._sample_idx = 0
            self._token_buffer = []

        def __iter__(self):
            while self._sample_idx < 50:
                self._token_buffer.append(self._sample_idx)
                v = self._sample_idx
                self._sample_idx += 1
                yield torch.tensor([v])

    ds = DummyHFDataset()
    dl = StatefulDataLoader(ds, batch_size=2)
    seen_batches = []

    class DummyValidator:
        def __init__(self, loader):
            self.validation_dataloader = loader

        def validate(self, model_parts, step):
            batch_vals = []
            for i, batch in enumerate(self.validation_dataloader):
                if i >= 2:
                    break
                batch_vals.append(batch.tolist())
            seen_batches.append(batch_vals)

    val = DummyValidator(dl)
    # Direct helper rewind check
    val.validate([], 1)
    assert ds._sample_idx > 0 and len(ds._token_buffer) > 0
    reset_validation_dataloader(val)
    assert ds._sample_idx == 0 and ds._token_buffer == []

    # Hooked via install_metric_hooks (covers centralized + federated runs)
    seen_batches.clear()
    fake_proc = types.SimpleNamespace(
        logger=None,
        log=lambda *a, **kw: None,
        log_validation=lambda *a, **kw: None,
        ntokens_since_last_log=0,
    )
    fake_trainer = types.SimpleNamespace(metrics_processor=fake_proc, validator=val)
    install_metric_hooks(fake_trainer)
    val.validate([], 100)  # endpoint_eval
    val.validate([], 100)  # global_eval
    val.validate([], 200)  # next round
    assert len(seen_batches) == 3
    assert seen_batches[0] == seen_batches[1] == seen_batches[2] == [[[0], [1]], [[2], [3]]], seen_batches


@check("Minimum site batch floor enforces solo batch >= min_site_batch and composes with dynamic_balance")
def _():
    import types
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.globalstate import GlobalState
    from pww.central.httpround import HttpClientManager
    from pww.central.strategy import FedMom

    reg = Path(__file__).resolve().parents[1] / "configs" / "site_throughput.env"
    p_empty = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(_write_pww(root / "init.pww", {"w": torch.ones((4, 4))}))
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="floor",
            dynamic_balance=True, balance_max=8, min_site_batch=64,
            throughput_registry=reg,
        )
        # Solo GH200 (base_batch=8) -> 8x (64 seqs); solo Snellius (32) -> 2x; solo Frontier (64) -> 1x
        for site, want in [("gh200", 8), ("snellius", 2), ("frontier", 1)]:
            mgr = HttpClientManager()
            mgr.touch(site)
            ins = strategy.configure_fit(1, p_empty, mgr)
            assert ins[0][1].config[proto.GRAD_ACCUM] == want, (site, ins[0][1].config)

        # Multi-site GH200 + Snellius: GH200 floor=8 (1.328s) > Snellius floor=2 (0.712s) -> Snellius=4x!
        mgr2 = HttpClientManager()
        mgr2.touch("gh200")
        mgr2.touch("snellius")
        ins2 = strategy.configure_fit(2, p_empty, mgr2)
        by_cid = {p.cid: fi.config[proto.GRAD_ACCUM] for p, fi in ins2}
        assert by_cid == {"gh200": 8, "snellius": 4}, by_cid

        # Unlisted site learns base_batch live from fit metrics (16 seqs/step -> floor 4x for 64)
        ok = Status(code=Code.OK, message="")
        res_new = FitRes(
            status=ok, parameters=p_empty, num_examples=16 * 2048 * 10,
            metrics={
                proto.CLUSTER: "newbox", proto.STEPS: 10, proto.SEQ_LEN: 2048,
                proto.TOKENS: 16 * 2048 * 10, proto.GRAD_ACCUM: 1, "seconds": 5.0,
            },
        )
        strategy._observe_fit_results([(types.SimpleNamespace(cid="newbox"), res_new)])
        mgr3 = HttpClientManager()
        mgr3.touch("newbox")
        ins3 = strategy.configure_fit(3, p_empty, mgr3)
        assert ins3[0][1].config[proto.GRAD_ACCUM] == 4, ins3[0][1].config


@check("Token-triggered WSD linear cooldown holds 1.0x until 80%, decays linearly to 0.01x, and stops cleanly")
def _():
    import types
    from flwr.common import Parameters
    from pww.central.globalstate import Contribution, GlobalState
    from pww.central.httpround import HttpClientManager
    from pww.central.strategy import FedMom
    from pww.titan.trainer import FederatedTrainer

    p_empty = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(_write_pww(root / "init.pww", {"w": torch.ones((4, 4))}))
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="wsd",
            target_tokens=1000, wsd_decay_fraction=0.2, wsd_min_lr_factor=0.01,
        )
        mgr = HttpClientManager()
        mgr.touch("a")

        # 0% and 80% of target_tokens -> stable plateau lr_mult == 1.0
        state.total_tokens = 0
        assert abs(strategy.configure_fit(1, p_empty, mgr)[0][1].config[proto.LR_MULT] - 1.0) < 1e-6
        state.total_tokens = 800
        assert abs(strategy.configure_fit(2, p_empty, mgr)[0][1].config[proto.LR_MULT] - 1.0) < 1e-6

        # 90% (midpoint of last-20% cooldown) -> linear midpoint 0.505
        state.total_tokens = 900
        assert abs(strategy.configure_fit(3, p_empty, mgr)[0][1].config[proto.LR_MULT] - 0.505) < 1e-6

        # 100% -> 0.01, and the budget is spent: no further training is dispatched
        state.total_tokens = 1000
        assert abs(strategy._wsd_lr_multiplier_at(1000) - 0.01) < 1e-6
        assert strategy.target_tokens_reached and strategy.configure_fit(4, p_empty, mgr) == []

        # Per-step interpolation: with no previous round known, end == start ...
        state.total_tokens = 800
        cfg = strategy.configure_fit(5, p_empty, mgr)[0][1].config
        assert abs(cfg[proto.LR_MULT_END] - 1.0) < 1e-6, cfg
        # ... and once a 100-token round was merged, end is predicted one round ahead.
        strategy._last_round_tokens = 100
        cfg = strategy.configure_fit(6, p_empty, mgr)[0][1].config
        assert abs(cfg[proto.LR_MULT] - 1.0) < 1e-6 and abs(cfg[proto.LR_MULT_END] - 0.505) < 1e-6, cfg
        state.total_tokens = 950  # prediction overshoots the target -> clamps at min factor
        cfg = strategy.configure_fit(7, p_empty, mgr)[0][1].config
        assert abs(cfg[proto.LR_MULT] - 0.2575) < 1e-6 and abs(cfg[proto.LR_MULT_END] - 0.01) < 1e-6, cfg

    # Client-side FederatedTrainer applies warmup * token_lr_mult cleanly across param groups
    p1 = torch.nn.Parameter(torch.ones((4, 4)))
    opt = torch.optim.AdamW([{"params": [p1], "lr": 4.5e-4}], lr=4.5e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.001)  # would decay early!
    fake_trainer = types.SimpleNamespace(
        job_config=types.SimpleNamespace(lr_scheduler=types.SimpleNamespace(warmup_steps=10)),
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched]),
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
    )
    ft = FederatedTrainer(fake_trainer, inner_steps=5)
    ft.set_token_lr_mult(1.0)
    ft._apply_token_lr_mult(step=5)    # mid-warmup -> 0.5 * 4.5e-4
    assert abs(opt.param_groups[0]["lr"] - 2.25e-4) < 1e-9, opt.param_groups[0]["lr"]
    ft._apply_token_lr_mult(step=5000) # past step-based decay -> still 1.0 * 4.5e-4!
    assert abs(opt.param_groups[0]["lr"] - 4.5e-4) < 1e-9, opt.param_groups[0]["lr"]
    ft.set_token_lr_mult(0.505)
    ft._apply_token_lr_mult(step=5000)
    assert abs(opt.param_groups[0]["lr"] - 4.5e-4 * 0.505) < 1e-9, opt.param_groups[0]["lr"]

    # Within a round the client walks linearly from start toward the predicted end.
    ft.set_token_lr_mult(1.0, 0.505)
    mults = [ft._round_lr_mult(i) for i in range(5)]  # inner_steps=5
    want = [1.0 - 0.495 * i / 5 for i in range(5)]
    assert all(abs(a - b) < 1e-9 for a, b in zip(mults, want)), mults
    ft._apply_token_lr_mult(step=5000, mult=mults[4])
    assert abs(opt.param_groups[0]["lr"] - 4.5e-4 * want[4]) < 1e-9, opt.param_groups[0]["lr"]
    ft.set_token_lr_mult(0.3)  # no end given -> flat round
    assert ft._round_lr_mult(0) == ft._round_lr_mult(4) == 0.3


@check("Audit fixes: floor-only never lowers a site's accum; target reached stops dispatch (also after resume); applied LR is reported")
def _():
    import types
    from flwr.common import Code, FitRes, Parameters, Status
    from pww.central.globalstate import GlobalState
    from pww.central.httpround import HttpClientManager
    from pww.central.strategy import FedMom
    from pww.titan.trainer import FederatedTrainer

    reg = Path(__file__).resolve().parents[1] / "configs" / "site_throughput.env"
    p_empty = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
    ok = Status(code=Code.OK, message="")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(_write_pww(root / "init.pww", {"w": torch.ones((4, 4))}))
        # Floor only (no dynamic balance): Snellius runs its own accum=4 (128 seqs/step),
        # floor 64 needs only 2x -> the server must NOT send 2 and halve its batch.
        strategy = FedMom(
            transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
            blob_url="http://127.0.0.1:9999", run_id="floor-only",
            dynamic_balance=False, min_site_batch=64, throughput_registry=reg,
        )
        res = FitRes(status=ok, parameters=p_empty, num_examples=128 * 2048 * 10, metrics={
            proto.CLUSTER: "snellius", proto.STEPS: 10, proto.SEQ_LEN: 2048,
            proto.TOKENS: 128 * 2048 * 10, proto.GRAD_ACCUM: 4, "seconds": 14.0})
        strategy._observe_fit_results([(types.SimpleNamespace(cid="snellius"), res)])
        mgr = HttpClientManager()
        mgr.touch("snellius")
        mgr.touch("gh200")
        by_cid = {c.cid: fi.config for c, fi in strategy.configure_fit(1, p_empty, mgr)}
        assert proto.GRAD_ACCUM not in by_cid["snellius"], by_cid["snellius"]
        assert by_cid["gh200"][proto.GRAD_ACCUM] == 8, by_cid["gh200"]   # 8 seqs -> raised to 8x

        # Target reached: no dispatch, and a fresh strategy over the same persisted
        # state (= a resumed server) knows it without another merge.
        tgt = FedMom(transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                     blob_url="http://127.0.0.1:9999", run_id="tgt", target_tokens=1000)
        state.total_tokens = 999
        assert not tgt.target_tokens_reached and tgt.configure_fit(1, p_empty, mgr)
        state.total_tokens = 1000
        resumed = FedMom(transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                         blob_url="http://127.0.0.1:9999", run_id="tgt", target_tokens=1000)
        assert resumed.target_tokens_reached and resumed.configure_fit(2, p_empty, mgr) == []

    # Reported LR follows the override, not the scheduler that rewrites param_groups.
    p1 = torch.nn.Parameter(torch.ones((4, 4)))
    opt = torch.optim.AdamW([{"params": [p1], "lr": 6e-4}], lr=6e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.001)
    fake_trainer = types.SimpleNamespace(
        job_config=types.SimpleNamespace(lr_scheduler=types.SimpleNamespace(warmup_steps=0)),
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched]),
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
    )
    ft = FederatedTrainer(fake_trainer, inner_steps=5)
    ft.set_token_lr_mult(0.5, 0.5)
    ft._apply_token_lr_mult(step=10, mult=0.5)
    sched.step()  # scheduler rewrites param_groups after the optimizer step
    assert abs(ft._current_lr() - 3e-4) < 1e-12, ft._current_lr()
    ft.set_token_lr_mult(None)
    assert abs(ft._current_lr() - opt.param_groups[0]["lr"]) < 1e-12


@check("Eval schedule: token/round triggers, final merge always, single fastest site, QSR ignores it")
def _():
    import types
    from flwr.common import Parameters
    from pww.central.globalstate import GlobalState
    from pww.central.httpround import HttpClientManager
    from pww.central.strategy import FedMom

    reg = Path(__file__).resolve().parents[1] / "configs" / "site_throughput.env"
    p_empty = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(_write_pww(root / "init.pww", {"w": torch.ones((4, 4))}))

        def make(**kw):
            st = FedMom(transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                        blob_url="http://127.0.0.1:9999", run_id="ev",
                        throughput_registry=reg, **kw)
            return st

        mgr = HttpClientManager()
        mgr.touch("snellius")
        mgr.touch("gh200")

        # Default (no schedule): every merge, every site.
        st = make()
        state.round, state.total_tokens = 1, 10
        assert len(st.configure_evaluate(1, p_empty, mgr)) == 2

        # Token schedule: 100-token interval.
        st = make(eval_every_tokens=100, num_rounds=50)
        due = []
        for r, toks in enumerate([40, 80, 120, 160, 199, 205, 330], start=1):
            state.round, state.total_tokens = r, toks
            due.append(bool(st.configure_evaluate(r, p_empty, mgr)))
        assert due == [False, False, True, False, False, True, True], due
        # Same merge twice (a round that merged nothing) is not re-scored.
        assert st.configure_evaluate(8, p_empty, mgr) == []
        # Single site, and it is the fastest: Snellius 89.8 seq/s > GH200 48.2 seq/s.
        state.round, state.total_tokens = 9, 420
        ins = st.configure_evaluate(9, p_empty, mgr)
        assert [c.cid for c, _ in ins] == ["snellius"], [c.cid for c, _ in ins]
        # Final merge is always scored: last configured round, or all sites exhausted.
        state.round, state.total_tokens = 10, 430
        assert st.configure_evaluate(50, p_empty, mgr)
        state.round, state.total_tokens = 11, 440
        st.all_exhausted = True
        assert st.configure_evaluate(11, p_empty, mgr)
        st.all_exhausted = False

        # Round schedule combines with tokens (either triggers).
        st = make(eval_every_rounds=3)
        hits = []
        for r in range(12, 18):
            state.round, state.total_tokens = r, 1000 + r
            hits.append(bool(st.configure_evaluate(r, p_empty, mgr)))
        assert hits == [True, False, False, True, False, False], hits

        # QSR/Jensen needs every round scored: the schedule is ignored.
        st = make(eval_every_tokens=10**9, qsr_h0=100)
        state.round, state.total_tokens = 20, 5
        assert len(st.configure_evaluate(20, p_empty, mgr)) == 2


@check("Standing lanes: round server GET /run (active/finished, token), lane_probe codes, GlobalState instance_id persists")
def _():
    import importlib.util
    import threading
    from http.server import ThreadingHTTPServer
    from pww.central.globalstate import GlobalState
    from pww.central.httpround import HttpClientManager, RoundState, make_handler

    spec = importlib.util.spec_from_file_location(
        "lane_probe", Path(__file__).resolve().parents[1] / "src" / "pww" / "lane_probe.py")
    lp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lp)

    with tempfile.TemporaryDirectory() as td:
        # instance_id: minted once, persisted, identical after a resume; new state -> new id.
        st = GlobalState(Path(td) / "state")
        st.initialise_from_file(_write_pww(Path(td) / "init.pww", {"w": torch.ones((2, 2))}))
        first = st.instance_id
        assert first and GlobalState(Path(td) / "state").instance_id == first
        assert GlobalState(Path(td) / "other").instance_id != first

    state = RoundState()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
        "tok", HttpClientManager(), state, lambda: {"run_id": "pww:abc"}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        code, body = lp.probe(url, "tok", use_proxy=False, timeout=5)
        assert code == lp.ACTIVE and body["run_id"] == "pww:abc", (code, body)
        code, _ = lp.probe(url, "wrong", use_proxy=False, timeout=5)
        assert code == lp.REFUSED, code
        state.finished = True
        code, body = lp.probe(url, "tok", use_proxy=False, timeout=5)
        assert code == lp.IDLE and body["state"] == "finished", (code, body)
    finally:
        httpd.shutdown()
    code, body = lp.probe("http://127.0.0.1:9", "tok", use_proxy=False, timeout=2)
    assert code == lp.IDLE and body["state"] == "unreachable", (code, body)


if __name__ == "__main__":
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)
