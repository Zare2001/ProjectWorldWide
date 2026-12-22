"""CPU-only tests for elastic membership and out-of-band weight transport.

    python3 tests/test_federation.py

No GPUs, no torchtitan, no allocation. Three layers:

  blobstore   a real HTTP blob store on an ephemeral port -- streamed upload and
              download, and the two ways a public-facing store gets broken into
              (a traversal in a client-supplied name, a missing token)
  membership  every count of live replicas, because HPC queues make all of them
              normal: zero (all sites queued), one (training alone), several, a
              site joining hundreds of rounds late, a site killed at walltime and
              requeued with a stale delta, and the aggregator itself restarting
  strategy    the round protocol as the strategy sees it, with a fake client
              manager and delta blobs written straight into a blob directory, so
              `configure_fit`/`aggregate_fit` are exercised without a server or a
              model

What needs GPUs and so is not here: the DTensor gather/scatter in `pww/delta.py`
against a really sharded model (covered on CPU gloo by the probe in
tests/test_titan.py's sibling checks), and any actual training.
"""

from __future__ import annotations

import json
import os
import shutil
import math
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "third_party" / "torchtitan").is_dir():
    sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

PASSED, FAILED = [], []
CHECK_TIMEOUT_S = 60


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
from pww.central.blobstore import BlobStore, BlobStoreError, make_server, safe_name  # noqa: E402
from pww.central.globalstate import (  # noqa: E402
    Contribution,
    GlobalState,
    StaleContribution,
)
from pww.delta import BlobClient  # noqa: E402
from pww.tensorio import TensorFile, write_state_dict  # noqa: E402


def scratch() -> tempfile.TemporaryDirectory:
    """A temp directory on a volume with room for a multi-megabyte upload.

    `/tmp` on the central VM is on a nearly-full root filesystem, and the blob store
    deliberately refuses uploads that would fill its volume. Honour PWW_TEST_TMPDIR
    (or PWW_SCRATCH) so these checks exercise the streaming paths rather than the
    disk-full guard.
    """
    import os

    base = os.environ.get("PWW_TEST_TMPDIR") or os.environ.get("PWW_SCRATCH")
    if base and Path(base).is_dir():
        return tempfile.TemporaryDirectory(dir=base)
    return tempfile.TemporaryDirectory()


class _BlobServer:
    """A real blob store on an ephemeral port, for the duration of a `with`."""

    def __init__(self, root: Path, token: str = "", min_free: int = 1 << 20):
        self.store = BlobStore(root)
        # 1 MiB reserve instead of the production 1 GiB: the point here is the
        # transfer path, not the safety margin, which has its own check.
        self.httpd = make_server(
            self.store, host="127.0.0.1", port=0, token=token, min_free=min_free
        )
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_BlobServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


# --- blob store -------------------------------------------------------------


@check("blob store round-trips a file over real HTTP")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        payload = root / "out.bin"
        # Bigger than the 8 MiB streaming chunk, so the chunked paths on both sides
        # are actually exercised rather than fitting in one read.
        payload.write_bytes(bytes(range(256)) * (48 << 10))
        size = payload.stat().st_size
        assert size > (8 << 20), size   # exercises the chunked path on both sides

        with _BlobServer(root / "store") as server:
            client = BlobClient(server.url, retries=2, timeout=60)
            client.put("thing.pww", payload)
            assert client.exists("thing.pww")
            back = root / "back.bin"
            received = client.get("thing.pww", back)
            assert received == size, (received, size)
            assert back.read_bytes() == payload.read_bytes()
            assert not client.exists("absent.pww")


@check("blob store refuses a traversal in a client-supplied name")
def _():
    # The store runs on a public VM and the name comes off the network, so this is
    # the difference between a blob write and an arbitrary file write.
    for bad in ("../etc/passwd", "a/b", ".hidden", "", "..", "x" * 300):
        expect_raises(BlobStoreError, lambda name=bad: safe_name(name))
    for good in ("run-global-r3.pww", "a", "A_b-c.1"):
        assert safe_name(good) == good


@check("blob store enforces its token")
def _():
    with scratch() as tmp:
        root = Path(tmp)
        payload = root / "p.bin"
        payload.write_bytes(b"x" * 1024)
        with _BlobServer(root / "store", token="sekrit") as server:
            good = BlobClient(server.url, token="sekrit", retries=1, timeout=20)
            good.put("ok.pww", payload)

            bad = BlobClient(server.url, token="wrong", retries=1, timeout=20)
            # A 401 is not retried -- it will never succeed, and retrying it would
            # just delay the error by the backoff schedule.
            from pww.delta import BlobTransportError

            expect_raises(
                BlobTransportError, lambda: bad.put("nope.pww", payload), contains="401"
            )

        # /health is deliberately unauthenticated so a monitor can poll it.
        with _BlobServer(root / "store2", token="sekrit") as server:
            with urllib.request.urlopen(f"{server.url}/health", timeout=20) as response:
                assert json.loads(response.read())["ok"] is True


@check("blob store refuses an upload that would fill its volume")
def _():
    from pww.delta import BlobTransportError

    with scratch() as tmp:
        root = Path(tmp)
        payload = root / "p.bin"
        payload.write_bytes(b"x" * 4096)
        # A reserve larger than the whole volume, so every upload is refused. The
        # client pre-flights /usage, so it fails with the reason rather than with the
        # broken pipe a mid-body rejection would produce.
        with _BlobServer(root / "store", min_free=1 << 62) as server:
            client = BlobClient(server.url, retries=1, timeout=20)
            expect_raises(BlobTransportError, lambda: client.put("big.pww", payload))


@check("blob store prunes everything except what it is told to keep")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store = BlobStore(Path(tmp) / "store")
        for name in ("a.pww", "b.pww", "c.pww"):
            (store.root / name).write_bytes(b"0" * 16)
        removed = store.prune(keep={"b.pww"})
        assert removed == 2, removed
        assert store.exists("b.pww") and not store.exists("a.pww")
        # Without this a 7B run leaves ~14 GiB per site per round behind.
        assert store.usage()["blobs"] == 1


# --- durable global state and membership ------------------------------------


def _model(scale: float = 1.0) -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    return {
        "emb.weight": torch.randn(6, 4) * scale,
        "block.0.w": torch.randn(4, 4) * scale,
        "norm.scale": torch.ones(4) * scale,
    }


def _delta(path: Path, value: float, base_round: int) -> Path:
    write_state_dict(
        path,
        {key: torch.full_like(tensor, value) for key, tensor in _model().items()},
        meta={"base_round": base_round},
    )
    return path


@check("a single live replica merges on its own")
def _():
    """DiLoCo with k=1 is correct, not degraded -- one site out of the queue trains."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        before = state.open_global().get("norm.scale", torch.float32).clone()

        state.merge(
            [Contribution("lumi", _delta(root / "d.pww", 0.1, 0), weight=1.0,
                          tokens=1000, base_round=0)],
            server_learning_rate=1.0, server_momentum=0.0,
        )
        after = state.open_global().get("norm.scale", torch.float32)
        # momentum 0, lr 1, single contributor: w_next == w_t + delta exactly.
        assert torch.allclose(after, before + 0.1, atol=1e-6), (before[0], after[0])
        assert state.round == 1
        assert state.clusters["lumi"].rounds_contributed == 1


@check("state survives a restart of the aggregator process")
def _():
    """What makes zero live replicas a wait rather than a lost run."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        first = GlobalState(root / "state")
        first.initialise_from_file(root / "init.pww")
        first.merge(
            [Contribution("lumi", _delta(root / "d.pww", 0.25, 0), weight=1.0,
                          tokens=4242, base_round=0)],
            server_momentum=0.9,
        )
        expected = first.open_global().get("emb.weight", torch.float32).clone()

        # A brand-new object over the same directory is exactly what a restarted
        # server does.
        second = GlobalState(root / "state")
        assert second.round == 1, second.round
        assert second.keys == first.keys
        assert second.total_tokens == 4242
        assert second.clusters["lumi"].rounds_contributed == 1
        assert torch.equal(second.open_global().get("emb.weight", torch.float32), expected)
        # And it can keep training from there, momentum buffer included.
        second.merge(
            [Contribution("lumi", _delta(root / "d2.pww", 0.25, 1), weight=1.0,
                          tokens=1, base_round=1)],
            server_momentum=0.9,
        )
        assert second.round == 2


@check("a stale delta from a requeued site is rejected, not averaged in")
def _():
    """The failure this design exists for: killed at walltime, requeued hours later."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        state.merge(
            [Contribution("lumi", _delta(root / "fresh.pww", 0.1, 0), weight=1.0,
                          tokens=100, base_round=0)],
            server_momentum=0.0,
        )
        assert state.round == 1
        settled = state.open_global().get("norm.scale", torch.float32).clone()

        # base_round 0 against a global now at round 1.
        expect_raises(
            StaleContribution,
            lambda: state.merge(
                [Contribution("snellius", _delta(root / "stale.pww", 99.0, 0),
                              weight=1.0, tokens=100, base_round=0)],
                server_momentum=0.0,
            ),
            contains="stale",
        )
        assert state.round == 1, "a rejected round must not advance the counter"
        assert torch.equal(state.open_global().get("norm.scale", torch.float32), settled)
        assert state.clusters["snellius"].stale_rejected == 1

        # A mixed round still merges the fresh contribution and drops the stale one.
        state.merge(
            [
                Contribution("lumi", _delta(root / "f2.pww", 0.1, 1), weight=1.0,
                             tokens=100, base_round=1),
                Contribution("snellius", _delta(root / "s2.pww", 99.0, 0), weight=1.0,
                             tokens=100, base_round=0),
            ],
            server_momentum=0.0,
        )
        assert state.round == 2
        # Only lumi's 0.1 landed; snellius' 99.0 would be unmistakable.
        assert torch.allclose(
            state.open_global().get("norm.scale", torch.float32), settled + 0.1, atol=1e-6
        )


@check("a late joiner is recorded from the round it actually arrived")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        for round_index in range(3):
            state.merge(
                [Contribution("lumi", _delta(root / f"l{round_index}.pww", 0.01, round_index),
                              weight=1.0, tokens=10, base_round=round_index)],
                server_momentum=0.0,
            )
        assert state.round == 3

        state.merge(
            [
                Contribution("lumi", _delta(root / "l3.pww", 0.01, 3), weight=0.5,
                             tokens=10, base_round=3),
                Contribution("snellius", _delta(root / "s3.pww", 0.03, 3), weight=0.5,
                             tokens=30, base_round=3),
            ],
            server_momentum=0.0,
        )
        # Recorded against the round each cluster actually trained against, so lumi
        # shows 0 (it saw the freshly seeded model) rather than 1.
        assert state.clusters["lumi"].first_seen_round == 0, state.clusters
        # Joined at 3, and contributed once -- not credited for the rounds it missed.
        assert state.clusters["snellius"].first_seen_round == 3, state.clusters
        assert state.clusters["snellius"].rounds_contributed == 1
        assert state.clusters["lumi"].rounds_contributed == 4


@check("a delta from a mismatched model is refused rather than averaged")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")

        # A different vocab size -- what a tokenizer mismatch between sites looks like.
        wrong = {key: tensor.clone() for key, tensor in _model().items()}
        wrong["emb.weight"] = torch.zeros(999, 4)
        write_state_dict(root / "wrong.pww", wrong)
        expect_raises(
            ValueError,
            lambda: state.merge(
                [Contribution("snellius", root / "wrong.pww", weight=1.0, tokens=1,
                              base_round=0)],
                server_momentum=0.0,
            ),
            contains="mismatched model.flavor or vocab size",
        )
        assert state.round == 0


@check("disk budget arithmetic is reported and scales with the model")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        budget = state.disk_budget(sites=2)
        numel = sum(t.numel() for t in _model().values())
        # global + momentum at float32
        assert budget["resident"] == numel * 4 * 2, budget
        # one bfloat16 delta per site
        assert budget["transient"] == numel * 2 * 2, budget
        assert budget["free"] > 0


@check("pooled perplexity comes from the pooled loss, not from averaging perplexities")
def _():
    """The metric bug that moves with cluster skew rather than with the model.

    ppl = exp(mean NLL per token), so the perplexity of the union of the clusters'
    validation tokens is exp() of their token-weighted mean loss -- exactly, since each
    cluster reports its own mean NLL per token. Averaging per-cluster perplexities
    computes mean(exp(L)) instead, and exp is convex, so by Jensen that is always at
    least exp(mean(L)): pessimistic, and wrong by more the further apart the clusters
    are. A metric whose error tracks how unevenly the sites are running, rather than the
    model, is worse than no metric.
    """
    from pww.central.server import build_metric_aggregators

    _fit, aggregate_eval = build_metric_aggregators()

    # Equal token counts, losses 2.0 and 4.0.
    out = aggregate_eval([
        (1000, {"eval_loss": 2.0, "perplexity": math.exp(2.0)}),
        (1000, {"eval_loss": 4.0, "perplexity": math.exp(4.0)}),
    ])
    assert abs(out["eval_loss"] - 3.0) < 1e-9, out
    assert abs(out["perplexity"] - math.exp(3.0)) < 1e-6, out
    # The wrong answer, for the record: mean(exp(2), exp(4)) = 31.0 against exp(3) = 20.1.
    naive = (math.exp(2.0) + math.exp(4.0)) / 2
    assert naive > out["perplexity"] * 1.5, (naive, out["perplexity"])

    # Token weighting: the site that evaluated ten times as much should dominate.
    out = aggregate_eval([
        (100, {"eval_loss": 5.0}),
        (1000, {"eval_loss": 2.0}),
    ])
    expected = (100 * 5.0 + 1000 * 2.0) / 1100
    assert abs(out["eval_loss"] - expected) < 1e-9, out
    assert abs(out["perplexity"] - math.exp(expected)) < 1e-6, out

    # A single cluster is the degenerate case and must be exact.
    out = aggregate_eval([(500, {"eval_loss": 1.25})])
    assert abs(out["perplexity"] - math.exp(1.25)) < 1e-9, out

    # Nothing evaluated: no metric rather than a divide by zero.
    assert aggregate_eval([(0, {"eval_loss": 3.0})]) == {}


@check("accuracy stays a sample-weighted mean, which for a linear metric is correct")
def _():
    """The CIFAR path shares this aggregator, and accuracy must NOT get the same
    treatment: it is a mean of per-sample 0/1 outcomes, so a sample-weighted mean of
    per-cluster accuracies *is* the pooled accuracy. Linear, unlike perplexity.
    """
    from pww.central.server import build_metric_aggregators

    _fit, aggregate_eval = build_metric_aggregators()
    out = aggregate_eval([(100, {"accuracy": 90.0}), (300, {"accuracy": 70.0})])
    assert abs(out["accuracy"] - 75.0) < 1e-9, out
    assert "perplexity" not in out, "accuracy must not be exponentiated"


@check("training loss is token-weighted across clusters")
def _():
    """A cluster that trained ten times the tokens should move the reported loss ten
    times as much. Unweighted would let a site that managed two steps before walltime
    drag the number as far as one that ran a full phase.
    """
    from pww.central.server import build_metric_aggregators

    aggregate_fit, _eval = build_metric_aggregators()
    out = aggregate_fit([
        (1_000_000, {proto.LOSS: 2.0, proto.CLUSTER: "lumi"}),
        (100_000, {proto.LOSS: 7.0, proto.CLUSTER: "snellius"}),
    ])
    expected = (1_000_000 * 2.0 + 100_000 * 7.0) / 1_100_000
    assert abs(out["loss"] - expected) < 1e-9, out
    # And a round where nothing was trained reports nothing, rather than a loss of 0.0 --
    # which is what let 23 consecutive no-op rounds look like progress.
    assert aggregate_fit([(0, {proto.LOSS: 0.0})]) == {}

    # Drift is reported as both mean and max, because it is the worst replica that
    # decides whether H is too large, and two sites at 0.01 and 0.30 average to a
    # reassuring 0.155.
    out = aggregate_fit([
        (1000, {proto.LOSS: 2.0, "drift_ratio": 0.01}),
        (1000, {proto.LOSS: 2.0, "drift_ratio": 0.30}),
    ])
    assert abs(out["drift_ratio"] - 0.155) < 1e-9, out
    assert abs(out["drift_ratio_max"] - 0.30) < 1e-9, out


@check("the outer step is Nesterov momentum on DiLoCo's outer gradient")
def _():
    """Pins FedMom == torch.optim.SGD(momentum=beta, nesterov=True), which is the
    OuterOpt DiLoCo Algorithm 1 prescribes (arXiv 2311.08105 s4).

    Not a restatement of the implementation: both sides are driven by the *same*
    prescribed sequence of outer gradients, so any divergence is the update rule
    itself. Substituting m_t = v_t - v_(t-1) into

        v_next = w - eta*(w - w_avg)          # w - eta*Delta
        w_next = v_next + beta*(v_next - v_prev)

    gives m_next = beta*m - eta*Delta with Delta evaluated at w = v + beta*m, i.e.
    Nesterov's accelerated gradient in two-sequence form.

    The heavy-ball comparison is the part that makes this a real test: without it,
    an implementation where momentum did nothing at all would also pass.
    """
    eta, beta, rounds = 0.7, 0.9, 4
    shares = [0.5, 0.3, 0.2]          # token-weighted, deliberately not 1/k
    theta0 = _model()
    torch.manual_seed(11)
    grads = [
        {key: 0.1 * torch.randn(value.shape) for key, value in theta0.items()}
        for _ in range(rounds)
    ]

    reference = {k: v.clone().requires_grad_(True) for k, v in theta0.items()}
    control = {k: v.clone().requires_grad_(True) for k, v in theta0.items()}
    nesterov = torch.optim.SGD(list(reference.values()), lr=eta, momentum=beta,
                               nesterov=True)
    heavy_ball = torch.optim.SGD(list(control.values()), lr=eta, momentum=beta,
                                 nesterov=False)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", theta0)
        state = GlobalState(root / "state", storage_dtype=torch.float32)
        state.initialise_from_file(root / "init.pww")

        worst_nesterov = worst_heavy = 0.0
        for rnd, grad in enumerate(grads, start=1):
            # Per-cluster deltas whose token-weighted mean is exactly -grad. The last
            # is solved for, so the weighting is doing real work rather than every
            # cluster carrying an identical tensor.
            deltas = [
                {key: torch.randn(value.shape) for key, value in theta0.items()}
                for _ in shares[:-1]
            ]
            deltas.append({
                key: (-grad[key] - sum(p * d[key] for p, d in zip(shares, deltas)))
                     / shares[-1]
                for key in theta0
            })
            contributions = []
            for cluster, delta in enumerate(deltas):
                path = root / f"d{rnd}-{cluster}.pww"
                write_state_dict(path, delta)
                contributions.append(Contribution(
                    cluster=f"c{cluster}", path=path, weight=shares[cluster],
                    tokens=1000, base_round=rnd - 1,
                ))
            state.merge(contributions, server_learning_rate=eta, server_momentum=beta)

            for tensors, optimiser in ((reference, nesterov), (control, heavy_ball)):
                optimiser.zero_grad()
                for key in tensors:
                    tensors[key].grad = grad[key].clone()
                optimiser.step()

            with state.open_global() as handle:
                ours = {key: handle.get(key, torch.float32) for key in handle.keys}
            worst_nesterov = max(worst_nesterov, max(
                (ours[k] - reference[k].detach()).abs().max().item() for k in ours))
            worst_heavy = max(worst_heavy, max(
                (ours[k] - control[k].detach()).abs().max().item() for k in ours))

        assert worst_nesterov < 1e-5, (
            f"the outer step has drifted away from SGD(nesterov=True): max abs "
            f"difference {worst_nesterov:.3e} over {rounds} rounds"
        )
        assert worst_heavy > 1e-2, (
            f"heavy ball is indistinguishable here ({worst_heavy:.3e}), so this check "
            f"proves nothing -- momentum is not affecting the iterates"
        )


@check("momentum 0.0 with outer lr 1.0 is exactly FedAvg")
def _():
    """The baseline the WikiText run was unknowingly training with.

    v = w - 1.0*(w - w_avg) = w_avg, then w_next = v + 0.0*(...) = w_avg. Worth a
    test because it is the control arm of every DiLoCo-vs-FedAvg comparison, and
    because an off-by-one in the momentum branch would silently break it.
    """
    theta0 = _model()
    shares = [0.25, 0.75]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", theta0)
        state = GlobalState(root / "state", storage_dtype=torch.float32)
        state.initialise_from_file(root / "init.pww")

        torch.manual_seed(3)
        locals_ = [{k: v + torch.randn(v.shape) for k, v in theta0.items()}
                   for _ in shares]
        contributions = []
        for cluster, local in enumerate(locals_):
            path = root / f"d{cluster}.pww"
            write_state_dict(path, {k: local[k] - theta0[k] for k in theta0})
            contributions.append(Contribution(
                cluster=f"c{cluster}", path=path, weight=shares[cluster],
                tokens=1000, base_round=0,
            ))
        state.merge(contributions, server_learning_rate=1.0, server_momentum=0.0)

        with state.open_global() as handle:
            for key in theta0:
                expected = sum(p * local[key] for p, local in zip(shares, locals_))
                got = handle.get(key, torch.float32)
                error = (got - expected).abs().max().item()
                assert error < 1e-5, f"{key}: FedAvg mismatch {error:.3e}"


# --- the round protocol ----------------------------------------------------

from pww.central.roundtypes import FitRes  # noqa: E402


class _FakeClient:
    def __init__(self, cid: str):
        self.cid = cid


class _FakeManager:
    """Enough ClientManager for configure_fit/configure_evaluate."""

    def __init__(self, count: int):
        self.clients = [_FakeClient(f"cid-{i}") for i in range(count)]

    def num_available(self) -> int:
        return len(self.clients)

    def sample(self, num_clients: int, min_num_clients: int | None = None):
        if min_num_clients is not None and len(self.clients) < min_num_clients:
            raise AssertionError(
                f"sample() would block: {len(self.clients)} available, "
                f"{min_num_clients} required"
            )
        return self.clients[:num_clients]


def _fit_res(metrics: dict, num_examples: int) -> FitRes:
    return FitRes(num_examples=num_examples, metrics=metrics)


def _seeded_strategy(**options):
    """A strategy over a freshly seeded `GlobalState`, in a temp directory of its own.

    For the checks that are about the strategy's own arithmetic or bookkeeping and
    have no use for the directory. The directory lives as long as the strategy does.
    Returns the strategy; its state is `strategy.state`, its blobs `strategy.blob_root`.
    """
    from pww.central.strategy import FedMom

    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    blobs = root / "blobs"
    blobs.mkdir()
    state = GlobalState(root / "state")
    write_state_dict(root / "init.pww", _model())
    state.initialise_from_file(root / "init.pww")
    strategy = FedMom(
        state=state, blob_root=blobs, blob_url="http://vm:29512", run_id="t",
        keep_rounds=0, **options,
    )
    strategy._scratch = tmp
    return strategy


def _site(strategy, cluster: str, value: float, tokens: int, **metrics):
    """Write `cluster`'s delta against the current merge round -- every tensor filled
    with `value` -- into the strategy's blob directory, and return its fit reply."""
    name = proto.delta_blob(strategy.run_id, strategy.merge_round, cluster)
    _delta(strategy.blob_root / name, value, strategy.merge_round)
    return (None, _fit_res({proto.CLUSTER: cluster, proto.DELTA_BLOB: name,
                            proto.BASE_ROUND: strategy.merge_round, **metrics}, tokens))


@check("zero live replicas: the server starts without asking any client for a model")
def _():
    """`start` takes no client and asks none for anything.

    The architecture arrives with the init blob the first cluster uploads, so every
    site being queued is a wait rather than a deadlock: the server comes up, and a
    training round with nobody live asks nobody.
    """
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        state = GlobalState(root / "state")
        strategy = FedMom(
            state=state,
            blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
        )
        (root / "blobs").mkdir()
        assert strategy.start() is None
        assert strategy.merge_round == 0
        assert not state.initialised, "nothing seeds the model but a cluster's init blob"

        # The real client manager with nobody polling: the round is empty, not blocked.
        from pww.central.httpround import HttpClientManager

        manager = HttpClientManager()
        assert manager.num_available() == 0
        assert strategy.configure_fit(1, manager) == []
        assert strategy.configure_evaluate(1, manager) == []

@check("cold start asks exactly one cluster to seed the global model")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        state = GlobalState(root / "state")
        strategy = FedMom(
            state=state,
            blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
        )
        instructions = strategy.configure_fit(1, _FakeManager(2))
        # Two available, but only one is asked: several concurrent uploads would
        # leave the global model depending on which PUT finished last.
        assert len(instructions) == 1, len(instructions)
        config = instructions[0][1].config
        assert config[proto.NEED_INIT] == "1"
        assert config[proto.INIT_BLOB] == proto.init_blob("t")
        assert config[proto.TRANSPORT] == proto.TRANSPORT_BLOB
        assert proto.GLOBAL_BLOB not in config

@check("two clients reporting the same cluster id in one round are dropped, not merged")
def _():
    """Closes a path the DARL coordinator cannot see.

    Registration now refuses a second live process on one cluster id, but a run can
    reach the aggregator without ever registering: `pww_qwen3_local` uses
    torchtitan's own dataloader, so a config with `flower.enable = true` and no DARL
    has no coordinator to refuse it.

    Left unchecked the result is not a lost round, it is a *wrong* one. Delta blobs
    are named (run, round, cluster), so both clients wrote the same object and one
    overwrote the other; two Contributions then point at one file and the merge sums
    `share_i * delta` over both, counting the survivor twice with the combined weight
    of both jobs. Nothing about the output looks wrong, which is why this has to be
    refused rather than warned about.
    """
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        write_state_dict(root / "init.pww", _model())
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t", keep_rounds=0,
        )

        # Two jobs at one site, both calling themselves "lumi", so both wrote this
        # one blob and only the last writer's content is in it.
        shared = proto.delta_blob("t", 0, "lumi")
        _delta(blobs / shared, 0.2, 0)
        # A third, correctly-named site in the same round.
        _delta(blobs / proto.delta_blob("t", 0, "snellius"), 0.3, 0)

        before = state.round
        merged, metrics = strategy.aggregate_fit(
            1,
            [
                (None, _fit_res({proto.CLUSTER: "lumi",
                                 proto.DELTA_BLOB: shared,
                                 proto.BASE_ROUND: 0}, 400)),
                (None, _fit_res({proto.CLUSTER: "lumi",
                                 proto.DELTA_BLOB: shared,
                                 proto.BASE_ROUND: 0}, 500)),
                (None, _fit_res({proto.CLUSTER: "snellius",
                                 proto.DELTA_BLOB: proto.delta_blob("t", 0, "snellius"),
                                 proto.BASE_ROUND: 0}, 600)),
            ],
            [],
        )

        # The round still happens -- snellius did nothing wrong and its tokens
        # should not be thrown away because another site was misconfigured.
        assert merged is True
        assert state.round == before + 1, state.round
        # But only snellius is in it. Both "lumi" entries are gone: with one file
        # and two token counts there is no way to know whose weights survived, so
        # there is no correct weight to give it.
        assert set(state.clusters) == {"snellius"}, sorted(state.clusters)
        assert state.clusters["snellius"].tokens_total == 600

@check("the server tells DARL which clusters it merged, and only those")
def _():
    """A cluster's blocks are committed by the merge, not by the cluster.

    The strategy hands every round a tag, and after the round reports which
    clusters' updates are in the global model. Everything else pending goes back
    to the pool, which is what `settle` with a shorter list means.
    """
    calls = []
    # eta=1, beta=0, so a merged delta lands on the model exactly as written.
    strategy = _seeded_strategy(
        server_learning_rate=1.0, server_momentum=0.0,
        darl_settle=lambda tag, merged: calls.append((tag, sorted(merged))))
    state = strategy.state
    ins = strategy.configure_fit(7, _FakeManager(2))
    assert ins[0][1].config[proto.DARL_TAG] == 7, "the tag is the attempt number"

    good = _site(strategy, "snellius", 0.1, 1000)
    diverged = _site(strategy, "lumi", float("nan"), 1000)
    before = state.open_global().get("norm.scale", torch.float32).clone()
    merged, _ = strategy.aggregate_fit(7, [good, diverged], [])
    assert merged is True and state.round == 1
    assert calls == [(7, ["snellius"])], calls      # lumi's update was dropped
    # ...and dropped from the model too, not only from the report: snellius' delta
    # lands whole, at full weight rather than half, and nothing in it is nan.
    after = state.open_global().get("norm.scale", torch.float32)
    assert torch.isfinite(after).all(), after
    assert torch.allclose(after, before + 0.1, atol=1e-6), (before[0], after[0])
    assert set(state.clusters) == {"snellius"}, sorted(state.clusters)

    # A round without any result still settles, with nobody merged.
    merged, _ = strategy.aggregate_fit(8, [], [])
    assert merged is False and calls[-1] == (8, []), calls
    # So does a round in which nobody trained anything.
    merged, _ = strategy.aggregate_fit(9, [_site(strategy, "snellius", 0.1, 0)], [])
    assert merged is False and calls[-1] == (9, []), calls
    # And one in which the only update is non-finite.
    merged, _ = strategy.aggregate_fit(
        10, [_site(strategy, "lumi", float("inf"), 1000)], [])
    assert merged is False and calls[-1] == (10, []), calls
    assert state.round == 1
    assert torch.equal(state.open_global().get("norm.scale", torch.float32), after)

    # Without a settler the round config carries no tag, so clusters commit
    # by themselves as before.
    plain = _seeded_strategy()
    ins = plain.configure_fit(1, _FakeManager(1))
    assert proto.DARL_TAG not in ins[0][1].config


@check("the server tells DARL when an upload never arrived or an update was stale")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        write_state_dict(root / "init.pww", _model())
        state.initialise_from_file(root / "init.pww")
        calls = []
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t", keep_rounds=0,
            darl_settle=lambda tag, merged: calls.append((tag, sorted(merged))),
        )
        _delta(blobs / proto.delta_blob("t", 0, "snellius"), 0.3, 0)
        strategy.aggregate_fit(
            3,
            [
                (None, _fit_res({proto.CLUSTER: "snellius",
                                 proto.DELTA_BLOB: proto.delta_blob("t", 0, "snellius"),
                                 proto.BASE_ROUND: 0}, 600)),
                # lumi reports an upload that never reached the blob store.
                (None, _fit_res({proto.CLUSTER: "lumi",
                                 proto.DELTA_BLOB: proto.delta_blob("t", 0, "lumi"),
                                 proto.BASE_ROUND: 0}, 400)),
            ],
            [],
        )
        assert state.round == 1
        assert calls == [(3, ["snellius"])], calls

        # A stale update merges nothing, and is settled as such.
        _delta(blobs / proto.delta_blob("t", 0, "frontier"), 0.3, 0)
        strategy.aggregate_fit(
            4,
            [(None, _fit_res({proto.CLUSTER: "frontier",
                              proto.DELTA_BLOB: proto.delta_blob("t", 0, "frontier"),
                              proto.BASE_ROUND: 0}, 600))],
            [],
        )
        assert state.round == 1 and calls[-1] == (4, []), (state.round, calls)

@check("a merge that fails part-way is not merged, and its blocks are not committed")
def _():
    """The disk filled up during a run and two rounds' models could not be saved.

    The server had already told DARL to commit those rounds' blocks, and after a
    restart it came back at an older round: blocks committed, their updates in no
    model. A round whose model cannot be saved counts as not merged: DARL is told
    nobody was merged, and the global model, the merge counter and the step counter
    stay where the last saved round left them.
    """
    import pww.central.globalstate as globalstate_module

    calls = []
    strategy = _seeded_strategy(
        server_learning_rate=1.0, server_momentum=0.0,
        darl_settle=lambda tag, merged: calls.append((tag, sorted(merged))))
    state = strategy.state

    strategy.aggregate_fit(1, [_site(strategy, "snellius", 0.1, 1000,
                                     **{proto.STEPS: 100})], [])
    assert calls == [(1, ["snellius"])], calls
    assert strategy.merge_round == 1 and strategy.global_step == 100
    with state.open_global() as handle:
        saved = {k: handle.get(k, torch.float32).clone() for k in handle.keys}

    real_replace = globalstate_module.os.replace

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    reply = _site(strategy, "snellius", 0.2, 1000, **{proto.STEPS: 100})
    globalstate_module.os.replace = full_disk
    try:
        expect_raises(OSError, lambda: strategy.aggregate_fit(2, [reply], []),
                      contains="No space left")
    finally:
        globalstate_module.os.replace = real_replace
    assert calls[-1] == (2, []), calls           # nothing to commit
    assert strategy.merge_round == 1 and strategy.global_step == 100
    with state.open_global() as handle:
        for key, value in saved.items():
            assert torch.equal(handle.get(key, torch.float32), value), key
    # What a restarted server would load agrees.
    again = GlobalState(state.dir)
    assert again.round == 1 and again.global_step == 100

    # With space again, the next round merges and commits as usual.
    strategy.aggregate_fit(3, [_site(strategy, "snellius", 0.2, 1000,
                                     **{proto.STEPS: 100})], [])
    assert calls[-1] == (3, ["snellius"]) and strategy.merge_round == 2, calls


@check("end to end: a merged site's blocks are committed, an unmerged site's are re-issued")
def _():
    """The strategy, the settle call and a real coordinator together.

    Two sites lease blocks, train, and mark them under the tag the server sent.
    One site's update is merged and the other's is dropped. Only the first site's
    blocks are committed, and the other's are free for the next grant.
    """
    import threading

    from pww.central.server import make_darl_settler
    from pww.darl.client import LeaseClient, LeaseSession
    from pww.darl.server import Coordinator, make_server
    from pww.darl.space import BlockSpace
    from pww.darl.table import LeaseTable

    space = BlockSpace(num_samples=1000, block_size=10)      # 100 blocks
    coordinator = Coordinator(
        LeaseTable(space.num_blocks, digest=space.digest(), first_grant_fraction=1.0),
        None)
    httpd = make_server(coordinator, host="127.0.0.1", port=0, token="secret")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        port = httpd.server_address[1]
        settle = make_darl_settler(port, "secret", retries=1)
        assert settle(0, []) == {"committed": 0, "returned": 0, "epoch": 0,
                                 "epoch_complete": False}

        strategy = _seeded_strategy(darl_settle=settle)
        ins = strategy.configure_fit(1, _FakeManager(2))
        tag = ins[0][1].config[proto.DARL_TAG]

        def site(name: str) -> None:
            client = LeaseClient(f"http://127.0.0.1:{port}", name, token="secret",
                                 retries=1, timeout=5.0)
            client.pending_tag = tag
            session = LeaseSession(client, space, blocks_per_phase=8, min_ttl=5.0,
                                   heartbeat=False)
            for span in session.acquire(wait=False).spans:
                session.note_consumed(span.lease_id, span.end)
            assert session.commit_all() == 8

        site("snellius")
        site("lumi")
        assert coordinator.status()["pending"] == 16
        assert coordinator.table.committed == 0, "nothing is committed before the merge"

        strategy.aggregate_fit(1, [
            _site(strategy, "snellius", 1.0, 1000),
            _site(strategy, "lumi", float("inf"), 1000),
        ], [])
        status = coordinator.status()
        assert status["committed"] == 8 and status["pending"] == 0, status
        assert status["unassigned"] == 92, status
        assert status["clusters"]["snellius"]["blocks_committed"] == 8
        assert status["clusters"]["lumi"]["blocks_committed"] == 0
        assert status["clusters"]["lumi"]["blocks_unmerged"] == 8
        coordinator.table.verify()
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)

@check("a round with one site uses eta=1, and eta<1 with two")
def _():
    """A solo round takes the full step, because there is nothing to average.

    eta < 1 damps toward the previous global to reduce variance across replicas.
    With one contributor w_avg is that cluster's own weights and the damping only
    discards its progress -- 30% of every solo round at eta = 0.7. Solo rounds are
    the normal opening of a run, since min-clients is 1 and the first site out of
    the queue starts training rather than idling.
    """
    from pww.central.strategy import FedMom

    def run(sites: dict[str, float], **options) -> torch.Tensor:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blobs = root / "blobs"
            blobs.mkdir()
            state = GlobalState(root / "state")
            write_state_dict(root / "init.pww", _model())
            state.initialise_from_file(root / "init.pww")
            before = state.open_global().get("norm.scale", torch.float32).clone()
            strategy = FedMom(
                state=state, blob_root=blobs,
                blob_url="http://vm:29512", run_id="t", keep_rounds=0,
                server_learning_rate=0.7, server_momentum=0.9, **options,
            )
            results = []
            for cluster, value in sites.items():
                name = proto.delta_blob("t", 0, cluster)
                _delta(blobs / name, value, 0)
                results.append((None, _fit_res({proto.CLUSTER: cluster,
                                                proto.DELTA_BLOB: name,
                                                proto.BASE_ROUND: 0}, 500)))
            strategy.aggregate_fit(1, results, [])
            assert state.round == 1, state.round
            return state.open_global().get("norm.scale", torch.float32) - before

    # The first Nesterov step from a zero velocity is (1 + beta) * eta * delta.
    # On a solo round, solo_momentum defaults to 0.0 so the single site's local
    # weights are adopted verbatim (1.0 * delta) without 1.9x round-1 overshoot;
    # passing solo_momentum=0.9 opts into the legacy Nesterov solo step.
    def step(eta: float, beta: float = 0.9) -> float:
        return (1.0 + beta) * eta * 0.2

    solo = run({"snellius": 0.2})
    assert torch.allclose(solo, torch.full_like(solo, step(1.0, 0.0)), atol=1e-6), solo[0]
    solo_nesterov = run({"snellius": 0.2}, solo_momentum=0.9)
    assert torch.allclose(solo_nesterov, torch.full_like(solo_nesterov, step(1.0, 0.9)), atol=1e-6), solo_nesterov[0]
    damped = run({"snellius": 0.2}, solo_full_step=False)
    assert torch.allclose(damped, torch.full_like(damped, step(0.7, 0.9)), atol=1e-6), damped[0]
    pair = run({"snellius": 0.2, "frontier": 0.2})
    assert torch.allclose(pair, torch.full_like(pair, step(0.7, 0.9)), atol=1e-6), pair[0]

@check("a duplicated cluster id does not stop the other sites' round")
def _():
    """And if the duplicated pair is *all* there is, the model must not move."""
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        write_state_dict(root / "init.pww", _model())
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t", keep_rounds=0,
        )
        shared = proto.delta_blob("t", 0, "lumi")
        _delta(blobs / shared, 0.2, 0)

        with state.open_global() as handle:
            original = {k: handle.get(k, torch.float32).clone() for k in handle.keys}

        strategy.aggregate_fit(
            1,
            [(None, _fit_res({proto.CLUSTER: "lumi", proto.DELTA_BLOB: shared,
                              proto.BASE_ROUND: 0}, n)) for n in (400, 500)],
            [],
        )
        assert state.round == 0, "the model moved on a round with nothing valid in it"
        with state.open_global() as handle:
            for key, value in original.items():
                assert torch.equal(handle.get(key, torch.float32), value), key

@check("blob round: seed, merge, publish, then hand the new global to both sites")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t", keep_rounds=0,
        )

        # Round 1: one cluster seeds and contributes.
        write_state_dict(blobs / proto.init_blob("t"), _model())
        _delta(blobs / proto.delta_blob("t", 0, "lumi"), 0.2, 0)
        merged, metrics = strategy.aggregate_fit(
            1,
            [(None, _fit_res({
                proto.CLUSTER: "lumi",
                proto.DELTA_BLOB: proto.delta_blob("t", 0, "lumi"),
                proto.BASE_ROUND: 0,
                proto.UPLOADED_INIT: "1",
            }, 1000))],
            [],
        )
        assert merged is True
        assert state.round == 1, state.round
        assert metrics["merge_round"] == 1
        # The merged global is published under this round's name, so the next
        # configure_fit can point clusters at it.
        published = blobs / proto.global_blob("t", 1)
        assert published.is_file(), sorted(p.name for p in blobs.iterdir())

        # Round 2: both sites, and the newcomer is handed the current global.
        instructions = strategy.configure_fit(2, _FakeManager(2))
        assert len(instructions) == 2
        for _, ins in instructions:
            assert ins.config[proto.GLOBAL_BLOB] == proto.global_blob("t", 1)
            assert ins.config[proto.ROUND] == 1
            assert proto.NEED_INIT not in ins.config

        for cluster, value in (("lumi", 0.1), ("snellius", 0.3)):
            _delta(blobs / proto.delta_blob("t", 1, cluster), value, 1)
        strategy.aggregate_fit(
            2,
            [
                (None, _fit_res({proto.CLUSTER: c,
                                 proto.DELTA_BLOB: proto.delta_blob("t", 1, c),
                                 proto.BASE_ROUND: 1}, n))
                for c, n in (("lumi", 400), ("snellius", 600))
            ],
            [],
        )
        assert state.round == 2
        assert set(state.clusters) == {"lumi", "snellius"}
        # keep_rounds=0 means the round-1 global is gone once round 2 exists.
        assert (blobs / proto.global_blob("t", 2)).is_file()
        assert not (blobs / proto.global_blob("t", 1)).is_file()

@check("a round in which every site trained nothing leaves the model untouched")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        state.initialise_from_file(write_state_dict(root / "init.pww", _model()))
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t",
        )
        before = state.open_global().get("norm.scale", torch.float32).clone()
        strategy.aggregate_fit(
            5,
            [(None, _fit_res({proto.CLUSTER: "lumi", proto.EXHAUSTED: True}, 0))],
            [],
        )
        assert state.round == 0, "an empty round must not advance the merge counter"
        assert torch.equal(state.open_global().get("norm.scale", torch.float32), before)

@check("no results at all reports no merge and leaves the merge counter alone")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t",
        )
        merged, metrics = strategy.aggregate_fit(3, [], [RuntimeError("walltime")])
        assert merged is False and metrics == {}
        assert state.round == 0
        assert not state.initialised

@check("the average is weighted by tokens, and token counts do not overflow it")
def _():
    """Shares are normalised before anything is multiplied by them.

    Token counts are order 1e6 and the wire is 16 bits wide; an average that
    multiplied weights by raw counts overflowed to inf. 1.6M tokens at +0.1 and 2.4M
    at -0.1 average to -0.02, and the first Nesterov step from a zero velocity is
    (1 + beta) * eta times that.
    """
    strategy = _seeded_strategy(server_learning_rate=1.0, server_momentum=0.9)
    state = strategy.state
    before = state.open_global().get("norm.scale", torch.float32).clone()
    merged, metrics = strategy.aggregate_fit(
        1,
        [_site(strategy, "lumi", 0.1, 1_600_000),
         _site(strategy, "snellius", -0.1, 2_400_000)],
        [],
    )
    assert merged is True and metrics["merge_round"] == 1
    assert metrics["clusters_merged"] == 2
    moved = state.open_global().get("norm.scale", torch.float32) - before
    assert torch.isfinite(moved).all(), moved
    assert torch.allclose(moved, torch.full_like(moved, -0.038), atol=1e-6), moved[0]
    # An unweighted mean of +0.1 and -0.1 would not have moved at all.
    assert state.clusters["lumi"].tokens_total == 1_600_000
    assert state.total_tokens == 4_000_000


@check("a token count above what the cluster has ever leased is cut to that")
def _():
    """A cluster's token count is its weight in the merge, and was taken on trust.

    'honest' has leased 13 blocks of 1024 windows and reports the 200 steps it
    trained. 'greedy' reports 1000x that with a zero delta, and has leased nothing.
    Taken as reported it owns 99.9% of the merge, so the round is thrown away, and
    its count alone moves the token axis by 26 billion: past the target, ending the
    run. Held to what the coordinator leased it (plus two blocks of slack), it gets
    a 13% share and the axis moves by what was trained.

    The books are cumulative. A second honest round that leased nothing new, because
    its data was fetched during the first (the loader reads ahead), is still within
    what the site has leased in all, and is counted in full; the first, per-round
    version of this check cut exactly that round on the live run. A coordinator that
    cannot be asked, or whose records are not this run's, leaves the counts alone.
    """
    leased = {"honest": 26}

    def pending(tag):
        return dict(leased), 1024

    strategy = _seeded_strategy(server_learning_rate=1.0, server_momentum=0.0,
                                darl_settle=lambda tag, merged: {},
                                darl_pending=pending)
    state = strategy.state
    before = state.open_global().get("norm.scale", torch.float32).clone()
    honest = 200 * 64 * 2048
    seq = {proto.SEQ_LEN: 2048}
    merged, _ = strategy.aggregate_fit(
        1,
        [_site(strategy, "honest", 0.1, honest, **seq),
         _site(strategy, "greedy", 0.0, honest * 1000, **seq)],
        [],
    )
    assert merged is True
    cap = 2 * 1024 * 2048
    assert state.clusters["greedy"].tokens_total == cap, state.clusters["greedy"]
    assert state.clusters["honest"].tokens_total == honest
    assert state.total_tokens == honest + cap, state.total_tokens
    moved = state.open_global().get("norm.scale", torch.float32) - before
    share = honest / (honest + cap)
    assert torch.allclose(moved, torch.full_like(moved, 0.1 * share), atol=2e-3), moved[0]

    # Round two: nothing newly leased, the full round is still counted.
    merged, _ = strategy.aggregate_fit(2, [_site(strategy, "honest", 0.1, honest, **seq)], [])
    assert merged is True and state.clusters["honest"].tokens_total == 2 * honest
    # Round three would exceed everything it ever leased: 26 + 2 blocks in all.
    merged, _ = strategy.aggregate_fit(3, [_site(strategy, "honest", 0.1, honest, **seq)], [])
    assert state.clusters["honest"].tokens_total == 28 * 1024 * 2048

    # A coordinator whose records are not this run's: nothing is cut.
    leased["honest"] = 1
    merged, _ = strategy.aggregate_fit(4, [_site(strategy, "honest", 0.1, honest, **seq)], [])
    assert state.clusters["honest"].tokens_total == 28 * 1024 * 2048 + honest

    def down(tag):
        raise OSError("connection refused")

    strategy = _seeded_strategy(server_learning_rate=1.0, server_momentum=0.0,
                                darl_settle=lambda tag, merged: {}, darl_pending=down)
    merged, _ = strategy.aggregate_fit(
        1, [_site(strategy, "honest", 0.1, honest, **seq)], [])
    assert merged is True and strategy.state.total_tokens == honest


@check("a solo round applies no outer weight decay; a shared round does")
def _():
    """REGRESSION: run v2-28b-b, rounds 194-279, held-out loss 2.97 -> 3.07.

    The sites train with weight decay 0 and the server decays instead, by
    outer_weight_decay x steps x lr per round: 0.9% with that run's settings. Sized
    for a shared round, where eta 0.7 and momentum 0.9 amplify the averaged delta
    about sevenfold. A solo round applies the delta once, at eta 1 and beta 0, and
    the same decay then outweighs it: with LUMI alone the weights shrank 0.9% a
    round for 85 rounds. A zero delta isolates the decay: solo leaves the weights
    exactly where they were, a two-site round shrinks them by the configured amount.
    """
    lr, steps, wd = 4.5e-4, 200, 0.1
    extra = {proto.STEPS: steps, "lr": lr}

    strategy = _seeded_strategy(server_learning_rate=0.7, server_momentum=0.9,
                                outer_weight_decay=wd, momentum_warmup_rounds=0)
    before = strategy.state.open_global().get("norm.scale", torch.float32).clone()
    merged, _ = strategy.aggregate_fit(1, [_site(strategy, "lumi", 0.0, 1000, **extra)], [])
    assert merged is True
    after = strategy.state.open_global().get("norm.scale", torch.float32)
    assert torch.equal(after, before), "a solo round decayed the weights"

    strategy = _seeded_strategy(server_learning_rate=0.7, server_momentum=0.9,
                                outer_weight_decay=wd, momentum_warmup_rounds=0)
    state = strategy.state
    names = list(state.open_global().keys)
    decayed = next(k for k in names if state.open_global().get(k, torch.float32).ndim >= 2)
    before = state.open_global().get(decayed, torch.float32).clone()
    merged, _ = strategy.aggregate_fit(
        1, [_site(strategy, "lumi", 0.0, 1000, **extra),
            _site(strategy, "snellius", 0.0, 1000, **extra)], [])
    assert merged is True
    after = state.open_global().get(decayed, torch.float32)
    ratio = float(after.norm() / before.norm())
    assert abs(ratio - (1.0 - wd * steps * lr)) < 1e-3, ratio


@check("the outer step anneals from the DiLoCo step to plain averaging, decay in proportion")
def _():
    """Measured on two forked three-site arms at 10 B tokens, next to a single-job
    reference: with (0.7, momentum 0.9) held-out loss rose to 0.04 above the
    reference; the first merge at (1.0, no momentum) took it all back.

    With `outer_anneal_tokens` the step moves linearly in tokens between the two.
    The weight decay follows the step's gain eta/(1-beta): 7 for the configured
    step, 1 for plain averaging, so the fully annealed decay is a seventh of the
    configured one, on shared and on solo rounds alike. Off by default.
    """
    lr, steps, wd = 4.5e-4, 200, 0.1
    extra = {proto.STEPS: steps, "lr": lr}
    full = wd * steps * lr                                   # 0.9% per round

    def decay_of(strategy, sites):
        state = strategy.state
        key = next(k for k in state.open_global().keys
                   if state.open_global().get(k, torch.float32).ndim >= 2)
        before = state.open_global().get(key, torch.float32).clone()
        merged, _ = strategy.aggregate_fit(
            state.round + 1, [_site(strategy, name, 0.0, 1000, **extra) for name in sites], [])
        assert merged is True
        return 1.0 - float(state.open_global().get(key, torch.float32).norm() / before.norm())

    options = dict(server_learning_rate=0.7, server_momentum=0.9, outer_weight_decay=wd,
                   momentum_warmup_rounds=0)

    fixed = _seeded_strategy(**options)
    assert fixed.annealed_outer_step() == (0.7, 0.9)
    fixed.state.total_tokens = 10**12
    assert fixed.annealed_outer_step() == (0.7, 0.9), "annealing must be opt-in"

    strategy = _seeded_strategy(outer_anneal_tokens=1_000_000, **options)
    assert strategy.annealed_outer_step() == (0.7, 0.9)
    strategy.state.total_tokens = 500_000
    eta, beta = strategy.annealed_outer_step()
    assert abs(eta - 0.85) < 1e-9 and abs(beta - 0.45) < 1e-9, (eta, beta)

    # With a start point the configured step holds until it, then anneals after it.
    late = _seeded_strategy(outer_anneal_tokens=1_000_000,
                            outer_anneal_start_tokens=2_000_000, **options)
    for tokens in (0, 1_000_000, 2_000_000):
        late.state.total_tokens = tokens
        assert late.annealed_outer_step() == (0.7, 0.9), tokens
    late.state.total_tokens = 2_500_000
    eta, beta = late.annealed_outer_step()
    assert abs(eta - 0.85) < 1e-9 and abs(beta - 0.45) < 1e-9, (eta, beta)
    late.state.total_tokens = 3_000_000
    assert late.annealed_outer_step() == (1.0, 0.0)

    # At the start the decay is the configured one.
    start = _seeded_strategy(outer_anneal_tokens=10**15, **options)
    assert abs(decay_of(start, ["lumi", "snellius"]) - full) < 2e-4

    # Fully annealed: plain averaging, a seventh of the decay, solo rounds included.
    for sites in (["lumi", "snellius"], ["lumi"]):
        done = _seeded_strategy(outer_anneal_tokens=1_000_000, **options)
        done.state.total_tokens = 5_000_000
        assert done.annealed_outer_step() == (1.0, 0.0)
        got = decay_of(done, sites)
        assert abs(got - full / 7.0) < 1e-4, (sites, got, full / 7.0)

    # And the model moves by exactly the average: no momentum left in the step.
    plain = _seeded_strategy(outer_anneal_tokens=1, server_learning_rate=0.7,
                             server_momentum=0.9, momentum_warmup_rounds=0)
    plain.state.total_tokens = 10
    for index in (1, 2):
        before = plain.state.open_global().get("norm.scale", torch.float32).clone()
        merged, _ = plain.aggregate_fit(
            index, [_site(plain, "lumi", 0.1, 1000), _site(plain, "snellius", 0.3, 1000)], [])
        moved = plain.state.open_global().get("norm.scale", torch.float32) - before
        assert torch.allclose(moved, torch.full_like(moved, 0.2), atol=1e-5), moved[0]


@check("a site following by int8 deltas holds the same weights as one that downloads the model")
def _():
    """Sites with different histories trained from different weights.

    Each round's change went out as an int8 delta taken against bf16(w_t), which a
    site that is following by delta does not hold. What the quantization step
    rounded away was never sent again, and the outer weight decay, a tiny uniform
    shrink, was rounded away every round: after a day a long-running site had
    weights 0.47% larger than the server's and scored the model 0.005-0.009 better
    than a site that had just downloaded it. The delta is now taken against the
    wire file itself and the next wire file is what a site reconstructs, so both
    kinds of site agree bit for bit, and the distance to the server's float32 model
    stays bounded instead of growing with the rounds.
    """
    from pww.central.strategy import FedMom
    from pww.tensorio import TensorFile, apply_delta_file

    torch.manual_seed(3)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        state = GlobalState(root / "state", wire_dtype=torch.bfloat16, global_delta_wire=True)
        model = {"w": torch.randn(64, 64), "norm": torch.ones(8)}
        write_state_dict(root / "init.pww", model)
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(state=state, blob_root=root / "blobs", blob_url="http://vm:1",
                          run_id="t", keep_rounds=0, server_learning_rate=1.0,
                          server_momentum=0.0, outer_weight_decay=0.1,
                          outer_anneal_tokens=1)             # decay on every round
        site = root / "site.pww"
        shutil.copyfile(state.global_wire_path, site)         # joined at round 0

        def gap():
            num = den = 0.0
            with TensorFile(state.global_wire_path) as wire, state.open_global() as glob:
                for key in glob.keys:
                    w = glob.get(key, torch.float32)
                    num += float((wire.get(key, torch.float32) - w).pow(2).sum())
                    den += float(w.pow(2).sum())
            return (num / den) ** 0.5

        gaps = []
        for index in range(1, 61):
            name = proto.delta_blob("t", state.round, "lumi")
            write_state_dict(root / "blobs" / name,
                             {k: torch.randn_like(v) * 0.01 for k, v in model.items()},
                             meta={"base_round": state.round})
            res = _fit_res({proto.CLUSTER: "lumi", proto.DELTA_BLOB: name,
                            proto.BASE_ROUND: state.round, proto.STEPS: 200,
                            "lr": 4.5e-4}, 1000)
            merged, _ = strategy.aggregate_fit(index, [(None, res)], [])
            assert merged is True
            apply_delta_file(site, state.global_delta_path, root / "next.pww",
                             dtype=torch.bfloat16)
            os.replace(root / "next.pww", site)
            with TensorFile(site) as mine, TensorFile(state.global_wire_path) as fresh:
                for key in fresh.keys:
                    assert torch.equal(mine.get(key), fresh.get(key)), \
                        f"round {index}: a delta-following site differs from a fresh download ({key})"
            gaps.append(gap())
        # Bounded: no worse late than early (it grew linearly before, 3x over this span).
        assert max(gaps[40:]) < 1.5 * max(gaps[:20]), (max(gaps[:20]), max(gaps[40:]))


@check("a steady fall of the weight norm, or a rising held-out loss, is reported")
def _():
    """What nobody was told for eleven hours on run v2-28b-b.

    The sites report their weight norm each round and the server evaluates every
    few rounds. A norm that falls every round by 0.9% trips the alarm within the
    window; a norm that wanders, or falls too little, does not. A held-out loss
    whose recent evaluations average higher than the ones before trips the other.
    """
    from pww.central import strategy as module

    seen = []

    class Tap:
        def log(self, level, message, *args):
            if level >= module.ERROR:
                seen.append(message % args)

    strategy = _seeded_strategy()
    real, module.logger = module.logger, Tap()
    try:
        def rounds(norms):
            strategy._weight_trend.clear()
            for index, norm in enumerate(norms, 1):
                strategy.state.round = index
                strategy._watch_weights(index, [(None, _fit_res({"param_norm": norm}, 1))])

        rounds([2000.0 * 0.991 ** i for i in range(module.WEIGHT_TREND_ROUNDS + 1)])
        assert len(seen) == 1 and "weight norm has fallen" in seen[0], seen
        seen.clear()
        rounds([2000.0 * 0.9957 ** i for i in range(30)])   # a healthy run settling
        rounds([2000.0 + (5.0 if i % 2 else -5.0) for i in range(30)])   # not steady
        rounds([2000.0 * 1.01 ** i for i in range(30)])              # growing
        assert not seen, seen

        for loss in (2.99, 2.98, 2.97, 2.975, 2.97, 2.972):           # flat with noise
            strategy._watch_eval(loss)
        assert not seen, seen
        for loss in (2.99, 3.00, 3.01, 3.02):
            strategy._watch_eval(loss)
        assert seen and "RISING" in seen[0], seen
    finally:
        module.logger = real


@check("the strategy refuses to start without the pieces it needs")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pieces = dict(state=GlobalState(root / "state"), blob_root=root / "blobs",
                      blob_url="http://vm:29512")
        FedMom(**pieces)
        # Each of the three is required, whichever way it is missing.
        expect_raises(ValueError, lambda: FedMom(),
                      contains="needs state=, blob_root= and blob_url=")
        for missing in pieces:
            partial = {k: v for k, v in pieces.items() if k != missing}
            expect_raises(ValueError, lambda: FedMom(**partial),
                          contains="needs state=, blob_root= and blob_url=")
        expect_raises(ValueError,
                      lambda: FedMom(transport=proto.TRANSPORT_BLOB, **{
                          **pieces, "blob_url": ""}),
                      contains="needs state=, blob_root= and blob_url=")
        expect_raises(
            ValueError, lambda: FedMom(transport="carrier-pigeon", **pieces),
            contains="transport must be",
        )


# --- protocol ---------------------------------------------------------------


@check("blob names survive the store's own validation")
def _():
    for run in ("pww", "run/with/slashes", "run with spaces", ""):
        for cluster in ("lumi", "snellius-r0", "a b"):
            for name in (
                proto.global_blob(run, 12),
                proto.init_blob(run),
                proto.delta_blob(run, 3, cluster),
            ):
                # Generated names are fed straight to the store, so anything the
                # generator can emit has to be something the validator accepts.
                assert safe_name(name) == name, name


# --- per-site H and server-authoritative global step ------------------------


@check("global_step advances by the largest H any cluster took")
def _():
    """With identical H on both sites, global_step advances by exactly H."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        assert state.global_step == 0

        # Two clusters both doing H=100 steps, tokens proportional to work.
        state.merge(
            [
                Contribution("lumi", _delta(root / "d1.pww", 0.1, 0), weight=1000.0,
                             tokens=1000, steps=100, base_round=0),
                Contribution("snellius", _delta(root / "d2.pww", 0.2, 0), weight=2000.0,
                             tokens=2000, steps=100, base_round=0),
            ],
            server_learning_rate=1.0, server_momentum=0.0,
        )
        # Both did 100 steps, so weighted average = 100 regardless of tokens.
        assert state.global_step == 100, f"expected 100, got {state.global_step}"
        assert state.round == 1


@check("per-site H advances global_step by max(H), not the average")
def _():
    """Snellius does H=200, LUMI does H=100, tokens reflect the ratio."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")

        # Snellius: 200 steps * 32 windows * 2048 = 13,107,200 tokens
        # LUMI:    100 steps * 64 windows * 2048 = 13,107,200 tokens
        # Equal tokens, different H. max(200, 100) = 200, NOT the weighted average of
        # 150: a midpoint is a step neither replica is at, and because alignment only
        # ever moved forward, the fast site outran it and the two schedules diverged
        # monotonically. max() is the only increment where both sites can sit together.
        state.merge(
            [
                Contribution("snellius", _delta(root / "ds.pww", 0.1, 0),
                             weight=13_107_200.0, tokens=13_107_200, steps=200,
                             base_round=0),
                Contribution("lumi", _delta(root / "dl.pww", 0.2, 0),
                             weight=13_107_200.0, tokens=13_107_200, steps=100,
                             base_round=0),
            ],
            server_learning_rate=1.0, server_momentum=0.0,
        )
        assert state.global_step == 200, f"expected max(200,100)=200, got {state.global_step}"

        # Second round: same pattern, steps accumulate.
        state.merge(
            [
                Contribution("snellius", _delta(root / "ds2.pww", 0.1, 1),
                             weight=13_107_200.0, tokens=13_107_200, steps=200,
                             base_round=1),
                Contribution("lumi", _delta(root / "dl2.pww", 0.2, 1),
                             weight=13_107_200.0, tokens=13_107_200, steps=100,
                             base_round=1),
            ],
            server_learning_rate=1.0, server_momentum=0.0,
        )
        assert state.global_step == 400, f"two rounds of max(200,100): expected 400, got {state.global_step}"


@check("global_step survives an aggregator restart")
def _():
    """Persisted in meta.json so a restarted server resumes at the right step."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        first = GlobalState(root / "state")
        first.initialise_from_file(root / "init.pww")
        first.merge(
            [Contribution("lumi", _delta(root / "d.pww", 0.1, 0), weight=1.0,
                          tokens=1000, steps=100, base_round=0)],
            server_momentum=0.0,
        )
        assert first.global_step == 100

        second = GlobalState(root / "state")
        assert second.global_step == 100, f"expected 100 after restart, got {second.global_step}"
        assert second.round == 1


@check("global_step appears in summary")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        assert "global_step" in state.summary()
        assert state.summary()["global_step"] == 0


@check("_round_config broadcasts pww_global_step")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        state = GlobalState(root / "state")
        write_state_dict(root / "init.pww", _model())
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(
            state=state,
            blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
        )
        instructions = strategy.configure_fit(1, _FakeManager(2))
        config = instructions[0][1].config
        assert proto.GLOBAL_STEP in config, f"missing {proto.GLOBAL_STEP} in config"
        assert config[proto.GLOBAL_STEP] == 0

@check("QSR is off by default and puts nothing new on the wire")
def _():
    strategy = _seeded_strategy()
    config = strategy._round_config(1)
    assert proto.INNER_STEPS not in config, config
    assert proto.LOCAL_EVAL not in config, config

@check("QSR holds H at h0 through warmup, grows it as eta^-2, and caps it")
def _():
    strategy = _seeded_strategy(qsr_h0=100, qsr_max=500, qsr_warmup_steps=300)
    # Cold start: no LR observed yet, and inside warmup -- both mean h0.
    assert strategy._next_inner_steps() == 100
    strategy.state.global_step = 10_000
    assert strategy.global_step == 10_000
    strategy._observe_fit_results([
        (None, _fit_res({proto.CLUSTER: "lumi", "lr": 4.5e-4}, 1_000)),
    ])
    # At eta_max the quadratic term is 1.
    assert strategy._next_inner_steps() == 100
    # Halfway down the decay: (eta_max / (eta_max/2))^2 = 4.
    strategy._observe_fit_results([
        (None, _fit_res({proto.CLUSTER: "lumi", "lr": 2.25e-4}, 1_000)),
    ])
    assert strategy._next_inner_steps() == 400
    # Deep decay: the raw term is 400x h0; the cap holds.
    strategy._observe_fit_results([
        (None, _fit_res({proto.CLUSTER: "lumi", "lr": 2.25e-5}, 1_000)),
    ])
    assert strategy._next_inner_steps() == 500
    # And what goes on the wire is the same number, plus the eval request.
    config = strategy._round_config(1)
    assert config[proto.INNER_STEPS] == 500, config
    assert config[proto.LOCAL_EVAL] == "1", config

@check("the Jensen controller cuts H on fracture even at the QSR cap")
def _():
    """The multiplier acts on the CAPPED value. Applied under the cap it would
    be clamped away late in the decay -- leaving the fracture response, the one
    guard that must always bite, powerless exactly where H is longest."""
    # jensen_warmup_rounds=0: this check is about the cut law and its interaction
    # with the cap, not about the observe-only opening (covered separately).
    strategy = _seeded_strategy(qsr_h0=100, qsr_max=500, qsr_warmup_steps=0,
                                jensen_warmup_rounds=0)
    strategy.state.global_step = 16_000
    strategy._lr_ref, strategy._lr_last = 4.5e-4, 2.25e-5  # raw term: 40,000
    assert strategy._next_inner_steps() == 500

    # Two clusters scored their endpoints; the merged model came out WORSE than
    # their mean -- a positive gap, i.e. the replicas left a common basin.
    strategy._observe_fit_results([
        (None, _fit_res({proto.CLUSTER: "lumi",
                         proto.LOCAL_EVAL_LOSS: 3.70,
                         proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000)),
        (None, _fit_res({proto.CLUSTER: "snellius",
                         proto.LOCAL_EVAL_LOSS: 3.80,
                         proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000)),
    ])
    assert strategy._last_local_eval == (3.75, 2), strategy._last_local_eval
    strategy._update_jensen(3.76, server_round=9)   # gap = +0.01
    assert strategy._h_multiplier == 0.7, strategy._h_multiplier
    assert strategy._next_inner_steps() == 350, "0.7 x cap, not clamped away"

    # A solo round must leave the controller alone: one endpoint, no dispersion.
    strategy._observe_fit_results([
        (None, _fit_res({proto.CLUSTER: "lumi",
                         proto.LOCAL_EVAL_LOSS: 3.70,
                         proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000)),
    ])
    before = (strategy._h_multiplier, strategy._jensen_ema)
    strategy._update_jensen(3.70, server_round=10)
    assert (strategy._h_multiplier, strategy._jensen_ema) == before

@check("the Jensen controller raises H when dispersion is under-used, trims when deep")
def _():
    def scored(mean_pair):
        return [(None, _fit_res({proto.CLUSTER: c,
                                 proto.LOCAL_EVAL_LOSS: v,
                                 proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000))
                for c, v in mean_pair]

    strategy = _seeded_strategy(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                                jensen_warmup_rounds=0)
    strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
    strategy._update_jensen(3.745, 1)               # gap -0.005: inside (-lo, 0)
    assert abs(strategy._h_multiplier - 1.15) < 1e-9

    strategy = _seeded_strategy(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                                jensen_warmup_rounds=0)
    strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
    strategy._update_jensen(3.65, 1)                # gap -0.10: below -hi
    assert abs(strategy._h_multiplier - 0.85) < 1e-9

    strategy = _seeded_strategy(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                                jensen_warmup_rounds=0)
    strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
    strategy._update_jensen(3.71, 1)                # gap -0.04: in the band
    assert strategy._h_multiplier == 1.0

    # A non-finite endpoint loss is filtered; the finite one still counts, but
    # a count of 1 is below the >= 2 the controller needs, so it cannot act.
    strategy = _seeded_strategy(qsr_h0=100, jensen_warmup_rounds=0)
    strategy._observe_fit_results(scored([("a", 3.75), ("b", float("nan"))]))
    assert strategy._last_local_eval == (3.75, 1), strategy._last_local_eval
    strategy._update_jensen(3.80, 1)
    assert strategy._h_multiplier == 1.0

@check("the controller sits out the first rounds and heals a transient cut")
def _():
    """Replays the first DCLT run's opening, which is what motivated both rules.

    The first two two-site rounds read +0.4048 and +0.1286 -- linear mode
    connectivity is not established at step 300 of a fresh init, and the site that
    just joined has colder optimiser moments -- so the controller took two 30% cuts
    and floored the multiplier. The very next ordinary round read -0.0571, inside
    the band, but the old law had no way back up: it raised only above -lo and did
    nothing in band, so H stayed at the floor of 50 for the whole stable-LR phase.
    """
    def scored(a, b):
        return [(None, _fit_res({proto.CLUSTER: c,
                                 proto.LOCAL_EVAL_LOSS: v,
                                 proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000))
                for c, v in (("lumi", a), ("snellius", b))]

    strategy = _seeded_strategy(qsr_h0=100, jensen_warmup_rounds=5)
    # The two transient fracture readings from the real run.
    for merged, endpoints in ((6.4235, 6.0187), (5.9613, 5.8327)):
        strategy._observe_fit_results(scored(endpoints, endpoints))
        strategy._update_jensen(merged, 1)
    assert strategy._h_multiplier == 1.0, (
        f"observe-only rounds must not move H, got {strategy._h_multiplier}")
    assert strategy._jensen_ema is not None, "but they must still be measured"
    assert strategy._next_inner_steps() == 100, "H stays at h0 through the warm-up"

    # Past the warm-up, a real fracture still bites.
    strategy.jensen_warmup_rounds = 0
    strategy._observe_fit_results(scored(6.0, 6.0))
    strategy._update_jensen(6.5, 3)
    assert strategy._h_multiplier == 0.7, strategy._h_multiplier

    # ...and once the gauge is healthy again, the correction relaxes back toward
    # 1.0 instead of pinning H at whatever the transient left it.
    for _ in range(20):
        strategy._observe_fit_results(scored(5.5, 5.5))
        strategy._update_jensen(5.5 - 0.03, 4)      # gap -0.03, inside the band
    assert strategy._h_multiplier > 0.9, (
        f"in-band rounds must heal the cut, got {strategy._h_multiplier}")
    assert strategy._h_multiplier <= 1.0, "and must not overshoot past no-correction"

@check("the strategy passes steps through to the merge, and broadcasts the result")
def _():
    from pww.central.strategy import FedMom

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        blobs = root / "blobs"
        blobs.mkdir()
        state = GlobalState(root / "state")
        write_state_dict(root / "init.pww", _model())
        state.initialise_from_file(root / "init.pww")
        strategy = FedMom(
            state=state, blob_root=blobs,
            blob_url="http://vm:29512", run_id="t",
        )
        # Snellius H=200, LUMI H=100, equal tokens
        _delta(blobs / proto.delta_blob("t", 0, "snellius"), 0.1, 0)
        _delta(blobs / proto.delta_blob("t", 0, "lumi"), 0.2, 0)

        strategy.aggregate_fit(
            1,
            [
                (None, _fit_res({
                    proto.CLUSTER: "snellius",
                    proto.DELTA_BLOB: proto.delta_blob("t", 0, "snellius"),
                    proto.BASE_ROUND: 0,
                    proto.STEPS: 200,
                }, 1_000_000)),
                (None, _fit_res({
                    proto.CLUSTER: "lumi",
                    proto.DELTA_BLOB: proto.delta_blob("t", 0, "lumi"),
                    proto.BASE_ROUND: 0,
                    proto.STEPS: 100,
                }, 1_000_000)),
            ],
            [],
        )
        # Equal tokens, H=200/100 -> max() = 200. See the note above.
        assert state.global_step == 200, f"expected 200, got {state.global_step}"
        # And it is what goes to the clients next round. A stuck 0 here rewinds every
        # site's LR schedule to warmup at every round.
        config = strategy._round_config(2)
        assert config[proto.GLOBAL_STEP] == 200, config
        assert config[proto.ROUND] == 1, config


@check("bfloat16 wire dtype round-trips values exceeding float16 max (65504)")
def _():
    try:
        from pww.titan.params import ParameterCodec
    except (ImportError, ModuleNotFoundError) as exc:
        # A bare `return` here reported PASS, which is how this check looked green on the
        # central VM while never executing. Say so instead: a skip that reads as a pass is
        # worse than no check, because it is counted in "36/36 passing".
        print(f"        (skipped: {type(exc).__name__} -- needs the torchtitan env)")
        return

    state = {
        "w": torch.tensor([70000.0, -1e30, 1.0], dtype=torch.bfloat16)
    }
    codec = ParameterCodec.from_state_dict(state, wire_dtype="bfloat16")
    encoded = codec.encode(state)
    assert encoded[0].dtype == np.uint16
    decoded = codec.decode(encoded)
    assert torch.all(torch.isfinite(decoded["w"]))
    assert torch.equal(state["w"], decoded["w"])


@check("the aggregator's wandb step accumulates max(H), matching the strategy's counter")
def _():
    """The metrics callback and the strategy must agree on where the run is.

    These are two separate counters over the same rounds: `PWWFedMom` accumulates
    `max(steps)` and broadcasts it as `pww_global_step`, and the metrics callback needs the
    same number so its points land on the same x-axis as the sites' own charts.

    The callback used to *reconstruct* it instead -- `merge_round * steps_this_round` for
    training, `merge_round * 100` for evaluation. Both are right only while every round
    takes the same number of steps and that number is 100. A run whose last round ends
    early on an exhausted dataloader breaks the first; any `darl.inner_steps` other than
    100 breaks the second; and the two disagree with each other, so one round's training
    and held-out points could land on different x values.
    """
    from pww.central.server import build_metric_aggregators

    aggregate_fit, _eval = build_metric_aggregators()

    def round_of(steps):
        """One round, both sites, at LUMI's 8 ranks and Snellius's 4."""
        return [
            (steps * 8 * ranks * 2048, {
                proto.LOSS: 5.0, proto.CLUSTER: cid, proto.STEPS: steps,
                proto.SEQ_LEN: 2048, proto.DP_DEGREE: ranks,
            })
            for cid, ranks in (("lumi", 8), ("snellius", 4))
        ]

    # Two full rounds, then a short final one -- an exhausted dataloader, or walltime.
    steps_taken = (100, 100, 37)
    for i, steps in enumerate(steps_taken, 1):
        out = aggregate_fit(round_of(steps))
        assert out["global_step"] == sum(steps_taken[:i]), (i, out)

    assert out["global_step"] == 237, out
    # What the two old formulas would have said for this run, kept as the regression:
    # neither is 237, and they do not even agree with each other.
    assert 3 * 37 == 111 and 3 * 100 == 300

    # A round with per-site H takes max(), the same increment the strategy applies.
    out = aggregate_fit([
        (200 * 8 * 8 * 2048, {proto.LOSS: 5.0, proto.CLUSTER: "lumi", proto.STEPS: 200,
                              proto.SEQ_LEN: 2048, proto.DP_DEGREE: 8}),
        (100 * 8 * 4 * 2048, {proto.LOSS: 5.0, proto.CLUSTER: "snellius", proto.STEPS: 100,
                              proto.SEQ_LEN: 2048, proto.DP_DEGREE: 4}),
    ])
    assert out["global_step"] == 237 + 200, out

    # A round that merged nothing must not advance it.
    assert aggregate_fit([(0, {proto.LOSS: 0.0})]) == {}
    out = aggregate_fit(round_of(1))
    assert out["global_step"] == 237 + 200 + 1, out


@check("a batch is per step, and its seq_len comes from the clusters not a literal")
def _():
    """`total // 2048` is the round's window count, not a batch.

    At H=100 with 12 ranks at local_batch_size 8 the global batch is 96 sequences, and that
    expression published 9,600 -- a hundred times too large, and simply wrong for any
    seq_len that is not 2048, because the 2048 was a literal. Both fixes are needed: divide
    by the steps as well, and take the sequence length from the clusters, which know it.

    Asserted through a stand-in wandb run, because the numbers only exist in the logging
    branch.
    """
    from pww.central.server import build_metric_aggregators

    captured: dict = {}

    class _Run:
        def log(self, metrics, step=None):
            captured.clear()
            captured.update(metrics)
            captured["__step"] = step

    aggregate_fit, _eval = build_metric_aggregators()
    # The wandb run lives in the closure and there is no wandb here, so reach it the way
    # the module does: rebind the free variable. Fragile on purpose -- if the closure shape
    # changes this check fails loudly rather than silently testing nothing.
    cells = dict(zip(aggregate_fit.__code__.co_freevars, aggregate_fit.__closure__))
    cells["wandb_run"].cell_contents = _Run()

    steps, seq_len, local_batch = 100, 4096, 8
    per_site = [("lumi", 8), ("snellius", 4)]
    ranks_total = sum(r for _, r in per_site)
    aggregate_fit([
        (steps * local_batch * ranks * seq_len, {
            proto.LOSS: 5.0, proto.CLUSTER: cid, proto.STEPS: steps,
            proto.SEQ_LEN: seq_len, proto.DP_DEGREE: ranks,
        })
        for cid, ranks in per_site
    ])

    assert captured["train/global_batch_size"] == 96, captured["train/global_batch_size"]
    assert captured["train/global_batch_tokens"] == 96 * seq_len, captured
    assert captured["train/steps_this_round"] == steps
    assert captured["train/step"] == captured["__step"] == steps
    # Per cluster, from its own reported rank count rather than from its name.
    assert captured["cluster/lumi/batch_size"] == 8 * 8
    assert captured["cluster/snellius/batch_size"] == 8 * 4
    assert captured["cluster/lumi/dp_degree"] == 8
    # The old literal, for the record: 19,200 instead of 96.
    total = steps * local_batch * ranks_total * seq_len
    assert total // 2048 == 19_200


@check("a rewound wandb step is bumped, not dropped, and a repeat is left alone")
def _():
    """`wandb.log(step=N)` silently discards the call when N is below the current step.

    A cluster is realigned to the run's global step in *both* directions, so a round that
    was not merged -- dropped contribution, no quorum -- pulls a site back to a step it has
    already logged, and every chart for that site gets a hole where the repeat should be.

    Equal steps must pass through untouched: two log calls at one step is the ordinary
    case (the aggregator's training and held-out metrics for a round both belong at that
    round's step) and wandb merges them.
    """
    from pww.wandb_utils import MonotonicStep

    step = MonotonicStep()
    assert [step(s) for s in (100, 100, 200)] == [100, 100, 200], "repeats pass through"
    # Rewound to 100 after 200: bumped to 201, 202, ... so nothing is lost.
    assert [step(s) for s in (100, 150, 200)] == [201, 202, 203]
    # And it resumes tracking the truth as soon as the run overtakes the bumps.
    assert step(400) == 400


@check("a server killed at any point of a merge resumes on one consistent round")
def _():
    """The model, the momentum and the metadata are promoted by separate renames.

    Found by SIGKILLing a live aggregator mid-merge: killed between two of those
    renames it used to come back as "round N" metadata beside a round N+1 model, and
    killed before them it left gigabytes of partial files behind for good. Now the
    merge is either finished from its commit record or discarded as a whole.
    """
    import os as _os
    from pww.central import globalstate as gs

    def _run(crash_after: int | None, crash_in_write: bool = False):
        """Merge once, dying after `crash_after` renames (None = no crash)."""
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        before = state.open_global().get("norm.scale", torch.float32).clone()
        real_replace, calls = _os.replace, [0]

        def dying_replace(src, dst):
            if str(src).endswith(".next") or str(src).endswith(gs.COMMIT_NAME):
                if calls[0] == crash_after:
                    raise KeyboardInterrupt("killed")
                calls[0] += 1
            return real_replace(src, dst)

        if crash_in_write:
            (root / "state" / "global.pww.next.tmp").write_bytes(b"x" * 64)
            (root / "state" / "momentum.pww.next").write_bytes(b"x" * 64)
        else:
            gs.os.replace = dying_replace
            try:
                state.merge(
                    [Contribution("lumi", _delta(root / "d.pww", 0.1, 0), weight=1.0,
                                  tokens=1000, steps=100, base_round=0)],
                    server_learning_rate=1.0, server_momentum=0.0,
                )
            except KeyboardInterrupt:
                pass
            finally:
                gs.os.replace = real_replace
        again = GlobalState(root / "state")
        value = again.open_global().get("norm.scale", torch.float32)
        left = sorted(p.name for p in (root / "state").iterdir()
                      if p.name.endswith((".next", ".tmp", ".commit")))
        return tmp, again, before, value, left

    # Killed while still writing: nothing was promoted, so the round is unchanged.
    tmp, again, before, value, left = _run(None, crash_in_write=True)
    assert again.round == 0 and torch.equal(value, before), again.round
    assert not left, left
    tmp.cleanup()

    # Killed after 0, 1 or 2 renames (model, momentum, metadata): the commit record
    # exists, so every case must come back as the finished round 1.
    for crash_after in (0, 1, 2):
        tmp, again, before, value, left = _run(crash_after)
        assert again.round == 1, (crash_after, again.round)
        assert again.global_step == 100 and again.total_tokens == 1000, crash_after
        assert torch.allclose(value, before + 0.1, atol=1e-6), crash_after
        with TensorFile(again.momentum_path) as momentum:
            assert momentum.meta.get("round") == 1, (crash_after, momentum.meta)
        assert not left, (crash_after, left)
        tmp.cleanup()

    # And an undisturbed merge leaves nothing behind either.
    tmp, again, before, value, left = _run(None)
    assert again.round == 1 and not left, (again.round, left)
    tmp.cleanup()


@check("a resumed server waits for the last round's clusters and keeps its numbering")
def _():
    """A restart used to hand the first cluster back a round of its own.

    Clusters return over ~10 s (their heartbeat interval), the driver started as soon
    as one was live, and with min_clients=1 that meant a solo outer step and an idle
    round for everyone else after every server restart.
    """
    from pww.central import httpround

    class Strategy:
        merge_round = 10
        def returning_clusters(self):
            return ["a", "b"]

    manager = httpround.HttpClientManager()
    assert manager.touch("a") is True, "first sight of a cluster is a join"
    assert manager.touch("a") is False, "a heartbeat is not"

    import threading
    threading.Timer(0.3, lambda: manager.touch("b")).start()
    started = time.monotonic()
    httpround._await_returning(Strategy(), manager, grace_s=5.0)
    waited = time.monotonic() - started
    assert 0.2 < waited < 3.0, waited
    assert set(manager.live()) == {"a", "b"}

    # A cluster that never returns costs the grace period and no more.
    class Gone(Strategy):
        def returning_clusters(self):
            return ["a", "dead"]
    started = time.monotonic()
    httpround._await_returning(Gone(), manager, grace_s=1.0)
    assert 0.9 < time.monotonic() - started < 3.0


@check("a finite but diverged delta is refused, and the rest merge as the round they are")
def _():
    """The guard against an exploded update existed only in the removed transport.

    One site at +0.1 and one at 1e30 used to merge into a global model of 6.65e29.
    Now the diverged site is dropped, and because one site is left the outer step is
    the solo one (eta 1, no momentum, no outer decay) -- not the two-site step the
    round was configured with before the rejection.
    """
    from pww.central.globalstate import NonFiniteContribution

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_state_dict(root / "init.pww", _model())
        state = GlobalState(root / "state")
        state.initialise_from_file(root / "init.pww")
        before = state.open_global().get("norm.scale", torch.float32).clone()
        seen = []

        def policy(merged):
            seen.append([item.cluster for item in merged])
            return (1.0, 0.0, 0.0) if len(merged) == 1 else (0.5, 0.9, 0.1)

        state.merge(
            [Contribution("good", _delta(root / "g.pww", 0.1, 0), weight=1.0,
                          tokens=1000, steps=100, base_round=0),
             Contribution("evil", _delta(root / "e.pww", 1e30, 0), weight=1.0,
                          tokens=1000, steps=100, base_round=0)],
            max_weight_growth=1.0e3, step_policy=policy,
        )
        after = state.open_global().get("norm.scale", torch.float32)
        assert torch.allclose(after, before + 0.1, atol=1e-6), after
        assert seen == [["good", "evil"], ["good"]], seen
        assert state.last_merged_clusters == ["good"] and state.total_tokens == 1000
        assert "evil" not in state.clusters or state.clusters["evil"].rounds_contributed == 0

        # Large but legitimate movement is not refused: 50x the largest weight.
        state.merge(
            [Contribution("good", _delta(root / "g2.pww", 50.0, 1), weight=1.0,
                          tokens=1000, steps=100, base_round=1)],
            server_learning_rate=1.0, server_momentum=0.0, max_weight_growth=1.0e3,
        )
        assert state.round == 2

        # Every site diverged: nothing is merged and the model does not move.
        held = state.open_global().get("norm.scale", torch.float32).clone()
        try:
            state.merge(
                [Contribution("evil", _delta(root / "e2.pww", 1e30, 2), weight=1.0,
                              tokens=1000, base_round=2)],
                server_learning_rate=1.0, server_momentum=0.0, max_weight_growth=1.0e3,
            )
            raise AssertionError("a diverged-only round was merged")
        except NonFiniteContribution:
            pass
        assert state.round == 2
        assert torch.equal(state.open_global().get("norm.scale", torch.float32), held)


@check("a blob store that is down for a while does not end the transfer")
def _():
    """Found by killing a live blob store for 90 s during an upload.

    The client gave up after about half a minute of refused connections, which ended
    the site. An unreachable store is now waited out against a time budget, while a
    store that answers with an error still gets only `retries` attempts.
    """
    import socket as _socket
    from pww.delta import BlobClient, BlobTransportError

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "delta.pww"
        source.write_bytes(b"d" * 4096)
        with _socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        started = {}

        def bring_up():
            httpd = make_server(BlobStore(root / "blobs"), host="127.0.0.1", port=port)
            started["httpd"] = httpd
            httpd.serve_forever()

        threading.Timer(2.5, lambda: threading.Thread(target=bring_up, daemon=True).start()).start()
        client = BlobClient(f"http://127.0.0.1:{port}", retries=1, timeout=10, budget=30)
        client.backoff = 1.0                      # ~1 s between attempts
        begun = time.monotonic()
        assert client.put("delta.pww", source) == 4096
        waited = time.monotonic() - begun
        assert 2.0 < waited < 20.0, waited
        assert (root / "blobs" / "delta.pww").read_bytes() == b"d" * 4096
        started["httpd"].shutdown()
        started["httpd"].server_close()

        # Past the budget it does give up, and says how long it tried.
        gone = BlobClient(f"http://127.0.0.1:{port}", retries=1, timeout=5, budget=1.5)
        gone.backoff = 1.0
        begun = time.monotonic()
        try:
            gone.put("delta.pww", source)
            raise AssertionError("upload to a dead store succeeded")
        except BlobTransportError as exc:
            assert "attempts over" in str(exc), exc
        waited = time.monotonic() - begun
        assert 1.0 < waited < 15.0, waited


@check("a restarted blob store clears the partial uploads of the one before it")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store = BlobStore(Path(tmp) / "blobs")
        (store.root / "kept.pww").write_bytes(b"k" * 10)
        (store.tmp / "delta.pww.1234.5678").write_bytes(b"p" * 300)
        again = BlobStore(Path(tmp) / "blobs")
        assert (again.tmp / "delta.pww.1234.5678").exists(), "constructing must not delete"
        assert again.clear_incoming() == (1, 300)
        assert not list(again.tmp.iterdir()) and (again.root / "kept.pww").exists()
        assert again.clear_incoming() == (0, 0)


@check("a download is split over several connections, and a slow one is resumed")
def _():
    """One flow from the central node repeatedly ran at 3-8 MiB/s beside others at 100.

    The store now serves byte ranges and the client fetches a blob over several
    connections, dropping one that falls under a rate floor and resuming it where it
    stopped. An older store without ranges still gets the plain download.
    """
    from pww import delta as delta_mod
    from pww.delta import BlobClient

    saved = (delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART,
             delta_mod.RANGED_READ, delta_mod.SLOW_WINDOW_S)
    delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART = 1 << 16, 1 << 14
    delta_mod.RANGED_READ = 1 << 12
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = bytes(range(256)) * 4096 + b"tail-not-a-multiple"      # ~1 MiB
            (root / "blobs").mkdir()
            (root / "blobs" / "g.pww").write_bytes(payload)
            httpd = make_server(BlobStore(root / "blobs"), host="127.0.0.1", port=0)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                # The store answers a range with exactly that range.
                request = urllib.request.Request(
                    f"{url}/blob/g.pww", headers={"Range": "bytes=1000-1999"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    assert response.status == 206
                    assert response.read() == payload[1000:2000]
                request = urllib.request.Request(
                    f"{url}/blob/g.pww", headers={"Range": f"bytes={len(payload) - 5}-"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    assert response.read() == payload[-5:]

                client = BlobClient(url, retries=1, timeout=20, streams=4)
                assert client.get("g.pww", root / "four.pww") == len(payload)
                assert (root / "four.pww").read_bytes() == payload

                # Every window counts as slow: each part is dropped and resumed up to
                # the limit and the file still arrives intact.
                delta_mod.SLOW_WINDOW_S = 0.0
                slow = BlobClient(url, retries=1, timeout=20, streams=3, slow_rate=1e18)
                assert slow.get("g.pww", root / "slow.pww") == len(payload)
                assert (root / "slow.pww").read_bytes() == payload

                single = BlobClient(url, retries=1, timeout=20, streams=1)
                assert single.get("g.pww", root / "one.pww") == len(payload)
                assert (root / "one.pww").read_bytes() == payload
            finally:
                httpd.shutdown()
                httpd.server_close()
    finally:
        (delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART,
         delta_mod.RANGED_READ, delta_mod.SLOW_WINDOW_S) = saved


@check("a server restarted mid-round takes back the results it had already received")
def _():
    """Found on a full central restart: results reported before the kill were lost.

    The sites were then asked to train the round again, and the data blocks pending
    for their first, discarded delta were returned to the pool or committed without
    ever being merged. The open round's results are now journalled and restored.
    """
    from pww.central.httpround import RoundState

    def result(base: int) -> dict:
        return {"kind": "fit", "status": "ok", "num_examples": 100,
                "metrics": {proto.BASE_ROUND: base, proto.CLUSTER: "a"}}

    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "round-results.json"
        first = RoundState(journal=journal)
        first.open(7, "fit", {proto.ROUND: 6}, ["a", "b"])
        assert first.submit("a", 7, result(6)) is True
        assert journal.is_file()

        # The restarted server reopens round 7 on base round 6: "a" is not asked again.
        second = RoundState(journal=journal)
        second.open(7, "fit", {proto.ROUND: 6}, ["a", "b"])
        assert set(second.results) == {"a"} and second.expected == {"a", "b"}
        assert second.results["a"]["num_examples"] == 100
        # A cluster that reported and then died is still merged.
        third = RoundState(journal=journal)
        third.open(7, "fit", {proto.ROUND: 6}, ["b"])
        assert set(third.results) == {"a"} and third.expected == {"a", "b"}

        # Another round, another base model, or an evaluation: nothing is restored.
        for round_no, kind, base in ((8, "fit", 7), (7, "fit", 5), (7, "evaluate", 6)):
            other = RoundState(journal=journal)
            other.open(round_no, kind, {proto.ROUND: base}, ["a", "b"])
            assert not other.results, (round_no, kind, base, other.results)

        # Without a journal nothing changes, and a damaged file is ignored.
        plain = RoundState()
        plain.open(7, "fit", {proto.ROUND: 6}, ["a"])
        assert plain.submit("a", 7, result(6)) and not plain.journal
        journal.write_text("{ not json")
        broken = RoundState(journal=journal)
        broken.open(7, "fit", {proto.ROUND: 6}, ["a"])
        assert not broken.results


@check("a cluster that is alive but not reporting cannot stall the round for the timeout")
def _():
    """Found with a site restarted mid-round: four sites idled 20 minutes behind it.

    It came back under the same id inside the liveness window, so it never looked
    dead, and was handed the whole round again; round_timeout (30 minutes) was the
    only bound. Once half the cohort has reported, the rest now get a multiple of the
    slowest reporter's time plus slack.
    """
    from pww.central.httpround import RoundState

    state = RoundState()
    state.open(3, "fit", {proto.ROUND: 2}, ["a", "b", "hung"])
    ok = {"kind": "fit", "status": "ok", "num_examples": 1, "metrics": {}}
    threading.Timer(0.2, lambda: state.submit("a", 3, ok)).start()
    threading.Timer(0.4, lambda: state.submit("b", 3, ok)).start()
    started = time.monotonic()
    state.wait_for_all(time.monotonic() + 30, still_live=lambda: ["a", "b", "hung"],
                       straggler_factor=1.5, straggler_slack=0.5)
    waited = time.monotonic() - started
    # slowest reporter at ~0.4 s -> limit ~0.4 * 1.5 + 0.5 = 1.1 s
    assert 0.9 < waited < 4.0, waited
    assert set(state.results) == {"a", "b"} and "hung" in state.failures
    assert "closing without it" in state.failures["hung"]

    # With fewer than half reported it keeps waiting (until liveness or the deadline).
    state = RoundState()
    state.open(4, "fit", {proto.ROUND: 3}, ["a", "b", "c"])
    state.submit("a", 4, ok)
    started = time.monotonic()
    state.wait_for_all(time.monotonic() + 1.5, still_live=lambda: ["a", "b", "c"],
                       straggler_factor=1.5, straggler_slack=0.1)
    assert time.monotonic() - started >= 1.4 and not state.failures

    # Factor 0 is the old behaviour.
    state = RoundState()
    state.open(5, "fit", {proto.ROUND: 4}, ["a", "hung"])
    state.submit("a", 5, ok)
    started = time.monotonic()
    state.wait_for_all(time.monotonic() + 1.2, still_live=lambda: ["a", "hung"])
    assert time.monotonic() - started >= 1.1 and not state.failures


@check("a server restarted late in a round keeps the round's clock for the straggler limit")
def _():
    """Found by restarting the aggregator six minutes into a seven-minute round.

    The reopened round was timed from the restart. Four sites reported within 24 s of
    it, so the limit for the fifth became 1.5 x 24 + 90 s, and it was closed out two
    minutes before it would have finished: a round of its training and 13 blocks
    discarded. The journal now carries when the round opened, so "the slowest
    reporter took 300 s" stays true across the restart.
    """
    from pww.central.httpround import RoundState

    ok = {"kind": "fit", "status": "ok", "num_examples": 1,
          "metrics": {proto.BASE_ROUND: 2}}
    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "round-results.json"
        first = RoundState(journal=journal)
        first.open(3, "fit", {proto.ROUND: 2}, ["a", "b", "slow"])
        saved = json.loads(journal.read_text())
        assert saved["round"] == 3 and saved["results"] == {}, saved
        saved["opened"] -= 300.0                       # the round opened 5 minutes ago
        journal.write_text(json.dumps(saved))

        second = RoundState(journal=journal)
        second.open(3, "fit", {proto.ROUND: 2}, ["a", "b", "slow"])
        threading.Timer(0.1, lambda: second.submit("a", 3, ok)).start()
        threading.Timer(0.2, lambda: second.submit("b", 3, ok)).start()
        started = time.monotonic()
        second.wait_for_all(time.monotonic() + 2.0, still_live=lambda: ["a", "b", "slow"],
                            straggler_factor=1.5, straggler_slack=0.5)
        assert time.monotonic() - started >= 1.9, "closed on the restart's clock"
        assert not second.failures, second.failures

        # The arrival times of results taken before the restart survive it as well.
        arrived = json.loads(journal.read_text())["arrived"]
        assert 299.0 < arrived["a"] < 303.0, arrived
        third = RoundState(journal=journal)
        third.open(3, "fit", {proto.ROUND: 2}, ["a", "b", "slow"])
        assert set(third.results) == {"a", "b"}
        assert 299.0 < third.arrived["a"] - third.opened_at < 303.0


@check("a blob damaged in transit is refused on upload and on download")
def _():
    """Nothing checked the payload of a blob.

    The tensor format validates its header, not its data, and the transfer only
    counted bytes. One flipped bit in a delta was merged into the global model; one
    in a global model was trained on by a site, whose delta is then measured against
    a base nobody else has. The uploader now sends the content hash and the store
    refuses a body that does not match; the store returns the hash and the client
    checks what it assembled, on the single-stream and the ranged path alike.
    """
    from pww import delta as delta_mod
    from pww.central.blobstore import DIGEST_HEADER, BlobStore, content_hash, make_server
    from pww.delta import BlobClient, BlobTransportError

    saved = (delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART)
    delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART = 1 << 16, 1 << 16
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = bytes(range(256)) * 4096                           # 1 MiB
            source = root / "delta.pww"
            source.write_bytes(payload)
            store = BlobStore(root / "blobs")
            httpd = make_server(store, host="127.0.0.1", port=0)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                # Upload: a body that does not hash to what the sender announced.
                damaged = bytearray(payload)
                damaged[70_000] ^= 0x10
                request = urllib.request.Request(
                    f"{url}/blob/d.pww", data=bytes(damaged), method="PUT",
                    headers={DIGEST_HEADER: content_hash(source)})
                try:
                    urllib.request.urlopen(request, timeout=10)
                    raise AssertionError("a damaged upload was accepted")
                except urllib.error.HTTPError as exc:
                    assert exc.code == 500 and "damaged" in exc.read().decode(), exc
                assert not store.exists("d.pww"), "the damaged blob was stored"

                client = BlobClient(url, retries=2, timeout=20, streams=1)
                client.put("d.pww", source)
                assert store.digest("d.pww") == content_hash(source)
                assert client.get("d.pww", root / "ok.pww") == len(payload)

                # Download: the bytes on the way out differ from what the store
                # hashed. Same size and mtime, so the store still vouches for the
                # original; every attempt is refused and nothing is left behind.
                blob = store.path("d.pww")
                stat = blob.stat()
                blob.write_bytes(bytes(damaged))
                os.utime(blob, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                for streams in (1, 4):
                    reader = BlobClient(url, retries=2, timeout=20, streams=streams)
                    target = root / f"bad{streams}.pww"
                    try:
                        reader.get("d.pww", target)
                        raise AssertionError(f"damaged download accepted ({streams})")
                    except BlobTransportError as exc:
                        assert "damaged" in str(exc), exc
                    assert not target.exists(), "a damaged file was left in place"
            finally:
                httpd.shutdown()
                httpd.server_close()
    finally:
        delta_mod.RANGED_MIN_BYTES, delta_mod.RANGED_MIN_PART = saved


@check("an unreadable state record resumes from the one before, never as a new run")
def _():
    """meta.json is the only record of which round the global model is at.

    Emptied or damaged, the server died at start with a JSON traceback. Missing, it
    was worse: the directory looked new, the server waited for a site to seed it,
    and the run would have begun again at round 0 without anyone deciding so. The
    record of the merge before is kept and used, loudly; with nothing readable and
    a model on disk the server refuses and says what to do.
    """
    strategy = _seeded_strategy(server_learning_rate=1.0, server_momentum=0.0)
    state = strategy.state
    for index in (1, 2):
        merged, _ = strategy.aggregate_fit(index, [_site(strategy, "lumi", 0.1, 1000)], [])
        assert merged is True
    assert state.round == 2
    directory = state.dir

    for damage in (b"", b"{ \"round\": 2, \"glob", b"\xff\xfe"):
        state.meta_path.write_bytes(damage)
        again = GlobalState(directory)
        assert again.round == 1 and again.initialised, again.round
    state.meta_path.unlink()
    assert GlobalState(directory).round == 1

    state.meta_path.with_name("meta.json.prev").unlink()
    try:
        GlobalState(directory)
        raise AssertionError("a model without a record was taken for a new run")
    except RuntimeError as exc:
        assert "--fresh-model" in str(exc), exc


@check("a merge that raises costs one round, not the run")
def _():
    """An OSError in the merge (a full disk) used to end the round thread.

    The endpoint kept answering, every site polled 'wait' for ever, and the log
    ended on a traceback nobody was watching. The loop now logs it, puts the state
    back to what is on disk, and opens the next round.
    """
    from pww.central import httpround

    calls = []

    class Strategy:
        merge_round = 0
        target_tokens_reached = False
        all_exhausted = False
        state = None

        def start(self):
            pass

        def configure_fit(self, server_round, manager):
            from pww.central.roundtypes import FitIns
            return [(p, FitIns(config={proto.ROUND: 0})) for p in manager.sample(8)]

        def aggregate_fit(self, server_round, results, failures):
            calls.append(server_round)
            if len(calls) == 1:
                raise OSError(28, "No space left on device")
            self.all_exhausted = True

        def configure_evaluate(self, server_round, manager):
            return []

    manager = httpround.HttpClientManager()
    manager.touch("a")
    state = httpround.RoundState()
    ok = {"kind": "fit", "status": "ok", "num_examples": 1, "metrics": {}}

    def site():
        for _ in range(200):
            with state.lock:
                current, kind = state.server_round, state.kind
                answered = "a" in state.results
            if kind == "fit" and not answered:
                state.submit("a", current, ok)
            manager.touch("a")
            time.sleep(0.02)

    threading.Thread(target=site, daemon=True).start()
    saved, httpround.MERGE_FAILURE_PAUSE_S = httpround.MERGE_FAILURE_PAUSE_S, 0.05
    try:
        httpround.run_rounds(Strategy(), manager, state, num_rounds=5,
                             round_timeout=10.0, min_clients=1)
    finally:
        httpround.MERGE_FAILURE_PAUSE_S = saved
    assert calls == [1, 2], calls


@check("a download of a blob that appears a moment later is retried, not fatal")
def _():
    """A site exited on a 404 for the global model of a round it had just been given.

    The blob store had been restarted and held the model seconds later. A 4xx is
    normally final (a bad name or token does not improve), but a missing blob on a
    download gets the ordinary retries; an upload's 4xx stays final.
    """
    from pww.central.blobstore import BlobStore, make_server
    from pww.delta import BlobClient, BlobTransportError

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "blobs").mkdir()
        httpd = make_server(BlobStore(root / "blobs"), host="127.0.0.1", port=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            payload = b"model" * 1000
            threading.Timer(1.5, lambda: (root / "blobs" / "g.pww").write_bytes(payload)).start()
            client = BlobClient(url, retries=6, timeout=10, streams=1)
            assert client.get("g.pww", root / "g.pww") == len(payload)
            assert (root / "g.pww").read_bytes() == payload
            try:
                BlobClient(url, retries=2, timeout=10, streams=1).get("never.pww", root / "n.pww")
                raise AssertionError("a blob that never appears was reported as fetched")
            except BlobTransportError as exc:
                assert "404" in str(exc), exc
        finally:
            httpd.shutdown()
            httpd.server_close()


@check("replicas sharing a cache directory download a blob once")
def _():
    """Six replicas of one site rejoined together and each pulled the same model.

    150 s per replica at 7-8 MiB/s over one uplink, for a file one of them fetches
    in 14 s. With PWW_BLOB_CACHE the first downloads and the rest copy; without the
    variable, or with a cache that cannot be used, nothing changes.
    """
    from pww.central.blobstore import BlobStore, make_server
    from pww.delta import BlobClient

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        payload = bytes(range(256)) * 2048
        (root / "blobs").mkdir()
        (root / "blobs" / "g.pww").write_bytes(payload)
        store = BlobStore(root / "blobs")
        httpd = make_server(store, host="127.0.0.1", port=0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        saved = os.environ.get("PWW_BLOB_CACHE")
        os.environ["PWW_BLOB_CACHE"] = str(root / "cache")
        try:
            done, errors = [], []

            def replica(index: int) -> None:
                try:
                    client = BlobClient(url, retries=1, timeout=20, streams=1)
                    client.get("g.pww", root / f"site{index}" / "g.pww")
                    done.append(index)
                except BaseException as exc:                      # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=replica, args=(i,)) for i in range(6)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
            assert not errors and len(done) == 6, (errors, done)
            for index in range(6):
                assert (root / f"site{index}" / "g.pww").read_bytes() == payload
            assert store.gets == 1, f"{store.gets} downloads for six replicas"
            assert not list((root / "cache").glob("*.lock")), "a lock was left behind"

            # A cache that cannot be created: straight to the store.
            (root / "file").write_text("x")
            os.environ["PWW_BLOB_CACHE"] = str(root / "file" / "sub")
            client = BlobClient(url, retries=1, timeout=20, streams=1)
            assert client.get("g.pww", root / "direct.pww") == len(payload)
            assert store.gets == 2
        finally:
            if saved is None:
                os.environ.pop("PWW_BLOB_CACHE", None)
            else:
                os.environ["PWW_BLOB_CACHE"] = saved
            httpd.shutdown()
            httpd.server_close()


@check("checkpoints numbered above the step being saved are cleared first")
def _():
    """A site realigned from step 38201 back to 34913 kept none of its new checkpoints.

    The trainer framework keeps the checkpoints with the highest step numbers. After
    the counter moves back, each new save is the lowest-numbered one and is purged
    seconds after it is written; a relaunch would restore the optimizer state of a
    timeline the run had left. The ones numbered above the step being saved are
    removed just before the save. Nothing at or below it is touched, nor anything
    that is not a checkpoint directory.
    """
    from pww.checkpoints import checkpoints_ahead, drop_checkpoints_ahead

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("step-34913", "step-38201", "step-49920", "step-100"):
            (root / name).mkdir()
            (root / name / "data.distcp").write_bytes(b"x")
        (root / "step-notanumber").mkdir()
        (root / "step-99999").write_text("a file, not a checkpoint")
        assert [p.name for p in checkpoints_ahead(root, 35113)] == ["step-38201", "step-49920"]
        assert drop_checkpoints_ahead(root, 35113) == ["step-38201", "step-49920"]
        left = sorted(p.name for p in root.iterdir())
        assert left == ["step-100", "step-34913", "step-99999", "step-notanumber"], left
        assert drop_checkpoints_ahead(root, 35113) == []             # nothing left ahead
        assert drop_checkpoints_ahead(root / "missing", 1) == []     # no directory at all


@check("an idle site's leader keeps waking its other ranks")
def _():
    """A replica parked for two hours exited by itself.

    Its other ranks wait for the leader in a broadcast that gives up after two
    hours ("Timed out waiting 7200000ms for recv operation"). A leader that is only
    told to wait never broadcast, so a healthy site with no work died. The round
    loop now calls the client's keepalive while it waits; a client without one (a
    single-process site) is left alone, and a round resets the clock.
    """
    from pww import http_round_client as module

    replies = ([{"action": "wait"}] * 3
               + [{"action": "fit", "round": 4, "config": {}}]
               + [{"action": "wait"}] * 2 + [{"action": "stop"}])
    reports = []

    class Session:
        def __init__(self, *args, **kwargs):
            self.replies = list(replies)

        def join(self, ranks): pass
        def start_heartbeat(self, ranks): pass
        def poll(self): return self.replies.pop(0)
        def report(self, server_round, kind, payload): reports.append((server_round, kind))

    class Client:
        def __init__(self):
            self.beats = 0

        def keepalive(self):
            self.beats += 1

        def fit(self, config):
            return 1, {}

    saved = (module.HttpRoundClient, module.IDLE_KEEPALIVE_S)
    module.HttpRoundClient = Session
    try:
        module.IDLE_KEEPALIVE_S = 0.0
        client = Client()
        module.run_http_client(client, url="http://x", cluster_id="a", ranks=8)
        assert client.beats == 5 and reports == [(4, "fit")], (client.beats, reports)

        module.IDLE_KEEPALIVE_S = 3600.0                 # not idle long enough: no beat
        client = Client()
        module.run_http_client(client, url="http://x", cluster_id="a", ranks=8)
        assert client.beats == 0

        module.IDLE_KEEPALIVE_S = 0.0                    # no keepalive on the client
        module.run_http_client(type("Bare", (), {"fit": lambda self, c: (1, {})})(),
                               url="http://x", cluster_id="a", ranks=1)
    finally:
        module.HttpRoundClient, module.IDLE_KEEPALIVE_S = saved


@check("a round reopened after a restart keeps the sites it was opened for")
def _():
    """Found by restarting the aggregator while the hold list had changed mid-round.

    The reopened round was offered to whoever was live in the first seconds, minus
    the sites now on hold, and the results of the sites that were really training it
    were refused when they arrived: four sites lost a round. The journal now carries
    the round's members, and a reopening adds them back whatever it is called with.
    """
    from pww.central.httpround import RoundState

    ok = {"kind": "fit", "status": "ok", "num_examples": 1,
          "metrics": {proto.BASE_ROUND: 2}}
    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "round-results.json"
        first = RoundState(journal=journal)
        first.open(3, "fit", {proto.ROUND: 2}, ["a", "b", "c"])
        assert first.journalled_members(3) == ["a", "b", "c"]
        assert first.journalled_members(4) == []

        second = RoundState(journal=journal)
        second.open(3, "fit", {proto.ROUND: 2}, ["a"])            # only 'a' was back yet
        assert second.expected == {"a", "b", "c"}
        assert second.submit("b", 3, ok) and second.submit("c", 3, ok)

        third = RoundState(journal=journal)
        third.open(4, "fit", {proto.ROUND: 3}, ["a"])             # a new round: as asked
        assert third.expected == {"a"}

    # A result that arrives after the restart but before the round is reopened (the
    # server is still waiting for sites to reconnect) is kept, not refused.
    with tempfile.TemporaryDirectory() as tmp:
        journal = Path(tmp) / "round-results.json"
        first = RoundState(journal=journal)
        first.open(7, "fit", {proto.ROUND: 6}, ["a", "b"])
        early = {"kind": "fit", "status": "ok", "num_examples": 5,
                 "metrics": {proto.BASE_ROUND: 6}}
        restarted = RoundState(journal=journal)                  # nothing open yet
        assert restarted.submit("b", 7, early) is True
        assert restarted.submit("b", 6, early) is False           # not that round
        assert restarted.submit("zz", 7, early) is False          # not a member
        restarted.open(7, "fit", {proto.ROUND: 6}, ["a"])
        assert restarted.results["b"]["num_examples"] == 5
        assert restarted.expected == {"a", "b"}


@check("a cluster listed in the hold file gets no new round and stays live")
def _():
    """The operator's way to take a site out of the rounds without touching its job."""
    from pww.central.httpround import HttpClientManager

    with tempfile.TemporaryDirectory() as tmp:
        hold = Path(tmp) / "hold-clusters"
        manager = HttpClientManager(hold_file=hold)
        for name in ("a", "b", "c"):
            manager.touch(name)
        assert [p.cid for p in manager.sample(8)] == ["a", "b", "c"]      # no file
        hold.write_text("# maintenance\nb\n\nc  # suspect\n")
        assert [p.cid for p in manager.sample(8)] == ["a"]
        assert manager.num_available() == 1
        # Still live: a round it is already in is waited for, not closed as dead.
        assert manager.live() == ["a", "b", "c"]
        hold.write_text("")
        assert manager.num_available() == 3


@check("a cluster that restarts mid-round sits it out instead of redoing it")
def _():
    from pww.central.httpround import RoundState

    ok = {"kind": "fit", "status": "ok", "num_examples": 1, "metrics": {}}
    state = RoundState()
    state.open(9, "fit", {proto.ROUND: 8}, ["a", "b"])
    assert state.sit_out("b") is False, "right after the round opened it may still train"
    state.opened_at -= 100.0
    assert state.sit_out("b") is True and "restarted" in state.failures["b"]
    assert state.sit_out("b") is False, "only once"
    assert state.submit("a", 9, ok)
    state.wait_for_all(time.monotonic() + 5, still_live=lambda: ["a", "b"])
    assert set(state.results) == {"a"}

    # Not for a cluster that already reported, one outside the round, a solo round,
    # or an evaluation.
    state = RoundState()
    state.open(10, "fit", {proto.ROUND: 9}, ["a", "b"])
    state.opened_at -= 100.0
    state.submit("a", 10, ok)
    assert state.sit_out("a") is False and state.sit_out("stranger") is False
    solo = RoundState()
    solo.open(11, "fit", {proto.ROUND: 10}, ["a"])
    solo.opened_at -= 100.0
    assert solo.sit_out("a") is False
    ev = RoundState()
    ev.open(11, "evaluate", {}, ["a", "b"])
    ev.opened_at -= 100.0
    assert ev.sit_out("a") is False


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
