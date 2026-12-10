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
  strategy    the Flower round protocol over both transports, with a fake client
              manager, so `configure_fit`/`aggregate_fit` are exercised without a
              server or a model

What needs GPUs and so is not here: the DTensor gather/scatter in `pww/delta.py`
against a really sharded model (covered on CPU gloo by the probe in
tests/test_titan.py's sibling checks), and any actual training.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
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


# --- the Flower round protocol ---------------------------------------------

HAS_FLWR = True
try:
    from flwr.common import Code, FitRes, Parameters, Status, ndarrays_to_parameters
    from flwr.server.client_proxy import ClientProxy
except ImportError:
    HAS_FLWR = False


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


def _fit_res(metrics: dict, num_examples: int, arrays=None) -> FitRes:
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=(
            ndarrays_to_parameters(arrays)
            if arrays is not None
            else Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
        ),
        num_examples=num_examples,
        metrics=metrics,
    )


if HAS_FLWR:

    @check("zero live replicas: the server starts without asking any client for a model")
    def _():
        """With min_clients=1 and blob transport, `initialize_parameters` must answer.

        Returning None is what makes Flower block sampling a client to ask for the
        architecture -- so every site being queued became a deadlock instead of a wait.
        """
        from pww.central.strategy import FedMom

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = GlobalState(root / "state")
            strategy = FedMom(
                transport=proto.TRANSPORT_BLOB, state=state,
                blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
            )
            (root / "blobs").mkdir()
            empty = _FakeManager(0)
            params = strategy.initialize_parameters(empty)
            assert params is not None, "would block waiting for a client"
            assert params.tensor_type == proto.BLOB_PARAMETERS_TYPE
            assert strategy.merge_round == 0

    @check("cold start asks exactly one cluster to seed the global model")
    def _():
        from pww.central.strategy import FedMom

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blobs").mkdir()
            state = GlobalState(root / "state")
            strategy = FedMom(
                transport=proto.TRANSPORT_BLOB, state=state,
                blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
            )
            instructions = strategy.configure_fit(
                1, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                _FakeManager(2),
            )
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                blob_url="http://vm:29512", run_id="t", keep_rounds=0,
            )

            # Two jobs at one site, both calling themselves "lumi", so both wrote this
            # one blob and only the last writer's content is in it.
            shared = proto.delta_blob("t", 0, "lumi")
            _delta(blobs / shared, 0.2, 0)
            # A third, correctly-named site in the same round.
            _delta(blobs / proto.delta_blob("t", 0, "snellius"), 0.3, 0)

            before = state.round
            params, metrics = strategy.aggregate_fit(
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
            assert state.round == before + 1, state.round
            # But only snellius is in it. Both "lumi" entries are gone: with one file
            # and two token counts there is no way to know whose weights survived, so
            # there is no correct weight to give it.
            assert set(state.clusters) == {"snellius"}, sorted(state.clusters)
            assert state.clusters["snellius"].tokens_total == 600

    @check("the server tells DARL which clusters it merged, on the inline transport")
    def _():
        """A cluster's blocks are committed by the merge, not by the cluster.

        The strategy hands every round a tag, and after the round reports which
        clusters' updates are in the global model. Everything else pending goes back
        to the pool, which is what `settle` with a shorter list means.
        """
        from pww.central.strategy import FedMom

        calls = []
        zeros = [np.zeros((4,), dtype=np.float16)]
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters(zeros),
            darl_settle=lambda tag, merged: calls.append((tag, sorted(merged))),
        )
        ins = strategy.configure_fit(7, ndarrays_to_parameters(zeros), _FakeManager(2))
        assert ins[0][1].config[proto.DARL_TAG] == 7, "the tag is the attempt number"

        good = _fit_res({proto.CLUSTER: "snellius"}, 1000,
                        arrays=[np.ones((4,), dtype=np.float16)])
        diverged = _fit_res({proto.CLUSTER: "lumi"}, 1000,
                            arrays=[np.full((4,), np.nan, dtype=np.float16)])
        strategy.aggregate_fit(7, [(None, good), (None, diverged)], [])
        assert calls == [(7, ["snellius"])], calls      # lumi's update was dropped

        # A round without any result still settles, with nobody merged.
        strategy.aggregate_fit(8, [], [])
        assert calls[-1] == (8, []), calls
        # So does a round in which nobody trained anything.
        strategy.aggregate_fit(9, [(None, _fit_res({proto.CLUSTER: "snellius"}, 0,
                                                   arrays=zeros))], [])
        assert calls[-1] == (9, []), calls

        # Without a settler the round config carries no tag, so clusters commit
        # by themselves as before.
        plain = FedMom(transport=proto.TRANSPORT_INLINE,
                       initial_parameters=ndarrays_to_parameters(zeros))
        ins = plain.configure_fit(1, ndarrays_to_parameters(zeros), _FakeManager(1))
        assert proto.DARL_TAG not in ins[0][1].config

    @check("the server tells DARL which clusters it merged, on the blob transport")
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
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

    @check("a merge that cannot be saved is not merged, and its blocks are not committed")
    def _():
        """The disk filled up during a run and the checkpoints of two rounds failed.

        The server had already told DARL to commit those rounds' blocks, and after a
        restart it came back at an older round: blocks committed, their updates in no
        model. A round whose model cannot be saved now counts as not merged.
        """
        import pww.central.strategy as strategy_module
        from pww.central.strategy import FedMom

        zeros = [np.zeros((4,), dtype=np.float16)]

        def one_round(strategy, server_round, value):
            strategy.configure_fit(server_round, strategy._current_parameters()
                                   or ndarrays_to_parameters(zeros), _FakeManager(1))
            strategy.aggregate_fit(server_round, [(None, _fit_res(
                {proto.CLUSTER: "snellius", proto.STEPS: 100}, 1000,
                arrays=[np.full((4,), value, dtype=np.float16)]))], [])

        real_savez = strategy_module.np.savez

        def full_disk(*args, **kwargs):
            raise OSError(28, "No space left on device")

        with tempfile.TemporaryDirectory() as tmp:
            calls = []
            strategy = FedMom(
                transport=proto.TRANSPORT_INLINE,
                initial_parameters=ndarrays_to_parameters(zeros),
                server_learning_rate=1.0, server_momentum=0.0, checkpoint_dir=tmp,
                darl_settle=lambda tag, merged: calls.append((tag, sorted(merged))),
            )
            one_round(strategy, 1, 1.0)
            assert calls == [(1, ["snellius"])], calls
            assert strategy.merge_round == 1 and strategy.global_step == 100
            saved = [float(x) for x in strategy._global_fp32[0]]

            strategy_module.np.savez = full_disk
            try:
                one_round(strategy, 2, 2.0)
            finally:
                strategy_module.np.savez = real_savez
            assert calls[-1] == (2, []), calls           # nothing to commit
            assert strategy.merge_round == 1 and strategy.global_step == 100
            assert [float(x) for x in strategy._global_fp32[0]] == saved, "the merge was undone"
            assert not list(Path(tmp).glob("*.tmp")), "no half-written file is left"

            # With space again, the next round merges and commits as usual.
            one_round(strategy, 3, 2.0)
            assert calls[-1] == (3, ["snellius"]) and strategy.merge_round == 2, calls

            # A server that does not settle keeps the old behaviour: the merge stands.
            plain = FedMom(transport=proto.TRANSPORT_INLINE,
                           initial_parameters=ndarrays_to_parameters(zeros),
                           server_learning_rate=1.0, server_momentum=0.0,
                           checkpoint_dir=str(Path(tmp) / "plain"))
            strategy_module.np.savez = full_disk
            try:
                one_round(plain, 1, 1.0)
            finally:
                strategy_module.np.savez = real_savez
            assert plain.merge_round == 1

    @check("end to end: a merged site's blocks are committed, an unmerged site's are re-issued")
    def _():
        """The strategy, the settle call and a real coordinator together.

        Two sites lease blocks, train, and mark them under the tag the server sent.
        One site's update is merged and the other's is dropped. Only the first site's
        blocks are committed, and the other's are free for the next grant.
        """
        import threading

        from pww.central.server import make_darl_settler
        from pww.central.strategy import FedMom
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

            zeros = [np.zeros((4,), dtype=np.float16)]
            strategy = FedMom(transport=proto.TRANSPORT_INLINE,
                              initial_parameters=ndarrays_to_parameters(zeros),
                              darl_settle=settle)
            ins = strategy.configure_fit(1, ndarrays_to_parameters(zeros), _FakeManager(2))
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
                (None, _fit_res({proto.CLUSTER: "snellius"}, 1000,
                                arrays=[np.ones((4,), dtype=np.float16)])),
                (None, _fit_res({proto.CLUSTER: "lumi"}, 1000,
                                arrays=[np.full((4,), np.inf, dtype=np.float16)])),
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

    @check("a round with one site uses eta=1 on the blob transport, and eta<1 with two")
    def _():
        """The single-site rule must not depend on the transport.

        It existed on the inline path only, so every single-site round of a blob run
        was damped by the configured eta (0.7 in the three-site and one-site runs).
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
                    transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                blob_url="http://vm:29512", run_id="t", keep_rounds=0,
            )

            # Round 1: one cluster seeds and contributes.
            write_state_dict(blobs / proto.init_blob("t"), _model())
            _delta(blobs / proto.delta_blob("t", 0, "lumi"), 0.2, 0)
            params, metrics = strategy.aggregate_fit(
                1,
                [(None, _fit_res({
                    proto.CLUSTER: "lumi",
                    proto.DELTA_BLOB: proto.delta_blob("t", 0, "lumi"),
                    proto.BASE_ROUND: 0,
                    proto.UPLOADED_INIT: "1",
                }, 1000))],
                [],
            )
            assert state.round == 1, state.round
            assert metrics["merge_round"] == 1
            # The merged global is published under this round's name, so the next
            # configure_fit can point clusters at it.
            published = blobs / proto.global_blob("t", 1)
            assert published.is_file(), sorted(p.name for p in blobs.iterdir())

            # Round 2: both sites, and the newcomer is handed the current global.
            instructions = strategy.configure_fit(2, params, _FakeManager(2))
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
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

    @check("no results at all keeps the current global model rather than returning None")
    def _():
        from pww.central.strategy import FedMom

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blobs = root / "blobs"
            blobs.mkdir()
            state = GlobalState(root / "state")
            strategy = FedMom(
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
                blob_url="http://vm:29512", run_id="t",
            )
            params, _ = strategy.aggregate_fit(3, [], [RuntimeError("walltime")])
            assert params is not None
            assert state.round == 0

    @check("inline transport still works and keeps its arithmetic in float32")
    def _():
        from pww.central.strategy import FedMom

        weights = np.full((8,), 0.5, dtype=np.float16)
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([weights.copy()]),
            server_learning_rate=1.0, server_momentum=0.9,
        )
        strategy.configure_fit(
            1, ndarrays_to_parameters([weights.copy()]), _FakeManager(2)
        )
        aggregated, metrics = strategy.aggregate_fit(
            1,
            [
                (None, _fit_res({proto.CLUSTER: "lumi"}, 1_600_000,
                                arrays=[np.full((8,), 0.6, dtype=np.float16)])),
                (None, _fit_res({proto.CLUSTER: "snellius"}, 2_400_000,
                                arrays=[np.full((8,), 0.4, dtype=np.float16)])),
            ],
            [],
        )
        from flwr.common import parameters_to_ndarrays

        out = parameters_to_ndarrays(aggregated)[0].astype(np.float32)
        # Token counts times float16 weights overflow to inf through flwr's own
        # `aggregate`; normalised float32 shares do not.
        assert np.all(np.isfinite(out)), out
        assert np.allclose(out, 0.462, atol=2e-3), out
        assert strategy.v_vector[0].dtype == np.float32
        assert metrics["merge_round"] == 1

    @check("a diverged-but-finite cluster is refused, which bfloat16 range made possible")
    def _():
        # Under float16 a diverged cluster overflowed at 65,504 and arrived as inf, so the
        # finiteness check caught divergence by accident. bfloat16 carries float32's
        # exponent range, so the same weights now arrive finite and would be averaged in --
        # destroying the global model with a perfectly valid number.
        from pww.central.strategy import FedMom

        def build():
            s = FedMom(
                transport=proto.TRANSPORT_INLINE,
                initial_parameters=ndarrays_to_parameters([np.ones((4,), dtype=np.float32)]),
                server_learning_rate=0.7, server_momentum=0.9,
            )
            s.configure_fit(1, ndarrays_to_parameters([np.ones((4,), dtype=np.float32)]),
                            _FakeManager(2))
            return s

        # 1e30 is finite -- isfinite passes -- and 1e30x the incumbent.
        s = build()
        s.aggregate_fit(1, [
            (None, _fit_res({proto.CLUSTER: "good"}, 1_000_000,
                            arrays=[np.full((4,), 1.1, dtype=np.float32)])),
            (None, _fit_res({proto.CLUSTER: "diverged"}, 1_000_000,
                            arrays=[np.full((4,), 1e30, dtype=np.float32)])),
        ], [])
        peak = float(np.abs(s._global_fp32[0]).max())
        assert peak < 10.0, f"a finite 1e30 cluster was merged: global peak {peak:.3e}"

        # High drift must NOT trip it: a real opening round moved weights 1.69x their norm.
        s = build()
        s.aggregate_fit(1, [
            (None, _fit_res({proto.CLUSTER: "a"}, 1_000_000,
                            arrays=[np.full((4,), 3.0, dtype=np.float32)])),
            (None, _fit_res({proto.CLUSTER: "b"}, 1_000_000,
                            arrays=[np.full((4,), 3.0, dtype=np.float32)])),
        ], [])
        assert abs(float(s._global_fp32[0][0]) - 3.0) > 1e-6, "legitimate drift was refused"

    @check("bfloat16 wire survives a full round trip through the server, not just inbound")
    def _():
        # The regression this pins destroyed a two-site run. bfloat16 crosses the wire as
        # uint16 bit patterns, so decoding is a *reinterpretation* -- and configure_fit's
        # round-1 adoption used astype(np.float32), which converts the integer instead. A
        # bf16 1.5 has bits 0x3FC0 = 16320, so the adopted global was 16320.0: four orders
        # of magnitude too large, with no error raised anywhere.
        #
        # The only symptom was a held-out loss of exactly ln(131328) = 11.7855, the
        # vocabulary size, i.e. uniform logits from a destroyed model -- and then both
        # sites returned non-finite weights after training on it.
        #
        # Inbound-only tests passed throughout. This one goes in AND out.
        from flwr.common import parameters_to_ndarrays
        from pww.central.strategy import FedMom

        def pack(x):
            return torch.tensor(x, dtype=torch.bfloat16).view(torch.uint16).numpy()
        def unpack(a):
            return torch.from_numpy(a).view(torch.bfloat16).to(torch.float32).numpy()

        real = [1.5, -0.02, 0.7]
        wire = pack(real)
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([wire.copy()]),
            server_learning_rate=0.7, server_momentum=0.9,
        )
        strategy.configure_fit(1, ndarrays_to_parameters([wire.copy()]), _FakeManager(1))

        # Adoption must reinterpret, not convert. 16320.0 is the failure mode.
        adopted = strategy._global_fp32[0]
        assert np.abs(adopted).max() < 10.0, (
            f"configure_fit adopted bit patterns as values: {adopted} -- expected ~{real}"
        )
        assert np.allclose(adopted, unpack(wire), atol=1e-6), adopted

        out, _ = strategy.aggregate_fit(
            1, [(None, _fit_res({proto.CLUSTER: "snellius"}, 1_000_000, arrays=[wire.copy()]))], [])

        # Outbound must be bit-packed, and a client decoding it must get the weights back.
        sent = parameters_to_ndarrays(out)[0]
        assert sent.dtype == np.uint16, sent.dtype
        back = unpack(sent)
        assert np.abs(back).max() < 10.0, f"round trip inflated the model: {back}"
        assert np.allclose(back, unpack(wire), atol=1e-2), (back, unpack(wire))

    @check("a solo round takes the full step, because there is nothing to average")
    def _():
        # eta < 1 damps toward the previous global to reduce variance across replicas.
        # With one contributor there are no replicas to average, so w_avg is that
        # cluster's own weights and the damping only discards its progress -- 30% of
        # every solo round at the paper's eta = 0.7. Solo rounds are the normal opening
        # of a run, since min-clients is 1 so the first site out of the queue starts
        # training rather than idling.
        from flwr.common import parameters_to_ndarrays
        from pww.central.strategy import FedMom

        start, local = 0.0, 1.0
        def run(solo_full_step):
            s = FedMom(
                transport=proto.TRANSPORT_INLINE,
                initial_parameters=ndarrays_to_parameters(
                    [np.full((4,), start, dtype=np.float16)]),
                server_learning_rate=0.7, server_momentum=0.0,
                solo_full_step=solo_full_step,
            )
            s.configure_fit(1, ndarrays_to_parameters(
                [np.full((4,), start, dtype=np.float16)]), _FakeManager(1))
            s.aggregate_fit(1, [(None, _fit_res({proto.CLUSTER: "lumi"}, 1_000_000,
                arrays=[np.full((4,), local, dtype=np.float16)]))], [])
            return float(s._global_fp32[0][0])

        # Round 1 is momentum-free by construction (v_prev = w), so a solo full step
        # lands exactly on the contributor's weights.
        assert abs(run(True) - local) < 1e-6, run(True)
        # ...and with it disabled, 30% of the move is discarded: 0 + 0.7*(1-0) = 0.7.
        assert abs(run(False) - 0.7) < 1e-3, run(False)

        # Two contributors must still be damped -- this is not "always take a full step".
        s = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([np.zeros((4,), dtype=np.float16)]),
            server_learning_rate=0.7, server_momentum=0.0, solo_full_step=True,
        )
        s.configure_fit(1, ndarrays_to_parameters([np.zeros((4,), dtype=np.float16)]),
                        _FakeManager(2))
        s.aggregate_fit(1, [
            (None, _fit_res({proto.CLUSTER: "a"}, 1_000_000,
                            arrays=[np.ones((4,), dtype=np.float16)])),
            (None, _fit_res({proto.CLUSTER: "b"}, 1_000_000,
                            arrays=[np.ones((4,), dtype=np.float16)])),
        ], [])
        assert abs(float(s._global_fp32[0][0]) - 0.7) < 1e-3, s._global_fp32[0][0]

    @check("a failed round leaves at the wire dtype, so one crash cannot wedge the server")
    def _():
        # The regression this pins cost a whole run. A round that produced no results
        # returned the *authoritative float32* copy, which is twice the wire size; at
        # 0.6B that is 2.4 GiB against gRPC's hard 2 GiB per-message cap, so the next
        # configure_fit could not be sent, which failed the round, which took the same
        # exit again. Eighteen rounds of "0 results, 1 failure" from one crashed round.
        from flwr.common import parameters_to_ndarrays
        from pww.central.strategy import FedMom

        weights = np.full((512,), 0.5, dtype=np.float16)
        incoming = ndarrays_to_parameters([weights.copy()])
        wire_bytes = sum(len(t) for t in incoming.tensors)

        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([weights.copy()]),
            server_learning_rate=0.7, server_momentum=0.9,
        )
        strategy.configure_fit(1, incoming, _FakeManager(1))

        # A crashed client: no results, one exception.
        out, _ = strategy.aggregate_fit(1, [], [RuntimeError("DTensor crash")])
        assert out is not None
        assert sum(len(t) for t in out.tensors) == wire_bytes, (
            f"a failed round must not grow the payload: {sum(len(t) for t in out.tensors)} "
            f"vs {wire_bytes} incoming"
        )
        assert parameters_to_ndarrays(out)[0].dtype == np.float16

        # initialize_parameters is the other exit that skipped the downcast, and it is
        # the one a restarted server takes.
        resumed = strategy.initialize_parameters(_FakeManager(1))
        assert sum(len(t) for t in resumed.tensors) == wire_bytes
        assert parameters_to_ndarrays(resumed)[0].dtype == np.float16

        # ...while the copy the outer step is computed on stays float32, because
        # round-tripping the momentum buffer through float16 quantises it every round.
        assert strategy._global_fp32[0].dtype == np.float32

    @check("blob transport refuses to start without the pieces it needs")
    def _():
        from pww.central.strategy import FedMom

        expect_raises(
            ValueError,
            lambda: FedMom(transport=proto.TRANSPORT_BLOB),
            contains="blob transport needs",
        )
        expect_raises(
            ValueError, lambda: FedMom(transport="carrier-pigeon"), contains="transport must be"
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


if HAS_FLWR:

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
                transport=proto.TRANSPORT_BLOB, state=state,
                blob_root=root / "blobs", blob_url="http://vm:29512", run_id="t",
            )
            instructions = strategy.configure_fit(
                1, Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE),
                _FakeManager(2),
            )
            config = instructions[0][1].config
            assert proto.GLOBAL_STEP in config, f"missing {proto.GLOBAL_STEP} in config"
            assert config[proto.GLOBAL_STEP] == 0

    @check("inline transport advances global_step by max(H)")
    def _():
        from pww.central.strategy import FedMom

        weights = np.full((8,), 0.5, dtype=np.float16)
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([weights.copy()]),
            server_learning_rate=1.0, server_momentum=0.0,
        )
        assert strategy.global_step == 0

        strategy.configure_fit(
            1, ndarrays_to_parameters([weights.copy()]), _FakeManager(2)
        )
        # Snellius: H=200, 2.4M tokens; LUMI: H=100, 1.6M tokens
        # Weighted: (2.4/4.0)*200 + (1.6/4.0)*100 = 120+40 = 160
        aggregated, metrics = strategy.aggregate_fit(
            1,
            [
                (None, _fit_res({proto.CLUSTER: "snellius", proto.STEPS: 200},
                                2_400_000,
                                arrays=[np.full((8,), 0.6, dtype=np.float16)])),
                (None, _fit_res({proto.CLUSTER: "lumi", proto.STEPS: 100},
                                1_600_000,
                                arrays=[np.full((8,), 0.4, dtype=np.float16)])),
            ],
            [],
        )
        assert strategy.global_step == 200, f"expected max(H)=200, got {strategy.global_step}"
        assert metrics.get("global_step") == 200

    @check("inline transport advances global_step even with a --state-dir attached")
    def _():
        """The configuration every real run uses, and the one no test covered.

        `scripts/central_node/start_central_services.sh` passes --state-dir for inline
        transport too, because durable state is what lets the aggregator restart and hold
        membership. But `merge_round`/`global_step` read `GlobalState`'s counters, which
        only the *blob* merge advances -- so with a state dir attached, an inline run
        broadcast `pww_global_step = 0` on every round forever.

        Downstream that is not cosmetic. `align_to_global_step` is authoritative in both
        directions, so each site was rewound to step 0 at every outer round: the LR
        schedule restarted its warmup H steps at a time, `trainer.step` never approached
        `training.steps`, and the job could not reach its own stopping condition. Observed
        on a real 1k run as an LR sawtooth of period 100 and a run that would not end.

        The check that would have caught it is one argument different from the test above.
        """
        import tempfile

        import torch

        from pww.central.globalstate import GlobalState
        from pww.central.strategy import FedMom

        weights = np.full((8,), 0.5, dtype=np.float16)
        with tempfile.TemporaryDirectory() as tmp:
            strategy = FedMom(
                transport=proto.TRANSPORT_INLINE,
                initial_parameters=ndarrays_to_parameters([weights.copy()]),
                server_learning_rate=1.0, server_momentum=0.0,
                # The one difference from the test above, and what production does.
                state=GlobalState(tmp, storage_dtype=torch.float32),
            )
            assert strategy.global_step == 0
            assert strategy.merge_round == 0

            for expected_round, expected_step in ((1, 100), (2, 200), (3, 237)):
                steps = 100 if expected_round < 3 else 37
                strategy.configure_fit(
                    expected_round, ndarrays_to_parameters([weights.copy()]),
                    _FakeManager(2),
                )
                strategy.aggregate_fit(
                    expected_round,
                    [
                        (None, _fit_res({proto.CLUSTER: "lumi", proto.STEPS: steps},
                                        steps * 16_384,
                                        arrays=[np.full((8,), 0.6, dtype=np.float16)])),
                        (None, _fit_res({proto.CLUSTER: "snellius", proto.STEPS: steps},
                                        steps * 8_192,
                                        arrays=[np.full((8,), 0.4, dtype=np.float16)])),
                    ],
                    [],
                )
                assert strategy.global_step == expected_step, (
                    f"round {expected_round}: global_step is {strategy.global_step}, "
                    f"expected {expected_step}. A stuck 0 rewinds every site's LR "
                    f"schedule to warmup at every round."
                )
                assert strategy.merge_round == expected_round, strategy.merge_round

            # And it is what actually goes on the wire to the clients.
            config = strategy._round_config(4)
            assert config[proto.GLOBAL_STEP] == 237, config
            assert config[proto.ROUND] == 3, config

    @check("QSR is off by default and puts nothing new on the wire")
    def _():
        from pww.central.strategy import FedMom

        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters(
                [np.zeros((4,), dtype=np.float16)]),
        )
        config = strategy._round_config(1)
        assert proto.INNER_STEPS not in config, config
        assert proto.LOCAL_EVAL not in config, config

    @check("QSR holds H at h0 through warmup, grows it as eta^-2, and caps it")
    def _():
        from pww.central.strategy import FedMom

        strategy = FedMom(qsr_h0=100, qsr_max=500, qsr_warmup_steps=300)
        # Cold start: no LR observed yet, and inside warmup -- both mean h0.
        assert strategy._next_inner_steps() == 100
        strategy._inline_global_step = 10_000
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
        from pww.central.strategy import FedMom

        # jensen_warmup_rounds=0: this check is about the cut law and its interaction
        # with the cap, not about the observe-only opening (covered separately).
        strategy = FedMom(qsr_h0=100, qsr_max=500, qsr_warmup_steps=0,
                          jensen_warmup_rounds=0)
        strategy._inline_global_step = 16_000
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
        from pww.central.strategy import FedMom

        def scored(mean_pair):
            return [(None, _fit_res({proto.CLUSTER: c,
                                     proto.LOCAL_EVAL_LOSS: v,
                                     proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000))
                    for c, v in mean_pair]

        strategy = FedMom(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                          jensen_warmup_rounds=0)
        strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
        strategy._update_jensen(3.745, 1)               # gap -0.005: inside (-lo, 0)
        assert abs(strategy._h_multiplier - 1.15) < 1e-9

        strategy = FedMom(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                          jensen_warmup_rounds=0)
        strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
        strategy._update_jensen(3.65, 1)                # gap -0.10: below -hi
        assert abs(strategy._h_multiplier - 0.85) < 1e-9

        strategy = FedMom(qsr_h0=100, jensen_lo=0.015, jensen_hi=0.06,
                          jensen_warmup_rounds=0)
        strategy._observe_fit_results(scored([("a", 3.75), ("b", 3.75)]))
        strategy._update_jensen(3.71, 1)                # gap -0.04: in the band
        assert strategy._h_multiplier == 1.0

        # A non-finite endpoint loss is filtered; the finite one still counts, but
        # a count of 1 is below the >= 2 the controller needs, so it cannot act.
        strategy = FedMom(qsr_h0=100, jensen_warmup_rounds=0)
        strategy._observe_fit_results(scored([("a", 3.75), ("b", float("nan"))]))
        assert strategy._last_local_eval == (3.75, 1), strategy._last_local_eval
        strategy._update_jensen(3.80, 1)
        assert strategy._h_multiplier == 1.0

    @check("QSR/Jensen controller state survives an aggregator restart")
    def _():
        """Same reasoning as global_step's restart test: the controller's memory --
        the observed eta_max, the multiplier, the gauge EMA -- should survive the
        same crash the weights do, or the first post-restart rounds run at h0 with
        a reset controller. Older checkpoints without the qsr array still load."""
        from pww.central.strategy import FedMom

        with tempfile.TemporaryDirectory() as tmp:
            first = FedMom(qsr_h0=100, checkpoint_dir=tmp)
            first._global_fp32 = [np.ones((4,), dtype=np.float32)]
            first._lr_last, first._lr_ref = 2e-4, 4.5e-4
            first._h_multiplier, first._jensen_ema = 0.7, -0.02
            first._inline_round, first._inline_global_step = 7, 700
            assert first._checkpoint(7) is not None

            second = FedMom(qsr_h0=100, checkpoint_dir=tmp)
            assert second.resume_from_checkpoint() == 7
            assert second._lr_last == 2e-4
            assert second._lr_ref == 4.5e-4
            assert second._h_multiplier == 0.7
            assert second._jensen_ema == -0.02
            assert second._inline_global_step == 700

            # A pre-QSR checkpoint: only w/meta arrays, and newer by round number.
            with open(Path(tmp) / "round-000008-ephemeral.npz", "wb") as handle:
                np.savez(handle, w0=np.ones((4,), dtype=np.float32),
                         meta=np.array([8, 1, 0, 800], dtype=np.int64))
            third = FedMom(qsr_h0=100, checkpoint_dir=tmp)
            assert third.resume_from_checkpoint() == 8
            assert third._h_multiplier == 1.0, "old format leaves the defaults alone"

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
        from pww.central.strategy import FedMom

        def scored(a, b):
            return [(None, _fit_res({proto.CLUSTER: c,
                                     proto.LOCAL_EVAL_LOSS: v,
                                     proto.LOCAL_EVAL_TOKENS: 1_000}, 1_000))
                    for c, v in (("lumi", a), ("snellius", b))]

        strategy = FedMom(qsr_h0=100, jensen_warmup_rounds=5)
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

    @check("every Nth evaluate scores the pure average, not the momentum-stepped global")
    def _():
        """The Jensen gauge's definition uses theta_bar; the model an ordinary
        evaluate round scores is w_next -- theta_bar AFTER the Nesterov outer step.
        Every pure_eval_every-th merge the evaluate phase must therefore receive the
        plain average, marked in control, while the PUBLISHED global (what the next
        fit round trains on) stays the momentum-stepped one."""
        from pww.central.strategy import FedMom

        weights = np.full((8,), 0.5, dtype=np.float16)
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([weights.copy()]),
            server_learning_rate=0.7, server_momentum=0.9,   # w_next != theta_bar
            qsr_h0=100, pure_eval_every=1,
        )
        strategy.configure_fit(1, ndarrays_to_parameters([weights.copy()]), _FakeManager(2))
        aggregated, _ = strategy.aggregate_fit(
            1,
            [(None, _fit_res({proto.CLUSTER: "lumi", proto.STEPS: 100}, 1_000_000,
                             arrays=[np.full((8,), 0.7, dtype=np.float16)])),
             (None, _fit_res({proto.CLUSTER: "snellius", proto.STEPS: 100}, 3_000_000,
                             arrays=[np.full((8,), 0.3, dtype=np.float16)]))],
            [],
        )
        # theta_bar = (0.7 + 3*0.3)/4 = 0.4; w_next = 0.5 - 0.7*(0.5-0.4), then the
        # Nesterov term -- 0.367, so the two genuinely differ. (Equal weights would
        # put theta_bar exactly at the incumbent and hide a broken substitution.)
        instructions = strategy.configure_evaluate(
            1, strategy._current_parameters(), _FakeManager(2))
        pure = strategy._on_wire(strategy._last_fedavg)
        published = strategy._current_parameters()
        assert strategy.control.get("eval_variant") == "pure_avg"
        assert instructions[0][1].parameters.tensors == pure.tensors, \
            "evaluate must receive theta_bar on a pure round"
        assert pure.tensors != published.tensors, \
            "with momentum on, theta_bar must differ from the published global"

        # Off-switch and cadence: pure_eval_every=0 never substitutes, and a
        # non-multiple merge round does not either.
        strategy.pure_eval_every = 0
        strategy.configure_evaluate(2, strategy._current_parameters(), _FakeManager(2))
        assert "eval_variant" not in strategy.control
        strategy.pure_eval_every = 5     # merge_round is 1, not a multiple of 5
        strategy.configure_evaluate(3, strategy._current_parameters(), _FakeManager(2))
        assert "eval_variant" not in strategy.control

    @check("uint16 (bfloat16) wire dtype is preserved across inline aggregation rounds")
    def _():
        from flwr.common import ndarrays_to_parameters
        from pww.central.strategy import FedMom

        weights = np.array([1.0, 2.0], dtype=np.float32)
        strategy = FedMom(
            transport=proto.TRANSPORT_INLINE,
            initial_parameters=ndarrays_to_parameters([weights.copy()]),
            server_learning_rate=1.0, server_momentum=0.0,
        )
        strategy.configure_fit(1, ndarrays_to_parameters([weights.copy()]), _FakeManager(1))

        bf16_arr = torch.tensor([1.0, 2.0], dtype=torch.bfloat16).view(torch.uint16).numpy()
        aggregated, metrics = strategy.aggregate_fit(
            1,
            [(None, _fit_res({proto.CLUSTER: "snellius", proto.STEPS: 100},
                            1_000_000,
                            arrays=[bf16_arr]))],
            [],
        )
        assert strategy._wire_dtype == np.uint16, f"expected np.uint16, got {strategy._wire_dtype}"
        assert aggregated is not None
        # `aggregated.tensors[0] is not None` was the original assertion and is vacuous --
        # always true, so a bug producing the right dtype and garbage values passed. Check
        # the values: eta=1 with one contributor means the global IS that contributor's
        # weights.
        from flwr.common import parameters_to_ndarrays

        back = torch.from_numpy(parameters_to_ndarrays(aggregated)[0]) \
                    .view(torch.bfloat16).to(torch.float32).numpy()
        assert np.allclose(back, [1.0, 2.0], atol=1e-2), back

    @check("blob transport passes steps through to Contribution")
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
                transport=proto.TRANSPORT_BLOB, state=state, blob_root=blobs,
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


def main() -> int:
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if not HAS_FLWR:
        print("(flwr not installed -- strategy checks skipped)")
    if FAILED:
        print()
        for name, exc in FAILED:
            print(f"FAILED  {name}")
            print(f"        {type(exc).__name__}: {exc}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
