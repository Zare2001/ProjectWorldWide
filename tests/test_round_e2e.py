"""End to end on CPU: the real aggregator, blob store and site round client over HTTP.

    python3 tests/test_round_e2e.py

Everything that carries a round is the production code: `httpround.serve` with the
real `PWWFedMom` and `GlobalState`, `blobstore.make_server`, and on the site side
`http_round_client.run_http_client` driving `titan.round_client.DiLoCoRoundClient`,
which streams real init, global and delta blobs with `pww.delta`.

Only the trainer is a stand-in. A site "trains" by adding a known constant to every
weight, so the merged global model has a value that can be computed by hand and
compared exactly. No GPUs, no torchtitan and no process group are needed: where
torchtitan is not importable, `pww.titan.trainer` (which needs it) is replaced by an
empty stand-in, because the round client only names its class in a type annotation.
"""

from __future__ import annotations

import socket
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

from pww import fedproto as proto                                  # noqa: E402
from pww.central.blobstore import BlobStore, make_server           # noqa: E402
from pww.central.globalstate import GlobalState                    # noqa: E402
from pww.central.httpround import serve                            # noqa: E402
from pww.central.strategy import FedMom                            # noqa: E402
from pww.http_round_client import run_http_client                  # noqa: E402
from pww.tensorio import TensorFile                                # noqa: E402

TOKEN = "e2e-token"
SEQ_LEN = 8
STEPS = 4
PASSED, FAILED = [], []


def check(name: str):
    def decorator(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:                                   # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn
    return decorator


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeFederated:
    """The part of `FederatedTrainer` the round client calls, with a known 'training'."""

    def __init__(self, cluster: str, dump: Path, shift: float, init: float):
        model = nn.Sequential(nn.Linear(6, 5), nn.Linear(5, 3))
        with torch.no_grad():
            for param in model.parameters():
                param.fill_(init)
        self.trainer = types.SimpleNamespace(model_parts=[model])
        self.job_config = types.SimpleNamespace(
            flower=types.SimpleNamespace(wire_dtype="float32"),
            darl=types.SimpleNamespace(cluster_id=cluster, site=cluster, token=TOKEN,
                                       use_proxy=False),
            job=types.SimpleNamespace(dump_folder=str(dump)),
            training=types.SimpleNamespace(seq_len=SEQ_LEN),
        )
        self.shift = shift
        self.inner_steps = STEPS
        self.phases = 0
        self.tags: list = []
        self.aligned: list[int] = []
        self.evaluated: list[float] = []

    def set_pending_tag(self, tag) -> None:
        self.tags.append(tag)

    def set_grad_accum(self, value: int) -> None:
        pass

    def set_token_lr_mult(self, *args) -> None:
        pass

    def decay_inner_momentum(self) -> None:
        pass

    def align_to_global_step(self, step: int) -> None:
        self.aligned.append(int(step))

    def dp_degree(self) -> int:
        return 1

    def _accum_steps(self) -> int:
        return 1

    def value(self) -> float:
        params = [p.detach().reshape(-1) for p in self.trainer.model_parts[0].parameters()]
        flat = torch.cat(params)
        assert float(flat.max() - flat.min()) < 1e-6, "weights are no longer one constant"
        return float(flat[0])

    def run_inner_phase(self) -> dict:
        with torch.no_grad():
            for param in self.trainer.model_parts[0].parameters():
                param.add_(self.shift)
        self.phases += 1
        return {"loss": 2.0, "steps": STEPS, "tokens": STEPS * SEQ_LEN * 2,
                "exhausted": False, "tokens_per_s": 100.0, "blocks_committed": 1,
                "seconds": 1.0, "lr": 1e-3}

    def validate(self) -> tuple[float, int]:
        # "Loss" is the weight value itself, so the server-side pooled loss says which
        # model each site scored.
        self.evaluated.append(self.value())
        return self.value(), 100


def run_federation(root: Path, *, eta: float, beta: float, rounds: int):
    blob_root = root / "blobs"
    blob_port, round_port = free_port(), free_port()
    blob_httpd = make_server(BlobStore(blob_root), host="127.0.0.1", port=blob_port,
                             token=TOKEN)
    threading.Thread(target=blob_httpd.serve_forever, daemon=True).start()

    state = GlobalState(root / "global", storage_dtype=torch.float32)
    merges: list[list[str]] = []
    pooled: list[float] = []
    settled: list[tuple[int, list[str]]] = []

    def eval_metrics(items):
        pooled.append(sum(n * m["eval_loss"] for n, m in items) / sum(n for n, _ in items))
        return {"eval_loss": pooled[-1]}

    strategy = FedMom(
        state=state, blob_root=blob_root, blob_url=f"http://127.0.0.1:{blob_port}",
        run_id="e2e", server_learning_rate=eta, server_momentum=beta,
        solo_full_step=False, min_fit_clients=2, min_evaluate_clients=2,
        min_available_clients=2, evaluate_metrics_aggregation_fn=eval_metrics,
        darl_settle=lambda tag, merged: settled.append((tag, sorted(merged))),
    )
    inner = strategy._aggregate_blob

    def recording(server_round, results, metrics):
        out = inner(server_round, results, metrics)
        merges.append(sorted(strategy._merged_clusters))
        return out

    strategy._aggregate_blob = recording

    server = threading.Thread(
        target=serve, daemon=True, args=(strategy,),
        kwargs=dict(host="127.0.0.1", port=round_port, token=TOKEN, num_rounds=rounds,
                    round_timeout=30.0, min_clients=2))
    server.start()

    sites = {
        "site-a": FakeFederated("site-a", root / "a", shift=0.25, init=1.0),
        "site-b": FakeFederated("site-b", root / "b", shift=0.75, init=5.0),
    }
    errors: list[BaseException] = []

    def site(name: str) -> None:
        try:
            client = DiLoCoRoundClient(sites[name])
            run_http_client(client, url=f"http://127.0.0.1:{round_port}",
                            cluster_id=name, ranks=1, token=TOKEN)
        except BaseException as exc:                               # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=site, args=(name,), daemon=True) for name in sites]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 150
    for thread in threads + [server]:
        thread.join(timeout=max(0.1, deadline - time.monotonic()))
    blob_httpd.shutdown()
    assert not errors, f"a site failed: {errors!r}"
    assert not any(t.is_alive() for t in threads + [server]), "the run did not finish"
    return state, sites, merges, pooled, settled


def global_value(state: GlobalState) -> float:
    with TensorFile(state.dir / "global.pww") as reader:
        values = torch.cat([tensor.reshape(-1) for _, tensor in reader.items(torch.float32)])
    assert float(values.max() - values.min()) < 1e-6
    return float(values[0])


def expected_run(sites, merges, *, eta: float, beta: float):
    """Replay the outer step by hand from who was merged in each round.

    v_next = w + eta * avg_delta ; w_next = (1 + beta) * v_next - beta * v_prev, with
    v_prev = w before the first merge. A site's delta is its own shift, because every
    site starts a round from the same global model, and the sites report equal tokens,
    so the average is the plain mean. The first round has one site: the cold start
    asks exactly one cluster to seed the global model with its initial weights.
    """
    seeder = merges[0][0]
    w = v_prev = {"site-a": 1.0, "site-b": 5.0}[seeder]
    after = []
    for merged in merges:
        delta = sum(sites[name].shift for name in merged) / len(merged)
        v_next = w + eta * delta
        w, v_prev = (1 + beta) * v_next - beta * v_prev, v_next
        after.append(w)
    return seeder, after


def assert_run(state, sites, merges, pooled, settled, *, eta: float, beta: float):
    both = ["site-a", "site-b"]
    assert state.round == 3, f"merge round {state.round}"
    assert len(merges[0]) == 1 and merges[1:] == [both, both], merges
    seeder, after = expected_run(sites, merges, eta=eta, beta=beta)
    other = "site-b" if seeder == "site-a" else "site-a"
    got = global_value(state)
    assert abs(got - after[-1]) < 1e-4, (got, after)
    # Both sites scored the merged model of every round, and the pooled loss (the
    # stand-in's loss is the weight value) is that model's value.
    assert len(pooled) == 3, pooled
    for loss, want in zip(pooled, after):
        assert abs(loss - want) < 1e-4, (pooled, after)
    for name in both:
        assert len(sites[name].evaluated) == 3, (name, sites[name].evaluated)
    # The seeder trained in all three rounds, the other site in the two after the
    # seed. Each round carries the server's DARL tag and its global step.
    assert sites[seeder].phases == 3 and sites[other].phases == 2
    assert sites[seeder].tags == [1, 2, 3] and sites[other].tags == [2, 3]
    assert sites[seeder].aligned == [0, STEPS, 2 * STEPS], sites[seeder].aligned
    assert sites[other].aligned == [STEPS, 2 * STEPS], sites[other].aligned
    # The server told DARL which clusters each round merged.
    assert settled == [(1, [seeder]), (2, both), (3, both)], settled
    assert state.global_step == 3 * STEPS, state.global_step
    assert state.total_tokens == 5 * STEPS * SEQ_LEN * 2, state.total_tokens


@check("plain averaging over HTTP: seed round, then two-site rounds, exact global model")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        state, sites, merges, pooled, settled = run_federation(
            Path(tmp), eta=1.0, beta=0.0, rounds=3)
        assert_run(state, sites, merges, pooled, settled, eta=1.0, beta=0.0)


@check("FedMom over HTTP: eta and Nesterov momentum reach the merged model exactly")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        state, sites, merges, pooled, settled = run_federation(
            Path(tmp), eta=0.5, beta=0.9, rounds=3)
        assert_run(state, sites, merges, pooled, settled, eta=0.5, beta=0.9)


def main() -> int:
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
