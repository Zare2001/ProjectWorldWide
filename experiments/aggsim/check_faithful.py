"""Two checks the simulation rests on.

1. `aggsim.outer_step` gives the same numbers as the production
   `GlobalState.merge` over several rounds, including clipping, momentum and outer
   weight decay.
2. PDMM (arXiv:1706.02654, Alg. 3) on the star graph, with the primal update solved
   exactly, converges to the centralized least-squares solution on heterogeneous
   sites -- where averaging locally-solved models (FedAvg with exact local solves)
   does not.
"""
import sys, tempfile
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(Path(__file__).parent))
from aggsim import outer_step
from pww.central.globalstate import Contribution, GlobalState
from pww.tensorio import TensorWriter, TensorFile

torch.manual_seed(0)
shapes = {"a.weight": (7, 5), "b.bias": (5,), "c.weight": (3, 4, 2)}
def write(path, tensors, kind):
    with TensorWriter(path, meta={"round": 0, "kind": kind}) as out:
        for k, t in tensors.items(): out.add(k, t)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    w0 = {k: torch.randn(s) for k, s in shapes.items()}
    write(tmp / "seed.pww", w0, "global")
    state = GlobalState(tmp / "state"); state.initialise_from_file(tmp / "seed.pww")
    w, v = [t.clone() for t in w0.values()], None
    worst = 0.0
    for rnd, (eta, beta, rel, wd, sites) in enumerate([
            (0.7, 0.0, 0.5, 0.009, 3), (0.7, 0.9, 0.5, 0.009, 3), (0.7, 0.9, 0.5, 0.009, 2),
            (0.7, 0.9, 0.05, 0.009, 3), (1.0, 0.0, 0.5, 0.0, 1), (0.7, 0.9, 0.5, 0.009, 3)]):
        deltas = [{k: 0.3 * torch.randn(s) for k, s in shapes.items()} for _ in range(sites)]
        weights = [float(i + 1) for i in range(sites)]
        items = []
        for i, d in enumerate(deltas):
            write(tmp / f"d{rnd}-{i}.pww", d, "delta")
            items.append(Contribution(cluster=f"s{i}", path=tmp / f"d{rnd}-{i}.pww",
                                      weight=weights[i], tokens=1, steps=10, base_round=state.round))
        state.merge(items, server_learning_rate=eta, server_momentum=beta,
                    max_outer_rel=rel, outer_wd_factor=wd)
        shares = [x / sum(weights) for x in weights]
        w, v, _ = outer_step(w, v, [list(d.values()) for d in deltas], shares,
                             eta=eta, beta=beta, max_outer_rel=rel, wd_factor=wd)
        with state.open_global() as g:
            for i, k in enumerate(shapes):
                worst = max(worst, float((g.get(k, torch.float32) - w[i]).abs().max()))
    print(f"1. outer_step vs GlobalState.merge over 6 rounds: max abs diff {worst:.2e}")
    assert worst < 1e-5

# --- 2. convex PDMM ---------------------------------------------------------------
rng = np.random.default_rng(0)
K, d, n = 3, 20, 40
A = [rng.normal(size=(n, d)) * (1 + k) for k in range(K)]            # heterogeneous
b = [A[k] @ rng.normal(size=d) * (1 + k) + rng.normal(size=n) for k in range(K)]
x_star = np.linalg.solve(sum(a.T @ a for a in A), sum(a.T @ y for a, y in zip(A, b)))
fedavg = np.mean([np.linalg.lstsq(a, y, rcond=None)[0] for a, y in zip(A, b)], axis=0)
rho = 30.0
c = [np.zeros(d) for _ in range(K)]; u = [np.zeros(d) for _ in range(K)]
for it in range(400):                         # Alg. 3, synchronous, exact primal update
    x = [np.linalg.solve(A[k].T @ A[k] + rho * np.eye(d), A[k].T @ b[k] + rho * c[k]) for k in range(K)]
    x_s = -np.mean(u, axis=0)
    new_u = [c[k] - 2 * x[k] for k in range(K)]
    c = [u[k] + 2 * x_s for k in range(K)]
    u = new_u
rel = lambda z: np.linalg.norm(z - x_star) / np.linalg.norm(x_star)
print(f"2. least squares, 3 heterogeneous sites: PDMM rel. error {rel(x_s):.2e} after 400 "
      f"iterations; average of local solutions {rel(fedavg):.2e}")
assert rel(x_s) < 1e-6
