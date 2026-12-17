"""CPU test for the experimental ADMM / PDMM outer step (titan/consensus.py).

    python3 tests/test_consensus.py

Three sites with *different* least-squares losses, the real `ConsensusState` on each,
and a server that only averages the uploaded deltas -- exactly what
configs/central_aggregator_consensus.yaml makes the central node do. Both methods must
reach the centralised solution, which plain averaging of locally-trained models does
not on heterogeneous sites. The phase's inner solve is gradient descent through
`add_prox_grad`, the same hook the trainer calls after backward.

`pww.titan` is loaded without its package __init__ when torchtitan is not importable,
as in tests/test_stream.py; the code under test is the real module either way.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))
try:
    import torchtitan.components.dataloader  # noqa: F401
except Exception:  # noqa: BLE001
    for name in [m for m in sys.modules if m.split(".")[0] == "torchtitan"]:
        del sys.modules[name]
    import pww  # noqa: F401

    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package

from pww.titan.consensus import ConsensusState  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
K, DIM, ROWS = 3, 12, 30
A = [torch.randn(ROWS, DIM) * (1 + k) for k in range(K)]
B = [A[k] @ torch.randn(DIM) * (1 + k) + torch.randn(ROWS) for k in range(K)]
X_STAR = torch.linalg.solve(sum(a.T @ a for a in A), sum(a.T @ b for a, b in zip(A, B)))


class Site(torch.nn.Module):
    """Two parameters, so the walk over named parameters is exercised."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Parameter(torch.zeros(DIM // 2))
        self.tail = torch.nn.Parameter(torch.zeros(DIM - DIM // 2))

    def vector(self) -> torch.Tensor:
        return torch.cat([self.head, self.tail])

    def load(self, vector: torch.Tensor) -> None:
        with torch.no_grad():
            self.head.copy_(vector[: DIM // 2])
            self.tail.copy_(vector[DIM // 2:])


def run(method: str, rho: float, rounds: int, inner: int = 400) -> tuple[float, float]:
    sites = [Site() for _ in range(K)]
    states = [ConsensusState([site], method, rho) for site in sites]
    # Step size from the smoothness of f_k + the penalty, so the inner solve converges.
    steps = [1.0 / (float(torch.linalg.eigvalsh(A[k].T @ A[k])[-1]) + rho) for k in range(K)]
    z = torch.zeros(DIM)
    for r in range(rounds):
        deltas = []
        for k, (site, state) in enumerate(zip(sites, states)):
            site.load(z)
            state.begin_round(f"global-r{r}")
            for _ in range(inner):
                site.zero_grad()
                loss = 0.5 * (A[k] @ site.vector() - B[k]).pow(2).sum()
                loss.backward()
                state.add_prox_grad()
                with torch.no_grad():
                    for p in site.parameters():
                        p.sub_(p.grad, alpha=steps[k])
            trained = site.vector().detach().clone()
            state.to_message(inner)
            deltas.append(site.vector().detach() - z)          # what the gather uploads
            state.restore()
            assert torch.equal(site.vector().detach(), trained), "restore lost the weights"
        z = z + sum(deltas) / K                                # the whole server step
    error = float((z - X_STAR).norm() / X_STAR.norm())
    dual_sum = float(sum(torch.cat([t.flatten() for t in s.w]) for s in states).norm())
    return error, dual_sum


def main() -> int:
    failed = 0
    naive = torch.stack([torch.linalg.lstsq(A[k], B[k]).solution for k in range(K)]).mean(0)
    print(f"average of locally solved models: rel. error "
          f"{float((naive - X_STAR).norm() / X_STAR.norm()):.2e}")
    for method, rounds in (("admm", 300), ("pdmm", 150)):
        error, dual_sum = run(method, rho=40.0, rounds=rounds)
        ok = error < 1e-6 and dual_sum < 1e-6
        failed += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {method}: rel. error to the centralised "
              f"solution {error:.2e} after {rounds} rounds, |sum of duals| {dual_sum:.2e}")

    # A round whose global model did not change must not move the dual.
    site = Site()
    state = ConsensusState([site], "admm", 1.0)
    state.begin_round("g0")
    site.load(torch.ones(DIM))
    state.to_message(1)
    state.restore()
    site.load(torch.zeros(DIM))
    state.begin_round("g0")
    ok = all(float(t.abs().max()) == 0.0 for t in state.w)
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  an unchanged global model leaves the dual alone")
    # A phase that trained nothing uploads nothing and must leave the weights alone.
    state.begin_round("g1")
    site.load(torch.full((DIM,), 3.0))
    state.to_message(0)
    ok = bool(torch.all(site.vector() == 3.0))
    failed += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  a zero-step phase does not touch the weights")
    print(f"\n{4 - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
