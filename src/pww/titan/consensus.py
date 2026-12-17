"""ADMM / PDMM consensus as the outer step, site side. Experimental.

The production outer step averages each site's delta and applies it with Nesterov
momentum (central/globalstate.py). This module tests a different family: solve

    minimise  sum_i f_i(x_i)   subject to   x_i = z  for every site i

where f_i is the LM loss on site i's data and z is the global model, with the
Primal-Dual Method of Multipliers (Sherson, Heusdens, Kleijn, arXiv:1706.02654) or
ADMM on the star graph sites <-> server. Each site keeps one extra model-sized
variable, its scaled dual w_i, and trains its round on

    f_i(x)  +  rho/2 * || x - (z - w_i) ||^2

i.e. the ordinary loss plus a pull toward the global model shifted by the dual. The
gradient of the penalty, rho * (x - z + w_i), is added after backward and before
gradient clipping; the inner optimiser is otherwise untouched.

The server needs no new code
----------------------------
Both methods end a round with "z_new = average over sites of some vector", so the site
uploads that vector as a *modified delta* m_i and the server runs plain averaging --
outer step size 1, no momentum, no outer weight decay, no clipping
(configs/central_aggregator_consensus.yaml). With d_i = x_i - z the site's own change:

    ADMM   z_new = mean(x_i + w_i)       m_i = d_i + w_i      w_i += x_i - z_new
    PDMM   z_new = mean(2 x_i - c_i)     m_i = 2 d_i + w_i    w_i += d_i + (x_i - z_new)

(c_i = z - w_i is the paper's z_{i|s}/rho; the PDMM line is Alg. 3 run sites-then-server,
i.e. Peaceman-Rachford. ADMM is its averaged, Douglas-Rachford, form.) At a fixed point
every x_i equals z, the w_i sum to zero, and rho * w_i = -grad f_i(z): the stationarity
condition of the centralised problem.

What this prototype does not do
-------------------------------
* The dual is not checkpointed. A job that restarts begins again from w_i = 0.
* The dual update assumes the site's last upload was merged. Ranks other than 0 cannot
  know whether it was, and all ranks must take the same decision, so the rule is "the
  global model changed and the last phase trained at least one step". A round the
  server dropped therefore perturbs w_i once.
* Sites are weighted by tokens on the server, as in production. The derivation above
  is for equal weights; with unequal sites the fixed point is still a consensus point
  but the duals no longer sum to zero exactly.
* Blob transport only, no pipeline parallelism (same limits as delta.py).

Everything here is rank-local arithmetic on the shards a rank owns: no collectives, so
it cannot desynchronise the ranks as long as every rank calls the same methods at the
same points -- which flower_client.py's leader path and worker loop do.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..delta import _named_parameters, reshard_fsdp_modules
from ..logging_utils import get_logger

logger = get_logger("pww.titan.consensus")

METHODS = ("admm", "pdmm")


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """The shard of `tensor` this rank owns, as a plain tensor sharing its storage."""
    to_local = getattr(tensor, "to_local", None)
    return (to_local() if to_local is not None else tensor).detach()


class ConsensusState:
    """One site's dual variable and the per-round bookkeeping around it."""

    def __init__(self, model_parts: list[nn.Module], method: str, rho: float):
        if method not in METHODS:
            raise ValueError(f"consensus method must be one of {METHODS}, got {method!r}")
        if rho <= 0.0:
            raise ValueError(f"consensus_rho must be > 0, got {rho}")
        self.model_parts = model_parts
        self.method = method
        self.rho = float(rho)
        # m_i = gain * d_i + w_i
        self.gain = 2.0 if method == "pdmm" else 1.0
        self.z: list[torch.Tensor] | None = None        # global model, this rank's shards
        self.w: list[torch.Tensor] | None = None        # scaled dual
        self._x_end: list[torch.Tensor] | None = None   # weights at the end of the phase
        self._d_end: list[torch.Tensor] | None = None   # x_end - z of that phase
        self._reference = ""
        self.rounds = 0

    def _params(self) -> list[torch.Tensor]:
        return [param for _key, param in _named_parameters(self.model_parts)]

    # --- round boundaries ----------------------------------------------------

    @torch.no_grad()
    def begin_round(self, reference: str) -> None:
        """Call right after the round's global model is in the parameters."""
        reshard_fsdp_modules(self.model_parts)
        z_new = [_local(p).clone() for p in self._params()]
        if self.w is None:
            self.w = [torch.zeros_like(t) for t in z_new]
        elif self._x_end is not None and reference != self._reference:
            for w, x, d, zn in zip(self.w, self._x_end, self._d_end, z_new):
                if self.method == "pdmm":
                    w.add_(d)
                w.add_(x - zn)
        self.z = z_new
        self._x_end = self._d_end = None
        self._reference = reference
        self.rounds += 1

    @torch.no_grad()
    def add_prox_grad(self, scale: float = 1.0) -> None:
        """Add ``scale * rho * (x - z + w)`` to the gradients. After backward.

        `scale` is 1/N under N-step gradient accumulation: torchtitan divides each
        microbatch loss by N, and this is called once per microbatch.
        """
        if self.z is None:
            return
        alpha = self.rho * scale
        for param, z, w in zip(self._params(), self.z, self.w):
            if param.grad is None:
                continue
            grad = _local(param.grad)
            grad.add_(_local(param) - z + w, alpha=alpha)

    @torch.no_grad()
    def to_message(self, steps: int) -> dict[str, float]:
        """Replace the weights by ``z + m_i`` so the ordinary delta gather uploads m_i.

        Call after the phase and before `stream_gather_delta`; `restore` puts the
        trained weights back afterwards. A phase that trained nothing leaves the
        weights alone -- its delta is not uploaded, and the dual must not move.
        Returns rank-local diagnostics (this rank's shards only).
        """
        if self.z is None or steps <= 0:
            self._x_end = None
            return {}
        reshard_fsdp_modules(self.model_parts)
        x_end, d_end = [], []
        d_sq = w_sq = z_sq = 0.0
        for param, z, w in zip(self._params(), self.z, self.w):
            local = _local(param)
            x = local.clone()
            d = x - z
            x_end.append(x)
            d_end.append(d)
            d_sq += float(d.pow(2).sum())
            w_sq += float(w.pow(2).sum())
            z_sq += float(z.pow(2).sum())
            local.copy_(z + self.gain * d + w)
        self._x_end, self._d_end = x_end, d_end
        z_norm = z_sq ** 0.5 or 1.0
        return {"consensus_drift": d_sq ** 0.5 / z_norm, "consensus_dual": w_sq ** 0.5 / z_norm}

    @torch.no_grad()
    def restore(self) -> None:
        """Put the trained weights back after the gather."""
        if self._x_end is None:
            return
        reshard_fsdp_modules(self.model_parts)
        for param, x in zip(self._params(), self._x_end):
            _local(param).copy_(x)


def build_consensus(model_parts: list[nn.Module], flower_cfg: Any) -> ConsensusState | None:
    method = str(getattr(flower_cfg, "consensus", "") or "").lower()
    if method in ("", "none", "fedmom"):
        return None
    state = ConsensusState(model_parts, method, float(getattr(flower_cfg, "consensus_rho", 0.0)))
    logger.info(
        "consensus outer step: %s, rho=%g -- the central node must run plain averaging "
        "(configs/central_aggregator_consensus.yaml)", method, state.rho,
    )
    return state
