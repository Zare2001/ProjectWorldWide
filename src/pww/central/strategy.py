# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Federated Momentum (FedMom) [Huo et al., 2020], with elastic membership.

Paper: arxiv.org/abs/2002.02090

Three things this does that a stock server-momentum strategy does not, each driven by
what running across queued HPC allocations actually requires.

**Elastic membership.** Clusters arrive when Slurm lets them, not when the run wants
them. Every count of live replicas is a normal state:

  0 live   every site is queued. `initialize_parameters` answers from durable state
           instead of returning None, so the server never blocks asking a client for
           the architecture, and it simply waits in `client_manager` until someone
           connects. Nothing is lost, including across a restart of the server itself.
  1 live   one site trains alone. That is DiLoCo with k=1 -- correct, not degraded --
           and the momentum buffer keeps accumulating across the gap. The outer step
           takes eta=1 on such a round, because with nothing to average eta<1 would
           only discard that site's progress; see `_aggregate_inline`.
  N live   the ordinary case.

A cluster joining at round 400 needs no special handling: `configure_fit` hands every
participant the current global weights before it trains, so a newcomer cannot
contribute an update derived from a stale or freshly-initialised model.

**Generation checking.** A delta is only meaningful against the global model it was
computed from. Each carries its `base_round` and the merge rejects any that do not
match the current merge counter. This is the situation the whole design exists for: a
cluster killed at walltime mid-round and requeued hours later would otherwise have its
stale update averaged in as though it were current. It is the cheap equivalent of the
`quorum_id`/`max_step` guard a peer-to-peer scheme needs a consensus service to get.

**Two transports.** `inline` keeps weights in the gRPC message -- simple, and capped
by gRPC's 2 GiB per-message limit at roughly 1B parameters in float16. `blob` sends
only a name and moves the bytes over HTTP, with the merge streamed one tensor at a
time on the server (see `globalstate.py`), which is what makes 7B and beyond possible
at all.

On not using the forked FedMom
------------------------------
An earlier version of this module preferred `flwr.server.strategy.FedMom` from the
fedmom-strategy fork when it was importable, and fell back to a local class otherwise.
That is now a trap rather than a convenience: the fork has no durable state, no
generation checking, no blob transport, and does its arithmetic in whatever dtype
arrives -- so on a central node with the fork installed, every fix here would be
silently bypassed. The local implementation is therefore always used, and the presence
of the fork is logged and ignored.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from logging import ERROR, INFO, WARNING
from pathlib import Path
from typing import Any

import torch

from .. import fedproto as proto
from ..logging_utils import get_logger

logger = get_logger("pww.central.strategy")

# How much larger than the incumbent global model a cluster's largest weight may be
# before its contribution is refused. See `_aggregate_inline`.
#
# Deliberately loose. A DiLoCo phase from a random initialisation legitimately moves the
# weights by more than their own norm -- drift of 1.69 was measured on a real opening
# round -- so this must not fire on high drift. 1000x is far outside anything training
# produces and far inside the 3.4e38 that bfloat16 will happily carry.
MAX_WEIGHT_GROWTH = 1.0e3

HAS_FLWR = False
try:
    import flwr as fl  # noqa: F401
    HAS_FLWR = True
except ImportError:
    HAS_FLWR = False

FedMom = None

if HAS_FLWR:
    import numpy as np
    from flwr.common import (
        EvaluateIns,
        FitIns,
        FitRes,
        MetricsAggregationFn,
        NDArrays,
        Parameters,
        Scalar,
        ndarrays_to_parameters,
        parameters_to_ndarrays,
    )
    from flwr.common.logger import log
    from flwr.server.client_manager import ClientManager
    from flwr.server.client_proxy import ClientProxy
    from flwr.server.strategy.fedavg import FedAvg

    try:
        from flwr.server.strategy import FedMom as _ForkedFedMom  # noqa: F401
        logger.info(
            "the forked flwr FedMom is installed but deliberately not used -- it has "
            "no durable state, generation checking or blob transport; see this "
            "module's docstring"
        )
    except ImportError:
        pass

    from .globalstate import (
        Contribution,
        GlobalState,
        NonFiniteContribution,
        StaleContribution,
    )

    class PWWFedMom(FedAvg):
        """FedMom with durable state, elastic membership and a choice of transport."""

        def __init__(
            self,
            *,
            fraction_fit: float = 1.0,
            fraction_evaluate: float = 1.0,
            min_fit_clients: int = 1,
            min_evaluate_clients: int = 1,
            min_available_clients: int = 1,
            evaluate_fn: (
                Callable[
                    [int, NDArrays, dict[str, Scalar]],
                    tuple[float, dict[str, Scalar]] | None,
                ]
                | None
            ) = None,
            on_fit_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
            on_evaluate_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
            accept_failures: bool = True,
            initial_parameters: Parameters | None = None,
            fit_metrics_aggregation_fn: MetricsAggregationFn | None = None,
            evaluate_metrics_aggregation_fn: MetricsAggregationFn | None = None,
            server_learning_rate: float = 1.0,
            server_momentum: float = 0.9,
            transport: str = proto.TRANSPORT_INLINE,
            state: GlobalState | None = None,
            blob_root: str | Path | None = None,
            blob_url: str = "",
            run_id: str = "pww",
            keep_rounds: int = 1,
            # Global-model checkpoints, two tiers. See `_checkpoint`.
            checkpoint_dir: str | Path | None = None,
            keep_ephemeral: int = 2,
            persist_every: int = 5,
            keep_persistent: int = 4,
            # eta = 1 for a round with a single contributor. See `_aggregate_inline`.
            solo_full_step: bool = True,
            # Outer momentum (beta) to apply on solo rounds when solo_full_step is True.
            # 0.0 (default) adopts the solo cluster's local weights directly without
            # Nesterov overshoot (prevents 1.9x round-1 overshoot and 10x steady-state
            # gain on top of inner AdamW momentum). Pass None to inherit server_momentum.
            solo_momentum: float | None = 0.0,
            # First N merges run with outer beta=0 (plain FedAvg) while populating the
            # momentum buffer, avoiding Nesterov extrapolation across basins at random init.
            momentum_warmup_rounds: int = 0,
            # Per-tensor relative outer pseudo-gradient clip: ||delta|| <= max_outer_rel * ||w||.
            # 0.0 disables clipping.
            max_outer_rel: float = 0.0,
            # Decoupled outer weight decay coefficient (lambda). Applied once per outer
            # round as (1 - lambda * H * lr) to >=2D tensors on both (v_next, w_next)
            # after Nesterov so outer momentum never compounds inner AdamW weight decay
            # by eta/(1-beta) (7x-10x) and 1D RMSNorm weights are never decayed.
            # Pair with optimizer.weight_decay = 0.0 on the clients. 0.0 disables.
            outer_weight_decay: float = 0.0,
            # Dynamic per-round gradient accumulation balancing across currently live
            # sites (equalizes phase wall-clock so fast sites do useful microbatches
            # instead of idling at the barrier). Adapts immediately when sites join/leave.
            dynamic_balance: bool = False,
            balance_max: int = 8,
            min_site_batch: int = 0,
            throughput_registry: str | Path | None = None,
            # --- Token-triggered WSD linear cooldown. 0 = off (use client step schedule).
            target_tokens: int = 0,
            wsd_decay_fraction: float = 0.2,
            wsd_min_lr_factor: float = 0.01,
            # --- QSR + Jensen-gauge dispersion control. 0 = off, every run before it.
            qsr_h0: int = 0,
            qsr_max: int = 500,
            qsr_warmup_steps: int = 0,
            qsr_lr_max: float = 0.0,
            jensen_lo: float = 0.015,
            jensen_hi: float = 0.06,
            jensen_warmup_rounds: int = 5,
            pure_eval_every: int = 5,
            # --- Global-model evaluation schedule. Both 0 = every merge (the old
            # behaviour). Otherwise evaluate at the first merge past each multiple of
            # eval_every_tokens global tokens, and/or every eval_every_rounds merges,
            # and always after the final merge. QSR/Jensen runs ignore it: the gauge
            # needs the global model scored every round.
            eval_every_tokens: int = 0,
            eval_every_rounds: int = 0,
            # Under a schedule, score the global model on ONE site (the fastest)
            # instead of all: every site holds the same model and the same windows,
            # so extra sites repeat identical work on the round's critical path.
            eval_single_site: bool = True,
            num_rounds: int = 0,
            darl_settle: Any = None,
            control: dict[str, Any] | None = None,
        ) -> None:
            super().__init__(
                fraction_fit=fraction_fit,
                fraction_evaluate=fraction_evaluate,
                min_fit_clients=min_fit_clients,
                min_evaluate_clients=min_evaluate_clients,
                min_available_clients=min_available_clients,
                evaluate_fn=evaluate_fn,
                on_fit_config_fn=on_fit_config_fn,
                on_evaluate_config_fn=on_evaluate_config_fn,
                accept_failures=accept_failures,
                initial_parameters=initial_parameters,
                fit_metrics_aggregation_fn=fit_metrics_aggregation_fn,
                evaluate_metrics_aggregation_fn=evaluate_metrics_aggregation_fn,
            )
            if transport not in proto.TRANSPORTS:
                raise ValueError(
                    f"transport must be one of {proto.TRANSPORTS}, got {transport!r}"
                )
            self.server_learning_rate = server_learning_rate
            self.server_momentum = server_momentum
            self.transport = transport
            self.state = state
            self.blob_root = Path(blob_root) if blob_root else None
            self.blob_url = blob_url
            self.run_id = run_id
            self.keep_rounds = max(0, int(keep_rounds))

            if transport == proto.TRANSPORT_BLOB:
                if state is None or self.blob_root is None or not blob_url:
                    raise ValueError(
                        "blob transport needs state=, blob_root= and blob_url= -- the "
                        "server reads deltas straight off the local blob directory and "
                        "tells clients where to reach the store"
                    )

            # Inline-transport state. The authoritative global model is float32
            # regardless of what crosses the wire: momentum accumulates over hundreds
            # of rounds, and round-tripping it through float16 once per round would
            # quantise it a little further every time.
            self.v_vector: NDArrays | None = None
            self._global_fp32: NDArrays | None = None
            self._inline_round = 0
            self._inline_global_step = 0
            self._inline_total_tokens = 0
            self.solo_full_step = bool(solo_full_step)
            self.solo_momentum = (
                None if solo_momentum is None else float(solo_momentum)
            )
            self.momentum_warmup_rounds = max(0, int(momentum_warmup_rounds))
            self.max_outer_rel = max(0.0, float(max_outer_rel))
            self.outer_weight_decay = max(0.0, float(outer_weight_decay))
            self.dynamic_balance = bool(dynamic_balance)
            self.balance_max = max(1, int(balance_max))
            self.min_site_batch = max(0, int(min_site_batch))
            self.target_tokens = max(0, int(target_tokens))
            self.wsd_decay_fraction = max(1e-6, min(1.0, float(wsd_decay_fraction)))
            self.wsd_min_lr_factor = max(0.0, min(1.0, float(wsd_min_lr_factor)))
            self._cid_to_cluster: dict[str, str] = {}
            self._cluster_step_s: dict[str, float] = {}
            self._cluster_base_batch: dict[str, int] = {}
            # Last grad_accum each cluster reported running at (its own setting until
            # the server first sends one). Floor-only mode never sends less than this.
            self._cluster_accum: dict[str, int] = {}
            self.all_exhausted: bool = False
            # Tokens the last merged round added; predicts where this round ends so the
            # WSD cooldown can be interpolated per inner step instead of per round.
            self._last_round_tokens: int = 0
            step_priors, batch_priors = (
                self._load_site_priors(Path(throughput_registry))
                if throughput_registry else ({}, {})
            )
            self._site_step_priors: dict[str, float] = step_priors
            self._site_batch_priors: dict[str, int] = batch_priors
            self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
            self.keep_ephemeral = max(0, int(keep_ephemeral))
            self.persist_every = max(0, int(persist_every))
            self.keep_persistent = max(0, int(keep_persistent))
            if self.checkpoint_dir is not None:
                self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            # --- QSR (Quadratic Synchronization Rule, arXiv:2310.14423) state -------
            #
            # H_next = clamp(h0 * (lr_ref / lr_now)^2 * jensen_multiplier, h0/2, qsr_max)
            #
            # The schedule is server-side because only the server sees every cluster's
            # reported learning rate and the Jensen gauge; the clients obey the round's
            # `pww_inner_steps`. lr comes from the fit metrics the clusters already
            # send, so the server never duplicates the client LR schedule -- it cannot
            # drift from what the sites actually run.
            #
            # Held at h0 until `qsr_warmup_steps`: QSR's K ~ eta^-2 is derived for the
            # decay phase, and applying it during warmup (small eta) would produce a
            # huge H exactly when the un-warmed model least tolerates long phases.
            self.qsr_h0 = max(0, int(qsr_h0))
            self.qsr_max = max(1, int(qsr_max))
            self.qsr_warmup_steps = max(0, int(qsr_warmup_steps))
            self._lr_ref = max(0.0, float(qsr_lr_max))  # 0 = learn from observations
            self._lr_last = 0.0
            # --- Jensen gauge J = L_val(theta_bar) - mean_i L_val(theta_i) ----------
            #
            # J < 0 is the per-round model-soup harvest (~ -1/2(1-1/N) tr(H Sigma));
            # J >= 0 means the endpoints left a common linearly-connected basin and
            # averaging is paying a barrier penalty instead of collecting one. The
            # controller keeps an EMA of J inside [-jensen_hi, -jensen_lo] by scaling
            # H: more H when dispersion is under-used, less when it approaches the
            # basin edge, a hard cut on fracture. Only updated on rounds where >= 2
            # clusters reported endpoint losses -- solo rounds have no dispersion.
            self.jensen_lo = float(jensen_lo)
            self.jensen_hi = float(jensen_hi)
            self._jensen_ema: float | None = None
            self._h_multiplier = 1.0
            self._last_local_eval: tuple[float, int] | None = None  # (mean, clusters)
            # Observe-only for the first few measurable rounds, then act.
            #
            # The gauge asks whether the replicas' endpoints lie in one linearly
            # connected basin, and in the rounds right after a site joins they
            # provably do not: mode connectivity is established early in training but
            # not at step 300 of a fresh init, and a newly joined site's optimiser
            # moments are colder than the incumbent's. Measured on the first DCLT run:
            # the first two two-site rounds read +0.4048 and +0.1286 -- read as
            # fracture, two 30% cuts, multiplier floored at 0.5 -- and the very next
            # ordinary round read -0.0571, comfortably inside the band. The controller
            # had spent its whole downward range on a transient it should have sat out.
            self.jensen_warmup_rounds = max(0, int(jensen_warmup_rounds))
            self._gauge_rounds = 0
            # The gauge as defined is J = L(theta_bar) - mean L(theta_i), but the
            # model the ordinary evaluate round scores is w_next -- theta_bar with the
            # Nesterov outer step already applied -- so the measured J is harvest PLUS
            # outer-step effect. Late in a QSR run that ambiguity matters: pseudo-
            # gradients grow like 1/eta, and momentum overshoot can push J >= 0 with
            # no basin fracture at all, making the controller cut H for the wrong
            # reason. So every `pure_eval_every`-th merge, `configure_evaluate` ships
            # the PLAIN token-weighted average (kept here from the merge) instead of
            # w_next. Those rounds measure the true harvest; the difference between
            # the two series estimates the momentum bias. Zero client changes -- the
            # clients score whatever parameters arrive. Inline transport only: the
            # blob path would need a second published blob per round. Costs one
            # fp32 model copy in RAM (~2.4 GiB at 0.6B).
            self.pure_eval_every = max(0, int(pure_eval_every))
            self.eval_every_tokens = max(0, int(eval_every_tokens))
            self.eval_every_rounds = max(0, int(eval_every_rounds))
            self.eval_single_site = bool(eval_single_site)
            self.num_rounds = max(0, int(num_rounds))
            self._last_eval_tokens: int | None = None
            self._last_eval_merge: int | None = None
            # darl_settle(tag, merged_clusters): tells the DARL coordinator which
            # clusters' updates a round merged. The clusters mark their blocks pending
            # under the round's tag (proto.DARL_TAG) and this call commits them, or
            # returns them to the pool for a cluster that was not merged. None: the
            # clusters commit by themselves, before their update is merged.
            self._darl_settle = darl_settle
            self._merged_clusters: list[str] = []
            # True when the last `_checkpoint` tried to write and could not. Not the
            # same as it returning None, which it also does when nothing is due.
            self._checkpoint_failed = False
            self._last_fedavg: NDArrays | None = None
            # Shared with server.py's metric closures, which log these to wandb; the
            # strategy is the single writer of everything derived here.
            self.control = control if control is not None else {}

            # The dtype the clients put on the wire, remembered.
            #
            # It used to be a local inside `_aggregate_inline`, discovered from the
            # incoming layers and discarded, so the paths that leave this strategy
            # *without* a merge -- `_current_parameters` after a failed round, and
            # `initialize_parameters` -- had no way to know it and handed Flower the
            # float32 authoritative copy instead. At 0.6B that is 2.4 GiB against
            # gRPC's hard 2 GiB message cap, so the next configure_fit could not be
            # sent, which produced another failed round, which took the same exit
            # again: one crashed round wedged the server permanently.
            self._wire_dtype: Any = None

        def __repr__(self) -> str:
            return (
                f"PWWFedMom(transport={self.transport}, lr={self.server_learning_rate}, "
                f"momentum={self.server_momentum}, accept_failures={self.accept_failures})"
            )

        # --- round bookkeeping --------------------------------------------

        @property
        def merge_round(self) -> int:
            """How many times the global model has actually changed.

            Deliberately not Flower's `server_round`, which advances even when every
            cluster was killed at walltime and nothing was merged. Deltas are stamped
            against this.

            Transport-aware, and it has to be: see `global_step` for what reading the
            wrong counter cost.
            """
            if self.transport == proto.TRANSPORT_BLOB:
                return self.state.round if self.state is not None else self._inline_round
            return self._inline_round

        @property
        def global_step(self) -> int:
            """Server-authoritative optimiser step counter.

            With per-site H (different inner_steps on each cluster), a client can no
            longer compute ``global_step = round * H`` locally. The server tracks the
            largest number of steps any contributing cluster took, and broadcasts this so
            every site's LR schedule stays aligned.

            Which counter that is depends on the **transport**, not on whether a state
            directory exists. `GlobalState.round`/`.global_step` are advanced only by the
            blob merge (`globalstate.merge`); the inline merge advances
            `_inline_round`/`_inline_global_step` and persists them in its own npz
            checkpoint (`_checkpoint`/`load_checkpoint`).

            This used to be `self.state.global_step if self.state is not None`, and
            `start_central_services.sh` passes --state-dir for inline transport too
            ("durable state is useful even inline" -- it is, for membership and restart).
            So on every real inline run `state` was not None, this returned GlobalState's
            untouched 0, and the server broadcast `pww_global_step = 0` every round.
            Since `align_to_global_step` is authoritative in both directions, each site
            was then rewound to step 0 at every outer round: the LR schedule restarted
            its warmup 100 steps at a time, `trainer.step` never approached
            `training.steps`, and the run could not terminate. Observed as an LR sawtooth
            with period H and a job that ran past its step budget.

            `_has_global` immediately below already keys off the transport for exactly
            this reason; these two did not.
            """
            if self.transport == proto.TRANSPORT_BLOB:
                return (self.state.global_step if self.state is not None
                        else self._inline_global_step)
            return self._inline_global_step

        @property
        def _has_global(self) -> bool:
            if self.transport == proto.TRANSPORT_BLOB:
                return self.state is not None and self.state.initialised
            return self._global_fp32 is not None

        # --- startup ------------------------------------------------------

        def initialize_parameters(self, client_manager: ClientManager) -> Parameters | None:
            """Answer without needing a client, so a run can start with zero live sites.

            Returning None makes Flower block until a client connects and then ask it
            for the architecture. That is what made every site being queued a deadlock
            rather than a wait.
            """
            if self.transport == proto.TRANSPORT_BLOB:
                # Weights never travel in the message here, so there is nothing to
                # fetch from a client -- the architecture arrives via the init blob.
                if self._has_global:
                    log(INFO, "resuming at merge round %d from durable state", self.merge_round)
                    # Ensure the resumed global blob is published in blob_root in case
                    # a previous process crashed between state.merge() and _publish_global().
                    self._publish_global(self.merge_round)
                else:
                    log(INFO, "cold start: the first cluster to connect will seed the global model")
                return Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)

            if self._global_fp32 is not None:
                return self._on_wire(self._global_fp32)
            return self.initial_parameters

        # --- fit ----------------------------------------------------------

        def _next_inner_steps(self) -> int:
            """This round's H under QSR, or 0 when the feature is off.

            Quadratic in the LR ratio (arXiv:2310.14423), scaled by the Jensen
            controller's multiplier, floored at h0/2 (only the fracture response can
            go below h0) and capped at qsr_max (H ~ eta^-2 reaches four figures at the
            end of a cosine decay, where a single round would otherwise swallow a
            quarter of the step budget -- and the outer update magnitude grows like
            eta*H ~ 1/eta, so an uncapped H hands FedMom ever-larger pseudo-gradients
            exactly when the model is settling).
            """
            if self.qsr_h0 <= 0:
                return 0
            h = float(self.qsr_h0)
            past_warmup = self.global_step >= self.qsr_warmup_steps
            if past_warmup and self._lr_last > 0 and self._lr_ref > 0:
                h *= min(self._lr_ref / self._lr_last, 1e3) ** 2
            # Cap BEFORE the Jensen multiplier: late in the decay the raw eta^-2 term
            # is far above qsr_max, and a multiplier applied under the cap would be
            # clamped away -- leaving the fracture response (the one guard that must
            # always bite) powerless exactly where H is longest.
            h = min(h, float(self.qsr_max)) * self._h_multiplier
            floor = max(1, self.qsr_h0 // 2)
            chosen = int(min(self.qsr_max, max(floor, round(h))))
            self.control["next_inner_steps"] = chosen
            self.control["h_multiplier"] = self._h_multiplier
            return chosen

        @property
        def target_tokens_reached(self) -> bool:
            """True once the merged global model has seen `--target-tokens`. Derived from
            the persisted token count, so a resumed server knows it too."""
            return self.target_tokens > 0 and self.total_tokens >= self.target_tokens

        @property
        def total_tokens(self) -> int:
            if self.transport == proto.TRANSPORT_BLOB:
                return self.state.total_tokens if self.state is not None else self._inline_total_tokens
            return self._inline_total_tokens

        def _wsd_lr_multiplier_at(self, tokens: float) -> float:
            """Linear last-N% WSD LR multiplier at a given cum_tokens count."""
            t_total = float(self.target_tokens)
            t_decay_start = (1.0 - self.wsd_decay_fraction) * t_total
            if tokens <= t_decay_start:
                return 1.0
            denom = max(1.0, t_total - t_decay_start)
            progress = min(1.0, max(0.0, (tokens - t_decay_start) / denom))
            return 1.0 - progress * (1.0 - self.wsd_min_lr_factor)

        def _wsd_lr_multiplier(self) -> tuple[float, float]:
            """(start, predicted end) WSD LR multipliers for this round, or (0, 0) when off.

            The end is predicted from the previous round's token count; clients
            interpolate linearly across their inner steps, so a large-H run still gets
            a smooth cooldown instead of one flat LR per round. A cohort change makes
            the prediction off by one round's worth; the next round's start corrects it.
            """
            if self.target_tokens <= 0:
                return 0.0, 0.0
            t_now = float(self.total_tokens)
            start = self._wsd_lr_multiplier_at(t_now)
            end = self._wsd_lr_multiplier_at(t_now + float(self._last_round_tokens))
            self.control["wsd_lr_mult"] = float(start)
            self.control["wsd_lr_mult_end"] = float(end)
            return float(start), float(end)

        def _round_config(self, server_round: int) -> dict[str, Scalar]:
            config: dict[str, Scalar] = {
                proto.TRANSPORT: self.transport,
                proto.ROUND: self.merge_round,
                proto.RUN_ID: self.run_id,
                proto.GLOBAL_STEP: self.global_step,
            }
            if self._darl_settle is not None:
                # The attempt number, not the merge counter: a round that merges
                # nothing leaves the merge counter where it was, and blocks marked in
                # that attempt must not be committed by the next one.
                config[proto.DARL_TAG] = int(server_round)
            inner = self._next_inner_steps()
            if inner > 0:
                config[proto.INNER_STEPS] = inner
                # The gauge needs theta_i scored every round; one extra ~512-window
                # validation pass per site, seconds against a multi-minute phase.
                config[proto.LOCAL_EVAL] = "1"
            lr_mult, lr_mult_end = self._wsd_lr_multiplier()
            if lr_mult > 0.0:
                config[proto.LR_MULT] = lr_mult
                config[proto.LR_MULT_END] = lr_mult_end
            if self.on_fit_config_fn is not None:
                config.update(self.on_fit_config_fn(server_round))
            if self.transport != proto.TRANSPORT_BLOB:
                return config

            config[proto.BLOB_URL] = self.blob_url
            if self._has_global:
                config[proto.GLOBAL_BLOB] = proto.global_blob(self.run_id, self.merge_round)
                self._attach_global_delta(config)
            else:
                config[proto.NEED_INIT] = "1"
                config[proto.INIT_BLOB] = proto.init_blob(self.run_id)
            return config

        def _attach_global_delta(self, config: dict[str, Scalar]) -> None:
            if self.blob_root is None or self.merge_round <= 0:
                return
            gdelta = proto.global_delta_blob(self.run_id, self.merge_round)
            if (self.blob_root / gdelta).is_file():
                config[proto.GLOBAL_DELTA_BLOB] = gdelta
                config[proto.GLOBAL_DELTA_FROM] = self.merge_round - 1

        @staticmethod
        def _load_site_priors(path: Path) -> tuple[dict[str, float], dict[str, int]]:
            """Parse PWW_TPUT_<SITE> and PWW_BATCH_<SITE> from site_throughput.env
            into (baseline step_s, baseline accum=1 batch_seqs) keyed by lowercase site."""
            if not path.is_file():
                return {}, {}
            tput: dict[str, float] = {}
            batch: dict[str, float] = {}
            for raw in path.read_text(errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.split("#", 1)[0].strip()
                try:
                    num = float(val)
                except ValueError:
                    continue
                if key.startswith("PWW_TPUT_"):
                    tput[key[len("PWW_TPUT_"):].lower()] = num
                elif key.startswith("PWW_BATCH_"):
                    batch[key[len("PWW_BATCH_"):].lower()] = num
            step_priors: dict[str, float] = {}
            batch_priors: dict[str, int] = {}
            for site, b in batch.items():
                if b > 0:
                    batch_priors[site] = int(round(b))
            for site, tp in tput.items():
                if site in batch and tp > 0 and batch[site] > 0:
                    step_priors[site] = batch[site] / tp
            return step_priors, batch_priors

        def _lookup_prior(self, cid: str, live: dict[str, Any], priors: dict[str, Any]):
            cluster = self._cid_to_cluster.get(cid, cid)
            if cluster in live:
                return live[cluster]
            low = cluster.lower()
            if low in priors:
                return priors[low]
            # Prefix match for replica/job-suffixed cluster names (e.g. "gh200-a" -> "gh200")
            for site, val in sorted(priors.items(), key=lambda kv: -len(kv[0])):
                if "_" not in site and (low.startswith(site + "-") or low.startswith(site + "_")):
                    return val
            return None

        def _step_time_for_cid(self, cid: str) -> float | None:
            return self._lookup_prior(cid, self._cluster_step_s, self._site_step_priors)

        def _base_batch_for_cid(self, cid: str) -> int | None:
            val = self._lookup_prior(cid, self._cluster_base_batch, self._site_batch_priors)
            return int(val) if val is not None and int(val) > 0 else None

        def _floor_accum_for_cid(self, cid: str) -> int:
            if self.min_site_batch <= 0:
                return 1
            base_batch = self._base_batch_for_cid(cid)
            if base_batch is None or base_batch <= 0:
                return 1
            needed = int(math.ceil(self.min_site_batch / float(base_batch)))
            if needed > self.balance_max:
                log(WARNING,
                    "site %s needs grad_accum %d to reach --min-site-batch %d at %d seqs "
                    "per microbatch, but --balance-max caps it at %d (%d seqs/step)",
                    self._cid_to_cluster.get(cid, cid), needed, self.min_site_batch,
                    base_batch, self.balance_max, base_batch * self.balance_max)
            return max(1, min(self.balance_max, needed))

        def _dynamic_grad_accums(self, clients: list[ClientProxy], server_round: int) -> dict[str, int]:
            """Compute per-client gradient_accumulation_steps for this round's live cohort.

            Enforces `--min-site-batch` (even when solo) and, when `--dynamic-balance` is
            enabled with >= 2 calibrated sites, equalises per-round wall-clock across live
            peers on top of each site's batch floor.
            """
            if (not self.dynamic_balance and self.min_site_batch <= 0) or not clients:
                return {}
            floors = {c.cid: self._floor_accum_for_cid(c.cid) for c in clients}
            if not self.dynamic_balance:
                # Floor only: the server does not own accumulation here, so send a value
                # only where it RAISES what the site already runs; otherwise leave the
                # site's own PWW_GRAD_ACCUM / global_batch_size untouched.
                plan: dict[str, int] = {}
                for c in clients:
                    current = self._cluster_accum.get(self._cid_to_cluster.get(c.cid, c.cid), 1)
                    if floors[c.cid] > current:
                        plan[c.cid] = floors[c.cid]
                if plan:
                    parts = [f"{self._cid_to_cluster.get(cid, cid)}={acc}x (floor)"
                             for cid, acc in plan.items()]
                    log(INFO, "Round %s site batch floor grad_accum: %s", server_round, ", ".join(parts))
                return plan
            if len(clients) == 1:
                if any(a > 1 for a in floors.values()):
                    parts = [
                        f"{self._cid_to_cluster.get(c.cid, c.cid)}={floors[c.cid]}x (floor)"
                        for c in clients
                    ]
                    log(INFO, "Round %s site batch floor grad_accum: %s", server_round, ", ".join(parts))
                return floors
            known: dict[str, float] = {}
            for c in clients:
                st = self._step_time_for_cid(c.cid)
                if st is not None and st > 0:
                    known[c.cid] = st
            if len(known) < 2:
                return floors
            # Match the slowest effective step time AFTER respecting each site's floor.
            slowest = max(st * floors[cid] for cid, st in known.items())
            plan: dict[str, int] = {}
            parts: list[str] = []
            for c in clients:
                st = known.get(c.cid)
                fl = floors[c.cid]
                if st is None:
                    acc = fl
                else:
                    acc = max(fl, min(self.balance_max, int(round(slowest / st))))
                plan[c.cid] = acc
                name = self._cid_to_cluster.get(c.cid, c.cid)
                parts.append(f"{name}={acc}x" + (f" ({st:.3f}s)" if st is not None else " (uncalibrated)"))
            if any(a > 1 for a in plan.values()):
                log(INFO, "Round %s dynamic grad_accum balance: %s", server_round, ", ".join(parts))
            return plan

        def configure_fit(
            self, server_round: int, parameters: Parameters, client_manager: ClientManager
        ) -> list[tuple[ClientProxy, FitIns]]:
            self.initial_parameters = parameters
            if self.target_tokens_reached:
                # The HTTP loop stops before calling us; under gRPC (start_server has
                # no stop hook) the remaining rounds become empty no-ops instead of
                # training past the token budget at the minimum LR.
                log(INFO, "Round %s: target_tokens=%s already reached (cum_tokens=%s); "
                    "dispatching no further training", server_round,
                    f"{self.target_tokens:,}", f"{self.total_tokens:,}")
                return []
            if self.transport != proto.TRANSPORT_BLOB and self._global_fp32 is None:
                # Round 1 only: adopt whatever the initial parameters are, then own
                # them from here.
                adopted = parameters_to_ndarrays(parameters)
                # Record the wire dtype *before* decoding, or it is gone. This is the only
                # place it is observable on a cold start, because the first merge may never
                # happen -- which is exactly the case that wedged the server.
                if self._wire_dtype is None and adopted:
                    self._wire_dtype = adopted[0].dtype
                # _from_wire, NOT astype: see its docstring. This was the missed call site.
                self._global_fp32 = self._from_wire(adopted)

            config = self._round_config(server_round)

            if self.transport == proto.TRANSPORT_BLOB and not self._has_global:
                # Exactly one cluster seeds the model. Letting several upload
                # concurrently would leave the global model depending on which HTTP
                # PUT finished last, and their deltas measured against different
                # starting points.
                clients = client_manager.sample(num_clients=1, min_num_clients=1)
                log(INFO, "cold start: asking %s to seed the global model",
                    [c.cid[:8] for c in clients])
            else:
                sample_size, minimum = self.num_fit_clients(client_manager.num_available())
                clients = client_manager.sample(
                    num_clients=sample_size, min_num_clients=minimum
                )

            outgoing = (
                Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
                if self.transport == proto.TRANSPORT_BLOB
                else parameters
            )
            accums = self._dynamic_grad_accums(clients, server_round)
            if accums:
                return [
                    (client, FitIns(outgoing, (
                        {**config, proto.GRAD_ACCUM: accums[client.cid]}
                        if client.cid in accums else config)))
                    for client in clients
                ]
            return [(client, FitIns(outgoing, config)) for client in clients]

        def configure_evaluate(
            self, server_round: int, parameters: Parameters, client_manager: ClientManager
        ) -> list[tuple[ClientProxy, EvaluateIns]]:
            if self.fraction_evaluate == 0.0 or not self._has_global:
                return []
            if not self._eval_due(server_round):
                return []
            self._last_eval_tokens = self.total_tokens
            self._last_eval_merge = self.merge_round
            # Pure-average round: score theta_bar itself instead of the momentum-
            # stepped w_next, so the Jensen gauge is uncontaminated. See __init__.
            # The published global model is untouched -- this substitutes only what
            # the evaluate phase measures. control["eval_variant"] tells the metric
            # closure to log it as jensen/pure_* rather than as eval/loss, so the
            # headline series never mixes the two models.
            self.control.pop("eval_variant", None)
            if (self.qsr_h0 > 0 and self.pure_eval_every > 0
                    and self.transport != proto.TRANSPORT_BLOB
                    and self._last_fedavg is not None
                    and self.merge_round > 0
                    and self.merge_round % self.pure_eval_every == 0):
                parameters = self._on_wire(self._last_fedavg)
                self.control["eval_variant"] = "pure_avg"
            config: dict[str, Scalar] = {
                proto.TRANSPORT: self.transport,
                proto.ROUND: self.merge_round,
                proto.RUN_ID: self.run_id,
            }
            if self.on_evaluate_config_fn is not None:
                config.update(self.on_evaluate_config_fn(server_round))
            if self.transport == proto.TRANSPORT_BLOB:
                config[proto.BLOB_URL] = self.blob_url
                config[proto.GLOBAL_BLOB] = proto.global_blob(self.run_id, self.merge_round)
                self._attach_global_delta(config)
                parameters = Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)

            sample_size, minimum = self.num_evaluation_clients(
                client_manager.num_available()
            )
            clients = client_manager.sample(
                num_clients=sample_size, min_num_clients=minimum
            )
            if self._eval_scheduled and self.eval_single_site and len(clients) > 1:
                clients = [self._fastest_client(clients)]
            log(INFO, "Round %s: evaluating global model (merge %d, %s tokens) on %s",
                server_round, self.merge_round, f"{self.total_tokens:,}",
                [self._cid_to_cluster.get(c.cid, c.cid) for c in clients])
            return [(client, EvaluateIns(parameters, config)) for client in clients]

        @property
        def _eval_scheduled(self) -> bool:
            """A sparse evaluation schedule is in force (not every merge)."""
            return (self.eval_every_tokens > 0 or self.eval_every_rounds > 0) and self.qsr_h0 <= 0

        def _eval_due(self, server_round: int) -> bool:
            """Whether this round's merged model should be scored on the val set."""
            if not self._eval_scheduled:
                return True
            if self._last_eval_merge is not None and self.merge_round == self._last_eval_merge:
                return False          # nothing merged since the last evaluation
            final = (bool(getattr(self, "all_exhausted", False)) or self.target_tokens_reached
                     or (self.num_rounds > 0 and server_round >= self.num_rounds))
            if final:
                return True
            if self.eval_every_rounds > 0 and self.merge_round % self.eval_every_rounds == 0:
                return True
            if self.eval_every_tokens > 0:
                prev = self._last_eval_tokens or 0
                if self.total_tokens // self.eval_every_tokens > prev // self.eval_every_tokens:
                    return True
            return False

        def _fastest_client(self, clients: list[ClientProxy]) -> ClientProxy:
            """Site with the highest measured throughput (seqs/s at accum 1); evaluation
            sits on the round's critical path, so it goes where it finishes first."""
            def rate(c: ClientProxy) -> float:
                st = self._step_time_for_cid(c.cid)
                bb = self._base_batch_for_cid(c.cid)
                return (bb / st) if st and bb else 0.0
            return max(clients, key=rate)

        def aggregate_fit(
            self,
            server_round: int,
            results: list[tuple[ClientProxy, FitRes]],
            failures: list[tuple[ClientProxy, FitRes] | BaseException],
        ) -> tuple[Parameters | None, dict[str, Scalar]]:
            # Settle on every way out, a merge or not: the blocks of a cluster whose
            # update was not merged have to go back to the pool. After the merge, which
            # has saved the global model by then, so a block is committed only once
            # its update is in a model that survives a restart.
            self._merged_clusters = []
            try:
                return self._aggregate_fit(server_round, results, failures)
            finally:
                self._settle_darl(server_round)

        def _settle_darl(self, server_round: int) -> None:
            if self._darl_settle is None:
                return
            try:
                self._darl_settle(int(server_round), list(self._merged_clusters))
            except Exception as exc:                              # noqa: BLE001
                # Not fatal: unsettled blocks return to the pool when their pending
                # time runs out, so the cost is that they are trained a second time.
                log(ERROR, "Round %s: could not settle DARL commits (%s). The blocks "
                    "of this round stay pending and return to the pool on their "
                    "deadline.", server_round, exc)

        def _aggregate_fit(self, server_round, results, failures):
            self.all_exhausted = False
            if failures:
                self._log_failures(server_round, failures)
            if not results:
                self._last_local_eval = None
                log(WARNING,
                    "Round %s: no results (%d failure(s)); global model unchanged at "
                    "merge round %d", server_round, len(failures), self.merge_round)
                return self._current_parameters(), {}
            if not self.accept_failures and failures:
                return self._current_parameters(), {}

            self._observe_fit_results(results)
            self.all_exhausted = (
                not failures
                and all(bool(res.metrics.get(proto.EXHAUSTED, False)) for _, res in results)
            )
            metrics = self._aggregate_metrics(results)
            tokens_before = self.total_tokens
            if self.transport == proto.TRANSPORT_BLOB:
                out = self._aggregate_blob(server_round, results, metrics)
            else:
                out = self._aggregate_inline(server_round, results, metrics)
            if self.total_tokens > tokens_before:
                self._last_round_tokens = int(self.total_tokens - tokens_before)
            if self.target_tokens_reached:
                log(
                    INFO,
                    "Round %s reached target_tokens=%s (cum_tokens=%s)",
                    server_round, f"{self.target_tokens:,}", f"{self.total_tokens:,}",
                )
            return out

        def _observe_fit_results(self, results) -> None:
            """Capture what QSR and the Jensen gauge need from this round's replies.

            The learning rate: max across clusters, because `align_to_global_step`
            keeps the schedules agreeing and the max is robust to one site reporting
            a stale value from mid-warmup. `_lr_ref` (eta_max, the QSR anchor) is the
            largest rate ever seen unless --qsr-lr-max pinned it.

            The endpoint losses: token-weighted mean of the finite ones, with the
            contributing cluster count -- the gauge is only meaningful at >= 2.
            Both transports pass through here, which is the point of hooking
            `aggregate_fit` rather than either `_aggregate_*`.
            """
            lrs = [float(res.metrics["lr"]) for _, res in results
                   if "lr" in res.metrics and math.isfinite(float(res.metrics["lr"]))]
            if lrs:
                self._lr_last = max(lrs)
                self._lr_ref = max(self._lr_ref, self._lr_last)

            # Observe per-cluster un-accumulated step time for dynamic_balance.
            for proxy, res in results:
                cluster = str(res.metrics.get(proto.CLUSTER, "") or "")
                cid = getattr(proxy, "cid", None)
                if cid and cluster:
                    self._cid_to_cluster[cid] = cluster
                key = cluster or (cid or "")
                steps = int(res.metrics.get(proto.STEPS, 0) or 0)
                secs = float(res.metrics.get("seconds", 0.0) or 0.0)
                acc = max(1, int(res.metrics.get(proto.GRAD_ACCUM, 1) or 1))
                if key and steps > 0 and secs > 0 and math.isfinite(secs):
                    base_step_s = (secs / steps) / acc
                    prev = self._cluster_step_s.get(key)
                    self._cluster_step_s[key] = (
                        base_step_s if prev is None else 0.5 * prev + 0.5 * base_step_s
                    )
                if key and acc > 0:
                    self._cluster_accum[key] = int(acc)
                seq_len = int(res.metrics.get(proto.SEQ_LEN, 0) or 0)
                toks = int(res.metrics.get(proto.TOKENS, res.num_examples) or 0)
                exhausted = bool(res.metrics.get(proto.EXHAUSTED, False))
                if key and steps > 0 and seq_len > 0 and toks > 0 and not exhausted:
                    est_base_batch = int(round(toks / float(steps * seq_len * acc)))
                    if est_base_batch > 0:
                        self._cluster_base_batch[key] = est_base_batch

            scored = []
            for _, res in results:
                loss = res.metrics.get(proto.LOCAL_EVAL_LOSS)
                tokens = int(res.metrics.get(proto.LOCAL_EVAL_TOKENS, 0) or 0)
                if loss is None or tokens <= 0 or not math.isfinite(float(loss)):
                    continue
                scored.append((float(loss), tokens))
            if scored:
                weight = sum(t for _, t in scored)
                mean = sum(l * t for l, t in scored) / weight
                self._last_local_eval = (mean, len(scored))
                self.control["local_eval_mean"] = mean
                self.control["local_eval_clusters"] = len(scored)
            else:
                self._last_local_eval = None

        def aggregate_evaluate(self, server_round, results, failures):
            loss, metrics = super().aggregate_evaluate(server_round, results, failures)
            # Prefer the closure's finite-filtered pooled loss over Flower's raw
            # weighted average, which would carry a diverged site's nan into the gauge.
            pooled = metrics.get("eval_loss", loss) if metrics else loss
            self._update_jensen(pooled, server_round)
            return loss, metrics

        def _update_jensen(self, pooled: float | None, server_round: int) -> None:
            """One controller step on the Jensen gauge. See __init__ for the law.

            EMA(0.5) over rounds before acting, because a single J is measured on
            ~1M validation tokens per side and its round-to-round noise is comparable
            to jensen_lo; acting on the raw value would thrash H. Asymmetric
            responses on purpose: fracture (J >= 0) means averaging is actively
            paying a barrier penalty, so the cut is the strongest move, while the
            under-dispersed nudge is gentle -- H also rises on its own through the
            QSR term as the LR decays.
            """
            if self.qsr_h0 <= 0 or pooled is None or not math.isfinite(float(pooled)):
                return
            if self._last_local_eval is None or self._last_local_eval[1] < 2:
                # Solo or unscored round: no dispersion to control. Keep the EMA as
                # it is rather than decaying it toward a value no round produced.
                return
            gap = float(pooled) - self._last_local_eval[0]
            self._jensen_ema = (gap if self._jensen_ema is None
                                else 0.5 * self._jensen_ema + 0.5 * gap)
            self._gauge_rounds += 1
            before = self._h_multiplier
            warming = self._gauge_rounds <= self.jensen_warmup_rounds
            if warming:
                pass                       # measured and logged, deliberately not acted on
            elif self._jensen_ema >= 0.0:
                self._h_multiplier *= 0.7
            elif self._jensen_ema > -self.jensen_lo:
                self._h_multiplier *= 1.15
            elif self._jensen_ema < -self.jensen_hi:
                self._h_multiplier *= 0.85
            else:
                # In band: relax the correction back toward 1.0 (no correction).
                #
                # Without this the law is a ratchet. It cuts on fracture, raises only
                # while J sits ABOVE -lo, and does nothing in band -- so a multiplier
                # knocked down by one transient stays down for as long as the gauge is
                # healthy, which is exactly when it should be recovering. On the first
                # DCLT run that pinned H at the floor of 50 with J at -0.057, i.e. half
                # the intended local computation for the whole stable-LR phase, and the
                # arm would have run the opposite of its own thesis.
                #
                # The multiplier is a CORRECTION to the QSR schedule, so absent evidence
                # it should decay to no-correction rather than persist. Rising H widens
                # dispersion, which drives J toward -hi and hands the trim branch back
                # control: the loop then has a setpoint instead of a floor.
                self._h_multiplier += (1.0 - self._h_multiplier) * 0.10
            self._h_multiplier = min(2.0, max(0.5, self._h_multiplier))
            self.control["jensen_gap"] = gap
            self.control["jensen_ema"] = self._jensen_ema
            self.control["h_multiplier"] = self._h_multiplier
            # On a pure-average round the pooled loss is L(theta_bar) itself, so this
            # gap is the uncontaminated harvest; on ordinary rounds it carries the
            # Nesterov outer step too. Both feed the same controller (the pure rounds
            # simply correct it every Nth), but they are logged as separate series so
            # the difference -- the momentum bias -- is readable off the chart.
            pure = self.control.get("eval_variant") == "pure_avg"
            log_fn = self.control.get("log")
            if callable(log_fn):
                payload = {"jensen/gap": gap, "jensen/gap_ema": self._jensen_ema,
                           "jensen/h_multiplier": self._h_multiplier}
                if pure:
                    payload["jensen/pure_gap"] = gap
                log_fn(payload)
            log(INFO,
                "Round %s Jensen gauge%s: merged %.4f vs endpoint mean %.4f -> gap "
                "%+.4f (ema %+.4f)%s. Negative is the averaging harvest; >= 0 means "
                "the replicas left a common basin.",
                server_round, " (PURE average, momentum excluded)" if pure else "",
                float(pooled), self._last_local_eval[0], gap, self._jensen_ema,
                (f"; observe-only, round {self._gauge_rounds} of "
                 f"{self.jensen_warmup_rounds} -- the replicas are not yet in a "
                 f"common basin and this reading is not steady-state" if warming
                 else f"; H multiplier {before:.2f} -> {self._h_multiplier:.2f}"
                 if self._h_multiplier != before else ""))

        # --- global-model checkpoints ---------------------------------------

        def _checkpoint(self, merge_round: int) -> Path | None:
            """Snapshot the merged global model and its momentum buffer.

            Two tiers, because they answer different questions:

            **ephemeral** -- written every merge, only the newest `keep_ephemeral`
            retained. This is crash recovery: if the aggregator dies, the run resumes
            from a round or two ago rather than from scratch. Frequent and cheap to
            discard.

            **persistent** -- every `persist_every` merges, retained separately. This
            is the one that matters for a poisoned run: it is a coarse history you can
            roll *back* to after discovering that the model went bad several rounds
            ago. An ephemeral-only scheme cannot do that, because by the time a human
            reads the loss the good state has already been evicted -- which is exactly
            what happened here: nan entered at round 9 and was noticed at round 18.

            Both are pruned oldest-first, so the newest N survive.

            Why this exists at all: with `transport=blob` the global model is written
            through `GlobalState`, but every `self.state` call is on the blob path, so
            **inline transport persisted nothing**. `--state-dir` was set, the log said
            "durable state in ...", and the directory stayed empty through eighteen
            successful merges. There was nothing to resume from and nothing to roll
            back to.

            Cost, stated because it is not small: weights and momentum are both
            float32, so one checkpoint is 2x the parameter count in bytes -- ~4.8 GiB
            at 0.6B. The defaults keep 2 ephemeral + 4 persistent, so ~29 GiB steady
            state. `keep_persistent=0` means unbounded, which over 200 rounds at
            `persist_every=5` is 40 checkpoints, ~192 GiB: check the filesystem first.
            """
            self._checkpoint_failed = False
            if self.checkpoint_dir is None or self._global_fp32 is None:
                return None
            persistent = (self.persist_every > 0
                          and merge_round % self.persist_every == 0)
            if not persistent and self.keep_ephemeral == 0:
                return None

            tier = "persistent" if persistent else "ephemeral"
            name = f"round-{merge_round:06d}-{tier}.npz"
            final = self.checkpoint_dir / name
            tmp = final.with_suffix(".npz.tmp")
            payload = {f"w{i}": layer for i, layer in enumerate(self._global_fp32)}
            if self.v_vector is not None:
                payload.update({f"v{i}": layer for i, layer in enumerate(self.v_vector)})
            payload["meta"] = np.array(
                [merge_round, len(self._global_fp32),
                 0 if self.v_vector is None else len(self.v_vector),
                 self._inline_global_step, self._inline_total_tokens], dtype=np.int64)
            # QSR/Jensen controller state. Without this a server restart forgets the
            # observed eta_max and the multiplier, so the first post-restart round
            # would run at h0 -- harmless once, but the controller's memory should
            # survive the same crash the weights do.
            payload["qsr"] = np.array(
                [self._lr_last, self._lr_ref, self._h_multiplier,
                 float("nan") if self._jensen_ema is None else self._jensen_ema,
                 float(self._gauge_rounds)],
                dtype=np.float64)
            try:
                # Uncompressed on purpose: these are float32 weights, which compress
                # by a few percent for several minutes of CPU. Write to .tmp and
                # rename, so a kill mid-write cannot leave a half file that looks
                # loadable -- the same reason the DARL snapshot does it this way.
                with open(tmp, "wb") as handle:
                    np.savez(handle, **payload)
                tmp.replace(final)
            except OSError as exc:
                log(ERROR, "could not write checkpoint %s: %s", name, exc)
                tmp.unlink(missing_ok=True)
                self._checkpoint_failed = True
                return None

            size = final.stat().st_size
            logger.info("checkpoint %s (%s, %.2f GiB)", name, tier, size / 2 ** 30)
            self._prune_checkpoints(tier, self.keep_persistent if persistent
                                    else self.keep_ephemeral)
            return final

        def _prune_checkpoints(self, tier: str, keep: int) -> None:
            """Keep the newest `keep`; 0 means unbounded."""
            if self.checkpoint_dir is None or keep <= 0:
                return
            existing = sorted(self.checkpoint_dir.glob(f"round-*-{tier}.npz"))
            for stale in existing[:-keep]:
                try:
                    freed = stale.stat().st_size
                    stale.unlink()
                    logger.info("pruned %s (%s, freed %.2f GiB)",
                                stale.name, tier, freed / 2 ** 30)
                except OSError as exc:
                    log(WARNING, "could not prune %s: %s", stale.name, exc)

        def latest_checkpoint(self) -> Path | None:
            """Newest checkpoint of either tier, for a resume or a rollback."""
            if self.checkpoint_dir is None:
                return None
            found = list(self.checkpoint_dir.glob("round-*-ephemeral.npz"))
            found += list(self.checkpoint_dir.glob("round-*-persistent.npz"))
            # Sort by the round in the name, not mtime: a rollback may reinstate an
            # older round, and mtime would then pick the wrong one.
            return max(found, key=lambda p: p.name.split("-")[1], default=None)

        def resume_from_checkpoint(self) -> int | None:
            """Adopt the newest *finite* checkpoint, newest-first. None if there is none.

            Newest-first, but "newest that is not poisoned" rather than simply newest.
            That distinction is the whole reason for two tiers: when a run dies from a
            non-finite merge, the newest checkpoints are the dead ones, and blindly
            loading the latest would reinstate exactly the state you are trying to
            escape. Walking backwards past them lands on the last good round -- which,
            with ephemerals evicted, is typically a persistent one.

            Loading here rather than in `initialize_parameters` is deliberate: setting
            `_global_fp32` makes that method return these weights, so Flower never asks a
            client to seed the model and a resumed run cannot be re-seeded from whatever
            site happens to connect first.
            """
            if self.checkpoint_dir is None:
                return None
            candidates = sorted(
                list(self.checkpoint_dir.glob("round-*-ephemeral.npz"))
                + list(self.checkpoint_dir.glob("round-*-persistent.npz")),
                key=lambda p: p.name.split("-")[1],
                reverse=True,
            )
            for path in candidates:
                try:
                    merge_round = self.load_checkpoint(path)
                except Exception as exc:                              # noqa: BLE001
                    log(WARNING, "checkpoint %s is unreadable (%s); trying the one "
                        "before it", path.name, exc)
                    continue
                if all(np.all(np.isfinite(layer)) for layer in self._global_fp32 or []):
                    if path is not candidates[0]:
                        log(WARNING,
                            "skipped %d newer checkpoint(s) containing nan/inf; resumed "
                            "at merge round %d instead. The rounds after it trained on a "
                            "poisoned model and are not recoverable.",
                            candidates.index(path), merge_round)
                    return merge_round
                log(WARNING, "checkpoint %s contains nan/inf; trying the one before it",
                    path.name)
            self._global_fp32 = None
            self.v_vector = None
            self._inline_round = 0
            self._inline_global_step = 0
            self._inline_total_tokens = 0
            if candidates:
                log(ERROR, "every checkpoint in %s contains nan/inf -- cold starting from "
                    "a client instead", self.checkpoint_dir)
            return None

        def load_checkpoint(self, path: str | Path) -> int:
            """Reinstate weights and momentum from a checkpoint. Returns its round."""
            with np.load(path) as data:
                meta = data["meta"]
                merge_round, n_w, n_v = int(meta[0]), int(meta[1]), int(meta[2])
                self._global_fp32 = [data[f"w{i}"] for i in range(n_w)]
                self.v_vector = [data[f"v{i}"] for i in range(n_v)] if n_v else None
                # global_step was added after the initial checkpoint format; older
                # checkpoints have only 3 elements in the meta array.
                self._inline_global_step = int(meta[3]) if len(meta) > 3 else 0
                # cum_tokens drives --target-tokens; checkpoints before it have 4 elements.
                self._inline_total_tokens = int(meta[4]) if len(meta) > 4 else 0
                # Older checkpoints predate the QSR/Jensen controller state.
                if "qsr" in data:
                    qsr = data["qsr"]
                    self._lr_last = float(qsr[0])
                    self._lr_ref = max(self._lr_ref, float(qsr[1]))
                    self._h_multiplier = float(qsr[2])
                    self._jensen_ema = None if math.isnan(float(qsr[3])) else float(qsr[3])
                    # Added with the observe-only warm-up; checkpoints written before
                    # it have four elements. Resuming as 0 would re-run the warm-up,
                    # which is the safe direction -- it only delays the controller.
                    self._gauge_rounds = int(qsr[4]) if len(qsr) > 4 else 0
            self._inline_round = merge_round
            logger.info("restored global model from %s at merge round %d "
                        "(global_step=%d)",
                        Path(path).name, merge_round, self._inline_global_step)
            return merge_round

        def _log_failures(self, server_round: int, failures) -> None:
            """Say *why* a round produced no results.

            Flower reports failures as a count, and this strategy used to pass that
            count straight through -- so "received 0 results and 1 failures" repeated
            every round with nothing to act on. A failure is either a raised exception
            or a client reply the transport rejected, and in both cases the reason is
            sitting in the object being discarded. Losing it turns a five-second
            diagnosis into reading stack traces on a compute node at the other end of
            a WAN.
            """
            for failure in failures:
                if isinstance(failure, BaseException):
                    log(ERROR, "Round %s failure: %s: %s", server_round,
                        type(failure).__name__, failure)
                    continue
                # (ClientProxy, FitRes): the client answered, but with a status the
                # strategy could not use. `status` carries the client's own reason.
                try:
                    proxy, res = failure
                    status = getattr(res, "status", None)
                    log(ERROR, "Round %s failure from client %s: code=%s message=%r",
                        server_round, getattr(proxy, "cid", "?"),
                        getattr(status, "code", "?"), getattr(status, "message", ""))
                except Exception:                                     # noqa: BLE001
                    log(ERROR, "Round %s failure (unparseable): %r", server_round, failure)

        @staticmethod
        def _from_wire(arrays: NDArrays) -> NDArrays:
            """Decode what arrived into float32. The exact inverse of `_on_wire`.

            This exists because doing it inline was got wrong twice. bfloat16 crosses the
            wire as uint16 bit patterns, because numpy has no bfloat16 -- so the decode is
            a *reinterpretation*, and `astype(np.float32)` silently converts the integer
            instead. A bf16 1.5 has bits 0x3FC0 = 16320, so `astype` yields 16320.0: the
            model comes out four orders of magnitude too large, with no error anywhere.

            Both sites then trained on a destroyed global model and returned non-finite
            weights, and the only visible symptom was a held-out loss of exactly
            ln(131328) = 11.7855 -- the vocabulary size, i.e. uniform logits.

            One function, called everywhere parameters arrive, so a fourth call site cannot
            reintroduce it.
            """
            if arrays and arrays[0].dtype == np.uint16:
                return [
                    torch.from_numpy(np.ascontiguousarray(layer))
                    .view(torch.bfloat16).to(torch.float32).numpy()
                    for layer in arrays
                ]
            return [layer.astype(np.float32) for layer in arrays]

        def _on_wire(self, arrays: NDArrays) -> Parameters:
            """Serialise for the wire, at the dtype the clients actually use.

            Every exit from this strategy goes through here, so a round that produced
            no merge hands back a payload the *same size* as one that did. The
            authoritative copy stays float32 -- see the comment on `v_vector` for why
            the momentum state must not be round-tripped through float16 -- but nothing
            that size ever goes into a gRPC message.
            """
            wire_dtype = self._wire_dtype if self._wire_dtype is not None else np.uint16
            if wire_dtype != np.float32:
                if wire_dtype == np.uint16:
                    arrays = [
                        torch.from_numpy(layer).to(torch.bfloat16).view(torch.uint16).numpy()
                        for layer in arrays
                    ]
                else:
                    arrays = [layer.astype(wire_dtype) for layer in arrays]
            params = ndarrays_to_parameters(arrays)
            # gRPC's cap is hard: 2**31 - 1 bytes, and no setting raises it. Exceeding
            # it fails the *send*, which Flower reports as an ordinary round failure
            # with no indication of the cause -- 18 rounds of "0 results, 1 failure"
            # with the reason nowhere in the log. If it is ever about to happen again,
            # say so here rather than leaving it to be inferred.
            total = sum(len(t) for t in params.tensors)
            if total >= 2_147_483_647:
                log(ERROR,
                    "outgoing parameters are %.2f GiB at dtype %s, at or above gRPC's "
                    "2 GiB per-message cap -- this send will fail and the round will be "
                    "reported as a plain failure. Lower flower.wire_dtype, or move this "
                    "run to transport=blob.",
                    total / 2 ** 30, self._wire_dtype)
            return params

        def _current_parameters(self) -> Parameters | None:
            if self.transport == proto.TRANSPORT_BLOB:
                return Parameters(tensors=[], tensor_type=proto.BLOB_PARAMETERS_TYPE)
            if self._global_fp32 is None:
                return self.initial_parameters
            return self._on_wire(self._global_fp32)

        def _aggregate_metrics(self, results) -> dict[str, Scalar]:
            if self.fit_metrics_aggregation_fn:
                return self.fit_metrics_aggregation_fn(
                    [(res.num_examples, res.metrics) for _, res in results]
                )
            return {}

        # --- blob transport ------------------------------------------------

        def _reject_duplicate_clusters(self, contributions, server_round):
            """Refuse a round where two clients claim the same cluster id.

            The DARL coordinator normally stops this at registration -- two live
            processes cannot hold one cluster id. But a run can reach here without ever
            registering: `pww_qwen3_local` uses torchtitan's own dataloader, so a config
            with `flower.enable = true` and no DARL has no coordinator to refuse it.

            Left unchecked the damage is not a lost round, it is a *wrong* one. Delta
            blobs are named (run, round, cluster), so both clients wrote to the same
            object and one overwrote the other. Two Contributions then point at the
            same file, and the merge sums `share_i * delta` over both -- so the
            surviving delta is counted twice, carrying the combined weight of both
            jobs, while the other's work is gone. Nothing about the result looks wrong.

            Dropping the whole duplicated set is deliberate: with one file and two token
            counts there is no way to tell which job's weights survived, so there is no
            correct weight to give it. Skipping the round costs H steps from those
            clusters; merging it corrupts the global model.
            """
            seen: dict[str, int] = {}
            for item in contributions:
                seen[item.cluster] = seen.get(item.cluster, 0) + 1
            duplicated = {name for name, count in seen.items() if count > 1}
            if not duplicated:
                return contributions

            for name in sorted(duplicated):
                log(ERROR,
                    "Round %s: %d clients reported as cluster %r. Their delta blobs "
                    "share a name, so one silently overwrote the other and the "
                    "survivor would be counted twice. Dropping every contribution "
                    "under that id. Give each concurrent job its own cluster id: "
                    "--replica a / --replica b on scripts/titan/run_train.sh.",
                    server_round, seen[name], name)
            return [item for item in contributions if item.cluster not in duplicated]

        def _aggregate_blob(self, server_round, results, metrics):
            assert self.state is not None and self.blob_root is not None

            if not self.state.initialised:
                if not self._seed_from_results(results):
                    return self._current_parameters(), metrics

            contributions: list[Contribution] = []
            for _, res in results:
                cluster = str(res.metrics.get(proto.CLUSTER, "unknown"))
                blob = str(res.metrics.get(proto.DELTA_BLOB, ""))
                if not blob:
                    log(WARNING, "cluster %r returned no delta blob; skipping", cluster)
                    continue
                if res.num_examples <= 0:
                    # Trained nothing -- DARL ran dry, or it was killed early. An
                    # honest zero, so it carries no weight rather than dragging the
                    # average toward its untouched weights.
                    log(INFO, "cluster %r reported 0 tokens; not merging its delta", cluster)
                    continue
                path = self.blob_root / blob
                if not path.is_file():
                    log(WARNING,
                        "delta %s from %r is not in the blob store -- the upload did "
                        "not complete", blob, cluster)
                    continue
                contributions.append(
                    Contribution(
                        cluster=cluster,
                        path=path,
                        weight=float(res.num_examples),
                        tokens=int(res.num_examples),
                        steps=int(res.metrics.get(proto.STEPS, 0)),
                        base_round=int(res.metrics.get(proto.BASE_ROUND, -1)),
                        blob=blob,
                    )
                )

            contributions = self._reject_duplicate_clusters(contributions, server_round)

            if not contributions:
                log(WARNING,
                    "Round %s: nothing mergeable; global model stays at merge round %d",
                    server_round, self.state.round)
                return self._current_parameters(), metrics

            # Determine solo status from FRESH contributions only (matching base_round),
            # so 1 fresh + 1 stale contributor is treated as a solo step.
            fresh_candidates = [
                item for item in contributions if item.base_round == self.state.round
            ]
            solo = len(fresh_candidates) == 1 and self.solo_full_step
            eta = 1.0 if solo else self.server_learning_rate
            beta = self.server_momentum
            if solo and self.solo_momentum is not None:
                beta = self.solo_momentum
            if self.merge_round < self.momentum_warmup_rounds:
                beta = 0.0
            if solo:
                log(INFO,
                    "Round %s: single fresh contributor (%s), applying outer step at "
                    "eta=1.0, beta=%.2f, no outer weight decay (configured eta=%.2f, "
                    "beta=%.2f)",
                    server_round, fresh_candidates[0].cluster, beta,
                    self.server_learning_rate, self.server_momentum)
            elif self.merge_round < self.momentum_warmup_rounds:
                log(INFO,
                    "Round %s: outer momentum warmup (%d/%d), applying beta=0.0 instead "
                    "of %.2f",
                    server_round, self.merge_round + 1, self.momentum_warmup_rounds,
                    self.server_momentum)

            step_inc = max((item.steps for item in fresh_candidates), default=0)
            outer_wd_factor = 0.0
            # Not on a solo round. With one contributor the outer step is that site's own
            # delta at eta=1, beta=0 -- plain single-site training, whose inner AdamW has
            # already applied weight decay over the same steps. Decaying again here
            # doubles it, and without momentum amplifying the update nothing outweighs
            # it: run v2-28b-b, LUMI alone for rounds 194-279 on 15 Dec, drift rose
            # 0.034 -> 0.097 (||w|| shrinking ~0.9% per round) and training loss 2.97 ->
            # 3.07. Multi-contributor rounds keep the decay as configured.
            if self.outer_weight_decay > 0.0 and step_inc > 0 and self._lr_last > 0.0 \
                    and not solo:
                outer_wd_factor = min(0.25, self.outer_weight_decay * step_inc * self._lr_last)

            try:
                new_round = self.state.merge(
                    contributions,
                    server_learning_rate=eta,
                    server_momentum=beta,
                    max_outer_rel=self.max_outer_rel,
                    outer_wd_factor=outer_wd_factor,
                )
            except (StaleContribution, NonFiniteContribution) as exc:
                log(WARNING, "Round %s: %s", server_round, exc)
                return self._current_parameters(), metrics

            merged_clusters = list(self.state.last_merged_clusters)
            self._merged_clusters = merged_clusters
            self._publish_global(new_round)
            self._prune(new_round)
            metrics = dict(metrics)
            metrics["merge_round"] = new_round
            metrics["clusters_merged"] = len(merged_clusters)
            return self._current_parameters(), metrics

        def _seed_from_results(self, results) -> bool:
            """Adopt the init blob a cold-start cluster uploaded."""
            expected = proto.init_blob(self.run_id)
            for _, res in results:
                if str(res.metrics.get(proto.UPLOADED_INIT, "")) != "1":
                    continue
                path = self.blob_root / expected
                if not path.is_file():
                    log(WARNING, "cluster claimed to seed %s but it is not present", expected)
                    continue
                self.state.initialise_from_file(path)
                self._publish_global(self.state.round)
                return True
            log(WARNING,
                "no cluster seeded the global model this round; nothing to merge into")
            return False

        def _link_or_copy(self, source: Path, target: Path, name: str) -> None:
            if target.exists():
                return
            try:
                import os

                os.link(source, target)
            except OSError:
                import shutil

                log(WARNING,
                    "could not hard-link %s into the blob store; copying instead. "
                    "Put --state-dir and --blob-root on the same filesystem to avoid this.",
                    name)
                shutil.copyfile(source, target)

        def _publish_global(self, round_index: int) -> None:
            """Expose the current global model (and optional int8 global delta) under
            this round's blob name(s), hard-linked rather than copied."""
            name = proto.global_blob(self.run_id, round_index)
            self._link_or_copy(self.state.publish_path, self.blob_root / name, name)
            if (
                round_index > 0
                and self.state.global_delta_wire
                and self.state.global_delta_path.is_file()
            ):
                dname = proto.global_delta_blob(self.run_id, round_index)
                self._link_or_copy(self.state.global_delta_path, self.blob_root / dname, dname)

        def _prune(self, current_round: int) -> None:
            """Drop blobs from finished rounds.

            Without this a 7B run leaves ~14 GiB per site per round on disk and fills
            the volume within an hour. `keep_rounds` retains a couple of recent
            globals so a cluster that was mid-download when the round advanced can
            still finish it.
            """
            keep: set[str] = {proto.init_blob(self.run_id)}
            for offset in range(self.keep_rounds + 1):
                r = current_round - offset
                if r >= 0:
                    keep.add(proto.global_blob(self.run_id, r))
                if r > 0:
                    keep.add(proto.global_delta_blob(self.run_id, r))
            prefix = f"{self.run_id}-"
            removed = 0
            for entry in self.blob_root.iterdir():
                if not entry.is_file() or entry.name.startswith("."):
                    continue
                if not entry.name.startswith(prefix):
                    continue
                if entry.name in keep:
                    continue
                try:
                    entry.unlink()
                    removed += 1
                except OSError as exc:
                    log(WARNING, "could not prune %s: %s", entry.name, exc)
            if removed:
                logger.info("pruned %d blob(s) from finished rounds", removed)

        # --- inline transport ----------------------------------------------

        def _aggregate_inline(self, server_round, results, metrics):
            total_examples = sum(res.num_examples for _, res in results)
            if total_examples <= 0:
                log(WARNING,
                    "Round %s: all %d cluster(s) reported 0 examples; keeping the "
                    "current global model and aggregating nothing",
                    server_round, len(results))
                return self._current_parameters(), metrics

            # The weighted mean is computed here rather than through flwr's own
            # `aggregate`, and everything is float32 regardless of what arrived. Two
            # reasons, both load-bearing once clients send float16 to keep a 0.6B model
            # under the 2 GiB gRPC cap:
            #
            #   overflow  `aggregate` forms `layer * num_examples` before dividing.
            #             num_examples is a token count (order 1e6) and float16
            #             saturates at 65504, so every parameter would become inf on
            #             the first round. Normalised weights are bounded by 1.
            #   drift     momentum accumulates over hundreds of rounds; held in
            #             float16 it quantises each update toward zero.
            # A cluster whose weights contain nan or inf is dropped, not averaged.
            #
            # This is not defensive tidiness. A single poisoned contribution does not
            # degrade the average, it destroys it: nan propagates through the weighted
            # sum, into w_next, into `self._global_fp32`, and from there into every
            # future round via configure_fit -- so one bad round from one site ends the
            # run, and the logs keep reporting healthy token counts and "merge complete"
            # while doing it. Observed exactly once, and it cost 9 rounds across two
            # allocations before anyone read the loss: a site joined at round 9, its
            # first contribution was nan, and rounds 10-18 were arithmetic on nan.
            #
            # Dropping it degrades that to a skipped merge for one site, which is the
            # same handling as a stale delta and is already a supported state (k varies
            # by round in this implementation -- see the DiLoCo notes in the guide).
            wire_dtype = None
            weighted_sum: NDArrays | None = None
            usable: list[tuple[Any, Any]] = []
            for proxy, res in results:
                if res.num_examples <= 0:
                    continue
                layers = parameters_to_ndarrays(res.parameters)
                if wire_dtype is None and layers:
                    wire_dtype = layers[0].dtype
                layers = self._from_wire(layers)
                bad = next((i for i, layer in enumerate(layers)
                            if not np.all(np.isfinite(layer))), None)
                # isfinite alone stopped being enough when the wire moved to bfloat16.
                #
                # Under float16 a diverged cluster's weights overflowed at 65,504 and came
                # in as inf, so the finiteness check caught divergence as a side effect.
                # bfloat16 carries the same exponent range as float32 -- up to ~3.4e38 --
                # so those same weights now arrive *finite* and would be averaged in,
                # destroying the global model with a perfectly valid number. Widening the
                # range removed the accidental detector; this is the deliberate one.
                #
                # Measured against the incumbent global rather than an absolute bound,
                # because the scale of a healthy model is not known in advance. Skipped on
                # a cold start, where there is no incumbent to compare against.
                if bad is None and self._global_fp32 is not None:
                    incumbent = max((float(np.abs(l).max()) for l in self._global_fp32),
                                    default=0.0)
                    arrived = max((float(np.abs(l).max()) for l in layers), default=0.0)
                    if incumbent > 0 and arrived > incumbent * MAX_WEIGHT_GROWTH:
                        log(ERROR,
                            "Round %s: dropping cluster %r -- its largest weight is %.3e "
                            "against the global model's %.3e, a %.0fx jump. Finite, so the "
                            "nan/inf check passes, but a single phase cannot legitimately "
                            "move weights that far: this is local divergence arriving as a "
                            "valid number. Its %s tokens are not counted. Check that "
                            "cluster's loss and learning rate.",
                            server_round,
                            res.metrics.get(proto.CLUSTER, getattr(proxy, "cid", "?")),
                            arrived, incumbent, arrived / incumbent,
                            f"{res.num_examples:,}")
                        continue
                if bad is not None:
                    log(ERROR,
                        "Round %s: dropping cluster %r -- tensor %d of %d contains "
                        "nan/inf, and averaging it would poison the global model "
                        "permanently. Its %s tokens are not counted this round. A site "
                        "producing this is diverging locally: check its loss, its "
                        "learning rate, and for float16 overflow on the wire.",
                        server_round,
                        res.metrics.get(proto.CLUSTER, getattr(proxy, "cid", "?")),
                        bad, len(layers), f"{res.num_examples:,}")
                    continue
                usable.append((proxy, res))
                share = res.num_examples / total_examples
                scaled = [layer.astype(np.float32) * share for layer in layers]
                if weighted_sum is None:
                    weighted_sum = scaled
                else:
                    for index, layer in enumerate(scaled):
                        weighted_sum[index] += layer

            if not usable:
                log(WARNING,
                    "Round %s: every cluster's contribution was non-finite; keeping the "
                    "current global model unchanged", server_round)
                return self._current_parameters(), metrics
            if len(usable) != len([r for r in results if r[1].num_examples > 0]):
                # Shares were computed against the original total, so renormalise over
                # what survived or the merge silently under-weights the good sites.
                kept = sum(res.num_examples for _, res in usable)
                rescale = total_examples / kept
                weighted_sum = [layer * rescale for layer in (weighted_sum or [])]
                log(WARNING, "Round %s: merging %d of %d cluster(s), reweighted over "
                    "%s surviving tokens", server_round, len(usable), len(results),
                    f"{kept:,}")
            fedavg_result: NDArrays = weighted_sum or []

            w_t: NDArrays = self._global_fp32 or self._from_wire(
                parameters_to_ndarrays(self.initial_parameters)
            )

            # eta = 1 when there is only one contributor, because with one contributor
            # there is nothing to average.
            #
            # w_avg is then that cluster's own weights, so the update reduces to
            #
            #     w_next = (1 - eta) * w + eta * w_local
            #
            # and eta < 1 is pure damping: it discards (1 - eta) of the round's local
            # progress in exchange for variance reduction across replicas that does not
            # exist here. At the paper's eta = 0.7 that is 30% of every solo round thrown
            # away. It is also not a hyperparameter question -- DiLoCo's eta is tuned for
            # the averaging case, and this is the degenerate one.
            #
            # It matters because solo rounds are the normal opening of a run: min-clients
            # is 1 precisely so the first site out of the queue starts training instead of
            # idling, and FEDERATION_GUIDE already promises that is "DiLoCo with k=1 --
            # correct, not degraded". Damping made that claim false.
            #
            # Momentum is deliberately left alone. Round 1 is momentum-free by
            # construction (v_prev = w), so this alone makes the opening round exactly
            # "adopt the local model", and changing beta as well would alter the behaviour
            # of a long run that merely loses a site for a while.
            #
            # solo_full_step = False restores the old behaviour. The reason to want it is
            # that eta < 1 bounds how far one cluster can drag the global model, which is
            # a real property if you do not trust a site -- but the non-finite check above
            # and the drift metric are the intended guards for that.
            solo = len(usable) == 1 and self.solo_full_step
            eta = 1.0 if solo else self.server_learning_rate
            beta = self.server_momentum
            if solo and self.solo_momentum is not None:
                beta = self.solo_momentum
            if self.merge_round < self.momentum_warmup_rounds:
                beta = 0.0
            if solo:
                log(INFO,
                    "Round %s: single contributor (%s), applying outer step at "
                    "eta=1.0, beta=%.2f, no outer weight decay (configured eta=%.2f, "
                    "beta=%.2f)",
                    server_round,
                    usable[0][1].metrics.get(proto.CLUSTER, "?"),
                    beta,
                    self.server_learning_rate,
                    self.server_momentum)
            elif self.merge_round < self.momentum_warmup_rounds:
                log(INFO,
                    "Round %s: outer momentum warmup (%d/%d), applying beta=0.0 instead "
                    "of %.2f",
                    server_round, self.merge_round + 1, self.momentum_warmup_rounds,
                    self.server_momentum)

            # Kept for the pure-average evaluate rounds (see __init__): this is the
            # theta_bar of the gauge's definition, before the outer step touches it.
            self._last_fedavg = fedavg_result

            pseudo_gradient = [w - w_avg for w, w_avg in zip(w_t, fedavg_result)]
            if self.max_outer_rel > 0.0:
                clipped = 0
                for idx, (w, pg) in enumerate(zip(w_t, pseudo_gradient)):
                    w_norm = float(np.linalg.norm(w))
                    pg_norm = float(np.linalg.norm(pg))
                    if w_norm > 0.0 and pg_norm > self.max_outer_rel * w_norm:
                        pseudo_gradient[idx] = pg * ((self.max_outer_rel * w_norm) / pg_norm)
                        clipped += 1
                if clipped:
                    log(WARNING,
                        "Round %s: clipped %d/%d tensor(s) whose outer delta norm "
                        "exceeded max_outer_rel=%.3g * ||w||",
                        server_round, clipped, len(pseudo_gradient), self.max_outer_rel)

            v_next = [w - eta * pg for w, pg in zip(w_t, pseudo_gradient)]
            if beta == 0.0:
                w_next = [vn.copy() for vn in v_next]
            else:
                v_prev: NDArrays = w_t if self.v_vector is None else self.v_vector
                w_next = [
                    vn + beta * (vn - vp)
                    for vn, vp in zip(v_next, v_prev)
                ]

            steps_taken = [int(res.metrics.get(proto.STEPS, 0)) for _, res in usable]
            step_increment = max(steps_taken, default=0)
            # Not on a solo round: see the blob-path merge above for why.
            if self.outer_weight_decay > 0.0 and step_increment > 0 and self._lr_last > 0.0 \
                    and not solo:
                wd_scale = 1.0 - min(0.25, self.outer_weight_decay * step_increment * self._lr_last)
                for idx in range(len(w_next)):
                    if w_next[idx].ndim >= 2:
                        w_next[idx] = w_next[idx] * wd_scale
                        v_next[idx] = v_next[idx] * wd_scale

            previous = (self.v_vector, self._global_fp32, self._inline_round,
                        self._inline_global_step, self._inline_total_tokens, self.initial_parameters)
            self.v_vector = v_next
            self._global_fp32 = w_next
            self._inline_round += 1
            self._inline_total_tokens += int(sum(res.num_examples for _, res in usable))

            # Advance the global step by the LARGEST number of steps any cluster
            # took, not the token-weighted average.
            #
            # The average looks fairer and is the wrong quantity. It is strictly less than the
            # fast site's H, and `align_to_global_step` only moved a site forward -- so the
            # fast site outran the counter, its alignment became a permanent no-op, and the
            # slow site alone was pulled to a value neither of them was at. The two schedules
            # then diverged monotonically: with H=200/100 they are 265 steps apart after six
            # rounds and growing, which is exactly the "learning rate differs across clusters"
            # warning.
            #
            # A midpoint is a point where *no* replica is. max() is the only increment under
            # which every site can sit at the same place, which is the whole purpose of a
            # server-authoritative step -- and it matches what the run actually advanced by,
            # since the global model absorbed the fast site's work.
            #
            # With identical H this is exactly H, unchanged.
            if step_increment > 0:
                self._inline_global_step += step_increment

            # Keep it, so a later round that fails to merge leaves at the same dtype.
            if wire_dtype is not None:
                self._wire_dtype = wire_dtype
            aggregated = self._on_wire(w_next)
            self.initial_parameters = aggregated
            # After the merge, so a checkpoint is always a state the run actually had.
            self._checkpoint(self._inline_round)
            if self._checkpoint_failed and self._darl_settle is not None:
                # The merged model could not be saved, so a restart of this server
                # would come back without this round. Committing its blocks would then
                # leave them committed with their update in no model. Undo the merge
                # instead: the round counts as not merged, and its blocks return to
                # the pool. A full disk therefore stops progress, loudly, and does not
                # lose data silently.
                (self.v_vector, self._global_fp32, self._inline_round,
                 self._inline_global_step, self._inline_total_tokens, self.initial_parameters) = previous
                log(ERROR,
                    "Round %s: the merged model could not be saved, so this round is "
                    "NOT merged: the global model stays at merge round %d and the "
                    "blocks of this round return to the pool. Free space in %s.",
                    server_round, self._inline_round, self.checkpoint_dir)
                return self._current_parameters(), metrics
            self._merged_clusters = [
                str(res.metrics.get(proto.CLUSTER, "")) for _, res in usable
            ]

            metrics = dict(metrics)
            metrics["merge_round"] = self._inline_round
            metrics["global_step"] = self._inline_global_step
            logger.info(
                "round %s inline FedMom merge complete (%d cluster(s), %s tokens, "
                "global_step=%d)",
                server_round, len(results), f"{total_examples:,}",
                self._inline_global_step,
            )
            return aggregated, metrics

    FedMom = PWWFedMom
