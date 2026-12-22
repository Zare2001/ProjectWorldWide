# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
# Modified for ProjectWorldWide: this module no longer uses or imports Flower.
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

  0 live   every site is queued. `start` answers from durable state, so the server never
           blocks asking a client for the architecture, and the round driver
           simply waits until someone connects. Nothing is lost, including across a restart of the server itself.
  1 live   one site trains alone. That is DiLoCo with k=1 -- correct, not degraded --
           and the momentum buffer keeps accumulating across the gap. The outer step
           takes eta=1 on such a round, because with nothing to average eta<1 would
           only discard that site's progress; see `_aggregate_blob`.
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

**Weights out of band.** A round message carries only config and metrics, a few
hundred bytes. The weights move through the blob store over HTTP, and the merge is
streamed one tensor at a time on the server (see `globalstate.py`), which is what
makes 7B parameters and beyond possible at all.

History
-------
This began as a subclass of Flower's FedAvg driven over Flower's gRPC stream. The
stream did not survive site proxies, so the round protocol moved to plain HTTP
(`httpround.py`) and the weights to the blob store; what was left of Flower was a
base class and a few container types, and those are now local (`roundtypes.py`).
"""

from __future__ import annotations

import math
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from logging import ERROR, INFO, WARNING
from pathlib import Path
from typing import Any

from .. import fedproto as proto
from ..logging_utils import get_logger

logger = get_logger("pww.central.strategy")

# How much larger than the global model's largest weight (per tensor) a cluster's
# delta may be before its contribution is refused. Enforced in `globalstate.merge`.
#
# Deliberately loose. A DiLoCo phase from a random initialisation legitimately moves the
# weights by more than their own norm -- drift of 1.69 was measured on a real opening
# round -- so this must not fire on high drift. 1000x is far outside anything training
# produces and far inside the 3.4e38 that bfloat16 will happily carry.
MAX_WEIGHT_GROWTH = 1.0e3
# Token claims (see FedMom._bound_token_claims): blocks of slack on top of what a
# cluster has leased, and a ceiling on the sequence length it may quote.
TOKEN_CLAIM_SLACK_BLOCKS = 2
MAX_SEQ_LEN = 1 << 16
# Trend alarms (see FedMom._watch_weights and _watch_eval). Weights: a fall of this
# fraction over this many merges. Held-out loss: a rise of this much over this many
# evaluations, measured between the means of the older and the newer half.
# The fall is set between two measured rates: 0.43% per round on a healthy five-site
# run still settling toward its decay equilibrium (loss falling throughout), and 0.9%
# per round on the solo rounds of v2-28b-b that degraded the model.
WEIGHT_TREND_ROUNDS = 8
WEIGHT_TREND_FALL = 0.05
EVAL_TREND_EVALS = 6
EVAL_TREND_RISE = 0.015

from .globalstate import (
    BACKLOG_CAP,
    BACKLOG_MODES,
    Contribution,
    GlobalState,
    NonFiniteContribution,
    StaleContribution,
)
from .roundtypes import (
    Client,
    ClientManager,
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    Scalar,
)


def _metric(metrics: dict, name: str, default: float = 0.0) -> float:
    """A number a site reported, or `default` if it did not or it is not one."""
    try:
        value = float(metrics.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


class PWWFedMom:
    """FedMom with durable state and elastic membership."""

    def __init__(
        self,
        *,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_fit_clients: int = 1,
        min_evaluate_clients: int = 1,
        min_available_clients: int = 1,
        on_fit_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
        on_evaluate_config_fn: Callable[[int], dict[str, Scalar]] | None = None,
        accept_failures: bool = True,
        fit_metrics_aggregation_fn: Callable[[list[tuple[int, dict]]], dict] | None = None,
        evaluate_metrics_aggregation_fn: Callable[[list[tuple[int, dict]]], dict] | None = None,
        server_learning_rate: float = 1.0,
        server_momentum: float = 0.9,
        transport: str = proto.TRANSPORT_BLOB,
        state: GlobalState | None = None,
        blob_root: str | Path | None = None,
        blob_url: str = "",
        run_id: str = "pww",
        keep_rounds: int = 1,
        # Sparse rounds whose manifest and uploads stay published after the base
        # has moved past them, so a site a few rounds behind catches up without
        # downloading a model.
        sparse_keep_rounds: int = 8,
        # Early-training remedies for sparse uploads, both off by default and both
        # driven by the run's token count; see `_attach_upload_format`.
        sparse_k_schedule: str = "",
        sparse_after_tokens: int = 0,
        # eta = 1 for a round with a single contributor. See `_aggregate_blob`.
        solo_full_step: bool = True,
        # Outer momentum (beta) to apply on solo rounds when solo_full_step is True.
        # 0.0 (default) adopts the solo cluster's local weights directly without
        # Nesterov overshoot (prevents 1.9x round-1 overshoot and 10x steady-state
        # gain on top of inner AdamW momentum). Pass None to inherit server_momentum.
        solo_momentum: float | None = 0.0,
        # First N merges run with outer beta=0 (plain FedAvg) while populating the
        # momentum buffer, avoiding Nesterov extrapolation across basins at random init.
        momentum_warmup_rounds: int = 0,
        # Tokens over which the outer step is annealed from (server_learning_rate,
        # server_momentum) to plain averaging (1.0, 0.0). 0 keeps it fixed.
        outer_anneal_tokens: float = 0.0,
        # Tokens at which that anneal begins; the configured step holds until then.
        outer_anneal_start_tokens: float = 0.0,
        # Sparse uploads under outer momentum: "pooled" or "site" gives the part of
        # an upload that waited in a site's error-feedback residual a plain step of
        # the momentum's whole gain instead of feeding it to the momentum; "off"
        # leaves the outer step as it is. See `GlobalState._merge_pass`.
        sparse_backlog: str = "off",
        # The bypass step on a tensor is at most this fraction of the tensor's
        # norm; the rest of the backlog goes to the momentum. 0 removes the bound.
        sparse_backlog_cap: float = BACKLOG_CAP,
        # Sparse uploads under outer momentum: the factor the sites put on their
        # unsent remainder while the step has the configured momentum, announced
        # per round and moved towards 1 in proportion as the round's momentum is
        # lower (warm-up, anneal). 1.0 announces nothing. See `_attach_ef_decay`.
        sparse_ef_decay: float = 1.0,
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
        darl_pending: Any = None,
        control: dict[str, Any] | None = None,
    ) -> None:
        # Cohort selection. A fraction of the live clusters, never fewer than the
        # minimum; `min_available_clients` is how many must be live for a round to
        # start at all (the round driver waits for it).
        self.fraction_fit = float(fraction_fit)
        self.fraction_evaluate = float(fraction_evaluate)
        self.min_fit_clients = int(min_fit_clients)
        self.min_evaluate_clients = int(min_evaluate_clients)
        self.min_available_clients = int(min_available_clients)
        self.on_fit_config_fn = on_fit_config_fn
        self.on_evaluate_config_fn = on_evaluate_config_fn
        self.accept_failures = bool(accept_failures)
        self.fit_metrics_aggregation_fn = fit_metrics_aggregation_fn
        self.evaluate_metrics_aggregation_fn = evaluate_metrics_aggregation_fn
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
        self.sparse_keep_rounds = max(1, int(sparse_keep_rounds))
        self.sparse_k_schedule = proto.parse_k_schedule(sparse_k_schedule)
        self.sparse_after_tokens = max(0, int(sparse_after_tokens))
        self._announced_k: int | None = None
        self._dense_warmup = self.sparse_after_tokens > 0
        self._sparse_publish_lock = threading.Lock()

        if state is None or self.blob_root is None or not blob_url:
            raise ValueError(
                "the strategy needs state=, blob_root= and blob_url= -- the server "
                "reads deltas straight off the local blob directory and tells "
                "clients where to reach the store"
            )

        self.solo_full_step = bool(solo_full_step)
        self.solo_momentum = (
            None if solo_momentum is None else float(solo_momentum)
        )
        self.momentum_warmup_rounds = max(0, int(momentum_warmup_rounds))
        self.outer_anneal_tokens = max(0.0, float(outer_anneal_tokens))
        self.outer_anneal_start_tokens = max(0.0, float(outer_anneal_start_tokens))
        self.sparse_backlog = str(sparse_backlog or "off")
        if self.sparse_backlog not in BACKLOG_MODES:
            raise ValueError(
                f"sparse_backlog must be one of {BACKLOG_MODES}, got {sparse_backlog!r}")
        self.sparse_backlog_cap = float(sparse_backlog_cap)
        if not (math.isfinite(self.sparse_backlog_cap) and self.sparse_backlog_cap >= 0.0):
            raise ValueError(
                f"sparse_backlog_cap must be a number >= 0, got {sparse_backlog_cap!r}")
        self.sparse_ef_decay = float(sparse_ef_decay)
        if not 0.0 <= self.sparse_ef_decay <= 1.0:
            raise ValueError(
                f"sparse_ef_decay must be in [0, 1], got {sparse_ef_decay!r}")
        self._announced_ef_decay: float | None = None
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
        # The last few rounds' token counts; their median is the size the next round
        # is expected to have. See `_wsd_lr_multiplier`.
        self._recent_round_tokens: list[int] = []
        step_priors, batch_priors = (
            self._load_site_priors(Path(throughput_registry))
            if throughput_registry else ({}, {})
        )
        self._site_step_priors: dict[str, float] = step_priors
        self._site_batch_priors: dict[str, int] = batch_priors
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
        # darl_pending(tag) -> ({cluster: blocks ever leased}, samples_per_block),
        # from the coordinator. Used to bound the tokens a cluster can claim. See
        # `_bound_token_claims`.
        self._darl_pending = darl_pending if darl_settle is not None else None
        # Trend alarms: (merge round, mean ||w|| of the merged sites, contributors)
        # per merge, and (merge round, held-out loss) per evaluation.
        self._weight_trend: list[tuple[int, float, int]] = []
        self._eval_trend: list[tuple[int, float]] = []
        self._merged_clusters: list[str] = []
        # Shared with server.py's metric closures, which log these to wandb; the
        # strategy is the single writer of everything derived here.
        self.control = control if control is not None else {}

    def __repr__(self) -> str:
        return (
            f"PWWFedMom(transport={self.transport}, lr={self.server_learning_rate}, "
            f"momentum={self.server_momentum}, accept_failures={self.accept_failures})"
        )

    # --- round bookkeeping --------------------------------------------

    @property
    def merge_round(self) -> int:
        """How many times the global model has actually changed.

        Deliberately not the round driver's `server_round`, which advances even when
        every cluster was killed at walltime and nothing was merged. Deltas are stamped
        against this.
        """
        return self.state.round

    @property
    def global_step(self) -> int:
        """Server-authoritative optimiser step counter.

        With per-site H (different inner_steps on each cluster), a client can no
        longer compute ``global_step = round * H`` locally. The server tracks the
        largest number of steps any contributing cluster took, and broadcasts this so
        every site's LR schedule stays aligned. Advanced only by `globalstate.merge`.
        """
        return self.state.global_step

    @property
    def _has_global(self) -> bool:
        return self.state.initialised

    # --- startup ------------------------------------------------------

    def start(self) -> None:
        """Called once by the round driver before the first round.

        Needs no client, so a run can start with zero live sites: the architecture
        arrives with the init blob the first cluster uploads.
        """
        sparse = getattr(self.state, "sparse", None)
        if sparse is not None:
            # A new base is published from the thread that wrote it.
            sparse.on_compacted = self._publish_sparse_base
        if self._has_global:
            logger.info("resuming at merge round %d from durable state", self.merge_round)
            # Ensure the resumed global blob is published in blob_root in case
            # a previous process crashed between state.merge() and _publish_global().
            self._publish_global(self.merge_round)
        else:
            logger.info("cold start: the first cluster to connect will seed the global model")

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
        return self.state.total_tokens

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

        The end is predicted from the size of recent rounds; clients interpolate
        linearly across their inner steps, so a large-H run still gets a smooth
        cooldown instead of one flat LR per round. A cohort change makes the
        prediction off for a round; the next round's start corrects it.

        The median of the last five rounds, not the last round alone. The round
        that finishes a data pass is a few blocks long (4M tokens where the others
        are 118M), and predicted from it the next full round ran at one flat
        multiplier: measured at the start of the cooldown, a round at 1.0 after
        the one before it had already come down to 0.99.
        """
        if self.target_tokens <= 0:
            return 0.0, 0.0
        t_now = float(self.total_tokens)
        start = self._wsd_lr_multiplier_at(t_now)
        recent = sorted(self._recent_round_tokens)
        expected = recent[len(recent) // 2] if recent else self._last_round_tokens
        end = self._wsd_lr_multiplier_at(t_now + float(expected))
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
        config[proto.BLOB_URL] = self.blob_url
        if self._has_global:
            config[proto.GLOBAL_BLOB] = proto.global_blob(self.run_id, self.merge_round)
            self._attach_global_delta(config)
        else:
            config[proto.NEED_INIT] = "1"
            config[proto.INIT_BLOB] = proto.init_blob(self.run_id)
        self._attach_sparse(config)
        return config

    def _attach_sparse(self, config: dict[str, Scalar]) -> None:
        """Say how the model of this round can be reached by sparse rounds."""
        sparse = getattr(self.state, "sparse", None)
        if sparse is None or not self._has_global:
            return
        if sparse.enabled:
            config[proto.SPARSE] = "1"
        if not sparse.active:
            return
        current = self.merge_round
        with sparse.lock:
            base_round, since = sparse.base_round, sparse.since
            newest = sparse.latest_digest()
            newest_state = sparse.state_digests.get(newest[0], "") if newest else ""
            base_momentum = sparse.base_momentum
        # The oldest round a site can catch up from: every manifest from there to
        # the current round is still in the store.
        log_from = current + 1
        floor = max(since, min(base_round + 1, current - self.sparse_keep_rounds + 1), 1)
        while log_from - 1 >= floor and (
                self.blob_root / proto.sparse_manifest_blob(self.run_id, log_from - 1)
        ).is_file():
            log_from -= 1
        if log_from > base_round + 1 or not (
                self.blob_root / proto.global_blob(self.run_id, base_round)).is_file():
            # Not publishable as base + log right now (a base still being hashed
            # into the store): sites take the full model this round.
            return
        if base_momentum and not (
                self.blob_root / proto.sparse_momentum_blob(self.run_id, base_round)
        ).is_file():
            return
        config[proto.SPARSE_ROUND] = current
        config[proto.SPARSE_BASE] = base_round
        config[proto.SPARSE_LOG_FROM] = log_from
        config[proto.SPARSE_INSTANCE] = self.state.instance_id
        if base_momentum:
            config[proto.SPARSE_BASE_MOMENTUM] = "1"
        if newest is not None:
            config[proto.SPARSE_DIGEST] = f"{newest[0]}:{newest[1]}"
            if newest_state:
                # The digest of model and look-ahead iterate together, for the
                # sites that hold both.
                config[proto.SPARSE_STATE_DIGEST] = f"{newest[0]}:{newest_state}"

    def _note_sparse_failures(self, failures) -> None:
        """A cluster whose round failed on its side is served a full model next.

        It may have failed because it could not follow the sparse rounds, and the
        full model is published only for clusters not known to follow them. A
        cluster that just went quiet (killed at walltime) keeps its standing: when
        it returns it catches up from the log or the base like any other.
        """
        sparse = getattr(self.state, "sparse", None)
        if sparse is None or not sparse.capable:
            return
        for failure in failures:
            cluster, _, reason = str(failure).partition(": ")
            if cluster in sparse.capable and not reason.startswith(
                    ("stopped heartbeating", "no result within")):
                sparse.capable.discard(cluster)
                logger.log(WARNING,
                    "cluster %r reported a failed round; it is given the full model "
                    "next round instead of sparse rounds", cluster)

    def _ensure_full_model(self, clients) -> None:
        """Publish the whole model of this round if a client in it needs one.

        While the model is held as base + log, `global_blob(run, round)` does not
        exist: nobody who follows sparse rounds asks for it. A cluster that has
        never said it can follow them (older code, or its first round here) is
        served the old way, which means folding the log into the base now. The
        cost is that compaction, on this round's path, every round such a cluster
        takes part in.
        """
        sparse = getattr(self.state, "sparse", None)
        if sparse is None or not sparse.active:
            return
        name = proto.global_blob(self.run_id, self.merge_round)
        if (self.blob_root / name).is_file():
            return
        needy = [c.cid for c in clients if c.cid not in sparse.capable]
        if sparse.outer_in_log:
            # The log cannot be followed without the outer step's state.
            needy += [c.cid for c in clients
                      if c.cid not in needy and c.cid not in sparse.outer_capable]
        started = time.monotonic()
        if needy:
            sparse.compact(wait=True)
        # Also when nobody needs the full model: a base a compaction has just
        # written may not be in the store yet, and a joining site downloads it.
        self._publish_sparse_base(sparse.base_round)
        if needy:
            logger.log(INFO,
                "materialised the full model of round %d in %.1fs for %s",
                self.merge_round, time.monotonic() - started, needy)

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
            logger.log(WARNING,
                "site %s needs grad_accum %d to reach --min-site-batch %d at %d seqs "
                "per microbatch, but --balance-max caps it at %d (%d seqs/step)",
                self._cid_to_cluster.get(cid, cid), needed, self.min_site_batch,
                base_batch, self.balance_max, base_batch * self.balance_max)
        return max(1, min(self.balance_max, needed))

    def _dynamic_grad_accums(self, clients: list[Client], server_round: int) -> dict[str, int]:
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
                logger.log(INFO, "Round %s site batch floor grad_accum: %s", server_round, ", ".join(parts))
            return plan
        if len(clients) == 1:
            if any(a > 1 for a in floors.values()):
                parts = [
                    f"{self._cid_to_cluster.get(c.cid, c.cid)}={floors[c.cid]}x (floor)"
                    for c in clients
                ]
                logger.log(INFO, "Round %s site batch floor grad_accum: %s", server_round, ", ".join(parts))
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
            logger.log(INFO, "Round %s dynamic grad_accum balance: %s", server_round, ", ".join(parts))
        return plan

    def num_fit_clients(self, num_available: int) -> tuple[int, int]:
        """(how many clusters to ask, how many must be live) for a training round."""
        wanted = int(num_available * self.fraction_fit)
        return max(wanted, self.min_fit_clients), self.min_available_clients

    def num_evaluation_clients(self, num_available: int) -> tuple[int, int]:
        """(how many clusters to ask, how many must be live) for an evaluation round."""
        wanted = int(num_available * self.fraction_evaluate)
        return max(wanted, self.min_evaluate_clients), self.min_available_clients

    def returning_clusters(self) -> list[str]:
        """Clusters that contributed to the most recent merge of a resumed state.

        Empty on a cold start. The round driver waits briefly for these after a
        restart instead of starting the first round with whoever polls first.
        """
        last = self.state.round - 1
        if last < 0:
            return []
        # Contributors only: a cluster known just from a rejected stale delta never
        # merged anything, and waiting for it would cost the grace period for nothing.
        return sorted(name for name, record in self.state.clusters.items()
                      if record.last_seen_round >= last and record.rounds_contributed > 0)

    def configure_fit(
        self, server_round: int, client_manager: ClientManager
    ) -> list[tuple[Client, FitIns]]:
        if self.target_tokens_reached:
            logger.info("Round %s: target_tokens=%s already reached (cum_tokens=%s); "
                        "dispatching no further training", server_round,
                        f"{self.target_tokens:,}", f"{self.total_tokens:,}")
            return []

        config = self._round_config(server_round)

        if not self._has_global:
            # Exactly one cluster seeds the model. Letting several upload
            # concurrently would leave the global model depending on which HTTP
            # PUT finished last, and their deltas measured against different
            # starting points.
            clients = client_manager.sample(num_clients=1, min_num_clients=1)
            logger.log(INFO, "cold start: asking %s to seed the global model",
                [c.cid[:8] for c in clients])
        else:
            sample_size, minimum = self.num_fit_clients(client_manager.num_available())
            clients = client_manager.sample(
                num_clients=sample_size, min_num_clients=minimum
            )

        self._attach_upload_format(config)
        self._attach_ef_decay(config)
        accums = self._dynamic_grad_accums(clients, server_round)
        if self._has_global:
            self._ensure_full_model(clients)
            if proto.SPARSE_ROUND not in config:
                self._attach_sparse(config)
        sparse = getattr(self.state, "sparse", None)
        instructions = []
        for client in clients:
            # Per cluster, from the durable record: whether ITS last delta was merged.
            record = self.state.clusters.get(client.cid)
            own = {**config, proto.DELTA_MERGED_ROUND: (
                record.last_merged_base_round if record is not None else -1)}
            if sparse is not None and sparse.take_resync(client.cid):
                own[proto.SPARSE_RESYNC] = "1"
            if client.cid in accums:
                own[proto.GRAD_ACCUM] = accums[client.cid]
            instructions.append((client, FitIns(own)))
        return instructions

    def _attach_upload_format(self, config: dict[str, Scalar]) -> None:
        """This round's upload format for clusters that upload sparse deltas.

        A first sparse round carries about 40% of a delta's norm (16% of its
        energy), and the rest only arrives through later uploads, so the merged
        model lags the sites most while it moves fastest. Two remedies, decided
        here from the token count so that every cluster changes at the same merge
        and a cluster that restarts is told where the run is:

          `sparse_k_schedule`    more entries per block early ("0:64,250e6:32,...").
          `sparse_after_tokens`  dense int8 uploads until that many tokens.
        """
        tokens = int(self.total_tokens)
        k = proto.scheduled_k(self.sparse_k_schedule, tokens)
        if k is not None:
            config[proto.SPARSE_K] = k
            if self._announced_k != k:
                logger.log(INFO, "sparse uploads send %d entries per block from %s "
                           "tokens on", k, f"{tokens:,}")
            self._announced_k = k
        if tokens < self.sparse_after_tokens:
            config[proto.WIRE_DTYPE] = "int8"
        elif self.sparse_after_tokens and self._dense_warmup:
            logger.log(INFO, "dense warm-up over at %s tokens: sparse uploads from "
                       "this round on", f"{tokens:,}")
        self._dense_warmup = tokens < self.sparse_after_tokens

    def ef_decay_for_round(self) -> float:
        """The factor on the sites' unsent remainder for the round about to be
        trained, from the outer step it will be merged with.

        An upload's backlog reaches the model late once, and under momentum a
        second time; the remainder is worth keeping whole only as long as nothing
        downstream remembers. So the factor is 1 while the step is plain (the
        momentum warm-up rounds, the end of an anneal) and `sparse_ef_decay` at
        the configured momentum, linear in the momentum in between. Plain
        averaging with a factor below 1 loses loss; momentum with 1 does.
        """
        if self.sparse_ef_decay >= 1.0 or self.server_momentum <= 0.0:
            return 1.0
        if self.merge_round < self.momentum_warmup_rounds:
            return 1.0
        _, beta = self.annealed_outer_step()
        part = min(1.0, max(0.0, beta / self.server_momentum))
        return 1.0 - (1.0 - self.sparse_ef_decay) * part

    def _attach_ef_decay(self, config: dict[str, Scalar]) -> None:
        if self.sparse_ef_decay >= 1.0:
            return
        value = round(self.ef_decay_for_round(), 6)
        config[proto.EF_BETA] = value
        if self._announced_ef_decay != value:
            logger.log(INFO, "sparse uploads carry their unsent remainder at a factor "
                       "of %g from merge round %d on", value, self.merge_round)
        self._announced_ef_decay = value

    def configure_evaluate(
        self, server_round: int, client_manager: ClientManager
    ) -> list[tuple[Client, EvaluateIns]]:
        if self.fraction_evaluate == 0.0 or not self._has_global:
            return []
        if not self._eval_due(server_round):
            return []
        self._last_eval_tokens = self.total_tokens
        self._last_eval_merge = self.merge_round
        config: dict[str, Scalar] = {
            proto.TRANSPORT: self.transport,
            proto.ROUND: self.merge_round,
            proto.RUN_ID: self.run_id,
        }
        if self.on_evaluate_config_fn is not None:
            config.update(self.on_evaluate_config_fn(server_round))
        config[proto.BLOB_URL] = self.blob_url
        config[proto.GLOBAL_BLOB] = proto.global_blob(self.run_id, self.merge_round)
        self._attach_global_delta(config)

        sample_size, minimum = self.num_evaluation_clients(
            client_manager.num_available()
        )
        clients = client_manager.sample(
            num_clients=sample_size, min_num_clients=minimum
        )
        if self._eval_scheduled and self.eval_single_site and len(clients) > 1:
            clients = [self._fastest_client(clients)]
        self._ensure_full_model(clients)
        self._attach_sparse(config)
        logger.log(INFO, "Round %s: evaluating global model (merge %d, %s tokens) on %s",
            server_round, self.merge_round, f"{self.total_tokens:,}",
            [self._cid_to_cluster.get(c.cid, c.cid) for c in clients])
        return [(client, EvaluateIns(config)) for client in clients]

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

    def _fastest_client(self, clients: list[Client]) -> Client:
        """Site with the highest measured throughput (seqs/s at accum 1); evaluation
        sits on the round's critical path, so it goes where it finishes first."""
        def rate(c: Client) -> float:
            st = self._step_time_for_cid(c.cid)
            bb = self._base_batch_for_cid(c.cid)
            return (bb / st) if st and bb else 0.0
        return max(clients, key=rate)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[Client, FitRes]],
        failures: list[tuple[Client, FitRes] | BaseException],
    ) -> tuple[bool, dict[str, Scalar]]:
        """Merge a round's replies. Returns (whether the global model changed, metrics)."""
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
            logger.log(ERROR, "Round %s: could not settle DARL commits (%s). The blocks "
                "of this round stay pending and return to the pool on their "
                "deadline.", server_round, exc)

    def annealed_outer_step(self) -> tuple[float, float]:
        """The outer step size and momentum for a multi-site round at this point.

        Measured on a three-site and a mixed three-site arm at 10 B tokens, forked
        from one model next to a single-job reference at the same batch: with the
        DiLoCo step (0.7, momentum 0.9) the held-out loss rose 0.005 a round, to
        0.04 above the reference; the first merge with plain averaging (1.0, no
        momentum) took all of it back, and both arms then ran at or below the
        reference. The momentum carries each round's averaged update about seven
        times its length, which pays while successive rounds agree, early on, and
        amplifies what is left when they no longer do. Earlier single-site runs
        show the other half: momentum ahead up to about 1 B tokens, behind from 2 B.

        So the step is annealed linearly in tokens from the configured values to
        plain averaging over `outer_anneal_tokens`. Communication is untouched: the
        same rounds, the same blobs.

        `outer_anneal_start_tokens` delays the anneal: the configured step holds up
        to that many tokens and the anneal runs over the `outer_anneal_tokens` after
        it, for example over the learning-rate cooldown.
        """
        if self.outer_anneal_tokens <= 0.0:
            return self.server_learning_rate, self.server_momentum
        since_start = float(self.total_tokens) - self.outer_anneal_start_tokens
        done = min(1.0, max(0.0, since_start) / self.outer_anneal_tokens)
        eta = self.server_learning_rate + (1.0 - self.server_learning_rate) * done
        beta = self.server_momentum * (1.0 - done)
        return eta, beta

    def _bound_token_claims(self, server_round, results) -> None:
        """Cap each cluster's claimed tokens by the data it has ever leased.

        A cluster's token count is its weight in the merge and its share of the
        run's token axis, and it was taken on trust. A result claiming 1000x its
        real tokens would own the merge (the round becomes that one delta), and its
        count alone could carry `total_tokens` past the target and end the run. The
        coordinator holds an independent record: the blocks it has leased to the
        cluster. Nothing can have trained on more windows than it was ever handed,
        so the tokens counted for a cluster over the whole run, this round
        included, may not exceed that.

        Over the whole run and not per round, on purpose. The first version compared
        a round's tokens with the blocks marked under that round's tag, and cut an
        honest site to a sixth on its first live day: the data loader reads ahead,
        so a phase is marked in the round that fetched it and may be trained in the
        next, and a round with 200 real steps had marked nothing. The books only
        balance cumulatively. Leases that were lost or never merged make the bound
        loose by that much; it is a limit on fabrication, not an audit.

        Skipped with a warning when the coordinator cannot be asked or its books do
        not cover this run (restarted fresh under a resumed server): a missing
        check must not stop a round or punish a site.
        """
        if self._darl_pending is None:
            return
        try:
            granted, block_size = self._darl_pending(int(server_round))
        except (OSError, ValueError) as exc:
            logger.log(WARNING, "Round %s: could not ask the DARL coordinator what the "
                       "clusters leased (%s); token counts are taken as reported",
                       server_round, exc)
            return
        if block_size <= 0:
            return
        for _, res in results:
            cluster = str(res.metrics.get(proto.CLUSTER, "unknown"))
            claimed = int(res.num_examples or 0)
            seq_len = int(res.metrics.get(proto.SEQ_LEN, 0) or 0)
            if claimed <= 0 or seq_len <= 0:
                continue
            seq_len = min(seq_len, MAX_SEQ_LEN)
            record = self.state.clusters.get(cluster)
            counted = int(record.tokens_total) if record is not None else 0
            leased = int(granted.get(cluster, 0))
            ceiling = (leased + TOKEN_CLAIM_SLACK_BLOCKS) * block_size * seq_len
            if counted > ceiling:
                # More is already on the books than the coordinator ever leased:
                # its records are not those of this run. Nothing to check against.
                logger.log(WARNING,
                    "Round %s: the coordinator has leased %r %d block(s) in all, fewer "
                    "than the %s tokens already counted for it; its records do not "
                    "cover this run, so the token count is taken as reported",
                    server_round, cluster, leased, f"{counted:,}")
                continue
            bound = ceiling - counted
            if claimed <= bound:
                continue
            logger.log(WARNING,
                "Round %s: %r claims %s tokens, but with %s already counted that is "
                "more than the %d block(s) it has ever leased can hold; counting %s",
                server_round, cluster, f"{claimed:,}", f"{counted:,}", leased,
                f"{bound:,}")
            res.num_examples = bound
            if proto.TOKENS in res.metrics:
                res.metrics[proto.TOKENS] = bound

    def _aggregate_fit(self, server_round, results, failures):
        self.all_exhausted = False
        if failures:
            self._log_failures(server_round, failures)
            self._note_sparse_failures(failures)
        if not results:
            self._last_local_eval = None
            logger.log(WARNING,
                "Round %s: no results (%d failure(s)); global model unchanged at "
                "merge round %d", server_round, len(failures), self.merge_round)
            return False, {}
        if not self.accept_failures and failures:
            return False, {}

        # Observed as reported, bounded afterwards. The observation feeds the batch
        # planner (tokens per step -> the site's batch -> its grad_accum). Bounded
        # first, a count that had been cut made the site look as if it ran a sixth
        # of its batch, and the next round told it to accumulate 7 micro-batches
        # per step: one solo round took 40 minutes instead of 6.
        self._observe_fit_results(results)
        self._bound_token_claims(server_round, results)
        self.all_exhausted = (
            not failures
            and all(bool(res.metrics.get(proto.EXHAUSTED, False)) for _, res in results)
        )
        tokens_before = self.total_tokens
        round_before = self.merge_round
        metrics = self._aggregate_blob(server_round, results, {})
        merged = self.merge_round > round_before
        # The round's reported loss, tokens and step are those of the clusters that
        # were MERGED, so they are aggregated after the merge has decided who that is.
        # Done before it, a refused contribution still counted: a site whose diverged
        # delta was rejected pulled the round's training loss toward its own number
        # and added its tokens to the aggregator's token axis, and a round lost whole
        # (server killed mid-merge) advanced that axis for work that was thrown away.
        if merged:
            kept = set(self._merged_clusters)
            counted = [(client, res) for client, res in results
                       if str(res.metrics.get(proto.CLUSTER, "unknown")) in kept]
            dropped = sorted(
                str(res.metrics.get(proto.CLUSTER, "unknown")) for _, res in results
                if str(res.metrics.get(proto.CLUSTER, "unknown")) not in kept)
            if dropped:
                logger.log(WARNING,
                    "Round %s: %s reported a result that was not merged; left out of "
                    "this round's loss and token counts", server_round, dropped)
            metrics = {**self._aggregate_metrics(counted), **metrics}
            self._watch_weights(server_round, counted)
        else:
            logger.log(WARNING,
                "Round %s: nothing was merged, so no training metrics are recorded "
                "for it (reported losses: %s)", server_round,
                ", ".join(f"{res.metrics.get(proto.CLUSTER, '?')}="
                          f"{float(res.metrics.get(proto.LOSS, float('nan'))):.4f}"
                          for _, res in results))
        out = (merged, metrics)
        if self.total_tokens > tokens_before:
            self._last_round_tokens = int(self.total_tokens - tokens_before)
            self._recent_round_tokens = (self._recent_round_tokens
                                         + [self._last_round_tokens])[-5:]
        if self.target_tokens_reached:
            logger.log(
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

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[Client, EvaluateRes]],
        failures: list[BaseException],
    ) -> tuple[float | None, dict[str, Scalar]]:
        """Pool an evaluation round. Returns (token-weighted loss or None, metrics)."""
        if not results or (failures and not self.accept_failures):
            return None, {}
        weight = sum(res.num_examples for _, res in results)
        loss = (sum(res.num_examples * res.loss for _, res in results) / weight
                if weight > 0 else None)
        metrics = {}
        if self.evaluate_metrics_aggregation_fn:
            metrics = self.evaluate_metrics_aggregation_fn(
                [(res.num_examples, res.metrics) for _, res in results])
        # Prefer the closure's finite-filtered pooled loss over the raw
        # weighted average, which would carry a diverged site's nan into the gauge.
        pooled = metrics.get("eval_loss", loss) if metrics else loss
        self._update_jensen(pooled, server_round)
        self._watch_eval(pooled)
        return loss, metrics

    def _watch_weights(self, server_round, counted) -> None:
        """Warn when the model's weight norm is being worn down round after round.

        Run v2-28b-b, rounds 194-279: one site alone, the outer weight decay still
        applied to its unamplified delta, ||w|| down 0.9% per round, held-out loss
        2.97 -> 3.07 over eleven hours before anyone looked. The cause is fixed
        (no outer decay on a solo round), but the signature is general -- any
        mismatch between how hard the outer step decays and how far it moves shows
        up as a steady fall of the norm long before the loss makes it obvious. The
        sites report their end-of-round norm, so the check costs nothing. It only
        warns: what to do about it is a decision about hyperparameters.
        """
        norms = []
        for _, res in counted:
            try:
                value = float(res.metrics.get("param_norm", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0.0:
                norms.append(value)
        if not norms:
            return
        trend = self._weight_trend
        trend.append((int(self.merge_round), sum(norms) / len(norms), len(counted)))
        del trend[:-(WEIGHT_TREND_ROUNDS + 1)]
        if len(trend) <= WEIGHT_TREND_ROUNDS:
            return
        (first_round, first, _), (_, last, _) = trend[0], trend[-1]
        falling = all(b[1] < a[1] for a, b in zip(trend, trend[1:]))
        fall = 1.0 - last / first
        if not falling or fall < WEIGHT_TREND_FALL:
            return
        sites = sorted({n for _, _, n in trend})
        logger.log(ERROR,
            "Round %s: the weight norm has fallen every round since merge %d, by %.1f%% "
            "in all (%.1f -> %.1f), in rounds merged from %s site(s). Weights worn "
            "down this steadily mean the outer weight decay outweighs the outer step; "
            "on run v2-28b-b the same signature preceded a slow rise of the loss. "
            "Check outer-weight-decay against the step actually applied.",
            server_round, first_round, 100.0 * fall, first, last,
            "/".join(str(n) for n in sites))
        del trend[:-1]                        # one alarm per window, not one per round

    def _watch_eval(self, pooled) -> None:
        """Say so, loudly, when the held-out loss has been rising for a while.

        Compares the mean of the newer half of the last evaluations with the mean
        of the older half, so one noisy evaluation neither raises nor hides it.
        """
        if pooled is None or not math.isfinite(float(pooled)):
            return
        trend = self._eval_trend
        trend.append((int(self.merge_round), float(pooled)))
        del trend[:-EVAL_TREND_EVALS]
        if len(trend) < EVAL_TREND_EVALS:
            return
        half = EVAL_TREND_EVALS // 2
        older = sum(loss for _, loss in trend[:half]) / half
        newer = sum(loss for _, loss in trend[half:]) / (len(trend) - half)
        if newer - older < EVAL_TREND_RISE:
            return
        logger.log(ERROR,
            "held-out loss is RISING: %.4f on average over merges %d-%d, %.4f over "
            "merges %d-%d. Training is making the model worse; the last merge came "
            "from %d site(s) (%s).",
            older, trend[0][0], trend[half - 1][0], newer, trend[half][0], trend[-1][0],
            len(self._merged_clusters), ", ".join(self._merged_clusters) or "none")
        del trend[:half]                      # re-arm on fresh evaluations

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
        log_fn = self.control.get("log")
        if callable(log_fn):
            payload = {"jensen/gap": gap, "jensen/gap_ema": self._jensen_ema,
                       "jensen/h_multiplier": self._h_multiplier}
            log_fn(payload)
        logger.log(INFO,
            "Round %s Jensen gauge: merged %.4f vs endpoint mean %.4f -> gap "
            "%+.4f (ema %+.4f)%s. Negative is the averaging harvest; >= 0 means "
            "the replicas left a common basin.",
            server_round,
            float(pooled), self._last_local_eval[0], gap, self._jensen_ema,
            (f"; observe-only, round {self._gauge_rounds} of "
             f"{self.jensen_warmup_rounds} -- the replicas are not yet in a "
             f"common basin and this reading is not steady-state" if warming
             else f"; H multiplier {before:.2f} -> {self._h_multiplier:.2f}"
             if self._h_multiplier != before else ""))

    def _log_failures(self, server_round: int, failures) -> None:
        """Say *why* a round produced no results.

        The round driver reports failures as a list, and this strategy used to pass its
        count straight through -- so "received 0 results and 1 failures" repeated
        every round with nothing to act on. A failure is either a raised exception
        or a client reply the transport rejected, and in both cases the reason is
        sitting in the object being discarded. Losing it turns a five-second
        diagnosis into reading stack traces on a compute node at the other end of
        a WAN.
        """
        for failure in failures:
            if isinstance(failure, BaseException):
                logger.log(ERROR, "Round %s failure: %s: %s", server_round,
                    type(failure).__name__, failure)
                continue
            logger.log(ERROR, "Round %s failure: %r", server_round, failure)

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
            logger.log(ERROR,
                "Round %s: %d clients reported as cluster %r. Their delta blobs "
                "share a name, so one silently overwrote the other and the "
                "survivor would be counted twice. Dropping every contribution "
                "under that id. Give each concurrent job its own cluster id: "
                "--replica a / --replica b on scripts/titan/run_train.sh.",
                server_round, seen[name], name)
        return [item for item in contributions if item.cluster not in duplicated]

    def _aggregate_blob(self, server_round, results, metrics):
        assert self.blob_root is not None

        if not self.state.initialised:
            if not self._seed_from_results(results):
                return metrics

        sparse = getattr(self.state, "sparse", None)
        contributions: list[Contribution] = []
        for _, res in results:
            cluster = str(res.metrics.get(proto.CLUSTER, "unknown"))
            if sparse is not None and str(res.metrics.get(proto.SPARSE_OK, "")) in ("1", "1.0"):
                sparse.capable.add(cluster)
            if sparse is not None:
                # Said with every result, so a site that stops keeping the outer
                # step's state stops being counted on for it.
                if str(res.metrics.get(proto.SPARSE_OUTER_OK, "")) in ("1", "1.0"):
                    sparse.outer_capable.add(cluster)
                else:
                    sparse.outer_capable.discard(cluster)
            blob = str(res.metrics.get(proto.DELTA_BLOB, ""))
            if not blob:
                logger.log(WARNING, "cluster %r returned no delta blob; skipping", cluster)
                continue
            if res.num_examples <= 0:
                # Trained nothing -- DARL ran dry, or it was killed early. An
                # honest zero, so it carries no weight rather than dragging the
                # average toward its untouched weights.
                logger.log(INFO, "cluster %r reported 0 tokens; not merging its delta", cluster)
                continue
            path = self.blob_root / blob
            if not path.is_file():
                logger.log(WARNING,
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
                    digest=self._recorded_digest(blob, path),
                    ref_digest=str(res.metrics.get(proto.REF_DIGEST, "")),
                    delta_norm=_metric(res.metrics, "delta_norm"),
                    carried_norm=_metric(res.metrics, "ef_carried_norm", -1.0),
                )
            )

        contributions = self._reject_duplicate_clusters(contributions, server_round)

        if not contributions:
            logger.log(WARNING,
                "Round %s: nothing mergeable; global model stays at merge round %d",
                server_round, self.state.round)
            return metrics

        # Solo status comes from the contributions that are actually merged: FRESH
        # (matching base_round) and not rejected as non-finite or diverged. So one
        # fresh + one stale, or one good + one rejected, is a solo step.
        fresh_candidates = [
            item for item in contributions if item.base_round == self.state.round
        ]
        warming = self.merge_round < self.momentum_warmup_rounds
        announced: list[tuple[str, ...]] = []

        eta_now, beta_now = self.annealed_outer_step()
        annealing = self.outer_anneal_tokens > 0.0

        def step_policy(merged: list) -> tuple[float, float, float]:
            solo = len(merged) == 1 and self.solo_full_step
            eta = 1.0 if solo else eta_now
            beta = beta_now
            if solo and self.solo_momentum is not None:
                beta = self.solo_momentum
            if warming:
                beta = 0.0
            names = tuple(item.cluster for item in merged)
            if names not in announced:
                announced.append(names)
                if solo:
                    logger.log(INFO,
                        "Round %s: single fresh contributor (%s), applying outer step "
                        "at eta=1.0, beta=%.2f, no outer weight decay (configured "
                        "eta=%.2f, beta=%.2f)",
                        server_round, merged[0].cluster, beta,
                        self.server_learning_rate, self.server_momentum)
                elif warming:
                    logger.log(INFO,
                        "Round %s: outer momentum warmup (%d/%d), applying beta=0.0 "
                        "instead of %.2f",
                        server_round, self.merge_round + 1,
                        self.momentum_warmup_rounds, self.server_momentum)
            # Not on a solo round. With one contributor the outer step is that site's
            # own delta at eta=1, beta=0 -- plain single-site training, whose inner
            # AdamW has already applied weight decay over the same steps. Decaying
            # again here doubles it, and without momentum amplifying the update
            # nothing outweighs it: run v2-28b-b, LUMI alone for rounds 194-279 on
            # 15 Dec, drift rose 0.034 -> 0.097 (||w|| shrinking ~0.9% per round) and
            # training loss 2.97 -> 3.07. Multi-contributor rounds keep the decay as
            # configured.
            step_inc = max((item.steps for item in merged), default=0)
            outer_wd = 0.0
            if self.outer_weight_decay > 0.0 and step_inc > 0 and self._lr_last > 0.0 \
                    and (annealing or not solo):
                outer_wd = min(0.25, self.outer_weight_decay * step_inc * self._lr_last)
                if annealing:
                    # The decay is sized for the configured step, whose momentum
                    # carries each round's update about eta/(1-beta) times its own
                    # length. Kept in that proportion to the step actually applied,
                    # it neither wears the weights down when the step is plain
                    # averaging (the v2-28b-b failure) nor vanishes on a solo round.
                    gain = eta / max(1e-6, 1.0 - beta)
                    configured = self.server_learning_rate / max(
                        1e-6, 1.0 - self.server_momentum)
                    outer_wd *= gain / configured
            return eta, beta, outer_wd

        try:
            new_round = self.state.merge(
                contributions,
                max_outer_rel=self.max_outer_rel,
                max_weight_growth=MAX_WEIGHT_GROWTH,
                step_policy=step_policy,
                backlog=self.sparse_backlog,
                backlog_cap=self.sparse_backlog_cap,
            )
        except (StaleContribution, NonFiniteContribution) as exc:
            logger.log(WARNING, "Round %s: %s", server_round, exc)
            return metrics

        merged_clusters = list(self.state.last_merged_clusters)
        self._merged_clusters = merged_clusters
        self._publish_global(new_round)
        self._prune(new_round)
        metrics = dict(metrics)
        metrics["merge_round"] = new_round
        metrics["clusters_merged"] = len(merged_clusters)
        return metrics

    def _seed_from_results(self, results) -> bool:
        """Adopt the init blob a cold-start cluster uploaded."""
        expected = proto.init_blob(self.run_id)
        for _, res in results:
            if str(res.metrics.get(proto.UPLOADED_INIT, "")) != "1":
                continue
            path = self.blob_root / expected
            if not path.is_file():
                logger.log(WARNING, "cluster claimed to seed %s but it is not present", expected)
                continue
            self.state.initialise_from_file(path)
            self._publish_global(self.state.round)
            return True
        logger.log(WARNING,
            "no cluster seeded the global model this round; nothing to merge into")
        return False

    def _link_or_copy(self, source: Path, target: Path, name: str) -> None:
        """Make `source` visible in the blob store as `name`, with its digest.

        The digest is computed here, on several threads, and recorded before the
        name exists. The store used to hash a published blob on the first request
        for it, inside that request, on one core: 20 s for a 9 GB model and 2.5
        minutes for a 64 GB one, behind a client that waits 15 s for a HEAD and then
        asks again, starting the hash again.
        """
        from .blobstore import publish_blob

        publish_blob(target.parent, name, source)

    def _recorded_digest(self, blob: str, path: Path) -> str:
        """The digest the blob store recorded for an upload, '' if it has none."""
        from .blobstore import read_sidecar

        try:
            found = read_sidecar(self.blob_root, blob, path.stat())
        except OSError:
            return ""
        return found[0].digest if found is not None else ""

    def _publish_sparse(self) -> None:
        """Expose the rounds of the sparse log: each manifest, and each upload
        under the name the manifest's round gives it. The uploads are the files
        the sites sent, linked, never re-encoded."""
        from .blobstore import read_sidecar, write_sidecar

        sparse = self.state.sparse
        with sparse.lock:
            rounds = {number: manifest for number, (manifest, _) in sparse.rounds.items()}
        for number in sorted(rounds):
            manifest = rounds[number]
            for site in manifest["sites"]:
                cluster = site["cluster"]
                name = proto.sparse_upload_blob(self.run_id, number, cluster)
                target = self.blob_root / name
                if target.is_file():
                    continue
                source = sparse.upload_path(number, cluster)
                # The same file the cluster uploaded, so the digest the store
                # took while receiving it is this blob's digest too.
                uploaded = proto.delta_blob(self.run_id, number - 1, cluster)
                known = None
                try:
                    if os.path.samefile(self.blob_root / uploaded, source):
                        known = read_sidecar(self.blob_root, uploaded, source.stat())
                except OSError:
                    known = None
                if known is not None:
                    try:
                        os.link(source, target)
                        write_sidecar(self.blob_root, name, target.stat(), known[0], known[1])
                        continue
                    except OSError:
                        target.unlink(missing_ok=True)
                self._link_or_copy(source, target, name)
            name = proto.sparse_manifest_blob(self.run_id, number)
            if not (self.blob_root / name).is_file():
                self._link_or_copy(sparse.manifest_path(number), self.blob_root / name, name)

    def _publish_sparse_base(self, round_index: int) -> None:
        """Expose the base of the sparse log as the full model of its round.

        Called when a compaction has replaced the base, from its thread, and when
        a full model is needed on the spot. The link is taken first and checked to
        be the model of `round_index`, because the base can be replaced again
        while this runs.
        """
        from ..tensorio import TensorFile

        name = proto.global_blob(self.run_id, round_index)
        with self._sparse_publish_lock:
            if (self.blob_root / name).is_file():
                # Published as a full model by the dense round before the log.
                self._publish_sparse_momentum(round_index)
                return
            held = self.blob_root / f".base-{round_index}.{os.getpid()}"
            held.unlink(missing_ok=True)
            try:
                try:
                    os.link(self.state.global_path, held)
                except OSError:
                    shutil.copyfile(self.state.global_path, held)
                with TensorFile(held) as model:
                    if int(model.meta.get("round", -1)) != int(round_index):
                        return
                self._publish_sparse_momentum(round_index)
                self._link_or_copy(held, self.blob_root / name, name)
            finally:
                held.unlink(missing_ok=True)

    def _publish_sparse_momentum(self, round_index: int) -> None:
        """Expose the base's look-ahead iterate, when it has one of its own,
        beside the base and before it: a site told of the base finds both."""
        from ..tensorio import TensorFile

        sparse = self.state.sparse
        name = proto.sparse_momentum_blob(self.run_id, round_index)
        if not sparse.base_momentum or (self.blob_root / name).is_file():
            return
        held = self.blob_root / f".momentum-{round_index}.{os.getpid()}"
        held.unlink(missing_ok=True)
        try:
            try:
                os.link(self.state.momentum_path, held)
            except OSError:
                shutil.copyfile(self.state.momentum_path, held)
            with TensorFile(held) as iterate:
                if int(iterate.meta.get("round", -1)) != int(round_index):
                    return
            self._link_or_copy(held, self.blob_root / name, name)
        finally:
            held.unlink(missing_ok=True)

    def _publish_global(self, round_index: int) -> None:
        """Expose the current global model (and optional int8 global delta) under
        this round's blob name(s), hard-linked rather than copied."""
        sparse = getattr(self.state, "sparse", None)
        if sparse is not None and sparse.active:
            # Held as base + log: the rounds are published, and the base under the
            # name of its own round. No full model of `round_index` exists unless
            # the log is empty.
            self._publish_sparse()
            self._publish_sparse_base(sparse.base_round)
            self._note_merge_reserve()
            return
        name = proto.global_blob(self.run_id, round_index)
        self._link_or_copy(self.state.publish_path, self.blob_root / name, name)
        if (
            round_index > 0
            and self.state.global_delta_wire
            and self.state.global_delta_path.is_file()
        ):
            dname = proto.global_delta_blob(self.run_id, round_index)
            self._link_or_copy(self.state.global_delta_path, self.blob_root / dname, dname)
        self._note_merge_reserve()

    def _note_merge_reserve(self) -> None:
        """Tell the blob store how much of the volume the next merge needs.

        A merge writes a new copy of every state file beside the old one before it
        promotes any of them: the global model, the momentum buffer, the wire copy
        and the int8 global delta. The store admitted uploads until 1 GiB was left,
        so at scale the deltas took that room and every merge ended in ENOSPC. The
        sizes are read off the files the last merge produced, so they are right for
        whatever dtype and model this run uses.
        """
        from .blobstore import write_merge_reserve

        state = self.state

        def size(path: Path) -> int:
            try:
                return path.stat().st_size
            except OSError:
                return 0

        detail = {"global": size(state.global_path)}
        if self.server_momentum:
            # Same shape and dtype as the global model, and absent until the first
            # merge wrote it.
            detail["momentum"] = size(state.momentum_path) or detail["global"]
        detail["wire"] = size(state.global_wire_path)
        sparse = getattr(state, "sparse", None)
        if sparse is not None and sparse.active:
            # A compaction writes one new float32 model beside the base, and a
            # dense round after sparse ones writes the wire copy again.
            detail["wire"] = detail["wire"] or detail["global"] // 2
        if state.global_delta_wire:
            detail["global_delta"] = (size(state.global_delta_path)
                                      or int(getattr(state, "model_numel", 0)))
        try:
            write_merge_reserve(self.blob_root, sum(detail.values()), detail)
        except OSError as exc:
            logger.log(WARNING, "could not record the merge's disk reserve for the "
                                "blob store: %s", exc)

    # A blob the store served part of this recently is being downloaded.
    PRUNE_READ_GRACE_S = 120.0

    def _prune(self, current_round: int) -> None:
        """Drop blobs from finished rounds.

        Without this a 7B run leaves ~14 GiB per site per round on disk and fills
        the volume within an hour. `keep_rounds` retains a couple of recent
        globals so a cluster that was mid-download when the round advanced can
        still finish it.
        """
        # The seed blob is the full model in the storage dtype (2.1 GiB at 0.6B) and
        # is read exactly once, to initialise the global state. It used to be kept for
        # the whole run.
        keep: set[str] = set()
        if current_round <= self.keep_rounds:
            keep.add(proto.init_blob(self.run_id))
        for offset in range(self.keep_rounds + 1):
            r = current_round - offset
            if r >= 0:
                keep.add(proto.global_blob(self.run_id, r))
            if r > 0:
                keep.add(proto.global_delta_blob(self.run_id, r))
        from .blobstore import forget_blob, seconds_since_read

        sparse = getattr(self.state, "sparse", None)
        sparse_from = None
        if sparse is not None and sparse.active:
            # The base, and every round after it or recent enough for a site a
            # few rounds behind to catch up from.
            keep.add(proto.global_blob(self.run_id, sparse.base_round))
            keep.add(proto.sparse_momentum_blob(self.run_id, sparse.base_round))
            sparse_from = min(sparse.base_round + 1,
                              current_round - self.sparse_keep_rounds + 1)
        sparse_name = re.compile(
            "^" + re.escape(proto.sanitise(self.run_id, "run")) + r"-sround-r(\d+)[.-]")
        # A global model a site is still downloading stays for up to two more
        # rounds. The download is a request per part, so unlike a single GET it
        # does not survive the file being unlinked under it, and at 64 GB it
        # outlasts a short round. Bounded, so a site that never finishes cannot
        # pin the volume.
        in_use: set[str] = set()
        for offset in range(self.keep_rounds + 1, self.keep_rounds + 3):
            r = current_round - offset
            for name in ((proto.global_blob(self.run_id, r),
                          proto.global_delta_blob(self.run_id, r)) if r >= 0 else ()):
                idle = seconds_since_read(self.blob_root, name)
                if idle is not None and idle < self.PRUNE_READ_GRACE_S:
                    in_use.add(name)
        prefix = f"{self.run_id}-"
        removed = 0
        for entry in self.blob_root.iterdir():
            if not entry.is_file() or entry.name.startswith("."):
                continue
            if not entry.name.startswith(prefix):
                continue
            if entry.name in keep or entry.name in in_use:
                continue
            match = sparse_name.match(entry.name)
            if match and sparse_from is not None and int(match.group(1)) >= sparse_from:
                continue
            if sparse_from is not None and "-global-r" in entry.name:
                # A base a joining site may still be downloading.
                idle = seconds_since_read(self.blob_root, entry.name)
                if idle is not None and idle < self.PRUNE_READ_GRACE_S:
                    continue
            try:
                entry.unlink()
                forget_blob(self.blob_root, entry.name)
                removed += 1
            except OSError as exc:
                logger.log(WARNING, "could not prune %s: %s", entry.name, exc)
        if removed:
            logger.info("pruned %d blob(s) from finished rounds", removed)


FedMom = PWWFedMom
