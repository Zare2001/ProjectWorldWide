"""torchtitan's Trainer, driven one DiLoCo inner phase at a time.

`FederatedTrainer` wraps `torchtitan.train.Trainer` without reimplementing it:
`train_step`, `forward_backward_step`, FSDP2 wrapping, the LR schedule, gradient
accumulation, activation checkpointing and DCP checkpointing are all torchtitan's,
unmodified. It adds exactly three things:

1. `run_inner_phase()` -- H optimiser steps, then stop, so the caller can do an
   outer step. torchtitan's own `train()` runs straight to `training.steps`.
2. loss and token accounting across a phase, because `train_step` logs metrics and
   returns nothing, and `Validator.validate` reports through the metrics processor
   rather than returning a value.
3. entry of the profiling contexts once for the whole run rather than once per
   phase, which would restart the profiler schedule every round.

Deliberately free of any round-protocol dependency, so a single-site run
(`flower.enable = false`) needs neither flwr nor a central node. The federated
half lives in `flower_client.py`.

Checkpoint before commit
------------------------
`run_inner_phase` writes the checkpoint and only then commits the DARL leases it
covers. That order is the exactly-once guarantee: {weights, committed blocks} then
fail together, so a crash between them loses the same work from both sides.
Committing first would mark blocks durable that the next restart has no weights
for, silently dropping them from the epoch.
"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Any

import torch

from ..logging_utils import get_logger

STALE_OPTIMIZER_ROUNDS = 5
"""A realignment of more than this many rounds' worth of steps means the optimizer
state on hand belongs to a different point of the run; the rejoin ramp then applies."""
from .wandb_metrics import cluster_sum, install_metric_hooks

_FIRST_MOMENT_KEYS = ("exp_avg", "momentum_buffer")
"""Optimizer state entries `decay_inner_momentum` scales: AdamW's first moment and
Muon's momentum buffer (see muon.py)."""

logger = get_logger("pww.titan.trainer")

class FederatedTrainer:
    """Wraps `torchtitan.train.Trainer` with phase-at-a-time execution.

    Composition rather than inheritance for the outer machinery, but the trainer
    instance itself is a real torchtitan Trainer built by
    `build_federated_trainer`, so every component behaves exactly as it does in a
    stock run.
    """

    def __init__(self, trainer: Any, inner_steps: int) -> None:
        self.trainer = trainer
        self.inner_steps = max(1, int(inner_steps))
        self.job_config = trainer.job_config
        self._stack = contextlib.ExitStack()
        self._data_iterator = None
        self._started = False
        self.rounds_done = 0
        self._rejoin_steps_remaining = 0
        self._rejoin_warmup_total = 0
        # Set by `align_to_global_step` when the step counter jumps by more than
        # STALE_OPTIMIZER_ROUNDS rounds: the optimizer moments restored from the
        # checkpoint are then that far from the model the round starts on.
        self._stale_optimizer_steps = 0
        self._token_lr_mult: float | None = None
        self._token_lr_mult_end: float | None = None
        # LR (param group 0) last set by the token-WSD override. The scheduler steps
        # after every optimizer step and rewrites param_groups, so while the override
        # is active this -- not param_groups -- is the LR the model trained at, and the
        # one reported to the server (QSR's H scaling and outer WD both read it).
        self._applied_lr: float | None = None
        self._base_lrs: list[float] | None = None

        # Patched in so loss survives train_step, which logs and returns None.
        self._loss_sum = 0.0
        self._loss_count = 0
        self._step_sum = 0.0
        self._step_count = 0
        self._last_loss: float | None = None
        self._reported_nonfinite = False
        original_fbs = trainer.forward_backward_step

        def counting_forward_backward(input_dict, labels):
            loss = original_fbs(input_dict, labels)
            # float() forces a device sync once per microbatch. torchtitan's own
            # metrics path already syncs at log_freq; this is the price of having a
            # per-round loss to report to the aggregator, and it is amortised over
            # a full forward+backward.
            #
            # Scaled back up by the accumulation factor, because what
            # `forward_backward_step` returns is NOT the microbatch's loss. torchtitan
            # wraps its loss_fn in `rescale_accumulated_loss(loss_fn, N)` (train.py, in
            # Trainer.__init__) so that summing N microbatch backwards gives a mean
            # rather than a sum -- every returned value is already divided by N. Its own
            # metrics path compensates with `torch.sum` over the accumulated losses; this
            # path took a *mean* over microbatches instead, so the reported figure was
            # the true loss divided by N.
            #
            # Silent at N=1 and wrong by exactly N otherwise. Observed at
            # PWW_GRAD_ACCUM=5: the aggregator logged "Training loss 1.9718 (ppl 7.18)"
            # for a round whose real loss was 9.859, while the held-out loss for the same
            # weights came in at 8.349. A training loss that reads 6 nats below the
            # held-out loss is not a plausible generalisation gap, it is a unit error, and
            # it made a crippled run look like a converging one.
            value = float(loss.detach()) * self._accum_steps()
            self._loss_sum += value
            self._loss_count += 1
            # Per step as well as per phase: with accumulation the honest per-step number
            # is the mean over that step's microbatches, which is what torchtitan logs.
            self._step_sum += value
            self._step_count += 1
            # Kept so `_log_step` can report the loss of the step just finished, and
            # spot the first non-finite one, without a second device sync.
            self._last_loss = value
            return loss

        trainer.forward_backward_step = counting_forward_backward

        # `Validator.validate` returns None and reports through the metrics
        # processor, so the only way to get the held-out loss back out is to
        # intercept where it is logged.
        #
        # Capture only. Publishing `eval/loss` and `eval/perplexity` is
        # `wandb_metrics.install_metric_hooks`'s job, because the plain torchtitan
        # path never builds a FederatedTrainer and so would otherwise have no
        # held-out series to compare this one against.
        self._validation_loss = float("nan")
        self._validation_tokens = 0
        self._validation_baseline = 0
        processor = trainer.metrics_processor
        original_log_validation = processor.log_validation

        def capturing_log_validation(loss, step, *args, **kwargs):
            self._validation_loss = float(loss)
            # Read here because `log_validation` zeroes the counter on its way out, and
            # relative to a baseline taken in validate() because training also
            # accumulates into it between its own log intervals.
            self._validation_tokens = max(
                0, processor.ntokens_since_last_log - self._validation_baseline
            )
            return original_log_validation(loss, step, *args, **kwargs)

        processor.log_validation = capturing_log_validation

    # --- cluster-level numbers --------------------------------------------

    def _cluster_total(self, value: float) -> float:
        """Sum a per-rank quantity across this cluster's data-parallel ranks.

        torchtitan keeps `ntokens_seen` and the training loss **per rank** --
        `self.ntokens_seen += labels.numel()` on the local batch -- and globalises them
        only inside its own logging path. That is right there and wrong here, because
        these numbers leave the process:

        * `num_examples` is the FedMom merge weight. A per-rank count silently collapses
          token weighting back into uniform 1/k averaging whenever two sites share a
          per-rank geometry: LUMI's 8 GCDs and Snellius's 4 H100s report the *same*
          rank-0 token count at the same local_batch_size and seq_len, while LUMI
          actually trained twice the tokens. The deliberate departure from DiLoCo's
          uniform average would then have been undone by an accounting bug.
        * a reported loss that is one rank's rather than the cluster's is then
          token-weighted across clusters as though it were a cluster-level mean.
        * throughput understates by the data-parallel degree, so tokens/s looks 8x worse
          on LUMI than it is.

        Collective, so every rank must reach it the same number of times. Both callers
        do -- rank 0 through the round client, the rest through
        `flower_client.run_worker_loop`.

        The reduction itself lives in `wandb_metrics.cluster_sum`, because the token
        axis on the metrics side needs exactly the same number and a second copy of it
        is a second chance for the two to disagree.
        """
        return cluster_sum(self.trainer, value)

    # --- lifecycle --------------------------------------------------------

    def start(self) -> None:
        """Load any existing checkpoint and open the long-lived contexts."""
        if self._started:
            return
        from torchtitan.tools.profiling import (
            maybe_enable_memory_snapshot,
            maybe_enable_profiling,
        )

        trainer = self.trainer
        trainer.checkpointer.load(step=self.job_config.checkpoint.load_step)

        try:
            from datetime import timedelta
            from torchtitan.distributed.utils import set_pg_timeouts
            timeout_sec = getattr(self.job_config.comm, "train_timeout_seconds", 1800)
            # The mesh lives on `parallel_dims`, not on the trainer: torchtitan's
            # Trainer keeps `world_mesh` as a local in __init__. This used to test
            # `hasattr(trainer, "world_mesh")`, which is always False there, so the
            # call was skipped without a word and every group -- the default one
            # included -- kept comm.init_timeout_seconds (300s). Observed killing
            # LUMI job 23885970 at step 1800: one rank blocked 450s in a Lustre
            # write, and the 300s watchdog SIGABRTed the other seven.
            world_mesh = getattr(getattr(trainer, "parallel_dims", None), "world_mesh", None)
            if world_mesh is None:
                world_mesh = getattr(trainer, "world_mesh", None)
            if world_mesh is not None:
                # A collective (barrier); every rank reaches start() -- see train.py.
                set_pg_timeouts(timedelta(seconds=timeout_sec), world_mesh)
            else:
                logger.warning(
                    "no device mesh found on the trainer; process-group timeouts stay "
                    "at comm.init_timeout_seconds instead of %ss", timeout_sec,
                )
        except Exception as exc:
            logger.warning("Could not set process group timeouts: %s", exc)

        # Entered once for the whole federated run, not once per round: these
        # write trace files keyed by step, and re-entering them every round would
        # restart the profiler schedule on each one.
        self._stack.enter_context(
            maybe_enable_profiling(
                self.job_config.profiling,
                global_step=trainer.step,
                base_folder=self.job_config.job.dump_folder,
            )
        )
        self._stack.enter_context(
            maybe_enable_memory_snapshot(
                self.job_config.profiling,
                global_step=trainer.step,
                base_folder=self.job_config.job.dump_folder,
            )
        )
        self._data_iterator = trainer.batch_generator(trainer.dataloader)
        self._started = True

        # Identical to what the plain torchtitan path installs, on purpose: a baseline
        # and a DiLoCo run are only comparable if `train/loss`, `train/cum_tokens` and
        # `eval/loss` were computed by the same code. See wandb_metrics.
        install_metric_hooks(
            trainer,
            cluster_total=self._cluster_total,
            read_power_watts=self._read_power_watts,
        )

        logger.info("federated trainer ready at step %d", trainer.step)

    def close(self) -> None:
        self._stack.close()
        self.trainer.close()

    # --- one inner phase ---------------------------------------------------

    def run_inner_phase(self) -> dict[str, Any]:
        """H optimiser steps. Returns what the round actually accomplished."""
        from torchtitan.components.dataloader import DataloaderExhaustedError

        self.start()
        trainer = self.trainer
        self._loss_sum = 0.0
        self._loss_count = 0
        self._last_loss = None
        # Per phase, not per run: a site that recovers should report the next phase's
        # first bad step too rather than staying silent because an earlier one fired.
        self._reported_nonfinite = False

        tokens_before = trainer.ntokens_seen
        step_before = trainer.step
        steps_done = 0
        exhausted = False
        short_round = False
        started = time.monotonic()

        rejoin_steps = int(
            getattr(getattr(self.job_config, "flower", None), "rejoin_warmup_steps", 0) or 0
        )
        stale = self._stale_optimizer_steps
        self._stale_optimizer_steps = 0
        if (
            rejoin_steps > 0
            and trainer.step > 0
            and self._rejoin_steps_remaining == 0
            and (stale or not self._has_optimizer_state())
        ):
            self._rejoin_steps_remaining = rejoin_steps
            self._rejoin_warmup_total = rejoin_steps
            if stale:
                # The moments are there but describe a model from long ago: a site
                # that resumed from a day-old checkpoint took its first steps on
                # them at the full rate, with an update 4% larger than its peers'.
                logger.info(
                    "optimizer state is %d steps from the run's position at "
                    "global_step=%d; applying %d-step local rejoin LR ramp",
                    stale, trainer.step, rejoin_steps,
                )
            else:
                logger.info(
                    "cold optimizer state at global_step=%d; applying %d-step local "
                    "rejoin LR ramp", trainer.step, rejoin_steps,
                )

        for _ in range(self.inner_steps):
            if trainer.step >= self.job_config.training.steps:
                logger.info(
                    "reached training.steps=%d; no further inner steps",
                    self.job_config.training.steps,
                )
                exhausted = True
                break
            trainer.step += 1
            trainer.gc_handler.run(trainer.step)
            self._step_sum = 0.0
            self._step_count = 0
            if self._token_lr_mult is not None:
                self._apply_token_lr_mult(trainer.step, self._round_lr_mult(steps_done))
            saved_lrs: list[tuple[dict[str, Any], float]] | None = None
            if self._rejoin_steps_remaining > 0:
                step_idx = self._rejoin_warmup_total - self._rejoin_steps_remaining + 1
                scale = step_idx / float(max(1, self._rejoin_warmup_total))
                saved_lrs = self._scale_optimizer_lrs(scale)
            try:
                trainer.train_step(self._data_iterator)
            except DataloaderExhaustedError:
                # The step was not executed, so undo its number.
                if saved_lrs is not None:
                    for group, orig_lr in saved_lrs:
                        group["lr"] = orig_lr
                trainer.step -= 1
                loader = trainer.dataloader
                if getattr(loader, "round_break", False):
                    # Not the end of the data: the pass has fewer blocks left than
                    # this round needs and the rest are this cluster's own. Close the
                    # round with what it trained so the central node merges it and
                    # those blocks are committed; the next round gets a fresh
                    # iterator, which asks the coordinator again.
                    loader.clear_round_break()
                    self._data_iterator = trainer.batch_generator(trainer.dataloader)
                    short_round = True
                    logger.info(
                        "round ended early after %d of %d inner steps: the pass ran "
                        "out of free blocks mid-round", steps_done, self.inner_steps,
                    )
                    break
                # DARL has no more blocks for this cluster and no further epoch is
                # configured.
                exhausted = True
                logger.info("dataloader exhausted at step %d", trainer.step)
                break
            if self._rejoin_steps_remaining > 0:
                self._rejoin_steps_remaining -= 1
            steps_done += 1
            self._log_step(trainer.step, steps_done)

        if trainer.step >= self.job_config.training.steps:
            exhausted = True

        # Checkpoint first, then commit the leases it covers: {weights, committed
        # blocks} then fail together, so a crash loses the same work from both
        # sides and the epoch stays exactly-once. Committing first would silently
        # drop those blocks from the epoch on a crash in between.
        committed = 0
        if steps_done:
            last_step = trainer.step >= self.job_config.training.steps
            # Asked before the call, because `save` returns None and no-ops when the
            # interval has not been reached -- committing regardless would mark
            # blocks durable that no checkpoint covers, which is the 'consumption'
            # policy wearing the 'checkpoint' policy's name.
            # A short round must commit its blocks: they are what the pass is waiting
            # on, and left uncommitted the next round would break short again with
            # nothing to train. Under the 'checkpoint' policy that needs a checkpoint at
            # this off-interval step, so force one -- via last_step, which is the only
            # forcing path upstream has, and only when it writes a full (resumable)
            # checkpoint rather than a model-only export.
            #
            # The same applies to a round that crosses a multiple of the checkpoint
            # interval without landing on one. Upstream only saves when
            # `step % interval == 0`, so once a short round knocks the step off the
            # interval grid (H=200, interval=100: a 167-step epoch-tail round leaves
            # every later round ending on ...67) no round ever checkpoints again, and
            # under the 'checkpoint' policy no round ever commits its DARL blocks.
            # Observed in the v2-28b run: zero commits for all of epoch 3 while
            # every round merged normally.
            crossed = self._crossed_checkpoint_interval(step_before, trainer.step)
            force = (short_round or crossed) and not getattr(
                trainer.checkpointer, "last_save_model_only", False)
            wrote = self._will_checkpoint(trainer.step, last_step or force)
            if wrote:
                self._drop_checkpoints_ahead(trainer.step)
            trainer.checkpointer.save(trainer.step, last_step=last_step or force)
            if force and wrote and not last_step:
                # Upstream's last-step save returns before `_purge_stale_checkpoints`
                # -- harmless once at the end of training, but a forced save can now
                # happen every round, and without the purge keep_latest_k stops
                # applying and full checkpoints pile up until the disk is full.
                purge = getattr(trainer.checkpointer, "_purge_stale_checkpoints", None)
                if purge is not None:
                    purge()
            # A phase whose loss went non-finite trained nothing usable, so its blocks
            # must go back to the pool rather than be marked durable.
            #
            # Committing means "this run has consumed these tokens", and the central node
            # will drop this contribution when it sees the non-finite weights -- so
            # committing here retires blocks that no model ever learned from. They are
            # never re-issued this epoch, and the loss is silent: DARL's coverage counter
            # advances, the epoch completes, and the tokens are simply missing. Observed
            # costing 2,400 windows in a single round with both sites diverged.
            #
            # Released rather than left to expire, so the other site can take them
            # immediately instead of waiting out a lease TTL.
            phase_ok = self._loss_count == 0 or math.isfinite(
                self._loss_sum / max(1, self._loss_count)
            )
            if not phase_ok:
                released = self._release_leases()
                logger.error(
                    "phase loss was non-finite, so its %d block(s) were released instead "
                    "of committed -- the central node will drop this contribution, and "
                    "committing would retire tokens no model learned from",
                    released,
                )
            elif wrote or self._commit_every_phase or short_round:
                committed = self._commit_leases()

        elapsed = max(1e-6, time.monotonic() - started)
        # Cluster-level, not rank-level -- see _cluster_total for why that distinction
        # is load-bearing rather than cosmetic. Three tiny all-reduces once per H steps.
        tokens = int(self._cluster_total(trainer.ntokens_seen - tokens_before))
        loss_sum = self._cluster_total(self._loss_sum)
        loss_count = self._cluster_total(self._loss_count)
        # Sum of per-rank loss sums over sum of per-rank microbatch counts. Equal to the
        # token-weighted mean because every microbatch carries the same token count here:
        # fixed seq_len, fixed local_batch_size, and drop_last=True in the dataloader, so
        # there are no partial batches to skew it.
        avg_loss = loss_sum / loss_count if loss_count else 0.0

        self.rounds_done += 1
        return {
            "steps": steps_done,
            "tokens": tokens,
            "loss": avg_loss,
            "exhausted": exhausted,
            "short_round": short_round,
            "blocks_committed": committed,
            "seconds": elapsed,
            "tokens_per_s": tokens / elapsed,
            **self._hardware_metrics(tokens, elapsed),
        }

    def align_to_global_step(self, global_step: int) -> int:
        """Put this cluster's step counter and LR schedule where the *run* is.

        Each site keeps its own `trainer.step`, and the LR scheduler advances off that.
        So a site that joins at outer round N starts its schedule at 0 while the global
        model is already N*H steps along -- and the two sites then optimise the same
        weights at different learning rates. Observed on the first two-site round: one
        cluster at 3.000e-04 (past a 200-step warmup) and the other at 1.515e-04, which
        is exactly 3e-4 * 101/200, i.e. a fresh joiner halfway through its own warmup.

        That contradicts what the config promises -- the schedule is meant to be over
        *global* steps and to survive outer rounds -- and it matters beyond tidiness:
        FedMom weights contributions by tokens alone, so it has no way to account for one
        replica having taken its steps at half the learning rate of another.

        Authoritative, in both directions.
        
        It used to move only forwards, on the reasoning that a site ahead of the global
        round signalled a different fault. That was wrong once H varies per site: the fast
        site's own scheduler outruns the server counter every round, so a forward-only
        alignment silently becomes a no-op for it while still pulling the slow site --
        and the two schedules diverge monotonically rather than converging. Forward-only
        alignment is only safe when there is nothing to disagree about.
        
        `LambdaLR` recomputes from `last_epoch`, so setting it and stepping once places the
        schedule exactly, backwards or forwards, without replaying every intervening step.

        Collective-free and cheap: LambdaLR recomputes from `last_epoch`, so catching up
        is one lambda evaluation per step, and it is called once per phase.
        """
        self.start()
        target = int(global_step)
        was = self.trainer.step
        if target == was:
            return was

        jump = abs(target - was)
        if was > 0 and jump > STALE_OPTIMIZER_ROUNDS * max(1, int(self.inner_steps)):
            self._stale_optimizer_steps = jump

        self.trainer.step = target
        schedulers = getattr(self.trainer, "lr_schedulers", None)
        placed = 0
        for sched in getattr(schedulers, "schedulers", []) or []:
            try:
                # last_epoch + one step, rather than replaying `target - was` steps: exact,
                # O(1), and works when target is behind as well as ahead.
                sched.last_epoch = target - 1
                sched.step()
                placed += 1
            except Exception as exc:                                  # noqa: BLE001
                logger.warning("could not place the LR schedule at step %d: %s", target, exc)
        lr = self._current_lr()
        logger.info(
            "aligned to the run's global step %d (was %d, %s%d): placed %d LR "
            "schedule(s)%s so this cluster optimises on the same schedule as the rest",
            target, was, "+" if target > was else "", target - was, placed,
            f", lr now {lr:.3e}" if lr is not None else "",
        )
        return self.trainer.step

    def set_token_lr_mult(self, mult: float | None, end: float | None = None) -> float | None:
        """Set or clear the server-driven WSD token-cooldown LR multiplier in (0, 1].

        `end` is the server's predicted multiplier at the end of this round; the
        phase interpolates linearly from `mult` to `end` over its inner steps.
        Omitted, the multiplier is flat for the round.
        """
        if mult is None or float(mult) <= 0.0:
            self._token_lr_mult = None
            self._token_lr_mult_end = None
            self._applied_lr = None
            return None
        val = max(1e-6, min(1.0, float(mult)))
        end_val = val if end is None or float(end) <= 0.0 else max(1e-6, min(1.0, float(end)))
        prev = (self._token_lr_mult, self._token_lr_mult_end)
        self._token_lr_mult = val
        self._token_lr_mult_end = end_val
        if prev[0] is None or abs(prev[0] - val) > 1e-4 or abs((prev[1] or 0.0) - end_val) > 1e-4:
            logger.info("token-triggered WSD LR multiplier %.4f -> %.4f this round", val, end_val)
        return val

    def _round_lr_mult(self, steps_done: int) -> float:
        """Multiplier for the inner step after `steps_done` steps of this phase: linear
        from the round's start value toward its predicted end, so step H would land on
        the end value (= the next round's start when the prediction holds)."""
        start = self._token_lr_mult
        if start is None:
            return 1.0
        end = self._token_lr_mult_end if self._token_lr_mult_end is not None else start
        frac = min(1.0, max(0.0, steps_done / float(max(1, self.inner_steps))))
        return start + (end - start) * frac

    def _capture_base_lrs(self) -> list[float]:
        if self._base_lrs is not None:
            return self._base_lrs
        schedulers = getattr(self.trainer, "lr_schedulers", None)
        base: list[float] = []
        for sched in getattr(schedulers, "schedulers", []) or []:
            base.extend(float(x) for x in getattr(sched, "base_lrs", []))
        if not base:
            optimizers = getattr(self.trainer, "optimizers", None)
            opt_list = getattr(optimizers, "optimizers", None)
            if opt_list is None and optimizers is not None:
                opt_list = [optimizers] if hasattr(optimizers, "param_groups") else list(optimizers)
            for opt in opt_list or []:
                for g in getattr(opt, "param_groups", []):
                    base.append(float(g.get("initial_lr", g.get("lr", 0.0))))
        self._base_lrs = base
        return base

    def _apply_token_lr_mult(self, step: int, mult: float | None = None) -> None:
        """Apply `base_lr * warmup(step) * mult` across every optimizer param group
        (`mult` defaults to the round's start multiplier)."""
        if self._token_lr_mult is None:
            return
        warmup = int(getattr(getattr(self.job_config, "lr_scheduler", None), "warmup_steps", 0) or 0)
        warm_scale = min(1.0, float(step) / float(warmup)) if warmup > 0 and step < warmup else 1.0
        eff = warm_scale * (self._token_lr_mult if mult is None else float(mult))
        base_lrs = self._capture_base_lrs()
        optimizers = getattr(self.trainer, "optimizers", None)
        opt_list = getattr(optimizers, "optimizers", None)
        if opt_list is None and optimizers is not None:
            opt_list = [optimizers] if hasattr(optimizers, "param_groups") else list(optimizers)
        idx = 0
        for opt in opt_list or []:
            for g in getattr(opt, "param_groups", []):
                if idx < len(base_lrs):
                    g["lr"] = base_lrs[idx] * eff
                    if idx == 0:
                        self._applied_lr = float(g["lr"])
                idx += 1
        if idx != len(base_lrs) and not getattr(self, "_warned_lr_groups", False):
            self._warned_lr_groups = True
            logger.warning(
                "token-WSD override: %d optimizer param group(s) but %d captured base LR(s); "
                "groups beyond the captured ones keep the scheduler's LR", idx, len(base_lrs))

    def _log_step(self, step: int, steps_done: int) -> None:
        """Per-step loss on stdout, and the first non-finite step of a phase.

        Not a substitute for torchtitan's own metrics line: `Trainer.train_step` calls
        `metrics_processor.log` itself whenever `should_log(step)`, so this path does
        get the upstream per-step logging and everything hooked onto it -- which is why
        `train/loss` and `train/cum_tokens` reach wandb from here at all. What this adds
        is the non-finite report below.

        That report matters at exactly the wrong moment. When a site starts
        returning non-finite weights, the question is whether the loss went bad
        gradually over the phase or on the first step, and those have different causes:
        gradual points at the learning rate or the outer step, immediate points at the
        weights the site was handed. Without a per-step trace neither can be told apart,
        and the evidence is gone once the round ends.

        So: log at `log_freq`, and log the **first** non-finite step unconditionally,
        with the step number. One line is enough to answer the question the round
        summary cannot.
        """
        # The step's own mean, not the last microbatch: under accumulation those differ,
        # and the mean is what torchtitan reports and what the phase average is built from.
        if self._step_count:
            loss = self._step_sum / self._step_count
        else:
            loss = self._last_loss
        if loss is None:
            return
        finite = math.isfinite(loss)
        if not finite and not self._reported_nonfinite:
            self._reported_nonfinite = True
            logger.error(
                "step %d: loss became NON-FINITE (%s) -- first occurrence this phase. "
                "The %d step(s) before it were finite, so this is where to look. "
                "Everything after it in this phase is meaningless, and the weights this "
                "cluster reports will be rejected by the central node.",
                step, loss, steps_done - 1,
            )
        freq = max(1, int(getattr(self.job_config.metrics, "log_freq", 10) or 10))
        if finite and step % freq == 0:
            lr = self._current_lr()
            logger.info("step %d  loss %.4f%s", step, loss,
                        f"  lr {lr:.3e}" if lr is not None else "")

    def _iter_optimizers(self) -> list[Any]:
        opts = getattr(self.trainer, "optimizers", None)
        if opts is None:
            return []
        inner = getattr(opts, "optimizers", None)
        if inner is not None:
            return list(inner)
        if hasattr(opts, "state") and hasattr(opts, "param_groups"):
            return [opts]
        return []

    def _has_optimizer_state(self) -> bool:
        for opt in self._iter_optimizers():
            if getattr(opt, "state", None):
                return True
        return False

    def _scale_optimizer_lrs(self, scale: float) -> list[tuple[dict[str, Any], float]]:
        saved: list[tuple[dict[str, Any], float]] = []
        for opt in self._iter_optimizers():
            for group in getattr(opt, "param_groups", ()):
                orig = float(group["lr"])
                saved.append((group, orig))
                group["lr"] = orig * scale
        return saved

    def decay_inner_momentum(self, factor: float | None = None) -> int:
        """Scale AdamW's first moment (`exp_avg`) by `factor` while preserving `exp_avg_sq`.

        Called after applying new global weights at an outer boundary so stale inner
        momentum from the pre-merge trajectory does not fight the post-merge direction,
        while keeping the second-moment preconditioner (`exp_avg_sq`) intact.

        Muon's `momentum_buffer` is a first moment too and gets the same factor. It is
        an un-normalised sum (m <- mu * m + g) rather than an average, but the update
        is the orthogonalisation of it and so depends only on its direction: scaling
        the buffer by `factor` weights the pre-merge direction by `factor` against the
        gradients that follow, which is what scaling `exp_avg` does under AdamW. Muon
        has no second moment to preserve. Returns the number of tensors scaled.
        """
        if factor is None:
            factor = float(
                getattr(
                    getattr(self.job_config, "flower", None),
                    "inner_momentum_decay",
                    1.0,
                )
            )
        if factor >= 1.0:
            return 0
        if factor < 0.0:
            raise ValueError(f"inner_momentum_decay must be in [0.0, 1.0], got {factor!r}")
        decayed = 0
        with torch.no_grad():
            for opt in self._iter_optimizers():
                for pstate in getattr(opt, "state", {}).values():
                    if not isinstance(pstate, dict):
                        continue
                    # A parameter has one or the other: AdamW's `exp_avg`, or the
                    # `momentum_buffer` of a Muon hidden matrix.
                    for key in _FIRST_MOMENT_KEYS:
                        moment = pstate.get(key)
                        if moment is None:
                            continue
                        local = moment.to_local() if hasattr(moment, "to_local") else moment
                        if factor == 0.0:
                            local.zero_()
                        else:
                            local.mul_(factor)
                        decayed += 1
        if decayed:
            logger.info(
                "decayed inner first moments (AdamW exp_avg / Muon momentum_buffer) by "
                "%.3g across %d parameter tensor(s) (exp_avg_sq preserved)",
                factor, decayed,
            )
        return decayed

    def _accum_steps(self) -> int:
        """torchtitan's microbatches-per-optimiser-step, or 1 if it is not set.

        Read from the trainer each call rather than cached in __init__: it is derived
        from `training.global_batch_size`, which run_train.sh sets from PWW_GRAD_ACCUM,
        and a stale copy would reintroduce exactly the scaling error it exists to undo.
        """
        return max(1, int(getattr(self.trainer, "gradient_accumulation_steps", 1) or 1))

    def set_grad_accum(self, accum: int) -> int:
        """Update gradient accumulation dynamically for the next inner phase.

        Updates both `trainer.gradient_accumulation_steps` and torchtitan's
        `RescaleAccumulatedLoss.accumulation_steps` so microbatch loss scaling stays
        exact. Collective-free; must be called identically on every rank.
        """
        new_accum = max(1, int(accum))
        old_accum = self._accum_steps()
        if new_accum == old_accum:
            return old_accum
        self.trainer.gradient_accumulation_steps = new_accum
        loss_fn = getattr(self.trainer, "loss_fn", None)
        if loss_fn is not None and hasattr(loss_fn, "accumulation_steps"):
            loss_fn.accumulation_steps = new_accum
        logger.info(
            "server set this round's gradient_accumulation_steps to %d (was %d)",
            new_accum, old_accum,
        )
        return new_accum

    def _current_lr(self) -> float | None:
        if self._token_lr_mult is not None and self._applied_lr is not None:
            return self._applied_lr
        try:
            schedulers = self.trainer.lr_schedulers
            return float(schedulers.schedulers[0].optimizer.param_groups[0]["lr"])
        except Exception:                                             # noqa: BLE001
            return None

    def _hardware_metrics(self, tokens: int, elapsed: float) -> dict[str, float]:
        """MFU, peak memory, learning rate, grad norm, and GPU power draw.

        These are the parts of a Megatron-style metrics set that mean something here.
        Deliberately not reported, because this configuration does not have them:

        * pipeline-bubble time -- no pipeline parallelism, so there is no bubble
        * P2P / NVLink bandwidth and all-reduce duration -- the intra-site collective is
          FSDP2's, and the only link this project adds is the WAN hop, whose cost shows up
          as the server's merge duration rather than as a fabric metric
        * scaling efficiency -- meaningful against a single-GPU baseline on identical
          hardware; across two facilities with different accelerators it would compare
          MI250X GCDs to H100s and report a number about the hardware, not the code

        MFU is per *rank* on purpose. It answers "is this GPU being used well", which is a
        local question; averaging it across two facilities with different peak FLOPs would
        produce a figure describing neither.
        """
        out: dict[str, float] = {}
        proc = getattr(self.trainer, "metrics_processor", None)
        if proc is None:
            return out

        flops_per_token = getattr(proc, "num_flops_per_token", -1)
        peak_flops = getattr(proc, "gpu_peak_flops", 0)
        ranks = self._dp_degree()
        if flops_per_token > 0 and peak_flops > 0 and ranks > 0 and elapsed > 0:
            # tokens is cluster-level, so divide back down: MFU is a per-device ratio.
            tps_per_rank = (tokens / ranks) / elapsed
            out["mfu_pct"] = 100.0 * flops_per_token * tps_per_rank / peak_flops
            out["tflops_per_rank"] = flops_per_token * tps_per_rank / 1e12

        monitor = getattr(proc, "device_memory_monitor", None)
        if monitor is not None:
            try:
                stats = monitor.get_peak_stats()
                # torchtitan returns a namedtuple; reserved is the number that predicts
                # an OOM, active is what the model actually holds.
                out["peak_memory_gib"] = float(getattr(stats, "max_reserved_gib", 0.0))
                out["peak_memory_pct"] = float(getattr(stats, "max_reserved_pct", 0.0))
            except Exception:                                         # noqa: BLE001
                pass

        schedulers = getattr(self.trainer, "lr_schedulers", None)
        try:
            groups = schedulers.schedulers[0].optimizer.param_groups   # type: ignore[union-attr]
            out["lr"] = (self._applied_lr
                         if self._token_lr_mult is not None and self._applied_lr is not None
                         else float(groups[0]["lr"]))
        except Exception:                                             # noqa: BLE001
            pass

        # --- Gradient Norm ---
        if hasattr(proc, "last_grad_norm"):
            out["grad_norm"] = float(proc.last_grad_norm)

        # --- GPU Power Draw (Watts) ---
        p_watts = self._read_power_watts()
        if p_watts is not None:
            out["power_watts"] = p_watts

        return out

    def _read_power_watts(self) -> float | None:
        try:
            import pynvml
            import torch
            pynvml.nvmlInit()
            device_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
            handle = pynvml.nvmlDeviceGetHandleByIndex(device_idx)
            return float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        except Exception:                                             # noqa: BLE001
            try:
                import subprocess
                import torch
                if torch.cuda.is_available():
                    device_idx = torch.cuda.current_device()
                    raw = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-i", str(device_idx)],
                        text=True, timeout=2.0
                    )
                    return float(raw.strip().splitlines()[0])
            except Exception:                                         # noqa: BLE001
                pass
            try:
                import glob
                hwmon_paths = glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average")
                if hwmon_paths:
                    with open(hwmon_paths[0], "r") as f:
                        return float(f.read().strip()) / 1e6  # uW to W
            except Exception:                                         # noqa: BLE001
                pass
        return None

    def dp_degree(self) -> int:
        """Data-parallel ranks in this cluster. Reported to the central node.

        Public because the round client sends it in the round's metrics: the server
        used to infer a site's rank count from its cluster id, which is wrong for a
        partial allocation, a third site, or a `--replica`-suffixed id.
        """
        return self._dp_degree()

    def _dp_degree(self) -> int:
        """Data-parallel ranks in this cluster, or 1 if not sharded."""
        parallel_dims = getattr(self.trainer, "parallel_dims", None)
        if parallel_dims is None or not getattr(parallel_dims, "dp_cp_enabled", False):
            return 1
        try:
            return int(parallel_dims.world_mesh["dp_cp"].size())
        except Exception:                                             # noqa: BLE001
            return 1

    @property
    def _commit_every_phase(self) -> bool:
        """True under the 'consumption' commit policy.

        The dataloader already commits at phase end in that mode; doing it here too
        is harmless -- a commit through a watermark already committed is a no-op --
        and covers the case where a phase boundary and a round boundary do not line
        up exactly.
        """
        policy = getattr(getattr(self.job_config, "darl", None), "commit_policy", "")
        return policy == "consumption"

    def _drop_checkpoints_ahead(self, step: int) -> None:
        """Before saving `step`: remove checkpoints numbered above it. See
        `pww.checkpoints` for why they would otherwise evict the one being written."""
        folder = getattr(self.trainer.checkpointer, "folder", None)
        if not folder:
            return
        try:
            import torch.distributed as dist

            if dist.is_initialized() and dist.get_rank() != 0:
                return
            from ..checkpoints import drop_checkpoints_ahead

            removed = drop_checkpoints_ahead(folder, step)
        except Exception as exc:                                       # noqa: BLE001
            logger.warning("could not clear checkpoints ahead of step %d: %s", step, exc)
            return
        if removed:
            logger.info(
                "removed %d checkpoint(s) numbered above step %d (%s): written before "
                "the step counter was moved back, they would have evicted this save",
                len(removed), step, ", ".join(removed))

    def _crossed_checkpoint_interval(self, step_before: int, step_after: int) -> bool:
        """Whether (step_before, step_after] contains a multiple of the checkpoint interval.

        Stepping over an interval boundary is as much "time to checkpoint" as landing
        on one; upstream's `curr_step % interval == 0` only sees the latter.
        """
        interval = int(getattr(self.trainer.checkpointer, "interval", 0) or 0)
        if interval <= 0 or step_after <= step_before:
            return False
        return step_after // interval > step_before // interval

    def _will_checkpoint(self, step: int, last_step: bool) -> bool:
        """Whether `checkpointer.save(step, last_step)` is about to write.

        `CheckpointManager.save` returns None, so there is no return value to test,
        and its interval logic lives in `_should_save`. Reaching for that private
        method is deliberate: the alternative is duplicating the interval arithmetic
        here, which would drift from upstream silently. If it ever disappears this
        falls back to committing every round, which is the safe direction -- spans
        recycle sooner than they strictly should rather than never.
        """
        should_save = getattr(self.trainer.checkpointer, "_should_save", None)
        if should_save is None:
            logger.warning(
                "CheckpointManager has no _should_save; committing DARL leases every "
                "round, which is the 'consumption' policy in practice"
            )
            return True
        try:
            return bool(should_save(step, last_step))
        except TypeError:
            return bool(should_save(step))

    def _release_leases(self) -> int:
        """Hand the phase's spans back instead of committing them. See `run_inner_phase`."""
        release = getattr(self.trainer.dataloader, "release", None)
        if release is None:
            return 0
        try:
            return release()
        except Exception as exc:            # a refused release must not kill the run
            logger.warning("darl release failed: %s; the spans will expire on their TTL "
                           "instead", exc)
            return 0

    def set_pending_tag(self, tag: int | None) -> None:
        """Send the next phase's DARL commits as pending under `tag` (None: final).

        See `darl.client.LeaseClient.pending_tag`. A dataloader without DARL has
        nothing to mark.
        """
        setter = getattr(self.trainer.dataloader, "set_pending_tag", None)
        if setter is not None:
            setter(tag)

    def _commit_leases(self) -> int:
        commit = getattr(self.trainer.dataloader, "commit", None)
        if commit is None:
            return 0
        try:
            return commit()
        except Exception as exc:            # a refused commit must not kill the run
            logger.warning("darl commit failed: %s", exc)
            return 0

    def validate(self) -> tuple[float, int]:
        """(held-out loss, tokens it was measured over). Loss is nan when disabled.

        The loss needs no reduction here -- torchtitan's Validator already all-reduces it
        over the dp mesh, so it is a cluster-level mean. The token count does, and it
        matters because it is the weight the central node aggregates by: reporting a
        constant (this returned `1` to the central node) makes the cross-site held-out loss an
        unweighted mean over clusters, so a site that evaluated a hundred thousand tokens
        counts exactly as much as one that evaluated a hundred.
        """
        if not self.job_config.validation.enable:
            return float("nan"), 0
        trainer = self.trainer
        self._validation_loss = float("nan")
        self._validation_tokens = 0
        self._validation_baseline = trainer.metrics_processor.ntokens_since_last_log
        reset_validation_dataloader(getattr(trainer, "validator", None))
        with trainer.loss_fn.no_rescale():
            trainer.validator.validate(trainer.model_parts, trainer.step)
        return self._validation_loss, int(self._cluster_total(self._validation_tokens))


def reset_validation_dataloader(validator: Any) -> None:
    """Rewind TorchTitan's validation dataset to window 0 before each eval pass.

    TorchTitan's HuggingFaceTextDataset retains mutable ``_sample_idx`` and
    ``_token_buffer`` across ``validate()`` calls. Without rewinding:
      1. Sequential evals score different slices (adding noise to val curves).
      2. A late-joining site or a site that ran an extra DCLT endpoint_eval drifts
         to a different slice than peers on the exact same global weights.
      3. DCLT's Jensen gauge ``J = L(merged) - mean L(endpoint)`` compares two
         different validation slices instead of the same held-out windows.
    """
    dl = getattr(validator, "validation_dataloader", None)
    ds = getattr(dl, "dataset", None)
    if ds is None:
        return
    if hasattr(ds, "_sample_idx"):
        ds._sample_idx = 0
    if hasattr(ds, "_token_buffer"):
        ds._token_buffer = []
    data = getattr(ds, "_data", None)
    if data is not None and hasattr(data, "set_epoch"):
        try:
            data.set_epoch(0)
        except Exception:                                              # noqa: BLE001
            pass
