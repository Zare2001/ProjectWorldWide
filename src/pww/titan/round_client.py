"""The site half of the cross-site outer step.

One DiLoCo inner phase is one `fit` call: take the global weights, run H local steps,
hand back what changed. `trainer.FederatedTrainer` runs the phase and knows nothing
about the round protocol; this module moves the weights.

Weights move out of band
------------------------
A round's `config` carries a blob *name*; the bytes go over HTTP to the central blob
store, and both sides stream one tensor at a time. There is no size ceiling, and peak
host memory is a small multiple of the largest single tensor instead of the whole
model -- which is the difference between 7B working and not.

`http_round_client.run_http_client` polls the central node and calls `fit` and
`evaluate` here with whatever config the round carries.

Rank topology
-------------
Only global rank 0 speaks HTTP. Every other rank waits on a broadcast that
says which collectives to enter next, and with which file paths. The weights themselves
never cross the process group: every rank reads the same file from shared
scratch, which is cheaper than broadcasting a model that is already on local disk.

Staging files therefore have to live somewhere every rank of the job can read -- the
run's dump folder, which is on scratch. `_staging_dir`.

Reporting
---------
`num_examples` is the true token count and is never floored to 1. That floor is what
let a WikiText run report "1 sample, loss 0.0" for 23 consecutive rounds after DARL ran
dry, so FedMom kept averaging untouched weights while the log showed zero failures.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .. import fedproto as proto
from ..delta import (
    BlobClient,
    ErrorFeedbackState,
    stream_apply_global,
    stream_gather_delta,
    stream_write_full,
)
from ..logging_utils import get_logger
from ..tensorio import apply_delta_file
from .trainer import FederatedTrainer

logger = get_logger("pww.titan.round_client")

CMD_FIT = "fit"
CMD_EVAL = "evaluate"
CMD_STOP = "stop"
CMD_NOOP = "noop"
"""Nothing to do; sent so the workers' wait on the control group does not time out.
See `DiLoCoRoundClient.keepalive`."""

DELTA_MERGED_ROUND = getattr(proto, "DELTA_MERGED_ROUND", "pww_delta_merged_round")
"""Round-config key, central node -> this cluster: the base round of the last merge
that included THIS cluster's delta (negative if none). It is what tells a site using
sparse uploads whether the residual of its previous delta may be carried forward; see
`delta.ErrorFeedbackState`. A central node that does not send it leaves the site to
infer the answer from the merge counter."""


class DiLoCoRoundClient:
    """The site's round client: one `fit` call is one DiLoCo inner phase.

    Only rank 0 constructs this object; the other ranks mirror its collectives in
    `run_worker_loop`.
    """

    def __init__(
        self,
        federated: FederatedTrainer,
        control_group: Any | None = None,
    ) -> None:
        self.federated = federated
        self.trainer = federated.trainer
        # The gloo group the command broadcasts ride on. See _broadcast for why this
        # must not default to the NCCL process group.
        self._control_group = control_group
        cfg = federated.job_config.flower
        self.wire_dtype = cfg.wire_dtype
        # Sparse-upload settings. Read with defaults so a config section written
        # before they existed still loads, and checked here: a bad value would
        # otherwise first be noticed by the encoder, after a whole phase of training.
        self.sparse_block = int(getattr(cfg, "sparse_block", 256))
        self.sparse_k = int(getattr(cfg, "sparse_k", 8))
        self.ef_beta = float(getattr(cfg, "ef_beta", 1.0))
        self.ef_max_age = int(getattr(cfg, "ef_max_age", 8))
        if not 1 <= self.sparse_block <= 256:
            raise ValueError(
                f"sparse_block must be in 1..256 (block indices are one byte), "
                f"got {self.sparse_block}")
        if not 1 <= self.sparse_k <= self.sparse_block:
            raise ValueError(
                f"sparse_k must be in 1..sparse_block ({self.sparse_block}), "
                f"got {self.sparse_k}")
        if not 0.0 <= self.ef_beta <= 1.0:
            raise ValueError(f"ef_beta must be in [0, 1], got {self.ef_beta}")
        self.cluster_id = (
            federated.job_config.darl.cluster_id or federated.job_config.darl.site or "pww"
        )

        self._blob: BlobClient | None = None
        self._blob_url = ""
        self._cached_global = ""
        self._cached_round = -1
        self._marks_pending = False
        self.done = False
        logger.info(
            "cluster %r (weights move out of band; the model is never gathered whole)",
            self.cluster_id,
        )

    # --- staging ----------------------------------------------------------

    def _staging_dir(self) -> Path:
        """Where downloaded globals and outgoing deltas live.

        Under the run's dump folder, which is on scratch, because every rank of the
        job reads these files -- including ranks on other nodes in a multi-node
        allocation. A node-local /tmp would work for one node and silently break for
        two.
        """
        path = Path(self.federated.job_config.job.dump_folder) / "blob-staging"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _client_for(self, config: dict) -> BlobClient:
        url = str(config.get(proto.BLOB_URL, "") or self._blob_url)
        if not url:
            raise RuntimeError(
                "the central node sent no blob store URL; "
                "start the server with --blob-url"
            )
        if self._blob is None or url != self._blob_url:
            self._blob = BlobClient(
                url,
                token=self.federated.job_config.darl.token,
                use_proxy=self.federated.job_config.darl.use_proxy,
            )
            self._blob_url = url
        return self._blob

    # --- the two calls a round makes ----------------------------------------

    def fit(self, config: dict) -> tuple[int, dict]:
        """Run one inner phase. Returns (tokens trained, metrics)."""
        # A central node that settles DARL commits sends a tag with every round. This
        # round's blocks are then marked pending, and the central node commits them
        # when it merges the update. Without the tag the commit is final, as before.
        tag = config.get(proto.DARL_TAG)
        self._marks_pending = tag is not None
        self.federated.set_pending_tag(None if tag is None else int(tag))
        return self._fit_blob(config)

    def _apply_round_length(self, config: dict) -> int:
        """Adopt the server's per-round H, if it sent one. Returns what was applied.

        The QSR schedule lives on the server (strategy._next_inner_steps) because only
        the server sees every cluster's learning rate and the Jensen gauge; the client
        just obeys. -1 when the server sent nothing, so `_broadcast` can tell the
        workers "leave yours alone" -- an old server must not zero a new client's H.
        """
        requested = int(config.get(proto.INNER_STEPS, -1) or -1)
        if requested > 0 and requested != self.federated.inner_steps:
            logger.info(
                "server set this round's inner steps to %d (was %d)",
                requested, self.federated.inner_steps,
            )
        if requested > 0:
            self.federated.inner_steps = requested
        return requested

    def _apply_grad_accum(self, config: dict) -> int:
        """Adopt the server's per-round grad_accum under --dynamic-balance (-1 = unchanged)."""
        requested = int(config.get(proto.GRAD_ACCUM, -1) or -1)
        if requested > 0:
            self.federated.set_grad_accum(requested)
        return requested

    def _apply_lr_mult(self, config: dict) -> tuple[float, float]:
        """Adopt the server's WSD token-cooldown LR multipliers for this round as
        (start, end); (-1.0, -1.0) = use the local step schedule."""
        raw = config.get(proto.LR_MULT, -1.0)
        start = float(raw) if raw is not None else -1.0
        if start <= 0.0:
            self.federated.set_token_lr_mult(None)
            return -1.0, -1.0
        raw_end = config.get(proto.LR_MULT_END, start)
        end = float(raw_end) if raw_end is not None and float(raw_end) > 0.0 else start
        self.federated.set_token_lr_mult(start, end)
        return start, end

    def _local_endpoint_eval(self, config: dict, metrics: dict) -> None:
        """Score this cluster's own endpoint for the Jensen gauge, when asked.

        Runs AFTER the endpoint has been gathered/streamed for the return payload, so
        the weights it scores are exactly the weights the server will average. It is a
        collective (torchtitan's Validator all-reduces over the dp mesh), so the
        workers mirror it in `run_worker_loop` -- gated by the same broadcast flag,
        in the same position after their own gather/delta collectives.
        """
        loss, tokens = self.federated.validate()
        metrics[proto.LOCAL_EVAL_LOSS] = float(loss)
        metrics[proto.LOCAL_EVAL_TOKENS] = int(tokens)
        if math.isfinite(loss):
            logger.info("endpoint held-out loss %.4f over %s tokens (Jensen gauge)",
                        loss, f"{tokens:,}")

    @staticmethod
    def _wants_local_eval(config: dict) -> bool:
        return str(config.get(proto.LOCAL_EVAL, "")) == "1"

    def evaluate(self, config: dict) -> tuple[float, int, dict]:
        """Score the global model. Returns (loss, tokens scored, metrics)."""
        reference = self._fetch_global(config)
        self._broadcast(CMD_EVAL, reference=str(reference))
        stream_apply_global(self.trainer.model_parts, reference)

        loss, tokens = self.federated.validate()
        if not math.isfinite(loss):
            # Report the real value, not 0.0.
            #
            # A fake 0.0 from a diverged cluster would be pooled as a *perfect* score.
            # nan is loud; 0.0 looks like success, which is the one thing a broken run
            # must not look like.
            #
            # isfinite rather than isnan, because inf is not nan: an infinite loss passed
            # the old check untouched and reached the pooled figure as a real number.
            logger.error(
                "validation produced a non-finite loss (%s); reporting it as-is. The "
                "central node excludes non-finite held-out losses from the pooled "
                "perplexity, so this will not corrupt the reported metric -- but this "
                "cluster is not producing a usable model and its training loss is where "
                "to look.", loss,
            )
            return float(loss), max(1, int(tokens)), {
                proto.CLUSTER: self.cluster_id,
                "eval_loss": float(loss),
                "perplexity": float("nan"),
            }
        if tokens <= 0:
            # Should not happen with validation enabled and steps > 0. Reported rather
            # than dropped, but flagged: the cross-site aggregate is only a token-weighted
            # mean if the weights are real token counts.
            logger.warning(
                "validation produced no token count; this cluster's held-out loss will "
                "carry weight 1 in the cross-site aggregate instead of its token count"
            )
            tokens = 1
        # `eval_loss` is what the central node aggregates; perplexity is derived there
        # from the pooled loss. Sent per-cluster too, for visibility -- but it must not be
        # what gets averaged. See central/server.py::aggregate_eval_metrics.
        # The cluster id travels with the eval metrics too, not just the fit ones. Without
        # it the server's cross-cluster spread warning can name neither side -- it printed
        # "?=9.32 vs ?=8.05", which is the one thing that warning exists to tell you.
        return float(loss), int(tokens), {
            proto.CLUSTER: self.cluster_id,
            "eval_loss": float(loss),
            "perplexity": float(math.exp(min(20.0, loss))),
        }

    # --- weights ------------------------------------------------------------

    def _blob_delta_dtype(self) -> torch.dtype | str:
        name = (self.wire_dtype or "bfloat16").lower()
        if name in ("int8", "sparseloco"):
            return name
        if name == "float16":
            return torch.float16
        if name == "float32":
            return torch.float32
        return torch.bfloat16

    def _error_feedback(self, run_id: str) -> ErrorFeedbackState:
        """This cluster's residual files for `run_id`, in the staging directory.

        On scratch like everything else there, and named by run and cluster, so a
        restarted job finds the residual its predecessor left and two replicas
        sharing a dump folder cannot read each other's.
        """
        name = f"{proto.sanitise(run_id, 'run')}-ef-{proto.sanitise(self.cluster_id, 'cluster')}.pww"
        return ErrorFeedbackState(self._staging_dir() / name, max_age=self.ef_max_age)

    @staticmethod
    def _merged_round(config: dict) -> int | None:
        """What the central node says about this cluster's last merged delta, if it
        says anything."""
        raw = config.get(DELTA_MERGED_ROUND)
        if raw is None or raw == "":
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    def _fetch_global(self, config: dict) -> Path:
        """Download the round's global weights, preferring an int8 global delta when
        we already have the preceding global round cached locally."""
        name = str(config.get(proto.GLOBAL_BLOB, ""))
        if not name:
            raise RuntimeError("blob transport round carried no global blob name")
        target_round = int(config.get(proto.ROUND, -1))
        staging = self._staging_dir()
        target = staging / name
        if name == self._cached_global and target.is_file():
            logger.info("reusing %s already staged at %s", name, target)
            return target

        delta_name = str(config.get(proto.GLOBAL_DELTA_BLOB, ""))
        delta_from = int(config.get(proto.GLOBAL_DELTA_FROM, -1))
        prev_path = staging / self._cached_global if self._cached_global else None
        if (
            delta_name
            and delta_from >= 0
            and delta_from == self._cached_round
            and prev_path is not None
            and prev_path.is_file()
        ):
            delta_target = staging / delta_name
            try:
                self._client_for(config).get(delta_name, delta_target)
                apply_delta_file(
                    prev_path, delta_target, target,
                    dtype=torch.bfloat16, meta={"round": target_round, "kind": "global"},
                )
                delta_target.unlink(missing_ok=True)
                # Drop superseded cached global so staging stays bounded to 1 file.
                if prev_path != target:
                    prev_path.unlink(missing_ok=True)
                self._cached_global = name
                self._cached_round = target_round
                logger.info(
                    "reconstructed %s locally from round %d + %s",
                    name, delta_from, delta_name,
                )
                return target
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "global delta %s failed (%s); falling back to full %s",
                    delta_name, exc, name,
                )
                delta_target.unlink(missing_ok=True)

        self._client_for(config).get(name, target)
        if prev_path is not None and prev_path != target:
            prev_path.unlink(missing_ok=True)
        self._cached_global = name
        self._cached_round = target_round
        return target

    def _fit_blob(self, config: dict) -> tuple[int, dict]:
        base_round = int(config.get(proto.ROUND, 0))
        run_id = str(config.get(proto.RUN_ID, "pww"))
        staging = self._staging_dir()

        inner_steps = self._apply_round_length(config)
        grad_accum = self._apply_grad_accum(config)
        lr_mult, lr_mult_end = self._apply_lr_mult(config)
        local_eval = self._wants_local_eval(config)
        delta_dtype = self._blob_delta_dtype()
        error_feedback: ErrorFeedbackState | None = None
        if delta_dtype == "sparseloco":
            # Settled before the phase rather than after it: the previous round's
            # residual is either promoted or gone by the time this one is written,
            # so scratch never holds three of them.
            error_feedback = self._error_feedback(run_id)
            carried = error_feedback.begin_round(base_round, self._merged_round(config))
            if carried is not None:
                logger.info("carrying the error-feedback residual of round %d into "
                            "round %d", carried, base_round)
        if str(config.get(proto.NEED_INIT, "")) == "1":
            # Cold start: this cluster's freshly initialised weights become the global
            # model. Written before any training so the delta below is measured against
            # exactly what the central node adopts.
            init_name = str(config.get(proto.INIT_BLOB, proto.init_blob(run_id)))
            reference = staging / init_name
            self._broadcast(CMD_FIT, reference=str(reference), write_full=True,
                            global_step=self._global_step_for(config),
                            inner_steps=inner_steps, local_eval=local_eval,
                            grad_accum=grad_accum, lr_mult=lr_mult,
                            lr_mult_end=lr_mult_end)
            stream_write_full(
                self.trainer.model_parts, reference,
                meta={"cluster": self.cluster_id, "round": base_round},
            )
            self._client_for(config).put(init_name, reference)
            self._cached_global = init_name
            self._cached_round = base_round
            seeded = True
            logger.info("seeded the global model from this cluster's initial weights")
        else:
            reference = self._fetch_global(config)
            self._broadcast(CMD_FIT, reference=str(reference),
                            global_step=self._global_step_for(config),
                            inner_steps=inner_steps, local_eval=local_eval,
                            grad_accum=grad_accum, lr_mult=lr_mult,
                            lr_mult_end=lr_mult_end)
            stream_apply_global(self.trainer.model_parts, reference)
            self.federated.decay_inner_momentum()
            seeded = False

        result = self.federated.run_inner_phase()

        delta_name = proto.delta_blob(run_id, base_round, self.cluster_id)
        delta_path = staging / delta_name
        written, drift = stream_gather_delta(
            self.trainer.model_parts, reference, delta_path,
            base_round=base_round, cluster=self.cluster_id,
            tokens=int(result["tokens"]),
            dtype=delta_dtype,
            ef_path=error_feedback.path if error_feedback is not None else None,
            ef_beta=self.ef_beta,
            sparse_block=self.sparse_block,
            sparse_k=self.sparse_k,
        )

        metrics = self._round_metrics(result, drift, base_round)
        if local_eval:
            self._local_endpoint_eval(config, metrics)
        if seeded:
            metrics[proto.UPLOADED_INIT] = "1"

        if result["exhausted"]:
            self.done = True

        if result["steps"] == 0 or not math.isfinite(float(result.get("loss", 0.0))):
            # Honest zero (DARL exhausted) or diverged phase (loss NaN/Inf, leases already
            # released by trainer.py). Do not upload a poisoned or empty delta blob.
            logger.warning(
                "round trained %d steps (exhausted=%s, loss=%s); reporting 0 tokens and not "
                "uploading a delta", result["steps"], result["exhausted"], result.get("loss"),
            )
            delta_path.unlink(missing_ok=True)
            if error_feedback is not None:
                error_feedback.discard_staged()
            return 0, metrics

        if written is None:
            # The sparse encoder refused a non-finite delta although the phase's loss
            # was finite. Same answer as a diverged phase: nothing to merge.
            logger.warning(
                "round %d produced a non-finite delta; reporting 0 tokens and not "
                "uploading it", base_round)
            if error_feedback is not None:
                error_feedback.discard_staged()
            return 0, metrics

        try:
            self._client_for(config).put(delta_name, delta_path)
        except BaseException:
            # Not uploaded, so its residual must never be carried forward.
            if error_feedback is not None:
                error_feedback.discard_staged()
            raise
        if error_feedback is not None:
            # Uploaded, not yet merged: the next round's config decides.
            error_feedback.mark_uploaded()
        metrics[proto.DELTA_BLOB] = delta_name
        # The staged delta is the server's now; keeping it would grow the site's
        # scratch by one model per round.
        delta_path.unlink(missing_ok=True)

        self._log_round(result, drift["drift_ratio"], base_round)
        return int(result["tokens"]), metrics

    def _round_metrics(
        self, result: dict[str, Any], drift: dict[str, float], base_round: int
    ) -> dict[str, Any]:
        """What this cluster reports for one round, built in exactly one place.

        `seq_len` and `dp_degree` are here because the central node cannot derive
        them and was guessing. It divided token counts by a literal 2048 to report a
        batch size, and mapped a cluster id to a rank count with
        `8 if "lumi" in cid else 4 if "snellius" in cid else 1` -- both correct only
        for the two sites this repo happens to ship configs for, at one seq_len, with
        no --replica suffix. A cluster knows its own geometry; it should say so.
        """
        return {
            proto.LOSS: float(result["loss"]),
            proto.STEPS: int(result["steps"]),
            proto.TOKENS: int(result["tokens"]),
            proto.EXHAUSTED: bool(result["exhausted"]),
            proto.CLUSTER: self.cluster_id,
            proto.BASE_ROUND: int(base_round),
            proto.SEQ_LEN: int(self.federated.job_config.training.seq_len),
            proto.DP_DEGREE: int(self.federated.dp_degree()),
            proto.GRAD_ACCUM: int(self.federated._accum_steps()),
            "tokens_per_s": float(result["tokens_per_s"]),
            "blocks_committed": int(result["blocks_committed"]),
            "seconds": float(result["seconds"]),
            # Hardware metrics, when the trainer could read them. Forwarded per cluster
            # rather than aggregated: MFU against an MI250X GCD and against an H100 are
            # not the same quantity, so a mean of the two would describe neither.
            **{key: float(result[key]) for key in
               ("mfu_pct", "tflops_per_rank", "peak_memory_gib", "peak_memory_pct", "lr", "grad_norm", "power_watts")
               if key in result},
            **{key: float(value) for key, value in drift.items()},
        }

    def _log_round(self, result: dict, drift: float, base_round: int) -> None:
        logger.info(
            "merge round %d: %d steps, %s tokens, loss %.4f (ppl %.2f), drift %.4f, "
            "%.0f tok/s, %d blocks %s",
            base_round, result["steps"], f"{result['tokens']:,}", result["loss"],
            math.exp(min(20.0, result["loss"])), drift, result["tokens_per_s"],
            result["blocks_committed"],
            # Under a central node that settles, this cluster only marks its blocks:
            # they are committed when the central node merges this round's update.
            "marked pending (committed when the central node merges this round)"
            if self._marks_pending else "committed",
        )

    # --- rank coordination -------------------------------------------------

    def _global_step_for(self, config: dict) -> int:
        """Where the run is, in optimiser steps, and align this rank to it.

        The server broadcasts ``pww_global_step`` -- the token-weighted average
        of steps across all contributing clusters.  With per-site H (different
        ``darl.inner_steps`` on each cluster), each client can no longer compute
        ``global_step = round * H`` locally because H varies across sites.

        Falls back to ``merge_round * H`` when the server does not send the key,
        which keeps old servers compatible until they are restarted with the new
        strategy code.

        Rank 0 aligns here; the other ranks get the same number through the CMD_FIT
        broadcast and align in ``run_worker_loop``.
        """
        if proto.GLOBAL_STEP in config:
            global_step = int(config[proto.GLOBAL_STEP])
        else:
            global_step = int(config.get(proto.ROUND, 0)) * self.federated.inner_steps
        self.federated.align_to_global_step(global_step)
        return global_step

    def _broadcast(
        self,
        command: str,
        *,
        reference: str = "",
        write_full: bool = False,
        global_step: int = -1,
        inner_steps: int = -1,
        local_eval: bool = False,
        grad_accum: int = -1,
        lr_mult: float = -1.0,
        lr_mult_end: float = -1.0,
    ) -> None:
        """Tell the other ranks which collectives to enter, and over which file.

        Every flag here guards a collective. If rank 0 read a file the workers did
        not know about, the job would
        hang in a mismatched collective rather than fail. Only this small tuple crosses
        the process group -- never the weights.

        Over the GLOO control group, never NCCL, and this is load-bearing. The workers
        enter this broadcast the moment their phase ends and then wait for however long
        the rest of the federation takes -- the fast site's wait at the round barrier is
        the slow site's remaining phase plus the merge, which is unbounded by design.
        A NCCL collective under the CUDA watchdog cannot wait like that: the default
        process group's timeout is `comm.init_timeout_seconds` (300s), so a fast site
        idling more than five minutes at the barrier was SIGABRTed by its own watchdog.
        Observed on Snellius as `Watchdog caught collective operation timeout: BROADCAST,
        NumelIn=1 ... 300027ms` in run_worker_loop -- rounds 2..25 each survived by
        seconds, round 26 lost the race, and the whole job died mid-run. Commit 8d9a8e1
        raised the mesh groups' timeouts to 1800s for exactly this symptom, but
        broadcast_object_list without a group rides the DEFAULT group, which kept 300s.

        gloo has no watchdog, carries this CPU-side tuple without touching a GPU, and
        the group's own generous timeout still bounds a genuinely dead leader.
        """
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.broadcast_object_list(
                [(command, reference, write_full,
                  global_step, inner_steps, local_eval, grad_accum, lr_mult, lr_mult_end)],
                src=0, group=self._control_group,
            )

    def stop_workers(self) -> None:
        self._broadcast(CMD_STOP)

    def keepalive(self) -> None:
        """Wake the other ranks with a no-op, for a site that has no round to train.

        Between rounds the workers sit in a broadcast on the gloo control group,
        which gives up after its timeout (two hours as configured). A site left
        without work for longer than that -- held out by the operator, queued behind
        a long outage, alone in a run that waits for a second site -- then lost its
        workers to "Timed out waiting 7200000ms for recv operation" and the whole
        job exited, although nothing was wrong. Measured on a replica parked for
        two hours. Called by the round loop while it is told to wait.
        """
        self._broadcast(CMD_NOOP)


def broadcast_stop(control_group: Any | None = None) -> None:
    """Release the workers when rank 0 failed before it had a client to do it.

    `DiLoCoRoundClient.__init__` can raise, and by
    then every other rank is already blocked in `run_worker_loop`'s broadcast. Without
    this they wait until Slurm kills the job, which buries the real error under a
    walltime timeout.

    The tuple has to be the same arity `run_worker_loop` unpacks. It was one element
    short of the `global_step` field, so the workers raised `ValueError: not enough
    values to unpack` the moment this fired -- on the one path whose entire job is to
    let them exit cleanly. A wedged rank 0 then produced a wedged job anyway, with the
    unpack error burying the real cause.

    `control_group` must be the same group the workers are blocked on -- see
    `DiLoCoRoundClient._broadcast` for why that is the gloo group, not the default.
    """
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast_object_list(
            [(CMD_STOP, "", False, -1, -1, False, -1, -1.0, -1.0)],
            src=0, group=control_group,
        )


def run_worker_loop(
    federated: FederatedTrainer, control_group: Any | None = None
) -> None:
    """What every rank but 0 does: mirror the leader's collectives, in the same order.

    Every rank reads the same file and shards it locally, so the workers call exactly
    the same functions rank 0 does, with `is_writer=False` where bytes would be
    produced.
    """
    while True:
        box: list[Any] = [None]
        # On the gloo control group: this wait spans the whole round barrier -- the slow
        # site's remaining phase plus the merge -- and under NCCL the default group's
        # 300s watchdog SIGABRTed the fast site mid-run. See _broadcast.
        dist.broadcast_object_list(box, src=0, group=control_group)
        (command, reference, write_full,
         global_step, inner_steps, local_eval, grad_accum, lr_mult, lr_mult_end) = box[0]

        if command == CMD_NOOP:
            continue                 # a keep-alive from an idle leader; keep waiting

        # Every rank owns an LR scheduler, so every rank has to be moved -- aligning only
        # rank 0 would leave the shards optimising at different learning rates within a
        # single cluster, which is worse than the cross-site skew this fixes.
        if global_step >= 0:
            federated.align_to_global_step(global_step)
        # Every rank runs its own `range(self.inner_steps)`, so every rank has to adopt
        # the server's per-round H or the phase ends in a mismatched collective.
        if inner_steps > 0:
            federated.inner_steps = inner_steps
        if grad_accum > 0:
            federated.set_grad_accum(grad_accum)
        if lr_mult > 0.0:
            federated.set_token_lr_mult(lr_mult, lr_mult_end)
        else:
            federated.set_token_lr_mult(None)

        if command == CMD_STOP:
            return

        if command == CMD_FIT:
            if write_full:
                stream_write_full(
                    federated.trainer.model_parts, reference, is_writer=False
                )
            else:
                stream_apply_global(federated.trainer.model_parts, reference)
                federated.decay_inner_momentum()
            federated.run_inner_phase()
            stream_gather_delta(
                federated.trainer.model_parts, reference, "",
                base_round=0, cluster="", tokens=0, is_writer=False,
            )
            # The Jensen-gauge endpoint validation, mirroring rank 0's
            # `_local_endpoint_eval` -- same collectives, same position after the
            # gather/delta, unconditional on how many steps the phase managed.
            if local_eval:
                federated.validate()
        elif command == CMD_EVAL:
            stream_apply_global(federated.trainer.model_parts, reference)
            federated.validate()
        else:
            logger.error("unknown command %r from rank 0", command)
            return
