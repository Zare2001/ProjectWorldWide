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

import atexit
import json
import math
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .. import fedproto as proto
from .. import sparsedevice
from .. import sparseround
from ..delta import (
    BlobClient,
    ErrorFeedbackState,
    _named_parameters,
    ef_identity,
    reshard_fsdp_modules,
    stream_apply_global,
    stream_gather_delta,
    stream_write_full,
)
from ..logging_utils import get_logger
from ..tensorio import TensorFile, TensorWriter, apply_delta_file
from .trainer import FederatedTrainer

logger = get_logger("pww.titan.round_client")

CMD_FIT = "fit"
CMD_EVAL = "evaluate"
CMD_STOP = "stop"
CMD_NOOP = "noop"
"""Nothing to do; sent so the workers' wait on the control group does not time out.
See `DiLoCoRoundClient.keepalive`."""
CMD_SYNC = "sync"
"""Carry out a plan on the device-resident reference and report
(`sparsedevice.run_plan`); any number of these precede a round's fit or evaluate."""


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def load_reference(holder: "sparsedevice.DeviceHolder", model_parts: list,
                   reference: str, group: Any = None, phase: dict | None = None):
    """Set the live parameters to the round's model, on every rank alike.

    `reference` is the file every rank reads, or the name of a reference held
    on the devices (`sparsedevice.DEVICE_SUFFIX`): then the parameters are
    copied from this rank's shards, nothing is read, and the shards are
    returned for the delta to be taken against. `phase` is what rank 0 sent
    with the round; a snapshot it asks for is written beside the phase.
    """
    if not str(reference).endswith(sparsedevice.DEVICE_SUFFIX):
        stream_apply_global(model_parts, reference)
        return None
    shards = holder.shards
    if shards is None or shards.round is None:
        raise RuntimeError(
            "rank 0 named a device-resident reference this rank does not hold")
    reshard_fsdp_modules(model_parts)
    shards.load_params(list(_named_parameters(model_parts)))
    snapshot = (phase or {}).get("snapshot")
    if snapshot:
        rank, world = sparsedevice._world(group)
        shards.start_snapshot(snapshot["dir"], snapshot["stem"], rank, world)
    return shards

DELTA_MERGED_ROUND = getattr(proto, "DELTA_MERGED_ROUND", "pww_delta_merged_round")
"""Round-config key, central node -> this cluster: the base round of the last merge
that included THIS cluster's delta (negative if none). It is what tells a site using
sparse uploads whether the residual of its previous delta may be carried forward; see
`delta.ErrorFeedbackState`. A central node that does not send it leaves the site to
infer the answer from the merge counter."""


SPARSE_K = getattr(proto, "SPARSE_K", "pww_sparse_k")
EF_BETA = getattr(proto, "EF_BETA", "pww_ef_beta")
SPARSE_WIRE_DTYPE = getattr(proto, "WIRE_DTYPE", "pww_wire_dtype")
"""Per-round upload settings the central node may announce; see `fedproto`."""

RUN_INSTANCE = getattr(proto, "RUN_INSTANCE", "pww_run_instance")
"""Round-config key, central node -> cluster: the identity of the global state this
round belongs to (a new one for every fresh model, kept across a server restart).
Used to tell a residual of this run from one a previous run left in the same dump
folder. A central node that does not send it is asked once over `GET /run` instead
(`set_run_identity`)."""


class StagingBusy(RuntimeError):
    """Another live process owns this staging directory."""


class StagingLock:
    """One process per staging directory, enforced.

    The staging directory holds the cached global model, the outgoing delta and the
    error-feedback residual, all under names fixed by run, round and cluster. Two
    processes in it -- two replicas given one dump folder, or one job launched twice
    -- write the same `.tmp` files and rename over each other's results. Measured:
    one of them applied a global delta to a half-written model, trained from that,
    and uploaded a finite delta 350 times the normal norm, which was merged (held-out
    loss 1.5 -> 8.0); with one cluster id the two also consumed each other's
    residual. Nothing failed at the time.

    `owner.lock` names the owner: host, pid, cluster and a token unique to this
    object. A second process finds it and refuses to start, at once when the owner is
    a live pid on this host, and otherwise after waiting out `stale_s` for a lock that
    is still being refreshed (the owner touches it every `beat_s`). A lock whose
    owner is gone -- dead pid here, or not refreshed for `stale_s` from another host,
    which is what a requeued job finds -- is taken over. `check` is called before
    anything is written each round: an owner that finds another token there stops
    instead of writing into a directory that is no longer its own.
    """

    NAME = "owner.lock"

    def __init__(self, directory: Path, cluster: str, *, beat_s: float = 20.0,
                 stale_s: float = 120.0):
        self.path = Path(directory) / self.NAME
        self.beat_s, self.stale_s = float(beat_s), float(stale_s)
        self.record = {"token": uuid.uuid4().hex, "pid": os.getpid(),
                       "host": socket.gethostname(), "cluster": cluster,
                       "started": time.time()}
        self._held = False
        self._stop = threading.Event()

    def _read(self) -> dict | None:
        try:
            raw = json.loads(self.path.read_text())
            return raw if isinstance(raw, dict) else {}
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}

    def _write_new(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(self.record))
        return True

    def _take_over(self) -> bool:
        staging = self.path.with_name(f"{self.NAME}.{self.record['token']}")
        staging.write_text(json.dumps(self.record))
        os.replace(staging, self.path)
        # Two processes can both decide the old owner is gone; the later rename wins
        # and the earlier one has to notice.
        time.sleep(0.2)
        return (self._read() or {}).get("token") == self.record["token"]

    def _owner_alive_here(self, holder: dict) -> bool | None:
        """True/False for a holder on this host; None when it is on another one."""
        if holder.get("host") != self.record["host"]:
            return None
        try:
            pid = int(holder.get("pid", -1))
        except (TypeError, ValueError):
            return False
        if pid == os.getpid():
            return False              # an earlier client of this same process
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except (PermissionError, OSError):
            return True
        return True

    def acquire(self) -> "StagingLock":
        deadline = time.monotonic() + self.stale_s + 2 * self.beat_s
        announced = False
        while True:
            if self._write_new():
                break
            holder = self._read()
            if holder is None:
                continue
            alive = self._owner_alive_here(holder)
            try:
                age = time.time() - self.path.stat().st_mtime
            except OSError:
                continue
            who = (f"pid {holder.get('pid')} on {holder.get('host')} "
                   f"(cluster {holder.get('cluster')!r})")
            if alive is True:
                raise StagingBusy(
                    f"{self.path.parent} is in use by {who}, which is running. Two "
                    f"processes in one staging directory overwrite each other's "
                    f"model, delta and residual files. Give every job its own "
                    f"job.dump_folder (and its own cluster id: --replica a / b).")
            if alive is False or age > self.stale_s:
                if self._take_over():
                    logger.warning("took over the staging directory lock left by %s "
                                   "(%.0fs old)", who, age)
                    break
                continue
            if time.monotonic() >= deadline:
                raise StagingBusy(
                    f"{self.path.parent} is in use by {who}: its lock was refreshed "
                    f"{age:.0f}s ago and has been kept fresh for {self.stale_s:.0f}s. "
                    f"Give every job its own job.dump_folder.")
            if not announced:
                announced = True
                logger.warning(
                    "%s holds the staging directory lock (refreshed %.0fs ago); "
                    "waiting up to %.0fs for it to go stale, as it does when that "
                    "job has ended", who, age, self.stale_s)
            time.sleep(min(2.0, self.beat_s))
        self._held = True
        threading.Thread(target=self._beat, daemon=True).start()
        atexit.register(self.release)
        return self

    def _beat(self) -> None:
        while not self._stop.wait(self.beat_s):
            try:
                if (self._read() or {}).get("token") != self.record["token"]:
                    return
                os.utime(self.path)
            except OSError:
                pass

    def check(self) -> None:
        holder = self._read()
        if not self._held or (holder or {}).get("token") != self.record["token"]:
            self._held = False
            raise StagingBusy(
                f"{self.path.parent} is no longer this process's: owner.lock now names "
                f"pid {(holder or {}).get('pid')} on {(holder or {}).get('host')} "
                f"(cluster {(holder or {}).get('cluster')!r}). Stopping before "
                f"writing into a staging directory another process is using.")

    def release(self) -> None:
        self._stop.set()
        if not self._held:
            return
        self._held = False
        try:
            if (self._read() or {}).get("token") == self.record["token"]:
                self.path.unlink(missing_ok=True)
        except OSError:
            pass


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
        # Bounds on the residual; see `delta.stream_gather_delta`. 0 turns one off.
        self.ef_max_ratio = float(getattr(cfg, "ef_max_ratio", 64.0))
        self.ef_outlier_factor = float(getattr(cfg, "ef_outlier_factor", 10.0))
        if self.ef_max_ratio < 0.0 or self.ef_outlier_factor < 0.0:
            raise ValueError("ef_max_ratio and ef_outlier_factor must be >= 0")
        self._run_identity = ""
        self._known_instance = ""
        self._round_k = self.sparse_k
        self._ef_identity: dict[str, Any] = {}
        self._last_feedback: ErrorFeedbackState | None = None
        self.cluster_id = (
            federated.job_config.darl.cluster_id or federated.job_config.darl.site or "pww"
        )

        self._blob: BlobClient | None = None
        self._blob_url = ""
        self._cached_global = ""
        self._cached_round = -1
        self._marks_pending = False
        # The reference of sparse rounds on the training devices instead of in a
        # file; see `pww.sparsedevice`. Off unless configured.
        self._device_enabled = _env_flag(
            "PWW_SPARSE_DEVICE", bool(getattr(cfg, "sparse_device", False)))
        self._device_outer = bool(getattr(cfg, "sparse_device_outer", False))
        self._device_budget = int(
            float(getattr(cfg, "sparse_device_budget_gib", 0.0)) * (1 << 30))
        self._device_snapshot_every = int(getattr(cfg, "sparse_device_snapshot_every", 0))
        self._device_verify_every = int(getattr(cfg, "sparse_device_verify_every", 0))
        self._device_holder = sparsedevice.DeviceHolder()
        self._device: sparsedevice.DeviceReference | None = None
        self._device_failures = 0
        self.done = False
        # Before anything is staged: a second process in this directory must fail
        # here, at start-up, not after it has trained a phase from a damaged file.
        self._staging_lock = StagingLock(
            self._staging_dir(), self.cluster_id,
            beat_s=float(getattr(cfg, "staging_lock_beat_s", 20.0)),
            stale_s=float(getattr(cfg, "staging_lock_stale_s", 120.0)),
        ).acquire()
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
        self._staging_lock.check()
        tag = config.get(proto.DARL_TAG)
        self._marks_pending = tag is not None
        self.federated.set_pending_tag(None if tag is None else int(tag))
        tokens, metrics = self._fit_blob(config)
        self._sparse_metrics(metrics)
        return tokens, metrics

    def set_run_identity(self, identity: str) -> None:
        """What `GET /run` says this run is; see `RUN_INSTANCE`."""
        self._run_identity = str(identity or "")

    def result_not_accepted(self, server_round: int) -> None:
        """The central node refused this round's result (it arrived after the round
        had closed), so the uploaded delta will not be merged.

        The round config of the next round says the same thing when the central
        node sends `pww_delta_merged_round`; one that does not would leave the site
        to infer "merged" from the merge counter having moved, which is exactly
        wrong here: the round merged, without this site.
        """
        logger.warning("round %d: the central node did not accept this cluster's "
                       "result; its delta counts as not merged", server_round)
        if self._last_feedback is not None:
            self._last_feedback.discard_pending()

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
        load_reference(self._device_holder, self.trainer.model_parts, str(reference),
                       self._control_group)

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
        return ErrorFeedbackState(self._staging_dir() / name, max_age=self.ef_max_age,
                                  identity=self._ef_identity)

    def _wire_copy(self, source: Path, target: Path, round_index: int) -> None:
        """`source` as the central node publishes it: every tensor in bfloat16.

        The seeding cluster used to keep its own float32 initial weights as "global
        round 0" and apply the round-1 global delta to that. The central node takes
        that delta against the model the sites hold, which is bf16(init), so the
        seeder was off by the rounding of every weight from then on -- and stayed
        off, drifting further each round, because the closed-loop delta re-sends the
        rounding remainder of the central node's own bf16 file every round: a site
        in step rounds it away again, a site out of step accumulates it (measured
        4.5% of the model norm after 320 rounds, until the process was restarted).
        """
        with TensorFile(source) as reader, TensorWriter(
                target, meta={"round": int(round_index), "kind": "global"}) as writer:
            for key in reader.keys:
                writer.add(key, reader.get(key, torch.float32).to(torch.bfloat16))

    def _round_ef_beta(self, config: dict) -> float:
        """The factor on the carried remainder for this round: the central node's,
        when it announces one that is a number in [0, 1], else this cluster's own."""
        raw = config.get(EF_BETA)
        if raw is None or raw == "":
            return self.ef_beta
        try:
            announced = float(raw)
        except (TypeError, ValueError):
            announced = float("nan")
        if not 0.0 <= announced <= 1.0:
            logger.warning("ignoring announced error-feedback factor %r; using %g",
                           raw, self.ef_beta)
            return self.ef_beta
        if announced != getattr(self, "_announced_ef_beta", None):
            logger.info("this round carries the unsent remainder at a factor of %g "
                        "(announced by the central node; own setting %g)",
                        announced, self.ef_beta)
            self._announced_ef_beta = announced
        return announced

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
        followed = self._fetch_sparse(config, staging, target_round)
        self._drop_own_uploads(config, staging, target_round)
        if followed is not None:
            return followed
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

    # --- following the model by sparse rounds ----------------------------------

    _sparse_reference: "sparseround.SiteReference | None" = None
    _outer_refused = False

    # Failures in a row after which the device-resident reference is given up for
    # this process and the file is used.
    DEVICE_STRIKES = 3

    def _reference_stem(self, config: dict) -> str:
        run_id = str(config.get(proto.RUN_ID, "pww"))
        return (f"{proto.sanitise(run_id, 'run')}-sref-"
                f"{proto.sanitise(self.cluster_id, 'cluster')}")

    def _device_sync(self, plan: list[dict]) -> list[dict]:
        """Have every rank carry out `plan` on its shards; their reports."""
        self._broadcast(CMD_SYNC, plan=plan)
        return sparsedevice.run_plan(
            self._device_holder, self.trainer.model_parts, plan, self._control_group)

    def _reference_for(self, staging: Path, stem: str):
        """The object that holds this site's copy of the model: on the devices
        when that is configured and every rank can do it, else the file."""
        if self._device_enabled:
            device = self._device
            if device is None or device.stem != stem:
                device = sparsedevice.DeviceReference(
                    staging, stem, self._device_sync, outer=self._device_outer,
                    budget_bytes=self._device_budget,
                    snapshot_every=self._device_snapshot_every,
                    verify_every=self._device_verify_every)
                problem = device.setup()
                if problem:
                    logger.warning(
                        "sparse_device is set but the reference stays a file: %s",
                        problem)
                    self._device_enabled = False
                    device = None
                else:
                    info = device.info
                    logger.info(
                        "the reference of sparse rounds is held on the devices: %d "
                        "rank(s) on %s, at most %.2f GiB a rank (%.2f GiB in all%s); "
                        "the start-up check of the device arithmetic passed on every "
                        "rank and the layout was confirmed by a gather",
                        info["ranks"], info["device"], info["needed_max"] / 2**30,
                        info["needed_total"] / 2**30,
                        ", outer-step state included" if self._device_outer else "")
                    # The file a previous configuration of this job kept is not
                    # followed any more.
                    sparseround.SiteReference(staging, stem).discard()
                self._device = device
            if device is not None:
                return device
        return sparseround.SiteReference(staging, stem)

    def _device_shards(self, reference: Any):
        """This rank's shards when `reference` names the device-resident copy."""
        if str(reference).endswith(sparsedevice.DEVICE_SUFFIX):
            return self._device_holder.shards
        return None

    def _phase_plan(self, reference: Any) -> dict | None:
        """What goes to every rank with a fit: a snapshot of the device-resident
        reference to write while training, when one is due."""
        device = self._device
        if device is None or not str(reference).endswith(sparsedevice.DEVICE_SUFFIX):
            return None
        snapshot = device.snapshot_request()
        return {"snapshot": snapshot} if snapshot else None

    def _own_upload(self, run_id: str, base_round: int) -> Path:
        return self._staging_dir() / proto.delta_blob(run_id, base_round, self.cluster_id)

    def _drop_own_uploads(self, config: dict, staging: Path, target_round: int) -> None:
        """Remove this cluster's kept uploads once the model of `target_round` has
        been reached: every round they were part of has been applied by now."""
        run_id = str(config.get(proto.RUN_ID, "pww"))
        marker = f"{proto.sanitise(run_id, 'run')}-delta-r"
        suffix = f"-{proto.sanitise(self.cluster_id, 'cluster')}.pww"
        for entry in staging.glob(f"{marker}*{suffix}"):
            number = entry.name[len(marker):-len(suffix)]
            if number.isdigit() and int(number) < target_round:
                entry.unlink(missing_ok=True)

    def _fetch_sparse(self, config: dict, staging: Path, target_round: int) -> Path | None:
        """Reach the round's model by applying sparse rounds to this site's float32
        copy, when the central node holds the model that way. None when it does
        not, or when that failed and the full model is to be downloaded instead.

        The copy is one file in the staging directory, updated where it lies, and
        it is what every rank then reads (`pww.sparseround.SiteReference`). What
        is downloaded per round is the other sites' uploads and a manifest; this
        cluster's own part of the round is applied from the upload it kept.
        """
        self._sparse_reference = None
        try:
            if int(config.get(proto.SPARSE_ROUND, -1)) != target_round or target_round < 0:
                raise KeyError(proto.SPARSE_ROUND)
            base_round = int(config[proto.SPARSE_BASE])
            log_from = int(config[proto.SPARSE_LOG_FROM])
        except (KeyError, TypeError, ValueError):
            if self._device is not None and self._device.round is not None:
                # The model is not held as base + log now: the copy on the
                # devices follows nothing and its memory is given back.
                self._device.discard()
            if self._device_enabled and self._device is None \
                    and str(config.get(proto.SPARSE, "")) == "1":
                # Sparse rounds may come. The mode is started now (it takes no
                # memory until a model is loaded) because what this site reports
                # it can follow decides how the central node records a round.
                self._reference_for(staging, self._reference_stem(config))
            return None
        stem = self._reference_stem(config)
        reference = self._reference_for(staging, stem)
        followed = self._follow_sparse(
            reference, config, staging, target_round, base_round, log_from)
        if followed is None and isinstance(reference, sparsedevice.DeviceReference) \
                and not self._outer_refused:
            # The devices could not be brought to the round. The round is not
            # lost for that: the reference is built as a file, now, and the
            # devices are tried again with the next round.
            followed = self._follow_sparse(
                sparseround.SiteReference(staging, stem), config, staging,
                target_round, base_round, log_from)
        return followed

    def _follow_sparse(self, reference: Any, config: dict, staging: Path,
                       target_round: int, base_round: int, log_from: int) -> Path | None:
        """Bring `reference` -- the file, or the copy on the devices -- to
        `target_round`. Its name when that worked, None when it did not."""
        run_id = str(config.get(proto.RUN_ID, "pww"))
        instance = str(config.get(proto.SPARSE_INSTANCE, ""))
        on_device = isinstance(reference, sparsedevice.DeviceReference)
        self._outer_refused = False
        if (reference.path.name == self._cached_global and self._cached_round == target_round
                and reference.load() and reference.round == target_round):
            logger.info("reusing %s already at round %d", reference.path.name, target_round)
            self._sparse_reference = reference
            return reference.path

        announced = None
        # A reference that holds the outer step's iterate as well is compared
        # with the digest of both, when the central node sends one.
        digest_key = proto.SPARSE_DIGEST
        if getattr(reference, "holds_outer_state", False) \
                and config.get(proto.SPARSE_STATE_DIGEST):
            digest_key = proto.SPARSE_STATE_DIGEST
        round_text, _, digest = str(config.get(digest_key, "")).partition(":")
        if digest and round_text.lstrip("-").isdigit():
            announced = (int(round_text), digest)
        dense = None
        if self._cached_global and self._cached_global != reference.path.name \
                and (staging / self._cached_global).is_file():
            # After a dense round the file this site holds is the base itself.
            dense = (staging / self._cached_global, self._cached_round)
        client = self._client_for(config)
        started = time.monotonic()
        try:
            info = sparseround.sync_reference(
                reference,
                target_round=target_round, base_round=base_round, log_from=log_from,
                instance=instance, fetch=client.get,
                base_blob=proto.global_blob(run_id, base_round),
                manifest_blob=lambda n: proto.sparse_manifest_blob(run_id, n),
                upload_blob=lambda n, c: proto.sparse_upload_blob(run_id, n, c),
                workdir=staging, cluster=self.cluster_id,
                own_upload=lambda base: self._own_upload(run_id, base),
                local_model=dense, announced=announced,
                force=str(config.get(proto.SPARSE_RESYNC, "")) == "1",
                momentum_blob=(
                    proto.sparse_momentum_blob(run_id, base_round)
                    if str(config.get(proto.SPARSE_BASE_MOMENTUM, "")) == "1" else ""),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "could not follow round %d by sparse rounds (%s: %s); falling back to "
                "%s", target_round, type(exc).__name__, exc,
                "a reference kept as a file" if on_device else "the full model")
            for leftover in staging.glob("*.part-sync"):
                leftover.unlink(missing_ok=True)
            if isinstance(exc, sparseround.OuterStepNotKept):
                # Not a fault of the copy or of the devices: this site does not
                # keep the outer step's state, and no reference of its own gets
                # it past such a round. The full model, this round.
                self._outer_refused = True
            elif on_device:
                reference.discard()
                self._device_failures += 1
                if self._device_failures >= self.DEVICE_STRIKES:
                    logger.warning(
                        "the device-resident reference failed %d times in a row; "
                        "this process keeps its reference in a file from here on",
                        self._device_failures)
                    self._device_enabled = False
                    self._device = None
            return None
        if on_device:
            self._device_failures = 0
        if dense is not None and dense[0] != reference.path:
            dense[0].unlink(missing_ok=True)
        self._cached_global = reference.path.name
        self._cached_round = target_round
        self._sparse_reference = reference
        if info.get("resynced"):
            logger.warning(
                "rebuilt the model copy from the base (%s)",
                info.get("problem", "no usable copy"))
        merged = self._merged_round(config)
        if info["rounds"] and merged is not None:
            # The manifest names the clusters of a round, and the central node says
            # per cluster which of its deltas was merged last. The error-feedback
            # residual is settled by the second; the two must tell the same story.
            in_last = info.get("merged_base_round") == target_round - 1
            if in_last != (merged == target_round - 1):
                logger.error(
                    "round %d: the manifest %s this cluster's delta, the central "
                    "node says its last merged delta is of round %d",
                    target_round, "includes" if in_last else "does not include", merged)
        logger.info(
            "reached round %d by %d sparse round(s) in %.1fs: %s downloaded, %d of "
            "this cluster's own uploads applied from disk",
            target_round, info["rounds"], time.monotonic() - started,
            f"{info['bytes']:,} bytes", info["own_reused"])
        return reference.path

    def _sparse_metrics(self, metrics: dict) -> None:
        """Tell the central node this site follows sparse rounds, and which model
        it trained from (see `fedproto.REF_DIGEST`)."""
        metrics[proto.SPARSE_OK] = 1
        if self._device_enabled and self._device_outer and self._device is not None:
            metrics[proto.SPARSE_OUTER_OK] = 1
        reference = self._sparse_reference
        if reference is not None and reference.round is not None:
            metrics[proto.REF_DIGEST] = f"{reference.round}:{reference.digest()}"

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
        sparse_k = self.sparse_k
        if delta_dtype == "sparseloco":
            # What the central node announces for this round wins over the site's
            # own setting, so that every cluster changes at the same merge.
            announced = str(config.get(SPARSE_WIRE_DTYPE, "") or "").lower()
            if announced == "int8":
                # Dense warm-up. No residual is kept, and none an earlier sparse
                # round left is allowed to wait for the first sparse upload.
                delta_dtype = "int8"
                self._error_feedback(run_id).reset()
                self._last_feedback = None
            elif announced not in ("", "sparseloco"):
                logger.warning("the central node announced upload format %r, which "
                               "this cluster does not switch to; uploading sparse",
                               announced)
            try:
                wanted = int(config.get(SPARSE_K, 0) or 0)
            except (TypeError, ValueError):
                wanted = 0
            if 1 <= wanted <= self.sparse_block:
                if wanted != self._round_k:
                    logger.info("this round uploads %d entries per block of %d "
                                "(announced by the central node)", wanted,
                                self.sparse_block)
                sparse_k = wanted
            elif wanted:
                logger.warning("ignoring announced sparse k %r (block is %d); using %d",
                               config.get(SPARSE_K), self.sparse_block, sparse_k)
            self._round_k = sparse_k
        if delta_dtype == "sparseloco":
            # Settled before the phase rather than after it: the previous round's
            # residual is either promoted or gone by the time this one is written,
            # so scratch never holds three of them.
            # The same value whichever way it arrives: the round config (under its
            # own key, or the one sparse rounds carry) or `GET /run`, whose `run_id`
            # is "<run id>:<instance>". A residual must not be dropped because two
            # rounds named the same run through different keys.
            instance = str(
                config.get(RUN_INSTANCE, "")
                or config.get(getattr(proto, "SPARSE_INSTANCE", "pww_sparse_instance"), "")
                or self._run_identity.rpartition(":")[2]
                or self._known_instance)
            # Kept once known: a round whose config does not carry it (a dense
            # round between sparse ones) must not stamp "unknown" after a round
            # that stamped the real value, or the other way round.
            self._known_instance = instance
            self._ef_identity = ef_identity(
                self.trainer.model_parts, run=f"{run_id}|{instance}",
                cluster=self.cluster_id, block=self.sparse_block, k=sparse_k)
            error_feedback = self._error_feedback(run_id)
            self._last_feedback = error_feedback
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
            # What the other sites will download as round 0, not the float32 file
            # itself: the base the next round's global delta is applied to.
            held_name = f"{init_name}.wire"
            self._wire_copy(reference, staging / held_name, base_round)
            self._cached_global = held_name
            self._cached_round = base_round
            seeded = True
            logger.info("seeded the global model from this cluster's initial weights")
        else:
            reference = self._fetch_global(config)
            phase = self._phase_plan(reference)
            self._broadcast(CMD_FIT, reference=str(reference),
                            global_step=self._global_step_for(config),
                            inner_steps=inner_steps, local_eval=local_eval,
                            grad_accum=grad_accum, lr_mult=lr_mult,
                            lr_mult_end=lr_mult_end, plan=phase)
            load_reference(self._device_holder, self.trainer.model_parts,
                           str(reference), self._control_group, phase)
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
            ef_beta=self._round_ef_beta(config),
            sparse_block=self.sparse_block,
            sparse_k=sparse_k,
            ef_meta=self._ef_identity if error_feedback is not None else None,
            ef_max_ratio=self.ef_max_ratio,
            ef_outlier_factor=self.ef_outlier_factor,
            device_reference=self._device_shards(reference),
        )
        if seeded:
            # The float32 seed was this round's reference and nothing reads it again.
            Path(reference).unlink(missing_ok=True)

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
            # The encoder refused a non-finite delta although the phase's loss was
            # finite. Same answer as a diverged phase: nothing to merge.
            logger.warning(
                "round %d produced a non-finite delta; reporting 0 tokens and not "
                "uploading it", base_round)
            if error_feedback is not None:
                error_feedback.discard_staged()
            return 0, metrics

        self._staging_lock.check()
        try:
            self._client_for(config).put(delta_name, delta_path)
        except BaseException:
            # Not uploaded, so its residual must never be carried forward -- and the
            # delta itself is of no further use: a model-sized file per failed
            # upload was left in staging.
            if error_feedback is not None:
                error_feedback.discard_staged()
            delta_path.unlink(missing_ok=True)
            raise
        if error_feedback is not None:
            # Uploaded, not yet merged: the next round's config decides.
            error_feedback.mark_uploaded()
        metrics[proto.DELTA_BLOB] = delta_name
        # The staged delta is the server's now; keeping it would grow the site's
        # scratch by one model per round. Where rounds can be sparse it is kept
        # until the next one, which applies it from here (`_fetch_sparse`).
        if str(config.get(proto.SPARSE, "")) != "1":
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
        plan: Any = None,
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
                  global_step, inner_steps, local_eval, grad_accum, lr_mult, lr_mult_end,
                  plan)],
                src=0, group=self._control_group,
            )

    def stop_workers(self) -> None:
        self._staging_lock.release()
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
            [(CMD_STOP, "", False, -1, -1, False, -1, -1.0, -1.0, None)],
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
    holder = sparsedevice.DeviceHolder()
    while True:
        box: list[Any] = [None]
        # On the gloo control group: this wait spans the whole round barrier -- the slow
        # site's remaining phase plus the merge -- and under NCCL the default group's
        # 300s watchdog SIGABRTed the fast site mid-run. See _broadcast.
        dist.broadcast_object_list(box, src=0, group=control_group)
        (command, reference, write_full,
         global_step, inner_steps, local_eval, grad_accum, lr_mult, lr_mult_end,
         plan) = box[0]

        if command == CMD_NOOP:
            continue                 # a keep-alive from an idle leader; keep waiting

        if command == CMD_SYNC:
            # This rank's part of the device-resident reference: files read and
            # tensors changed here, then one exchange of reports with every rank.
            sparsedevice.run_plan(
                holder, federated.trainer.model_parts, plan, control_group)
            continue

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
                shards = load_reference(
                    holder, federated.trainer.model_parts, reference, control_group, plan)
                federated.decay_inner_momentum()
            federated.run_inner_phase()
            stream_gather_delta(
                federated.trainer.model_parts, reference, "",
                base_round=0, cluster="", tokens=0, is_writer=False,
                device_reference=None if write_full else shards,
            )
            # The Jensen-gauge endpoint validation, mirroring rank 0's
            # `_local_endpoint_eval` -- same collectives, same position after the
            # gather/delta, unconditional on how many steps the phase managed.
            if local_eval:
                federated.validate()
        elif command == CMD_EVAL:
            load_reference(holder, federated.trainer.model_parts, reference, control_group)
            federated.validate()
        else:
            logger.error("unknown command %r from rank 0", command)
            return
