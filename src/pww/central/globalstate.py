"""The authoritative global model on the central node, and the FedMom merge.

Two problems this solves that the in-memory strategy could not.

**Durability, which is what makes membership elastic.** `LocalFedMom` kept the
global weights and the momentum buffer in Python attributes, so the central node
could not survive a restart and could not start a run before a cluster connected:
it had to ask a client for the architecture. With the state on disk, the server holds the run: every cluster
can be sitting in a Slurm queue, the server waits, and whoever arrives first
receives the current global model. Zero live replicas becomes a normal state rather
than a failure.

**Memory, which is what makes >1B possible.** FedMom needs the global weights, the
weighted mean of the clusters' weights, and the momentum buffer. Held as dense
tensors that is three full copies of the model -- 84 GB at 7B in float32, 840 GB at
70B -- on a VM with tens of gigabytes of RAM. So `merge` streams **one tensor at a
time** through `pww.tensorio`, and peak memory is a small multiple of the *largest
single tensor* (the embedding) rather than of the model:

    7B    embedding 131328 x 4096 fp32 = 2.1 GiB  ->  ~9 GiB peak
    70B   embedding 131328 x 8192 fp32 = 4.3 GiB  ->  ~17 GiB peak

Disk is then the binding constraint, not RAM. See `disk_budget`.

Generation checking
-------------------
A delta is only meaningful against the global weights it was derived from. Each one
records `base_round`, and `merge` refuses any that does not match the current round.
That is the cheap equivalent of the `quorum_id`/`max_step` guard a peer-to-peer
scheme needs a consensus service for -- and it matters in exactly the situation this
whole design is built around: a cluster killed at walltime mid-round, requeued hours
later, uploading a delta computed against a global model that has since moved on.
Without the check that stale delta would be averaged in as though it were current.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from ..logging_utils import get_logger
from ..tensorio import TensorFile, TensorWriter, dtype_name, DTYPES

logger = get_logger("pww.central.globalstate")

COMMIT_NAME = "meta.json.commit"
# The smallest magnitude a tensor's largest weight is taken to have when a delta is
# checked against it, so a tensor that is still all zeros cannot reject every update.
WEIGHT_FLOOR = 1.0e-2
META_NAME = "meta.json"
GLOBAL_NAME = "global.pww"
GLOBAL_WIRE_NAME = "global-wire.pww"
GLOBAL_DELTA_WIRE_NAME = "global-delta-wire.pww"
MOMENTUM_NAME = "momentum.pww"


@dataclass
class Contribution:
    """One cluster's upload for the current round."""

    cluster: str
    path: Path
    weight: float                # normalised share of this round's tokens
    tokens: int = 0
    steps: int = 0
    base_round: int = -1
    blob: str = ""


@dataclass
class ClusterRecord:
    """What the central node remembers about a cluster across its comings and goings."""

    first_seen_round: int = 0
    last_seen_round: int = 0
    rounds_contributed: int = 0
    tokens_total: int = 0
    stale_rejected: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_seen_round": self.first_seen_round,
            "last_seen_round": self.last_seen_round,
            "rounds_contributed": self.rounds_contributed,
            "tokens_total": self.tokens_total,
            "stale_rejected": self.stale_rejected,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClusterRecord":
        return cls(**{k: int(v) for k, v in raw.items() if k in cls.__annotations__})


class StaleContribution(ValueError):
    """A delta computed against a global model that is no longer current."""


class NonFiniteContribution(ValueError):
    """A delta contained NaN/Inf values or diverged beyond safe bounds."""


class _BadContributorsError(Exception):
    """Internal control-flow signal to drop non-finite contributors and retry once."""


class GlobalState:
    """Durable global weights, momentum buffer, round counter and membership.

    `round` is the number of *successful merges*, deliberately not the round driver's attempt
    counter. A round in which every cluster was killed at walltime consumes a
    round number but changes nothing, and conflating the two makes "how much training
    has actually happened" unanswerable from the logs.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        *,
        storage_dtype: torch.dtype = torch.float32,
        wire_dtype: torch.dtype | None = None,
        global_delta_wire: bool = False,
    ):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.storage_dtype = storage_dtype
        self.wire_dtype = storage_dtype if wire_dtype is None else wire_dtype
        self.global_delta_wire = bool(global_delta_wire)
        self.round = 0
        self.global_step = 0
        self.keys: tuple[str, ...] = ()
        self.clusters: dict[str, ClusterRecord] = {}
        self.total_tokens = 0
        self.model_numel = 0
        self.last_merged_clusters: list[str] = []
        self.last_clipped_tensors = 0
        # Identity of THIS global state: minted once, persisted, and kept across a
        # server restart that resumes it. Standing lanes compare it to the run they
        # last trained in, so "same run, resumed" and "a new run on the same
        # --run-id" are told apart (production leaves --run-id at "pww").
        self.instance_id = uuid.uuid4().hex[:12]
        self._recover()
        self._load_meta()

    # --- paths ------------------------------------------------------------

    @property
    def global_path(self) -> Path:
        return self.dir / GLOBAL_NAME

    @property
    def global_wire_path(self) -> Path:
        return self.dir / GLOBAL_WIRE_NAME

    @property
    def global_delta_path(self) -> Path:
        return self.dir / GLOBAL_DELTA_WIRE_NAME

    @property
    def publish_path(self) -> Path:
        """File published to the blob store for clients to download.

        When `wire_dtype != storage_dtype` (e.g. bfloat16 downlink over float32
        authoritative state), serves the half-size wire file while keeping full
        float32 precision in `global.pww` and `momentum.pww`.
        """
        if self.wire_dtype != self.storage_dtype and self.global_wire_path.is_file():
            return self.global_wire_path
        return self.global_path

    @property
    def momentum_path(self) -> Path:
        return self.dir / MOMENTUM_NAME

    @property
    def meta_path(self) -> Path:
        return self.dir / META_NAME

    @property
    def initialised(self) -> bool:
        return self.global_path.is_file() and bool(self.keys)

    # --- metadata ---------------------------------------------------------

    def _read_meta(self) -> dict | None:
        """The run's counters from meta.json, or from the copy kept of the one before.

        None only when this is a new state directory. A directory that holds a
        global model but no readable record of which round it is must not be taken
        for a new run: the server would wait for a site to seed it and the run
        would start again from round 0 with nobody having decided that.
        """
        previous = self.meta_path.with_name(self.meta_path.name + ".prev")
        problems = []
        for path in (self.meta_path, previous):
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text())
                if not isinstance(raw, dict) or "round" not in raw:
                    raise ValueError("not a global-state record")
            except (OSError, ValueError) as exc:
                problems.append(f"{path.name}: {type(exc).__name__}: {exc}")
                continue
            if path is previous:
                logger.error(
                    "%s cannot be used (%s); resuming from %s, the record of the "
                    "merge before. The weights on disk are one merge newer than "
                    "these counters: round, step and token totals restart one round "
                    "behind, and the sites' next results are refused once as stale.",
                    self.meta_path, "; ".join(problems) or "missing", previous.name)
            return raw
        if problems or self.global_path.is_file():
            raise RuntimeError(
                f"{self.dir} holds a global model but no readable record of its round "
                f"({'; '.join(problems) or 'meta.json is missing'}). Restore meta.json "
                f"from a backup, or start with --fresh-model to begin a new run "
                f"knowingly.")
        return None

    def _load_meta(self) -> None:
        raw = self._read_meta()
        if raw is None:
            return
        self.round = int(raw.get("round", 0))
        self.global_step = int(raw.get("global_step", 0))
        self.keys = tuple(raw.get("keys", ()))
        self.total_tokens = int(raw.get("total_tokens", 0))
        # Older states have none; keep the fresh one minted in __init__ and persist it
        # at the next save, so the id is stable from then on.
        self.instance_id = str(raw.get("instance_id") or self.instance_id)
        self.model_numel = int(raw.get("model_numel", 0))
        stored = raw.get("storage_dtype")
        if stored in DTYPES:
            self.storage_dtype = DTYPES[stored]
        self.clusters = {
            name: ClusterRecord.from_dict(record)
            for name, record in (raw.get("clusters") or {}).items()
        }
        logger.info(
            "resumed global state from %s: round %d, %d tensors, %s tokens, "
            "clusters %s",
            self.dir, self.round, len(self.keys), f"{self.total_tokens:,}",
            sorted(self.clusters) or "none yet",
        )

    def _meta_payload(self) -> dict:
        return {
            "round": self.round,
            "global_step": self.global_step,
            "storage_dtype": dtype_name(self.storage_dtype),
            "keys": list(self.keys),
            "model_numel": self.model_numel,
            "total_tokens": self.total_tokens,
            "instance_id": self.instance_id,
            "updated_at": time.time(),
            "clusters": {name: rec.to_dict() for name, rec in self.clusters.items()},
        }

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        staging = path.with_name(path.name + ".tmp")
        with open(staging, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(staging, path)

    def _save_meta(self) -> None:
        self._keep_previous_meta()
        self._write_json(self.meta_path, self._meta_payload())

    def _keep_previous_meta(self) -> None:
        """Keep the outgoing meta.json as meta.json.prev. See `_read_meta`."""
        try:
            if self.meta_path.is_file():
                json.loads(self.meta_path.read_text())       # only a readable one
                staging = self.meta_path.with_name(self.meta_path.name + ".prev.tmp")
                staging.write_bytes(self.meta_path.read_bytes())
                os.replace(staging, self.meta_path.with_name(self.meta_path.name + ".prev"))
        except (OSError, ValueError):
            pass

    # --- crash recovery ---------------------------------------------------

    @property
    def commit_path(self) -> Path:
        """The commit record of a merge: the metadata of the round being promoted.

        A merge replaces up to four tensor files and then the metadata. Those are
        separate renames, so a process killed between them used to leave a round N+1
        model beside round N metadata -- resumed as "round N", handed to sites that
        still hold the real round N, and merged against deltas computed from it.
        The record is written (and fsynced) once every `.next` file is complete and
        before the first rename, so from that instant the merge can always be
        finished, and before it nothing has been touched.
        """
        return self.dir / COMMIT_NAME

    def _promote(self) -> None:
        """Move every finished `.next` file into place, then the metadata. Idempotent."""
        for path in (self.global_path, self.global_wire_path, self.global_delta_path,
                     self.momentum_path):
            staged = path.with_name(path.name + ".next")
            if staged.is_file():
                os.replace(staged, path)
        self._keep_previous_meta()
        os.replace(self.commit_path, self.meta_path)

    def _recover(self) -> None:
        """Finish or discard a merge that a previous process did not complete."""
        if self.commit_path.is_file():
            try:
                target = int(json.loads(self.commit_path.read_text()).get("round", -1))
            except (OSError, ValueError):
                target = -1
            if target >= 0:
                logger.warning(
                    "a previous server stopped while promoting merge round %d; "
                    "finishing that merge from its commit record", target)
                self._promote()
            else:
                # Unreadable means it was never fully written (it is renamed into
                # place only after fsync), so no file had been promoted yet.
                self.commit_path.unlink(missing_ok=True)
        leftovers = [p for pattern in ("*.next", "*.next.tmp", "*.tmp")
                     for p in self.dir.glob(pattern)]
        freed = 0
        for path in leftovers:
            try:
                freed += path.stat().st_size
                path.unlink()
            except OSError:
                pass
        if leftovers:
            logger.warning(
                "removed %d partial file(s) (%s) left by a merge that did not finish; "
                "the global model is unchanged by it",
                len(leftovers), _human(freed))

    # --- lifecycle --------------------------------------------------------

    def initialise_from_file(self, path: str | os.PathLike[str]) -> None:
        """Adopt the first arriving cluster's model as the global model.

        The central node cannot invent an architecture, so on a cold start the first
        cluster to connect defines it. Every later cluster is checked against these
        keys and shapes, which is how a run with mismatched `model.flavor` or a
        different tokenizer vocabulary fails loudly instead of averaging tensors that
        do not correspond.
        """
        write_wire = self.wire_dtype != self.storage_dtype
        with TensorFile(path) as source, TensorWriter(
            self.global_path, meta={"round": 0, "kind": "global"}
        ) as out:
            out_wire = (
                TensorWriter(self.global_wire_path, meta={"round": 0, "kind": "global"})
                if write_wire else None
            )
            try:
                for key in source.keys:
                    t = source.get(key, self.storage_dtype)
                    out.add(key, t)
                    if out_wire is not None:
                        out_wire.add(key, t.to(self.wire_dtype))
                if out_wire is not None:
                    out_wire.close()
            except BaseException:
                if out_wire is not None:
                    out_wire.abort()
                raise
            self.keys = source.keys
            self.model_numel = source.numel()
        self.round = 0
        self.momentum_path.unlink(missing_ok=True)
        self._save_meta()
        logger.info(
            "initialised global model: %d tensors, %s parameters, %s on disk (%s)",
            len(self.keys), f"{self.model_numel:,}",
            _human(self.global_path.stat().st_size), dtype_name(self.storage_dtype),
        )
        self.log_disk_budget()

    def open_global(self) -> TensorFile:
        if not self.initialised:
            raise FileNotFoundError(
                f"no global model in {self.dir} -- it is adopted from the first "
                f"cluster that connects"
            )
        return TensorFile(self.global_path)

    # --- membership -------------------------------------------------------

    def note_seen(self, cluster: str) -> ClusterRecord:
        record = self.clusters.get(cluster)
        if record is None:
            record = ClusterRecord(
                first_seen_round=self.round, last_seen_round=self.round
            )
            self.clusters[cluster] = record
            logger.info(
                "cluster %r joined at round %d (%d cluster(s) known)",
                cluster, self.round, len(self.clusters),
            )
        record.last_seen_round = self.round
        return record

    def note_stale(self, cluster: str) -> None:
        self.note_seen(cluster).stale_rejected += 1

    # --- the merge --------------------------------------------------------

    def merge(
        self,
        contributions: Iterable[Contribution],
        *,
        server_learning_rate: float = 1.0,
        server_momentum: float = 0.9,
        strict_generation: bool = True,
        max_outer_rel: float = 0.0,
        outer_wd_factor: float = 0.0,
        max_weight_growth: float = 0.0,
        step_policy: Any = None,
    ) -> int:
        """Apply FedMom to the deltas in `contributions`; returns the new round.

        Streams key by key. `contributions` weights must already be normalised to
        sum to 1 -- see `normalise`.
        """
        items = list(contributions)
        if not items:
            raise ValueError("merge called with no contributions")

        fresh: list[Contribution] = []
        for item in items:
            if strict_generation and item.base_round != self.round:
                logger.warning(
                    "rejecting delta from %r: computed against round %d, current "
                    "round is %d. The cluster was almost certainly killed at "
                    "walltime and requeued; its next round will be current.",
                    item.cluster, item.base_round, self.round,
                )
                self.note_stale(item.cluster)
                continue
            fresh.append(item)

        if not fresh:
            raise StaleContribution(
                f"every delta for round {self.round} was stale; global model unchanged"
            )

        total = sum(item.weight for item in fresh)
        if total <= 0:
            raise ValueError("contribution weights sum to zero")
        # Normalised into a local list rather than by mutating the caller's objects.
        # Weights bounded by 1 are also what keeps the accumulation below in range --
        # multiplying by raw token counts (order 1e6) is how the inline path used to
        # overflow float16 to inf.
        shares = [item.weight / total for item in fresh]

        write_wire = self.wire_dtype != self.storage_dtype
        write_gdelta = self.global_delta_wire
        new_global = self.dir / f"{GLOBAL_NAME}.next"
        new_wire = self.dir / f"{GLOBAL_WIRE_NAME}.next"
        new_gdelta = self.dir / f"{GLOBAL_DELTA_WIRE_NAME}.next"
        new_momentum = self.dir / f"{MOMENTUM_NAME}.next"

        deltas = [TensorFile(item.path) for item in fresh]
        try:
            self._check_shapes(deltas, fresh)
            started = time.monotonic()
            peak_bytes = 0
            active_pairs: list[tuple[Contribution, TensorFile]] = list(zip(fresh, deltas))

            while True:
                cur_items = [p[0] for p in active_pairs]
                cur_deltas = [p[1] for p in active_pairs]
                total = sum(item.weight for item in cur_items)
                if total <= 0:
                    raise ValueError("contribution weights sum to zero")
                shares = [item.weight / total for item in cur_items]

                # The outer step depends on who is actually merged, and a contributor
                # can be dropped by the checks below -- so it is chosen per attempt,
                # from the contributors still in. Deciding it once from the incoming
                # list gave a round of one good and one rejected site the two-site
                # step (eta<1, momentum, outer weight decay) on a single site's delta.
                if step_policy is not None:
                    server_learning_rate, server_momentum, outer_wd_factor = (
                        step_policy(cur_items))
                has_momentum = self.momentum_path.is_file() and server_momentum != 0.0

                bad_indices: set[int] = set()
                clipped_tensors = 0
                try:
                    with self.open_global() as current, TensorWriter(
                        new_global, meta={"round": self.round + 1, "kind": "global"}
                    ) as out_global, TensorWriter(
                        new_momentum, meta={"round": self.round + 1, "kind": "momentum"}
                    ) as out_momentum:
                        out_wire = (
                            TensorWriter(new_wire, meta={"round": self.round + 1, "kind": "global"})
                            if write_wire else None
                        )
                        out_gdelta = (
                            TensorWriter(
                                new_gdelta,
                                meta={
                                    "round": self.round + 1,
                                    "from_round": self.round,
                                    "kind": "global_delta",
                                },
                            )
                            if write_gdelta else None
                        )
                        previous = TensorFile(self.momentum_path) if has_momentum else None
                        # The model the sites hold now; see the closed loop below.
                        held = (TensorFile(self.global_wire_path)
                                if write_wire and write_gdelta
                                and self.global_wire_path.is_file() else None)
                        try:
                            for key in current.keys:
                                w_t = current.get(key, torch.float32)

                                # Single-pass merge + finiteness check: healthy rounds read
                                # each delta tensor exactly once.
                                accumulator = torch.zeros_like(w_t)
                                for idx, (share, delta) in enumerate(zip(shares, cur_deltas)):
                                    d_t = delta.get(key, torch.float32)
                                    if not torch.isfinite(d_t).all():
                                        bad_indices.add(idx)
                                        logger.error(
                                            "rejecting delta from %r: non-finite values in "
                                            "tensor %r; global model and momentum left "
                                            "untouched for this contributor",
                                            cur_items[idx].cluster, key,
                                        )
                                    elif max_weight_growth > 0.0 and float(
                                            d_t.abs().max()) > max_weight_growth * max(
                                            float(w_t.abs().max()), WEIGHT_FLOOR):
                                        # Finite, and far outside anything training
                                        # produces: a diverged site, a corrupted upload
                                        # or a wrong model. Averaged in, it replaces
                                        # the global model with garbage for good.
                                        bad_indices.add(idx)
                                        logger.error(
                                            "rejecting delta from %r: tensor %r changes "
                                            "by up to %.3g, more than %gx the global "
                                            "model's largest weight there (%.3g); the "
                                            "site diverged or its upload is corrupt",
                                            cur_items[idx].cluster, key,
                                            float(d_t.abs().max()), max_weight_growth,
                                            float(w_t.abs().max()),
                                        )
                                    elif not bad_indices:
                                        accumulator.add_(d_t, alpha=share)
                                if bad_indices:
                                    # Abort partial outputs and retry without bad contributors.
                                    raise _BadContributorsError()

                                if max_outer_rel > 0.0:
                                    w_norm = float(w_t.norm().item())
                                    d_norm = float(accumulator.norm().item())
                                    if w_norm > 0.0 and d_norm > max_outer_rel * w_norm:
                                        accumulator.mul_((max_outer_rel * w_norm) / d_norm)
                                        clipped_tensors += 1

                                v_next = accumulator.mul_(server_learning_rate).add_(w_t)

                                if server_momentum == 0.0:
                                    w_next = v_next.clone()
                                else:
                                    v_prev = previous.get(key, torch.float32) if previous else w_t.clone()
                                    w_next = v_prev.mul_(-server_momentum).add_(
                                        v_next, alpha=1.0 + server_momentum
                                    )

                                # Decoupled outer weight decay on >=2D weights only
                                # (automatically excludes 1D RMSNorm scales and biases).
                                # Applied identically to (v_next, w_next) so outer Nesterov
                                # never compounds weight decay across rounds: after R rounds
                                # pure decay is (1 - outer_wd_factor)^R regardless of beta.
                                if outer_wd_factor > 0.0 and w_t.ndim >= 2:
                                    wd_scale = 1.0 - min(0.25, float(outer_wd_factor))
                                    w_next.mul_(wd_scale)
                                    v_next.mul_(wd_scale)

                                if not (torch.isfinite(w_next).all() and torch.isfinite(v_next).all()):
                                    raise NonFiniteContribution(
                                        f"merged tensor {key!r} became non-finite; aborting round "
                                        f"{self.round} without modifying global state"
                                    )

                                out_global.add(key, w_next.to(self.storage_dtype))
                                if out_gdelta is not None and out_wire is not None \
                                        and held is not None:
                                    # Closed loop. `held` is the model every site has:
                                    # the wire file, which a new site downloads whole
                                    # and a running site reaches by applying deltas.
                                    # The delta is taken against THAT, and the next
                                    # wire file is what a site computes from it, bit
                                    # for bit (tensorio.apply_delta_file). The delta
                                    # used to be taken against bf16(w_t), which a
                                    # running site does not hold: whatever the int8
                                    # step rounded away was never sent again. Chiefly
                                    # that was the outer weight decay, a tiny uniform
                                    # shrink, so sites following by delta kept larger
                                    # weights than the server (+0.47% of the norm
                                    # after a day), scored the model 0.005-0.009
                                    # better than a site that had just downloaded it,
                                    # and no two sites with different histories
                                    # trained from the same weights. Here what one
                                    # delta leaves out is part of the next one.
                                    base = held.get(key, torch.float32)
                                    sent = out_gdelta.add_quantized_int8(key, w_next - base)
                                    out_wire.add(key, base.add_(sent).to(self.wire_dtype))
                                else:
                                    if out_wire is not None:
                                        out_wire.add(key, w_next.to(self.wire_dtype))
                                    if out_gdelta is not None:
                                        # No wire file to close the loop on: against
                                        # the wire-precision w_t, as before.
                                        base_wire = (w_t.to(self.wire_dtype).to(torch.float32)
                                                     if write_wire else w_t)
                                        out_gdelta.add_quantized_int8(key, w_next - base_wire)
                                out_momentum.add(key, v_next.to(self.storage_dtype))
                                peak_bytes = max(peak_bytes, w_t.numel() * 4 * 4)
                            if out_wire is not None:
                                out_wire.close()
                            if out_gdelta is not None:
                                out_gdelta.close()
                        except BaseException:
                            if out_wire is not None:
                                out_wire.abort()
                            if out_gdelta is not None:
                                out_gdelta.abort()
                            raise
                        finally:
                            if previous is not None:
                                previous.close()
                            if held is not None:
                                held.close()
                    fresh = cur_items
                    break
                except _BadContributorsError:
                    active_pairs = [
                        pair for idx, pair in enumerate(active_pairs) if idx not in bad_indices
                    ]
                    if not active_pairs:
                        raise NonFiniteContribution(
                            f"every fresh delta for round {self.round} was non-finite "
                            f"or diverged; global model unchanged"
                        ) from None
        finally:
            for handle in deltas:
                handle.close()

        self.last_merged_clusters = [item.cluster for item in fresh]
        self.last_clipped_tensors = clipped_tensors
        if clipped_tensors:
            logger.warning(
                "round %d: clipped %d/%d tensor(s) whose outer delta norm exceeded "
                "max_outer_rel=%.3g * ||w||",
                self.round + 1, clipped_tensors, len(self.keys), max_outer_rel,
            )

        # Membership is recorded against the round the clusters actually trained
        # against, before the counter advances -- for both first_seen and last_seen, so
        # the two are comparable. A cluster that first appears in the merge producing
        # round N trained against N-1: that is the global model it saw, and recording N
        # instead would misreport every join by one round.
        for item in fresh:
            record = self.note_seen(item.cluster)
            record.rounds_contributed += 1
            record.tokens_total += item.tokens
            self.total_tokens += item.tokens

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
        step_increment = max((item.steps for item in fresh), default=0)
        if step_increment > 0:
            self.global_step += step_increment

        self.round += 1
        # Commit point. Everything above only changed this object; the record makes
        # the new round durable before any file is renamed (see `commit_path`).
        self._write_json(self.commit_path, self._meta_payload())
        self._promote()

        logger.info(
            "round %d merged from %d cluster(s) in %.1fs (peak ~%s, lr=%g, momentum=%g, "
            "global_step=%d)",
            self.round, len(fresh), time.monotonic() - started,
            _human(peak_bytes), server_learning_rate, server_momentum,
            self.global_step,
        )
        return self.round

    def _check_shapes(self, deltas: list[TensorFile], items: list[Contribution]) -> None:
        """Refuse to average tensors that do not correspond.

        Two clusters running different `model.flavor`, or the same flavor against
        different tokenizers, produce parameter sets that are the same *shape of
        object* but mean different things. Averaging them elementwise produces a
        model that trains without erroring and never converges, which is a far worse
        outcome than a startup failure.
        """
        expected = set(self.keys)
        # Shapes come from the header, so checking every key costs no reads.
        with self.open_global() as current:
            want = {key: tuple(current.spec(key)["shape"]) for key in current.keys}

        for item, delta in zip(items, deltas):
            missing = expected - set(delta.keys)
            extra = set(delta.keys) - expected
            if missing or extra:
                raise ValueError(
                    f"delta from {item.cluster!r} does not match the global model: "
                    f"{len(missing)} missing key(s) {sorted(missing)[:3]}, "
                    f"{len(extra)} unexpected {sorted(extra)[:3]}. Both clusters must "
                    f"run the same model.flavor and the same tokenizer."
                )
            for key, shape in want.items():
                got = tuple(delta.spec(key)["shape"])
                if shape != got:
                    raise ValueError(
                        f"delta from {item.cluster!r}: {key} has shape {got}, global "
                        f"has {shape} -- mismatched model.flavor or vocab size"
                    )

    # --- reporting --------------------------------------------------------

    def disk_budget(self, sites: int = 2) -> dict[str, int]:
        """Bytes needed on this volume, and what is available.

        The global model and momentum buffer are permanent; one delta per site is
        transient but all of them exist at once during a merge.
        """
        element = torch.finfo(self.storage_dtype).bits // 8 if self.storage_dtype.is_floating_point else 4
        resident = self.model_numel * element * 2          # global + momentum
        transient = self.model_numel * 2 * max(1, sites)   # deltas, bfloat16
        return {
            "resident": resident,
            "transient": transient,
            "total": resident + transient,
            "free": shutil.disk_usage(self.dir).free,
        }

    def log_disk_budget(self, sites: int = 2) -> None:
        budget = self.disk_budget(sites)
        logger.info(
            "disk budget: %s resident (global + momentum) + %s transient "
            "(%d delta) = %s, %s free",
            _human(budget["resident"]), _human(budget["transient"]), sites,
            _human(budget["total"]), _human(budget["free"]),
        )
        if budget["total"] > budget["free"]:
            logger.error(
                "NOT ENOUGH DISK: this run needs %s but only %s is free on %s. "
                "Point --state-dir and the blob store at a larger volume before "
                "starting, or the merge will fail partway through a round.",
                _human(budget["total"]), _human(budget["free"]), self.dir,
            )

    def summary(self) -> dict[str, Any]:
        return {
            "round": self.round,
            "global_step": self.global_step,
            "initialised": self.initialised,
            "tensors": len(self.keys),
            "parameters": self.model_numel,
            "total_tokens": self.total_tokens,
            "storage_dtype": dtype_name(self.storage_dtype),
            "clusters": {name: rec.to_dict() for name, rec in self.clusters.items()},
        }


def normalise(weights: list[float]) -> list[float]:
    total = sum(weights)
    if total <= 0:
        return [0.0 for _ in weights]
    return [value / total for value in weights]


def _human(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TiB"
