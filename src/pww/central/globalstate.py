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
import math
import mmap
import os
import queue
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from ..logging_utils import get_logger
from ..sparseround import advance_state, apply_rounds
from ..tensorio import TensorFile, TensorWriter, dtype_name, DTYPES
from .sparselog import SparseLog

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
    # The chunked digest of the upload, when the caller already has it (the blob
    # store records one for every upload); computed otherwise where it is needed.
    digest: str = ""
    # "<round>:<digest>" of the model the site trained from, as the site reports
    # it when it follows the model by sparse rounds. See `sparselog`.
    ref_digest: str = ""
    # Norms a site reports with a sparse upload: of this round's own delta, and of
    # the unsent remainder of earlier rounds it added to it before encoding. Only
    # read for the backlog bypass; see `backlog_shares`.
    delta_norm: float = 0.0
    carried_norm: float = 0.0


BACKLOG_MODES = ("off", "pooled", "site")
BACKLOG_CAP = 0.10
"""Default trust region of the backlog bypass: the plain step it takes on a tensor is
at most this fraction of that tensor's norm; what does not fit goes to the momentum
like the rest of the upload. Without a bound the step is eta/(1-beta) times a sparse
mean in one round. On the 0.6B model (200 inner steps a round, drift 4-11% of the
weight norm) that was 15-29% of the weight norm every round, from the first round
after the momentum warm-up on, and the merged model was damaged for as long as it
lasted; a dense momentum step there is about 9%, most of it the smooth tail.
Measured there with two sites and a remainder factor of 0.5, held-out loss against
int8 at 1.05 B tokens: bound 0.02 +0.094, 0.05 +0.024, 0.10 +0.007, 0.20 +0.007; at
2.83 B tokens 0.05 and 0.10 both ended level with int8."""
BACKLOG_MAX_SHARE = 0.95
"""Upper bound on the part of an upload treated as backlog. The norms it is worked
out from are the site's word; this keeps a wrong one from switching momentum off."""


def backlog_shares(items: list[Contribution], shares: list[float],
                   mode: str = "pooled") -> list[float]:
    """The part of each sparse upload that is backlog: work of earlier rounds that
    waited in the site's error-feedback residual, as opposed to this round's delta.

    An upload is `Q(delta + carried)`. The central node cannot tell entry by entry
    which of the two a value came from, so the split is one number per upload, from
    the two norms the site reports: `carried / (delta + carried)`. "pooled" uses one
    number for the round, from the share-weighted norms of every site that reported
    them, which is what a site reproducing the outer step needs to be told; "site"
    uses each site's own. A site that reported no norms (a dense upload, an older
    client) has share 0: all of its upload is this round's.
    """
    if mode not in BACKLOG_MODES:
        raise ValueError(f"backlog mode must be one of {BACKLOG_MODES}, got {mode!r}")
    out = [0.0] * len(items)
    if mode == "off":
        return out

    def norms(item: Contribution) -> tuple[float, float] | None:
        try:
            fresh, carried = float(item.delta_norm), float(item.carried_norm)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(fresh) and math.isfinite(carried)) or fresh <= 0.0 \
                or carried < 0.0:
            return None
        return fresh, carried

    known = [(idx, pair) for idx, pair in enumerate(map(norms, items)) if pair is not None]
    if not known:
        return out
    if mode == "site":
        for idx, (fresh, carried) in known:
            out[idx] = min(BACKLOG_MAX_SHARE, carried / (fresh + carried))
        return out
    fresh_sq = sum(shares[idx] * fresh * fresh for idx, (fresh, _) in known)
    carried_sq = sum(shares[idx] * carried * carried for idx, (_, carried) in known)
    fresh, carried = math.sqrt(fresh_sq), math.sqrt(carried_sq)
    pooled = min(BACKLOG_MAX_SHARE, carried / (fresh + carried)) if fresh > 0.0 else 0.0
    for idx, _ in known:
        out[idx] = pooled
    return out


@dataclass
class ClusterRecord:
    """What the central node remembers about a cluster across its comings and goings."""

    first_seen_round: int = 0
    last_seen_round: int = 0
    rounds_contributed: int = 0
    tokens_total: int = 0
    stale_rejected: int = 0
    # The round the cluster's last MERGED delta was computed against; -1 if none
    # has been merged. A delta that was left out (late, stale, refused) does not
    # move it, which is how the cluster learns its update was not applied.
    last_merged_base_round: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_seen_round": self.first_seen_round,
            "last_seen_round": self.last_seen_round,
            "rounds_contributed": self.rounds_contributed,
            "tokens_total": self.tokens_total,
            "stale_rejected": self.stale_rejected,
            "last_merged_base_round": self.last_merged_base_round,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClusterRecord":
        return cls(**{k: int(v) for k, v in raw.items() if k in cls.__annotations__})


class StaleContribution(ValueError):
    """A delta computed against a global model that is no longer current."""


class NonFiniteContribution(ValueError):
    """A delta contained NaN/Inf values or diverged beyond safe bounds."""


class MalformedContribution(NonFiniteContribution):
    """An upload that cannot be decoded, or does not describe the global model.

    A kind of `NonFiniteContribution` so that a caller which already treats "the
    round's deltas were unusable" as a round without a merge does the same here.
    """


class _BadContributorsError(Exception):
    """Internal control-flow signal to drop bad contributors and retry."""

    def __init__(self, indices: set[int]):
        super().__init__(f"bad contributors {sorted(indices)}")
        self.indices = set(indices)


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
        sparse_rounds: bool = False,
        sparse_compact_every: int = 8,
        sparse_compact_bytes: int = 0,
        replicated_outer: bool = False,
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
        # Cluster -> the part of its upload the last merge treated as backlog.
        self.last_backlog_shares: dict[str, float] = {}
        # What the last merge's backlog step came to; see `_merge_pass`.
        self.last_backlog_step: dict[str, float] = {}
        # Identity of THIS global state: minted once, persisted, and kept across a
        # server restart that resumes it. Standing lanes compare it to the run they
        # last trained in, so "same run, resumed" and "a new run on the same
        # --run-id" are told apart (production leaves --run-id at "pww").
        self.instance_id = uuid.uuid4().hex[:12]
        # Rounds of plain averaging over sparse uploads are recorded, not
        # computed; see `sparselog`. Off unless asked for: with it a site holds
        # the float32 model.
        # `replicated_outer`: a round with a step size, momentum or outer decay
        # is recorded as well, when every site in it reproduces the outer step
        # from the round's sparse aggregate (`sparseround.OuterStep`).
        self.sparse = SparseLog(self, enabled=sparse_rounds,
                                compact_every=sparse_compact_every,
                                compact_bytes=sparse_compact_bytes,
                                replicated_outer=replicated_outer)
        self._recover()
        self._load_meta()
        self.sparse.recover()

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
        if self.sparse.active:
            # The sites hold the float32 model, and this file is it only when
            # the log is empty; `SparseLog.base_round` says which round it is.
            return self.global_path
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
        self.sparse.load_meta(raw.get("sparse"))
        logger.info(
            "resumed global state from %s: round %d, %d tensors, %s tokens, "
            "clusters %s",
            self.dir, self.round, len(self.keys), f"{self.total_tokens:,}",
            sorted(self.clusters) or "none yet",
        )

    def _meta_payload(self) -> dict:
        payload = self._counters_payload()
        if self.sparse.enabled or self.sparse.active:
            payload["sparse"] = self.sparse.to_meta()
        return payload

    def _counters_payload(self) -> dict:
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
        self.sparse.forget()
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
        workers: int | None = None,
        memory_budget: int | None = None,
        direct_io: bool | None = None,
        backlog: str = "off",
        backlog_cap: float = BACKLOG_CAP,
    ) -> int:
        """Apply FedMom to the deltas in `contributions`; returns the new round.

        `backlog` ("off", "pooled" or "site"): with outer momentum, give the part
        of a sparse upload that is backlog a plain step of the momentum's whole
        gain instead of feeding it to the momentum, as far as that step stays
        within `backlog_cap` of each tensor's norm (0: unbounded); see `_merge_pass`.

        Streams tensor by tensor, `workers` of them at a time (default: see
        `_default_workers`), holding at most about `memory_budget` bytes of tensors
        (default: see `_default_memory`; never less than one tensor needs). `direct_io` writes
        the new files past the page cache; left None it is decided by
        `_direct_io_wanted`. `contributions` weights must already be normalised to
        sum to 1 -- see `normalise`.

        An upload that cannot be read, or does not describe this model, is left
        out and the others are merged; `MalformedContribution` if none is left.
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

        admitted = self._admit(fresh)
        deltas = [handle for _, handle in admitted]
        plan = None
        try:
            admitted = self.sparse.check_references(admitted)
            if not admitted:
                raise MalformedContribution(
                    f"no delta for round {self.round} was trained from the "
                    f"published model; global model unchanged")
            started = time.monotonic()
            active_pairs: list[tuple[Contribution, TensorFile]] = list(admitted)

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

                # Decided with the step, for the same reason. Without momentum the
                # bypass is the plain step itself, and nothing changes.
                stale_shares = None
                if backlog != "off" and float(server_momentum) != 0.0:
                    stale_shares = backlog_shares(cur_items, shares, backlog)
                    if not any(stale_shares):
                        stale_shares = None
                    else:
                        logger.info(
                            "round %d: backlog bypass (%s), part of each sparse upload "
                            "stepped plainly at gain %.3g: %s", self.round + 1, backlog,
                            float(server_learning_rate)
                            / max(1e-12, 1.0 - float(server_momentum)),
                            ", ".join(f"{item.cluster} {share:.3f}" for item, share
                                      in zip(cur_items, stale_shares)))
                self.last_backlog_shares = (
                    {} if stale_shares is None else
                    {item.cluster: share for item, share in zip(cur_items, stale_shares)})

                try:
                    # A round with a backlog bypass is always merged here: a sparse
                    # round's manifest has no way to say it.
                    if stale_shares is None and self.sparse.wants(
                            cur_items, cur_deltas, eta=float(server_learning_rate),
                            beta=float(server_momentum),
                            outer_wd=float(outer_wd_factor),
                            max_outer_rel=max_outer_rel):
                        # Plain averaging over sparse uploads: nothing is
                        # computed here, the round is its manifest.
                        plan = self.sparse.plan(
                            cur_items, cur_deltas, shares,
                            max_outer_rel=max_outer_rel,
                            max_weight_growth=max_weight_growth,
                            eta=float(server_learning_rate),
                            beta=float(server_momentum),
                            outer_wd=float(outer_wd_factor))
                        clipped_tensors, peak_bytes = plan.clipped, 0
                        fresh = cur_items
                        break
                    # A dense merge reads the base and the log and replaces both;
                    # a compaction must not be doing the same underneath it.
                    self.sparse.pause()
                    clipped_tensors, peak_bytes = self._merge_pass(
                        cur_items, cur_deltas, shares,
                        server_learning_rate=server_learning_rate,
                        server_momentum=server_momentum,
                        outer_wd_factor=outer_wd_factor,
                        max_outer_rel=max_outer_rel,
                        max_weight_growth=max_weight_growth,
                        workers=workers,
                        memory_budget=memory_budget,
                        direct_io=direct_io,
                        stale_shares=stale_shares,
                        backlog_cap=backlog_cap,
                    )
                    if stale_shares is not None:
                        took = self.last_backlog_step
                        logger.info(
                            "round %d: the backlog step is %.4f of the weight norm "
                            "(%d of %d tensor(s) held to the bound of %g)",
                            self.round + 1, took["step_rel"], took["capped"],
                            took["tensors"], backlog_cap)
                    fresh = cur_items
                    break
                except _BadContributorsError as bad:
                    # Partial outputs are gone; retry without the bad contributors.
                    active_pairs = [
                        pair for idx, pair in enumerate(active_pairs)
                        if idx not in bad.indices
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
            record.last_merged_base_round = self.round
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
        if plan is not None:
            # Commit point of a sparse round: its manifest (`SparseLog.commit`).
            self.sparse.commit(plan)
            logger.info(
                "round %d recorded as a sparse round of %d cluster(s) in %.2fs "
                "(base round %d + %d in the log, global_step=%d)",
                self.round, len(fresh), time.monotonic() - started,
                self.sparse.base_round, len(self.sparse.rounds), self.global_step)
            self.sparse.maybe_compact()
            return self.round
        with self.sparse.lock:
            self.sparse.before_dense_commit()
            # Commit point. Everything above only changed this object; the record
            # makes the new round durable before any file is renamed (see
            # `commit_path`).
            self._write_json(self.commit_path, self._meta_payload())
            self._promote()
            self.sparse.after_dense_commit()

        logger.info(
            "round %d merged from %d cluster(s) in %.1fs (peak ~%s, lr=%g, momentum=%g, "
            "global_step=%d)",
            self.round, len(fresh), time.monotonic() - started,
            _human(peak_bytes), server_learning_rate, server_momentum,
            self.global_step,
        )
        return self.round

    def _admit(self, items: list[Contribution]) -> list[tuple[Contribution, TensorFile]]:
        """Open every upload, leaving out any that cannot be merged into this model.

        An upload is written by another machine and arrives over a network. One
        that is not a tensor file, whose index does not agree with its own bytes,
        or that describes a different model used to raise out of the merge: the
        round was lost for every site, and lost again the next round for as long
        as that site kept sending it. It is refused on its own, with the reason
        logged, and the rest of the round goes ahead.
        """
        admitted: list[tuple[Contribution, TensorFile]] = []
        reasons: list[str] = []
        try:
            for item in items:
                handle = None
                try:
                    handle = TensorFile(item.path)
                    self._check_shapes([handle], [item])
                except ValueError as exc:
                    if handle is not None:
                        handle.close()
                    reasons.append(str(exc))
                    logger.error(
                        "rejecting delta from %r: %s. The rest of the round is "
                        "merged without it.", item.cluster, exc)
                    continue
                admitted.append((item, handle))
        except BaseException:
            for _, handle in admitted:
                handle.close()
            raise
        if not admitted:
            raise MalformedContribution(
                f"no delta for round {self.round} could be merged; global model "
                f"unchanged: " + "; ".join(reasons))
        return admitted

    def _merge_pass(
        self,
        items: list[Contribution],
        deltas: list[TensorFile],
        shares: list[float],
        *,
        server_learning_rate: float,
        server_momentum: float,
        outer_wd_factor: float,
        max_outer_rel: float,
        max_weight_growth: float,
        workers: int | None,
        memory_budget: int | None,
        direct_io: bool | None = None,
        stale_shares: list[float] | None = None,
        backlog_cap: float = BACKLOG_CAP,
    ) -> tuple[int, int]:
        """Write the `.next` files of one outer step. Returns (clipped, peak bytes).

        Backlog bypass (`stale_shares`, one number per contributor; see
        `backlog_shares`). A sparse upload is `Q(delta + carried)`: this round's
        delta and what earlier rounds left unsent. Under momentum every merged
        value keeps moving the model for about 1/(1-beta) rounds, so the carried
        part, which already waited in the site's residual, is delayed a second
        time, and the site trains on meanwhile against a model that has received
        neither. With F the fresh part of the weighted mean and S the backlog,

            v_next = w + eta*F;  w_next = (1+beta)*v_next - beta*v_prev
            v_next += kappa*S;   w_next += kappa*S;   kappa = eta / (1 - beta)

        the backlog moves the model at once by everything the momentum would
        eventually have given it (the sum of eta*beta^n), and the iterate with
        it, so it is not carried on. Every delta still ends up with the same
        total weight as under dense momentum, each delayed once. Tensors a site
        sends whole have no backlog. With beta = 0 this is the plain step.

        The bound (`backlog_cap`). kappa*S is a step with no memory: nothing
        averages it over rounds the way the momentum averages F, and it is
        eta/(1-beta) times a sparse mean. It is only sound while it is small
        against the weights. Per tensor, S is scaled down until
        ||kappa*S|| <= backlog_cap * ||w||, and what is taken off S is left in F,
        so no part of an upload is dropped and the total weight is unchanged: at
        a bound of 0 this is the ordinary momentum step, without one the step
        above. `last_backlog_step` says what the round's step came to.

        Nothing that is current is touched: the outputs are staged beside it and
        `merge` promotes them. Raises `_BadContributorsError` naming the
        contributors to leave out when a delta fails a check, with every staged
        file of the attempt removed.

        Each tensor is independent of the others, so `workers` of them are in
        progress at once (reads included: `TensorFile` reads are positioned), and
        each output file has a thread of its own that writes tensors in the
        model's order as they are handed over. The disk therefore works on up to
        four files while the next tensors are computed, where everything used to
        wait on one write at a time. Memory is bounded by `memory_budget`: a
        tensor is not started until the ones in progress or waiting to be written
        leave room for it.
        """
        eta, beta = float(server_learning_rate), float(server_momentum)
        if stale_shares is not None and not 0.0 <= beta < 1.0:
            raise ValueError(f"the backlog bypass needs 0 <= momentum < 1, got {beta}")
        kappa = eta / (1.0 - beta) if stale_shares is not None else 0.0
        backlog_cap = float(backlog_cap)
        if stale_shares is not None and not (math.isfinite(backlog_cap)
                                             and backlog_cap >= 0.0):
            raise ValueError(f"backlog_cap must be a number >= 0, got {backlog_cap}")
        took = {"step_sq": 0.0, "w_sq": 0.0, "capped": 0, "tensors": 0}
        wd_scale = 1.0 - min(0.25, float(outer_wd_factor)) if outer_wd_factor > 0.0 else 1.0
        write_wire = self.wire_dtype != self.storage_dtype
        write_gdelta = self.global_delta_wire
        staged = {name: self.dir / f"{name}.next"
                  for name in (GLOBAL_NAME, MOMENTUM_NAME, GLOBAL_WIRE_NAME,
                               GLOBAL_DELTA_WIRE_NAME)}
        next_round = self.round + 1
        # While the model is held as base + log, `momentum.pww` is the BASE's
        # look-ahead iterate (if it has one), not this round's: the iterate of
        # the current round comes out of the replay below.
        has_momentum = (self.momentum_path.is_file() and beta != 0.0
                        and not self.sparse.active)
        # Without momentum v_next IS w_next, so momentum.pww would be a second copy
        # of global.pww, value for value. It becomes a hard link to it instead of
        # the model being written twice.
        share_momentum = beta == 0.0

        workers = max(1, int(workers) if workers else _default_workers())
        all_threads = max(1, torch.get_num_threads())
        inner_threads = max(1, all_threads // workers)
        budget = _Budget(memory_budget if memory_budget else _default_memory())
        abort = threading.Event()
        lock = threading.Lock()
        bad: set[int] = set()
        failures: list[BaseException] = []
        clipped = [0]
        sinks: dict[str, _Sink] = {}
        readers: list[TensorFile] = []
        pool: ThreadPoolExecutor | None = None
        done = False

        try:
            current = self.open_global()
            readers.append(current)
            if direct_io is None:
                element = {GLOBAL_NAME: self.storage_dtype.itemsize,
                           MOMENTUM_NAME: 0 if share_momentum else self.storage_dtype.itemsize,
                           GLOBAL_WIRE_NAME: self.wire_dtype.itemsize if write_wire else 0,
                           GLOBAL_DELTA_WIRE_NAME: 1 if write_gdelta else 0}
                direct_io = _direct_io_wanted(current.numel() * sum(element.values()))
            if direct_io:
                # Files written past the page cache are not in it to be read from.
                current.close()
                current = TensorFile(self.global_path, direct=True)
                readers[0] = current
            previous = (TensorFile(self.momentum_path, direct=direct_io)
                        if has_momentum else None)
            if previous is not None:
                readers.append(previous)
            # The model the sites hold now; see the closed loop below.
            held = (TensorFile(self.global_wire_path, direct=direct_io)
                    if write_wire and write_gdelta and not self.sparse.active
                    and self.global_wire_path.is_file() else None)
            if held is not None:
                readers.append(held)
            # After sparse rounds the current model is the base with the log
            # applied, and it is the model the sites hold, in float32.
            replay = self.sparse.open_updates() if self.sparse.active else []
            readers.extend(replay)
            # Rounds with an outer step move the pair (model, iterate); see
            # `sparseround.advance_state`.
            replay_pair = self.sparse.active and self.sparse.outer_in_log
            base_iterate = (TensorFile(self.momentum_path, direct=direct_io)
                            if self.sparse.active and self.sparse.base_momentum else None)
            if base_iterate is not None:
                readers.append(base_iterate)
            sites_hold_global = self.sparse.active
            note_stats = self.sparse.enabled

            def open_sink(name: str, meta: dict[str, Any]) -> None:
                writer = TensorWriter(staged[name], meta=meta)
                if direct_io:
                    _write_past_page_cache(writer)
                sinks[name] = _Sink(writer, abort)

            open_sink(GLOBAL_NAME, {"round": next_round, "kind": "global"})
            if not share_momentum:
                open_sink(MOMENTUM_NAME, {"round": next_round, "kind": "momentum"})
            if write_wire:
                open_sink(GLOBAL_WIRE_NAME, {"round": next_round, "kind": "global"})
            if write_gdelta:
                open_sink(GLOBAL_DELTA_WIRE_NAME, {
                    "round": next_round, "from_round": self.round,
                    "kind": "global_delta"})

            def merge_one(key: str) -> list[tuple[str, torch.Tensor, dict | None]] | None:
                w_t = current.get(key, torch.float32)
                replayed = None
                if replay_pair:
                    shape = w_t.shape
                    ahead = (base_iterate.get(key, torch.float32).contiguous().reshape(-1)
                             if base_iterate is not None else None)
                    flat, ahead, _ = advance_state(
                        replay, key, w_t.contiguous().reshape(-1), ahead, ndim=len(shape))
                    w_t = flat.view(shape)
                    replayed = ahead.view(shape) if ahead is not None else None
                elif replay:
                    if not w_t.is_contiguous():
                        w_t = w_t.contiguous()
                    apply_rounds(replay, key, w_t.reshape(-1))

                # One accumulator for all contributors. A sparse delta is added
                # entry by entry, never built as a dense tensor of its own.
                accumulator = torch.zeros_like(w_t)
                backlog: torch.Tensor | None = None
                w_peak: float | None = None
                flagged: list[int] = []
                for idx, (share, delta) in enumerate(zip(shares, deltas)):
                    cluster = items[idx].cluster
                    try:
                        d_peak = _accumulate(delta, key, accumulator, share)
                        if (stale_shares is not None and stale_shares[idx] > 0.0
                                and math.isfinite(d_peak) and delta.is_sparse(key)):
                            if backlog is None:
                                backlog = torch.zeros_like(w_t)
                            delta.add_sparse_into(
                                key, backlog, alpha=share * stale_shares[idx])
                    except ValueError as exc:
                        flagged.append(idx)
                        logger.error(
                            "rejecting delta from %r: tensor %r cannot be decoded "
                            "(%s); global model and momentum left untouched for "
                            "this contributor", cluster, key, exc)
                        continue
                    if not math.isfinite(d_peak):
                        flagged.append(idx)
                        logger.error(
                            "rejecting delta from %r: non-finite values in "
                            "tensor %r; global model and momentum left "
                            "untouched for this contributor", cluster, key)
                    elif max_weight_growth > 0.0:
                        if w_peak is None:
                            w_peak = _peak(w_t)
                        if d_peak > max_weight_growth * max(w_peak, WEIGHT_FLOOR):
                            # Finite, and far outside anything training
                            # produces: a diverged site, a corrupted upload
                            # or a wrong model. Averaged in, it replaces
                            # the global model with garbage for good.
                            flagged.append(idx)
                            logger.error(
                                "rejecting delta from %r: tensor %r changes "
                                "by up to %.3g, more than %gx the global "
                                "model's largest weight there (%.3g); the "
                                "site diverged or its upload is corrupt",
                                cluster, key, d_peak, max_weight_growth, w_peak)
                if flagged:
                    # Abort partial outputs and retry without bad contributors.
                    with lock:
                        bad.update(flagged)
                    abort.set()
                    return None

                if max_outer_rel > 0.0:
                    w_norm = float(w_t.norm().item())
                    d_norm = float(accumulator.norm().item())
                    if w_norm > 0.0 and d_norm > max_outer_rel * w_norm:
                        accumulator.mul_((max_outer_rel * w_norm) / d_norm)
                        if backlog is not None:
                            backlog.mul_((max_outer_rel * w_norm) / d_norm)
                        with lock:
                            clipped[0] += 1

                if backlog is not None:
                    # The fresh part is what the momentum sees; the backlog is
                    # added to model and iterate below, after the step.
                    w_sq = float(w_t.double().pow(2).sum())
                    step = kappa * float(backlog.double().pow(2).sum()) ** 0.5
                    held_back = False
                    if backlog_cap > 0.0 and step > backlog_cap * w_sq ** 0.5:
                        # Only what fits jumps; the rest stays in the accumulator.
                        backlog.mul_(backlog_cap * w_sq ** 0.5 / step)
                        step = backlog_cap * w_sq ** 0.5
                        held_back = True
                    with lock:
                        took["step_sq"] += step * step
                        took["w_sq"] += w_sq
                        took["capped"] += int(held_back)
                        took["tensors"] += 1
                    accumulator.sub_(backlog)
                    backlog.mul_(kappa)
                if eta != 1.0:
                    accumulator.mul_(eta)
                v_next = accumulator.add_(w_t)

                # w_t itself is needed again only where the global delta has no
                # wire file to be taken against.
                w_t_needed = write_gdelta and held is None
                if beta == 0.0:
                    w_next = v_next
                else:
                    if previous is not None:
                        v_prev = previous.get(key, torch.float32)
                    elif replayed is not None:
                        v_prev = replayed
                    else:
                        v_prev = w_t.clone() if w_t_needed else w_t
                    w_next = v_prev.mul_(-beta).add_(v_next, alpha=1.0 + beta)
                if backlog is not None:
                    w_next.add_(backlog)
                    if v_next is not w_next:
                        v_next.add_(backlog)
                    del backlog

                # Decoupled outer weight decay on >=2D weights only
                # (automatically excludes 1D RMSNorm scales and biases).
                # Applied identically to (v_next, w_next) so outer Nesterov
                # never compounds weight decay across rounds: after R rounds
                # pure decay is (1 - outer_wd_factor)^R regardless of beta.
                if outer_wd_factor > 0.0 and w_next.ndim >= 2:
                    w_next.mul_(wd_scale)
                    if v_next is not w_next:
                        v_next.mul_(wd_scale)

                if not (_all_finite(w_next)
                        and (v_next is w_next or _all_finite(v_next))):
                    raise NonFiniteContribution(
                        f"merged tensor {key!r} became non-finite; aborting round "
                        f"{self.round} without modifying global state"
                    )

                if note_stats:
                    self.sparse.note_dense_stats(key, w_next)
                outputs: list[tuple[str, torch.Tensor, dict | None]] = [
                    (GLOBAL_NAME, w_next.to(self.storage_dtype), None)]
                if not share_momentum:
                    outputs.append((MOMENTUM_NAME, v_next.to(self.storage_dtype), None))
                if write_gdelta and write_wire and sites_hold_global:
                    # The same closed loop as below, against the float32 model the
                    # sites reached by sparse rounds: `w_t`, exactly.
                    stored, extra, sent = _quantize_int8(torch.sub(w_next, w_t))
                    outputs.append((GLOBAL_DELTA_WIRE_NAME, stored, extra))
                    outputs.append(
                        (GLOBAL_WIRE_NAME, w_t.add_(sent).to(self.wire_dtype), None))
                elif write_gdelta and write_wire and held is not None:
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
                    stored, extra, sent = _quantize_int8(torch.sub(w_next, base))
                    outputs.append((GLOBAL_DELTA_WIRE_NAME, stored, extra))
                    outputs.append(
                        (GLOBAL_WIRE_NAME, base.add_(sent).to(self.wire_dtype), None))
                else:
                    if write_wire:
                        outputs.append(
                            (GLOBAL_WIRE_NAME, w_next.to(self.wire_dtype), None))
                    if write_gdelta:
                        # No wire file to close the loop on: against
                        # the wire-precision w_t, as before.
                        base_wire = (w_t.to(self.wire_dtype).to(torch.float32)
                                     if write_wire else w_t)
                        stored, extra, _ = _quantize_int8(torch.sub(w_next, base_wire))
                        outputs.append((GLOBAL_DELTA_WIRE_NAME, stored, extra))
                return outputs

            ready: dict[int, tuple[str, list, _Ticket]] = {}
            cursor = [0]

            def run(position: int, key: str, cost: int, threads: int) -> None:
                outputs = None
                try:
                    if not abort.is_set():
                        # Per calling thread in torch, so set where the work is.
                        torch.set_num_threads(threads)
                        outputs = merge_one(key)
                except BaseException as exc:                # noqa: BLE001
                    with lock:
                        failures.append(exc)
                    abort.set()
                if outputs is None:
                    budget.release(cost)
                    return
                ticket = _Ticket(budget, cost, len(outputs))
                # Tensors finish in any order and are written in the model's.
                with lock:
                    ready[position] = (key, outputs, ticket)
                    while cursor[0] in ready:
                        name, parts, held_ticket = ready.pop(cursor[0])
                        cursor[0] += 1
                        for sink_name, tensor, extra in parts:
                            sinks[sink_name].put(name, tensor, extra, held_ticket)

            keys = current.keys
            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pww-merge")
            # torch's own loops are split so that workers x inner threads stays
            # what the process had. A tensor that is a large part of the model by
            # itself (the embedding) would then be the whole merge's pace on one
            # thread, so it gets them all.
            large = current.numel() // (4 * workers)
            for position, key in enumerate(keys):
                numel = 1
                for dim in current.spec(key)["shape"]:
                    numel *= dim
                cost = numel * 4 * (MERGE_COPIES + (1 if stale_shares is not None else 0))
                if not budget.acquire(cost, abort):
                    break
                pool.submit(run, position, key, cost,
                            all_threads if numel > large else inner_threads)
            pool.shutdown(wait=True)
            pool = None

            if bad:
                raise _BadContributorsError(bad)
            if failures:
                raise failures[0]
            for sink in sinks.values():
                sink.finish()
            for sink in sinks.values():
                sink.join()
            for sink in sinks.values():
                if sink.error is not None:
                    raise sink.error
            if cursor[0] != len(keys):
                raise RuntimeError(
                    f"merge wrote {cursor[0]} of {len(keys)} tensors and stopped")
            if share_momentum:
                _link_or_copy(staged[GLOBAL_NAME], staged[MOMENTUM_NAME])
            done = True
            self.last_backlog_step = {
                "step_rel": (took["step_sq"] / took["w_sq"]) ** 0.5 if took["w_sq"] > 0.0 else 0.0,
                "capped": took["capped"], "tensors": took["tensors"]}
            return clipped[0], budget.peak
        finally:
            if not done:
                abort.set()
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
                for sink in sinks.values():
                    sink.discard()
                for path in staged.values():
                    path.unlink(missing_ok=True)
            for reader in readers:
                reader.close()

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


# --- merge machinery ------------------------------------------------------

MERGE_COPIES = 6
"""Float32 copies of a tensor the merge may hold while it works on it: the weights,
the accumulator, the momentum, the model the sites hold, the delta to it and the
outputs on their way to disk. Sizes the memory budget; a little over the true
figure."""

DEFAULT_MERGE_MEMORY = 8 << 30
"""Least the merge allows itself for tensors in progress; see `_default_memory`."""


def _default_memory() -> int:
    """Bytes of tensors in progress at once unless `merge` is told otherwise.

    PWW_MERGE_MEMORY_GIB, or an eighth of this machine's memory and at least
    8 GiB. One tensor is always allowed whatever this says, so the real floor is
    MERGE_COPIES times the largest tensor.
    """
    try:
        chosen = float(os.environ.get("PWW_MERGE_MEMORY_GIB", "0"))
    except ValueError:
        chosen = 0.0
    if chosen > 0:
        return int(chosen * (1 << 30))
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        memory = 0
    return max(DEFAULT_MERGE_MEMORY, memory // 8)


def _default_workers() -> int:
    """Tensors merged at once: PWW_MERGE_WORKERS, or up to 4 of torch's threads."""
    try:
        chosen = int(os.environ.get("PWW_MERGE_WORKERS", "0"))
    except ValueError:
        chosen = 0
    return chosen if chosen > 0 else max(1, min(4, torch.get_num_threads()))


def _peak(tensor: torch.Tensor) -> float:
    """Largest magnitude in `tensor`; nan or inf if it holds one."""
    if tensor.numel() == 0:
        return 0.0
    low, high = tensor.aminmax()
    return max(-float(low), float(high))


def _all_finite(tensor: torch.Tensor) -> bool:
    # A sum is one cheap reduction and propagates nan and inf; the exact test
    # only runs when it trips, which also covers a finite sum overflowing.
    return bool(torch.isfinite(tensor.sum())) or bool(torch.isfinite(tensor).all())


def _accumulate(delta: TensorFile, key: str, accumulator: torch.Tensor,
                share: float) -> float:
    """`accumulator += share * delta[key]`; returns the delta's largest magnitude.

    Nothing is added when that is not finite. ValueError if the data cannot be
    decoded.
    """
    if delta.is_sparse(key):
        return delta.add_sparse_into(key, accumulator, alpha=share)
    d_t = delta.get(key, torch.float32)
    d_peak = _peak(d_t)
    if math.isfinite(d_peak):
        accumulator.add_(d_t, alpha=share)
    return d_peak


def _quantize_int8(
    difference: torch.Tensor, *, min_numel: int = 1024,
    fallback_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, dict[str, Any] | None, torch.Tensor]:
    """What `TensorWriter.add_quantized_int8` stores for `difference`, and returns.

    (tensor to store, its extra index fields, the float32 a reader decodes), the
    same values bit for bit, computed in the storage of `difference` instead of
    through five temporaries of its size. `difference` is consumed.
    """
    if difference.numel() < min_numel:
        stored = difference.to(fallback_dtype)
        return stored, None, stored.to(torch.float32)
    absmax = _peak(difference)
    if absmax > 0.0:
        scale = absmax / 127.0
        difference.div_(scale).round_().clamp_(-127, 127)
        quantized = difference.to(torch.int8)
        # + 0.0 turns the -0.0 that rounding leaves into the 0.0 an int8 decodes to.
        sent = difference.add_(0.0).mul_(scale)
    else:
        scale = 1.0
        quantized = torch.zeros(difference.shape, dtype=torch.int8)
        sent = difference.zero_()
    return quantized, {"quant": "int8_sym", "scale": scale}, sent


def _link_or_copy(source: Path, target: Path) -> None:
    """Make `target` the same file as `source`: a hard link, or a durable copy."""
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        staging = target.with_name(target.name + ".tmp")
        with open(source, "rb") as src, open(staging, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(staging, target)


def _direct_io_wanted(output_bytes: int) -> bool:
    """Whether a merge writing `output_bytes` should bypass the page cache.

    PWW_MERGE_DIRECT_IO=1 or 0 decides it. Otherwise: when the new files are more
    than a quarter of this machine's memory. Below that the page cache holds them
    and the next merge reads them back from memory, which is worth more than the
    faster write; above it the cache cannot hold a round's files anyway, and a
    buffered write of one file is limited by the cache, not the disk (measured
    0.55 GiB/s against 2.4 GiB/s direct on the same volume).
    """
    choice = os.environ.get("PWW_MERGE_DIRECT_IO", "").strip().lower()
    if choice in ("1", "true", "yes", "on"):
        return True
    if choice in ("0", "false", "no", "off"):
        return False
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return False
    return output_bytes > memory // 4


class _DirectFile:
    """A write-only file whose data goes to the disk past the page cache.

    O_DIRECT wants the memory, the length and the file offset of every write
    aligned to the device's block. Data is therefore collected in one aligned
    buffer and written a full buffer at a time; `flush` writes what is left, and
    the unaligned end of it through an ordinary descriptor. After such a flush
    everything else goes through that descriptor too, so any sequence of calls
    produces the same bytes as a plain file would.
    """

    BLOCK = 4096
    CHUNK = 16 << 20

    def __init__(self, path: Path):
        self._path = path
        self._fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o644)
        self._plain_fd: int | None = None
        self._buffer = mmap.mmap(-1, self.CHUNK)        # page-aligned
        self._view = memoryview(self._buffer)
        self._bytes = torch.frombuffer(self._buffer, dtype=torch.uint8)
        self._fill = 0
        self._position = 0
        self.closed = False

    @staticmethod
    def _pwrite(fd: int, view: memoryview, position: int) -> None:
        done = 0
        while done < len(view):
            wrote = os.pwrite(fd, view[done:], position + done)
            if wrote <= 0:
                raise OSError(f"write of {len(view)} bytes stopped at {done}")
            done += wrote

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        size = len(view)
        if self._plain_fd is not None:
            self._pwrite(self._plain_fd, view, self._position)
            self._position += size
            return size
        done = 0
        while done < size:
            take = min(size - done, self.CHUNK - self._fill)
            if take >= (1 << 16) and not view.readonly:
                # torch's copy releases the interpreter lock; a slice assignment
                # of this size would hold it against every other thread.
                self._bytes[self._fill:self._fill + take].copy_(
                    torch.frombuffer(view[done:done + take], dtype=torch.uint8))
            else:
                self._view[self._fill:self._fill + take] = view[done:done + take]
            self._fill += take
            done += take
            if self._fill == self.CHUNK:
                self._pwrite(self._fd, self._view, self._position)
                self._position += self.CHUNK
                self._fill = 0
        return size

    def flush(self) -> None:
        if self._plain_fd is not None or self._fill == 0:
            return
        whole = self._fill - self._fill % self.BLOCK
        if whole:
            self._pwrite(self._fd, self._view[:whole], self._position)
            self._position += whole
        if whole < self._fill:
            self._plain_fd = os.open(self._path, os.O_WRONLY)
            self._pwrite(self._plain_fd, self._view[whole:self._fill], self._position)
            self._position += self._fill - whole
        self._fill = 0

    def fileno(self) -> int:
        return self._fd

    def close(self) -> None:
        """Close the file. Does not flush: unwritten data is dropped, as wanted
        when a writer is abandoned; a writer that completes flushes first."""
        if self.closed:
            return
        self.closed = True
        for fd in (self._fd, self._plain_fd):
            if fd is not None:
                os.close(fd)
        self._bytes = None
        self._view.release()
        try:
            self._buffer.close()
        except BufferError:
            pass                                   # freed with the last reference


def _write_past_page_cache(writer: TensorWriter) -> bool:
    """Put a `_DirectFile` under a writer that has not been given a tensor yet.

    False, with the writer left as it was, where the volume has no O_DIRECT
    (tmpfs) or the writer is not laid out as expected.
    """
    handle = getattr(writer, "_handle", None)
    staging = getattr(writer, "_staging_path", None)
    if handle is None or staging is None or getattr(writer, "_offset", None) != 0:
        return False
    try:
        handle.flush()
        prefix = Path(staging).read_bytes()        # the file's opening marker
        direct = _DirectFile(Path(staging))
    except OSError:
        return False
    handle.close()
    direct.write(prefix)
    writer._handle = direct
    return True


class _Budget:
    """Bytes of tensors the merge may hold at once."""

    def __init__(self, limit: int):
        self.limit = int(limit)
        self.used = 0
        self.peak = 0
        self._changed = threading.Condition()

    def acquire(self, cost: int, abort: threading.Event) -> bool:
        """Wait for room for `cost` bytes. False if the merge was abandoned."""
        with self._changed:
            # A tensor larger than the whole budget still has to be merged: it
            # goes ahead alone.
            while self.used > 0 and self.used + cost > self.limit:
                if abort.is_set():
                    return False
                self._changed.wait(0.2)
            if abort.is_set():
                return False
            self.used += cost
            self.peak = max(self.peak, self.used)
            return True

    def release(self, cost: int) -> None:
        with self._changed:
            self.used -= cost
            self._changed.notify_all()


class _Ticket:
    """Returns a tensor's share of the budget once all its outputs are written."""

    def __init__(self, budget: _Budget, cost: int, parts: int):
        self._budget, self._cost, self._left = budget, cost, parts
        self._lock = threading.Lock()

    def done(self) -> None:
        with self._lock:
            self._left -= 1
            finished = self._left == 0
        if finished:
            self._budget.release(self._cost)


class _Sink:
    """One output file, and the thread that writes it in the order it is handed."""

    _CLOSE, _DISCARD = object(), object()

    def __init__(self, writer: TensorWriter, abort: threading.Event):
        self.writer = writer
        self.error: BaseException | None = None
        self._abort = abort
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._ended = False
        self._thread = threading.Thread(
            target=self._run, name=f"pww-write-{writer.path.name}", daemon=True)
        self._thread.start()

    def put(self, key: str, tensor: torch.Tensor, extra: dict | None,
            ticket: _Ticket) -> None:
        self._queue.put((key, tensor, extra, ticket))

    def _run(self) -> None:
        torch.set_num_threads(1)
        while True:
            item = self._queue.get()
            if item is self._CLOSE or item is self._DISCARD:
                try:
                    if item is self._CLOSE and self.error is None \
                            and not self._abort.is_set():
                        self.writer.close()             # flush, fsync, rename
                    else:
                        self.writer.abort()
                except BaseException as exc:            # noqa: BLE001
                    self.error = self.error or exc
                    self._abort.set()
                    self.writer.abort()
                return
            key, tensor, extra, ticket = item
            try:
                if self.error is None and not self._abort.is_set():
                    self.writer.add(key, tensor, extra=extra)
            except BaseException as exc:                # noqa: BLE001
                self.error = exc
                self._abort.set()
            finally:
                del item, tensor
                ticket.done()

    def finish(self) -> None:
        """Ask for the file to be completed; `join` waits for it."""
        if not self._ended:
            self._ended = True
            self._queue.put(self._CLOSE)

    def join(self) -> None:
        self._thread.join()

    def discard(self) -> None:
        """Stop, and leave no file behind."""
        if not self._ended:
            self._ended = True
            self._queue.put(self._DISCARD)
        self._thread.join()
        self.writer.abort()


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
