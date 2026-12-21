"""The global model as a base file plus a log of sparse rounds.

A dense merge rewrites every state file: 7 bytes a parameter written and as much
read, whatever the round changed. A round of plain averaging over sparse uploads
changes a few percent of the entries, and is fully described by the uploads
themselves and a page of JSON. So such a round is not computed here at all. It is
*recorded*:

    <state>/global.pww                 the base: the model at round B (its own
                                       `round`), any float dtype, never modified
    <state>/sparse-log/r<N>.json       the manifest of round N, for B < N <= round
    <state>/sparse-log/r<N>-<c>.pww    cluster c's upload for it (a hard link)

and the model at the current round is the base with the log applied in order
(`pww.sparseround.RoundUpdate.apply`). Sites follow by applying the same
manifests to their own copy; a site that joins downloads the base and the log.

Crash consistency
-----------------
A round exists if and only if its manifest is in place under its final name. The
uploads are linked first, the manifest is written, fsynced and renamed, and only
then is meta.json brought up to date -- from the copy of the metadata the manifest
carries, so a process killed in between finishes the job when it starts again
(`recover`). Nothing a round does modifies a file that an earlier round, or the
base, depends on, so there is no state to roll back and replaying is idempotent.

Compaction
----------
The log is folded into a new base (`compact`) every `compact_every` rounds or
`compact_bytes` of uploads, on a thread of its own: it reads the base and the log
as they were when it started, writes `global.pww.compact`, and replaces the base
with one rename, under the lock a merge also takes. Rounds committed meanwhile
are simply still in the log afterwards. A dense merge needs the files to hold
still, so it stops a compaction in progress first (`pause`), and a compaction
that finds the state changed under it discards its work. Left by a crash, a
complete `global.pww.compact` is promoted at the next start and a partial one is
removed with the other `*.tmp` files.

Compaction is also where the central node learns the digest of its own model
(`pww.sparseround.tensor_digest`), for every round it folds in. Sites report the
digest of the copy they trained from with every result; a site whose digest
differs from the central node's, or from the other sites' when the central node
has not computed that round yet, is left out of the merge and told to download
the model again.

Dense rounds in between
-----------------------
A round with momentum, outer weight decay or a dense upload goes through
`GlobalState._merge_pass` as before, reading the base through the log, and leaves
an empty log. The momentum buffer is not kept across sparse rounds: such a round
has beta = 0, for which v is w, so a later round with momentum starts from
v_prev = the model after the last sparse round -- exactly what a dense round with
beta = 0 leaves in momentum.pww.

Rounds with an outer step (`replicated_outer`)
---------------------------------------------
With `replicated_outer` a round with a step size, outer momentum or outer weight
decay is recorded too, when every cluster in it keeps the outer step's state
(`fedproto.SPARSE_OUTER_OK`). Its manifest carries the step
(`sparseround.OuterStep`) and the state is then a pair: the model, and the
look-ahead iterate v of the Nesterov step. The pair after a round is
`sparseround.advance_state` of the pair before it -- the one function this node
uses to fold and replay such rounds and the sites use on their shards, so both
hold the same bits without the model, which momentum changes at every entry,
being sent.

    <state>/momentum.pww               the iterate at round B, present only while
                                       it is a tensor of its own: after a round
                                       without momentum v is the model and no
                                       file is kept

The base says which (`momentum` in its own metadata, written with it), so the
two files are never read as a pair they are not: a compaction renames the
iterate first and the base second, and a process killed in between finds a
complete `global.pww.compact` and finishes. A site that joins, or is told to
rebuild, downloads the base and, when the base has one, its iterate, and
replays the log; a site already following needs neither.

While the log is in use the sites hold the float32 model, not the bfloat16 wire
copy. Entering that state from a dense round, the wire copy -- what every site
holds at that moment -- becomes the base: the central node gives up the part of
its float32 master the sites never received (at most half an int8 step and half
a bfloat16 ulp per weight) instead of sending 4 bytes a parameter to every site.
Leaving it, the int8 delta of the dense round is taken against the float32 model
the sites hold, so they follow it as they follow any other.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from .. import sparseround
from ..logging_utils import get_logger
from ..sparseround import RoundUpdate, SparseRoundError
from ..tensorio import TensorFile, TensorWriter

logger = get_logger("pww.central.sparselog")

LOG_DIR = "sparse-log"
COMPACT_NAME = "global.pww.compact"
COMPACT_MOMENTUM_NAME = "momentum.pww.compact"
ADOPT_NAME = "global.pww.adopt"
BASE_RECORD = "base.json"
DIGEST_RECORD = "digests.json"
_MANIFEST = re.compile(r"^r(\d+)\.json$")
_UPLOAD = re.compile(r"^r(\d+)-(.+)\.pww$")
# Model digests remembered, newest first to go.
DIGESTS_KEPT = 64


class _Stopped(Exception):
    """A compaction was asked to stop."""


@dataclass
class SparsePlan:
    """A sparse round that has passed every check and is ready to be recorded."""

    sites: list[dict[str, Any]]
    sources: dict[str, Path]
    scales: dict[str, float] = field(default_factory=dict)
    clipped: int = 0
    adopt_wire: bool = False
    # None for plain averaging; see `sparseround.OuterStep`.
    outer: Any = None
    # The first round of a log whose base has a look-ahead iterate of its own
    # (the dense round before it had momentum).
    momentum_entry: bool = False


@dataclass
class _Snapshot:
    generation: int
    base_round: int
    target: int
    rounds: list[int]
    base_digests: dict[str, int] | None
    base_momentum: bool = False
    momentum_digests: dict[str, int] | None = None


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _link_or_copy(source: Path, target: Path) -> None:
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


class SparseLog:
    """The log of sparse rounds on top of `state`'s global model. See the module."""

    def __init__(self, state: Any, *, enabled: bool = False, compact_every: int = 8,
                 compact_bytes: int = 0, replicated_outer: bool = False):
        self.state = state
        self.enabled = bool(enabled)
        # Rounds with an outer step are recorded as well, for sites that
        # reproduce it; see the module docstring.
        self.replicated = bool(replicated_outer) and self.enabled
        # The base round's look-ahead iterate is `state.momentum_path`; False
        # when it is the base itself.
        self.base_momentum = False
        self.momentum_entry = False
        self.base_momentum_digests: dict[str, int] | None = None
        # Per round whose iterate is a tensor of its own: the digest of the pair.
        self.state_digests: dict[int, str] = {}
        self.outer_capable: set[str] = set()
        self.compact_every = max(0, int(compact_every))
        self.compact_bytes = max(0, int(compact_bytes))
        self.dir = Path(state.dir) / LOG_DIR
        self.lock = threading.RLock()
        # Sites hold the float32 model (base + log), not the wire copy.
        self.active = False
        # First round of the unbroken run of sparse rounds the log belongs to.
        self.since = 0
        self.base_round = 0
        self.rounds: dict[int, tuple[dict[str, Any], bytes]] = {}
        self.last_id = ""
        self.digests: dict[int, str] = {}
        self.base_digests: dict[str, int] | None = None
        # Per tensor (norm, largest magnitude) of a recent model: what a clip and
        # the divergence check compare an update with. A few rounds old at most.
        self.stats: dict[str, tuple[float, float]] = {}
        self._dense_stats: dict[str, tuple[float, float]] = {}
        self.capable: set[str] = set()
        self.resync: set[str] = set()
        self.reported: dict[int, dict[str, str]] = {}
        self.generation = 0
        self.on_compacted: Callable[[int], None] | None = None
        self.last_compaction: dict[str, Any] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # --- metadata ---------------------------------------------------------

    def to_meta(self) -> dict[str, Any]:
        meta = {"active": self.active, "since": self.since,
                "capable": sorted(self.capable), "resync": sorted(self.resync)}
        if self.replicated or self.momentum_entry:
            meta["outer_capable"] = sorted(self.outer_capable)
            meta["momentum_entry"] = bool(self.momentum_entry)
        return meta

    def load_meta(self, raw: Any) -> None:
        raw = raw if isinstance(raw, dict) else {}
        self.active = bool(raw.get("active", False))
        self.since = int(raw.get("since", 0))
        self.capable = {str(name) for name in raw.get("capable", ())}
        self.resync = {str(name) for name in raw.get("resync", ())}
        self.outer_capable = {str(name) for name in raw.get("outer_capable", ())}
        self.momentum_entry = bool(raw.get("momentum_entry", False))

    def momentum_at(self, round_index: int) -> bool:
        """Whether the look-ahead iterate of `round_index` (the base round or a
        round of the log) is a tensor of its own."""
        entry = self.rounds.get(int(round_index))
        if entry is None:
            return self.base_momentum
        outer = entry[0].get("outer")
        return outer is not None and outer["beta"] != 0.0

    @property
    def outer_in_log(self) -> bool:
        """Whether following the log from the base takes the outer-step state."""
        return self.base_momentum or any(
            manifest.get("outer") is not None for manifest, _ in self.rounds.values())

    def manifest_path(self, round_index: int) -> Path:
        return self.dir / f"r{int(round_index)}.json"

    def upload_path(self, round_index: int, cluster: str) -> Path:
        return self.dir / f"r{int(round_index)}-{cluster}.pww"

    @property
    def log_bytes(self) -> int:
        return sum(site["size"] for manifest, _ in self.rounds.values()
                   for site in manifest["sites"])

    def latest_digest(self) -> tuple[int, str] | None:
        if not self.digests:
            return None
        newest = max(self.digests)
        return newest, self.digests[newest]

    # --- start-up -----------------------------------------------------------

    def _base_round_on_disk(self) -> int:
        try:
            with TensorFile(self.state.global_path) as base:
                return int(base.meta.get("round", self.state.round))
        except (OSError, ValueError, TypeError):
            return int(self.state.round)

    @staticmethod
    def _file_round(path: Path) -> int | None:
        try:
            with TensorFile(path) as handle:
                return int(handle.meta["round"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _base_momentum_on_disk(self, base_round: int) -> bool:
        """Whether the base on disk has a look-ahead iterate of its own.

        A base a compaction wrote says so itself. One that does not is the
        base the log started from, for which the first round's record holds
        the answer (`momentum_entry`). Either way the file must then be there
        and be of the base's round: the pair is the state, and the model
        without its iterate is another state.

        Asked of the files, not of `replicated`: a server started without the
        flag over a state that holds such rounds still reads that state as
        what it is, and only stops recording new ones.
        """
        if not self.active:
            return False
        try:
            with TensorFile(self.state.global_path) as base:
                marked = base.meta.get("momentum")
        except (OSError, ValueError):
            marked = None
        wanted = bool(self.momentum_entry if marked is None else marked)
        if wanted and self._file_round(self.state.momentum_path) != base_round:
            raise RuntimeError(
                f"{self.state.dir}: the base of round {base_round} has an outer-step "
                f"iterate of its own and {self.state.momentum_path.name} is not it "
                f"(round {self._file_round(self.state.momentum_path)}). Restore the "
                f"directory from a backup, or start with --fresh-model to begin a "
                f"new run knowingly.")
        return wanted

    def recover(self) -> None:
        """Bring memory and disk to one consistent round after a restart.

        Called once the dense commit record has been dealt with and meta.json is
        loaded. Finishes a sparse round whose manifest is in place but whose
        metadata is not, promotes a complete compaction, and removes whatever
        belongs to neither the log nor a round in progress.
        """
        state = self.state
        compact = state.dir / COMPACT_NAME
        (state.dir / ADOPT_NAME).unlink(missing_ok=True)
        if not state.global_path.is_file():
            compact.unlink(missing_ok=True)
            self._sweep(keep=set())
            return

        found: dict[int, tuple[dict[str, Any], bytes]] = {}
        if self.dir.is_dir():
            for entry in self.dir.iterdir():
                match = _MANIFEST.match(entry.name)
                if not match:
                    continue
                try:
                    raw = entry.read_bytes()
                    manifest = sparseround.parse_manifest(raw)
                    if manifest["round"] != int(match.group(1)):
                        raise SparseRoundError("round does not match its name")
                    found[manifest["round"]] = (manifest, raw)
                except (OSError, SparseRoundError) as exc:
                    logger.warning("ignoring %s: %s", entry, exc)

        # A manifest one round ahead of meta.json: the round was committed and the
        # process stopped before the metadata followed.
        while state.round + 1 in found:
            manifest, raw = found[state.round + 1]
            meta = (manifest.get("server") or {}).get("meta")
            if not isinstance(meta, dict) or meta.get("round") != state.round + 1 \
                    or manifest["instance"] != state.instance_id:
                break
            logger.warning(
                "a previous server stopped after committing sparse round %d and "
                "before recording it; finishing that round from its manifest",
                state.round + 1)
            self._finish_commit(manifest)
            state._load_meta()

        base_round = self._base_round_on_disk()
        compact_momentum = state.dir / COMPACT_MOMENTUM_NAME
        if compact.is_file():
            with_momentum = False
            try:
                with TensorFile(compact) as staged:
                    folded = int(staged.meta["round"])
                    with_momentum = bool(staged.meta.get("momentum", False))
            except (OSError, ValueError, KeyError, TypeError):
                folded = -1
            usable = (self.active and base_round < folded <= state.round
                      and all(n in found for n in range(base_round + 1, folded + 1)))
            if usable and with_momentum:
                # The iterate goes into place before the base does: it is
                # either still staged, whole, or already there.
                usable = folded in (self._file_round(compact_momentum),
                                    self._file_round(state.momentum_path))
            if usable:
                logger.warning(
                    "a previous server stopped while replacing the base with the "
                    "model of round %d; finishing that", folded)
                if with_momentum and self._file_round(compact_momentum) == folded:
                    os.replace(compact_momentum, state.momentum_path)
                os.replace(compact, state.global_path)
                _fsync_dir(state.dir)
                base_round = folded
            else:
                compact.unlink(missing_ok=True)
        compact_momentum.unlink(missing_ok=True)
        self.base_momentum = self._base_momentum_on_disk(base_round)

        self.base_round = base_round
        self.rounds = {}
        if self.active:
            missing = [n for n in range(base_round + 1, state.round + 1) if n not in found]
            for n in range(base_round + 1, state.round + 1):
                if n in found:
                    for site in found[n][0]["sites"]:
                        if not self.upload_path(n, site["cluster"]).is_file():
                            missing.append(n)
            if missing:
                raise RuntimeError(
                    f"{state.dir}: the global model is at round {state.round} as a "
                    f"base of round {base_round} plus sparse rounds, and the record "
                    f"of round(s) {sorted(set(missing))} is not in {self.dir}. "
                    f"Restore the directory from a backup, or start with "
                    f"--fresh-model to begin a new run knowingly.")
            self.rounds = {n: found[n] for n in range(base_round + 1, state.round + 1)}
        elif base_round != state.round and found:
            logger.warning("discarding %d sparse-round record(s) that no round uses",
                           len(found))
        self.last_id = (sparseround.manifest_id(self.rounds[state.round][1])
                        if state.round in self.rounds else "")
        if not self.last_id and state.round in found and self.active:
            self.last_id = sparseround.manifest_id(found[state.round][1])
        self._sweep(keep=set(self.rounds))
        self._load_records()
        if self.active:
            for stale in (state.global_wire_path, state.global_delta_path):
                stale.unlink(missing_ok=True)
            if not self.base_momentum:
                state.momentum_path.unlink(missing_ok=True)

    def _sweep(self, keep: set[int]) -> None:
        """Remove every file of the log directory that is not of a round in `keep`."""
        if not self.dir.is_dir():
            return
        for entry in self.dir.iterdir():
            match = _MANIFEST.match(entry.name) or _UPLOAD.match(entry.name)
            if entry.name in (BASE_RECORD, DIGEST_RECORD):
                continue
            if match and int(match.group(1)) in keep:
                continue
            try:
                entry.unlink()
            except OSError:
                pass

    def _load_records(self) -> None:
        self.base_digests = None
        self.base_momentum_digests = None
        try:
            raw = json.loads((self.dir / BASE_RECORD).read_text())
            if int(raw["round"]) == self.base_round and self.active:
                self.base_digests = {str(k): int(v) for k, v in raw["digests"].items()}
                self.stats = {str(k): (float(v[0]), float(v[1]))
                              for k, v in raw.get("stats", {}).items()}
                held = raw.get("momentum_digests")
                self.base_momentum_digests = None if held is None else {
                    str(k): int(v) for k, v in held.items()}
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass
        try:
            raw = json.loads((self.dir / DIGEST_RECORD).read_text())
            if raw.get("instance") == self.state.instance_id:
                self.digests = {int(k): str(v) for k, v in raw["digests"].items()
                                if int(k) <= self.state.round}
                self.state_digests = {
                    int(k): str(v) for k, v in raw.get("state_digests", {}).items()
                    if int(k) <= self.state.round}
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _save_digests(self) -> None:
        kept = dict(sorted(self.digests.items())[-DIGESTS_KEPT:])
        self.digests = kept
        self.state_digests = {k: v for k, v in self.state_digests.items() if k in kept}
        self.dir.mkdir(exist_ok=True)
        record = {"instance": self.state.instance_id,
                  "digests": {str(k): v for k, v in kept.items()}}
        if self.state_digests:
            record["state_digests"] = {str(k): v for k, v in self.state_digests.items()}
        self.state._write_json(self.dir / DIGEST_RECORD, record)

    def forget(self) -> None:
        """A new model replaces everything (`initialise_from_file`)."""
        self.pause()
        with self.lock:
            self.generation += 1
            self.active = False
            self.since = 0
            self.rounds = {}
            self.last_id = ""
            self.digests = {}
            self.state_digests = {}
            self.base_digests = None
            self.base_momentum_digests = None
            self.base_momentum = self.momentum_entry = False
            self.stats = {}
            self.reported = {}
            self.resync = set()
            self.base_round = 0
            (self.state.dir / COMPACT_NAME).unlink(missing_ok=True)
            (self.state.dir / COMPACT_MOMENTUM_NAME).unlink(missing_ok=True)
            if self.dir.is_dir():
                shutil.rmtree(self.dir, ignore_errors=True)

    # --- what the sites say they hold ---------------------------------------

    def check_references(self, admitted: list[tuple[Any, TensorFile]]
                         ) -> list[tuple[Any, TensorFile]]:
        """Leave out every upload computed from a model that is not the published one.

        Each site says which digest its copy had for the round it trained from.
        Compared with the central node's own digest of that round when it has one;
        otherwise the sites are compared with each other, and if they differ the
        log is folded now to find out which of them is right. A site left out is
        told to download the model again with its next round.
        """
        if not self.active:
            return admitted
        current = self.state.round
        claims = {}
        for item, _ in admitted:
            claim = str(getattr(item, "ref_digest", "") or "")
            round_text, _, value = claim.partition(":")
            if value and round_text == str(current):
                claims[item.cluster] = value
        if not claims:
            return admitted
        expected = self.digests.get(current)
        if expected is None:
            # Kept, to be compared when a compaction has computed this round.
            self.reported.setdefault(current, {}).update(claims)
            for old in [r for r in self.reported if r < current - DIGESTS_KEPT]:
                del self.reported[old]
        if expected is None and len(set(claims.values())) > 1:
            logger.error(
                "round %d: the sites report different digests for the model they "
                "trained from (%s); computing the central node's to decide",
                current, claims)
            self.compact(wait=True)
            expected = self.digests.get(current)
        if expected is None:
            return admitted
        self.reported.pop(current, None)
        kept = []
        # A site that keeps the outer step's state reports the digest of the
        # pair; one that holds the model alone, the model's.
        accepted = (expected, self.state_digests.get(current, expected))
        for item, handle in admitted:
            claim = claims.get(item.cluster)
            if claim is not None and claim not in accepted:
                logger.error(
                    "rejecting delta from %r: it was trained from a model with "
                    "digest %s, the global model of round %d has %s. The site is "
                    "told to download the model again.",
                    item.cluster, claim, current, expected)
                self.resync.add(item.cluster)
                handle.close()
                continue
            kept.append((item, handle))
        return kept

    def _settle_reports(self) -> None:
        """Compare what sites reported earlier with digests computed since."""
        for round_index, claims in self.reported.items():
            expected = self.digests.get(round_index)
            if expected is None:
                continue
            for cluster, claim in claims.items():
                if claim not in (expected, self.state_digests.get(round_index, expected)) \
                        and cluster not in self.resync:
                    logger.error(
                        "site %r trained round %d from a model with digest %s, the "
                        "global model had %s; it is told to download the model again",
                        cluster, round_index, claim, expected)
                    self.resync.add(cluster)
        for round_index in [r for r in self.reported if r in self.digests]:
            del self.reported[round_index]

    def take_resync(self, cluster: str) -> bool:
        """Whether `cluster` is to be told to rebuild its copy; asked once."""
        if cluster in self.resync:
            self.resync.discard(cluster)
            return True
        return False

    # --- deciding and planning a round --------------------------------------

    def wants(self, items: list[Any], deltas: list[TensorFile], *, eta: float,
              beta: float, outer_wd: float, max_outer_rel: float) -> bool:
        """Whether this merge can be recorded as a sparse round."""
        plain = eta == 1.0 and beta == 0.0 and outer_wd == 0.0
        if not self.enabled or not (plain or self.replicated):
            return False
        if not plain:
            # Recorded only if every site in the round can reproduce the step,
            # and the step is one a manifest may carry.
            without = sorted(item.cluster for item in items
                             if item.cluster not in self.outer_capable)
            if without:
                logger.info("round %d is merged densely: %s do(es) not keep the "
                            "outer step's state", self.state.round + 1, without)
                return False
            if not (0.0 < eta <= 16.0 and 0.0 <= beta < 1.0 and outer_wd >= 0.0):
                return False
        state = self.state
        if state.storage_dtype != torch.float32:
            return False
        if not self.active and self.base_round != state.round:
            return False
        names = [item.cluster for item in items]
        if len(set(names)) != len(names) or not all(
                sparseround._CLUSTER.match(name) for name in names):
            return False
        with state.open_global() as current:
            shapes = sparseround.model_shapes(current)
        for item, delta in zip(items, deltas):
            problem = sparseround.site_file_problem(delta, shapes)
            if problem:
                logger.info("round %d is merged densely: upload of %r: %s",
                            state.round + 1, item.cluster, problem)
                return False
        if max_outer_rel > 0.0 and not all(key in self.stats for key in shapes):
            logger.info("round %d is merged densely: no tensor norms yet for the "
                        "outer clip", state.round + 1)
            return False
        return True

    def plan(self, items: list[Any], deltas: list[TensorFile], shares: list[float], *,
             max_outer_rel: float, max_weight_growth: float, eta: float = 1.0,
             beta: float = 0.0, outer_wd: float = 0.0) -> SparsePlan:
        """Check the uploads of a sparse round and work out what its manifest says.

        Reads the index of every upload and the tensors sent dense (norm gains);
        the sparse payload is read only for an outer clip, or to validate indices
        when a block is shorter than 256. Raises the merge's `_BadContributorsError`
        naming the uploads to leave out.
        """
        from . import globalstate as gs

        state = self.state
        with state.open_global() as current:
            shapes = sparseround.model_shapes(current)
        flagged: set[int] = set()
        for idx, (item, delta) in enumerate(zip(items, deltas)):
            for key in shapes:
                try:
                    if delta.is_sparse(key):
                        spec = delta.sparse_spec(key)
                        peak = max(spec.lo, spec.hi)
                        sparseround.check_site_payload(delta, key)
                    else:
                        peak = gs._peak(delta.get(key, torch.float32))
                except ValueError as exc:
                    logger.error(
                        "rejecting delta from %r: tensor %r cannot be decoded (%s)",
                        item.cluster, key, exc)
                    flagged.add(idx)
                    break
                if not math.isfinite(peak):
                    logger.error("rejecting delta from %r: non-finite values in "
                                 "tensor %r", item.cluster, key)
                    flagged.add(idx)
                    break
                if max_weight_growth > 0.0:
                    known = self.stats.get(key, (0.0, 0.0))[1]
                    if peak > max_weight_growth * max(known, gs.WEIGHT_FLOOR):
                        logger.error(
                            "rejecting delta from %r: tensor %r changes by up to "
                            "%.3g, more than %gx the global model's largest weight "
                            "there (%.3g); the site diverged or its upload is "
                            "corrupt", item.cluster, key, peak, max_weight_growth,
                            known)
                        flagged.add(idx)
                        break
        if flagged:
            raise gs._BadContributorsError(flagged)

        sites = []
        sources: dict[str, Path] = {}
        for item, share in zip(items, shares):
            path = Path(item.path)
            digest = str(getattr(item, "digest", "") or "") \
                or sparseround.upload_digest(path)
            sites.append({"cluster": item.cluster, "weight": float(share),
                          "tokens": int(item.tokens), "steps": int(item.steps),
                          "digest": digest, "size": path.stat().st_size})
            sources[item.cluster] = path
        plan = SparsePlan(sites=sites, sources=sources)
        plan.adopt_wire = (not self.active
                           and state.wire_dtype != state.storage_dtype
                           and state.global_wire_path.is_file())
        # The decay as the dense merge takes it: at most a quarter a round.
        step = sparseround.OuterStep(
            eta, beta, 1.0 - min(0.25, outer_wd) if outer_wd > 0.0 else 1.0)
        plan.outer = None if step.plain else step
        plan.momentum_entry = not self.active and self._dense_momentum()

        if max_outer_rel > 0.0:
            probe = sparseround.build_manifest(
                round_index=state.round + 1, instance=state.instance_id, prev="",
                sites=sites)
            with RoundUpdate(probe, sources) as update:
                def factor(key: str) -> float:
                    torch.set_num_threads(1)
                    numel = 1
                    for dim in shapes[key]:
                        numel *= dim
                    w_norm = self.stats[key][0]
                    d_norm = math.sqrt(update.aggregate_sumsq(key, numel))
                    if w_norm > 0.0 and d_norm > max_outer_rel * w_norm:
                        return (max_outer_rel * w_norm) / d_norm
                    return 1.0

                with ThreadPoolExecutor(max_workers=sparseround.default_workers()) as pool:
                    factors = dict(zip(shapes, pool.map(factor, list(shapes))))
            plan.scales = {key: value for key, value in factors.items() if value < 1.0}
            plan.clipped = len(plan.scales)
        return plan

    def _dense_momentum(self) -> bool:
        """Whether the dense round the log starts from left a look-ahead iterate
        that is not the model: a momentum file of this round that is not the
        model's own file under a second name (which it is after a round with
        beta = 0)."""
        state = self.state
        if not self.replicated or self._file_round(state.momentum_path) != state.round:
            return False
        try:
            return not os.path.samefile(state.momentum_path, state.global_path)
        except OSError:
            return False

    # --- recording a round ---------------------------------------------------

    def commit(self, plan: SparsePlan) -> None:
        """Make the planned round durable. `state.round` is already the new round."""
        state = self.state
        number = state.round
        with self.lock:
            was = (self.active, self.since)
            momentum_was = (self.base_momentum, self.momentum_entry)
            self.active = True
            if not was[0]:
                self.since = number
                self.digests = {}
                self.state_digests = {}
                self.base_digests = None
                self.base_momentum_digests = None
                self.base_momentum = self.momentum_entry = bool(plan.momentum_entry)
            try:
                self.dir.mkdir(exist_ok=True)
                for cluster, source in plan.sources.items():
                    _link_or_copy(source, self.upload_path(number, cluster))
                server = {"meta": state._meta_payload(),
                          "adopt_wire": bool(plan.adopt_wire)}
                if self.base_momentum:
                    # `momentum.pww` is the base's iterate and stays.
                    server["keep_momentum"] = True
                manifest = sparseround.build_manifest(
                    round_index=number, instance=state.instance_id, prev=self.last_id,
                    sites=plan.sites, scales=plan.scales, server=server,
                    outer=plan.outer)
                raw = sparseround.encode_manifest(manifest)
                target = self.manifest_path(number)
                staging = target.with_name(target.name + ".tmp")
                with open(staging, "wb") as handle:
                    handle.write(raw)
                    handle.flush()
                    os.fsync(handle.fileno())
                _fsync_dir(self.dir)
                # The commit point: from this rename on the round exists.
                os.replace(staging, target)
                _fsync_dir(self.dir)
            except BaseException:
                self.active, self.since = was
                self.base_momentum, self.momentum_entry = momentum_was
                raise
            self.rounds[number] = (manifest, raw)
            self.last_id = sparseround.manifest_id(raw)
            self._finish_commit(manifest)

    def _finish_commit(self, manifest: dict[str, Any]) -> None:
        """Everything after the commit point. Idempotent: `recover` repeats it."""
        state = self.state
        server = manifest.get("server") or {}
        wire = state.global_wire_path
        if server.get("adopt_wire") and wire.is_file() and not (
                state.global_path.is_file() and os.path.samefile(wire, state.global_path)):
            staged = state.dir / ADOPT_NAME
            staged.unlink(missing_ok=True)
            os.link(wire, staged)
            os.replace(staged, state.global_path)
            _fsync_dir(state.dir)
        state._keep_previous_meta()
        state._write_json(state.meta_path, server["meta"])
        # Copies of a model the sites no longer hold. The momentum buffer of a
        # round without momentum is the model itself; see the module docstring.
        for stale in (wire, state.global_delta_path):
            stale.unlink(missing_ok=True)
        if not server.get("keep_momentum"):
            state.momentum_path.unlink(missing_ok=True)

    def note_dense_stats(self, key: str, tensor: torch.Tensor) -> None:
        self._dense_stats[key] = (float(tensor.norm()), _peak(tensor))

    def before_dense_commit(self) -> None:
        """Called with the lock held, before a dense merge's commit record."""
        self.generation += 1
        self.active = False
        self.since = 0
        self.base_momentum = self.momentum_entry = False

    def after_dense_commit(self) -> None:
        self.rounds = {}
        self.last_id = ""
        self.base_round = self.state.round
        self.base_digests = None
        self.base_momentum_digests = None
        self.digests = {}
        self.state_digests = {}
        self.reported = {}
        if self._dense_stats:
            self.stats, self._dense_stats = self._dense_stats, {}
        (self.state.dir / COMPACT_NAME).unlink(missing_ok=True)
        (self.state.dir / COMPACT_MOMENTUM_NAME).unlink(missing_ok=True)
        self._sweep(keep=set())
        for record in (BASE_RECORD, DIGEST_RECORD):
            (self.dir / record).unlink(missing_ok=True)

    # --- reading the model through the log -----------------------------------

    def open_updates(self, rounds: list[int] | None = None) -> list[RoundUpdate]:
        """The rounds of the log (or `rounds`), opened, in order."""
        with self.lock:
            chosen = sorted(self.rounds) if rounds is None else list(rounds)
            entries = [(n, self.rounds[n][0]) for n in chosen]
        opened: list[RoundUpdate] = []
        try:
            for number, manifest in entries:
                files = {site["cluster"]: self.upload_path(number, site["cluster"])
                         for site in manifest["sites"]}
                opened.append(RoundUpdate(manifest, files))
        except BaseException:
            for update in opened:
                update.close()
            raise
        return opened

    # --- compaction ----------------------------------------------------------

    def compaction_due(self) -> bool:
        if not self.active or not self.rounds:
            return False
        if self.compact_every and len(self.rounds) >= self.compact_every:
            return True
        return bool(self.compact_bytes) and self.log_bytes >= self.compact_bytes

    def maybe_compact(self) -> bool:
        """Start a compaction in the background if one is due and none is running."""
        with self.lock:
            if not self.compaction_due() or self.compacting:
                return False
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._compact_guarded, name="pww-compact", daemon=True)
            self._thread.start()
            return True

    @property
    def compacting(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def pause(self) -> None:
        """Stop a compaction in progress and wait until it has let go of the files."""
        thread = self._thread
        if thread is not None and thread.is_alive() \
                and thread is not threading.current_thread():
            self._stop.set()
            thread.join()
        self._stop.clear()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for a compaction in progress to finish. True if none is running."""
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        return not self.compacting

    def compact(self, wait: bool = True) -> bool:
        """Fold the whole log into the base now. True when the base is the model
        of the current round afterwards."""
        if not wait:
            return self.maybe_compact()
        self.wait()
        with self.lock:
            if not self.active:
                return self.base_round == self.state.round
        self._stop.clear()
        while self.rounds or self.digests.get(self.state.round) is None:
            if not self._compact_once():
                break
        return self.base_round == self.state.round

    def _compact_guarded(self) -> None:
        try:
            self._compact_once()
        except _Stopped:
            logger.info("compaction stopped to make way for a merge")
        except BaseException as exc:                               # noqa: BLE001
            logger.error("compaction failed (%s: %s); the model is unchanged and "
                         "still held as base + log", type(exc).__name__, exc)

    def _compact_once(self) -> bool:
        from . import globalstate as gs

        state = self.state
        with self.lock:
            if not self.active:
                return False
            rounds = sorted(self.rounds)
            snapshot = _Snapshot(
                generation=self.generation, base_round=self.base_round,
                target=rounds[-1] if rounds else self.base_round, rounds=rounds,
                base_digests=dict(self.base_digests) if self.base_digests else None,
                base_momentum=self.base_momentum,
                momentum_digests=(dict(self.base_momentum_digests)
                                  if self.base_momentum_digests else None))
            # Whether the new base has a look-ahead iterate of its own.
            final_momentum = self.momentum_at(snapshot.target)
            if not rounds and snapshot.base_digests is not None and (
                    not snapshot.base_momentum or snapshot.momentum_digests is not None):
                self.digests.setdefault(
                    snapshot.base_round, sparseround.model_digest(snapshot.base_digests))
                if snapshot.base_momentum:
                    self.state_digests.setdefault(
                        snapshot.base_round, sparseround.state_digest(
                            snapshot.base_digests, snapshot.momentum_digests))
                return False
        started = time.monotonic()
        target = state.dir / COMPACT_NAME
        momentum_target = state.dir / COMPACT_MOMENTUM_NAME
        rewrite = bool(rounds)
        size = state.global_path.stat().st_size
        # The model is read once and written once. Past the page cache when the
        # two together would not fit in it anyway (see `_direct_io_wanted`):
        # buffered, a 9B-shaped fold was paced by the cache at 0.5 GiB/s.
        direct = gs._direct_io_wanted(2 * size) if rewrite else False
        base = TensorFile(state.global_path, direct=direct)
        momentum_base: TensorFile | None = None
        updates: list[RoundUpdate] = []
        writer: TensorWriter | None = None
        momentum_writer: TensorWriter | None = None
        pool: ThreadPoolExecutor | None = None
        finished = False
        # Per tensor, for the base round and every round folded: the digest of
        # the model and of the iterate (None where that is the model).
        trails: dict[str, list[tuple[int, int | None]]] = {}
        stats: dict[str, tuple[float, float]] = {}
        workers = sparseround.default_workers()
        inner = max(1, torch.get_num_threads() // workers)
        try:
            updates = self.open_updates(rounds)
            if snapshot.base_momentum:
                momentum_base = TensorFile(state.momentum_path, direct=direct)
            if rewrite:
                meta = {"round": snapshot.target, "kind": "global"}
                if self.replicated or final_momentum or self.momentum_entry:
                    # Read back by `_base_momentum_on_disk`: the base says whether
                    # an iterate belongs to it.
                    meta["momentum"] = final_momentum
                writer = TensorWriter(target, meta=meta)
                if final_momentum:
                    momentum_writer = TensorWriter(momentum_target, meta={
                        "round": snapshot.target, "kind": "momentum"})
                if direct:
                    gs._write_past_page_cache(writer)
                    if momentum_writer is not None:
                        gs._write_past_page_cache(momentum_writer)

            def fold(key: str) -> tuple[str, torch.Tensor, torch.Tensor | None]:
                if self._stop.is_set():
                    raise _Stopped()
                torch.set_num_threads(inner)
                tensor = base.get(key, torch.float32)
                if not tensor.is_contiguous():
                    tensor = tensor.contiguous()
                shape = tensor.shape
                flat = tensor.reshape(-1)
                digest = (snapshot.base_digests or {}).get(key)
                if digest is None:
                    digest = sparseround.tensor_digest(flat)
                ahead, ahead_digest = None, None
                if momentum_base is not None:
                    ahead = momentum_base.get(key, torch.float32).contiguous().reshape(-1)
                    ahead_digest = (snapshot.momentum_digests or {}).get(key)
                    if ahead_digest is None:
                        ahead_digest = sparseround.tensor_digest(ahead)
                # Plain rounds as `apply_rounds` applies them, rounds with an
                # outer step by the function the sites run on their shards.
                flat, ahead, steps = sparseround.advance_state(
                    updates, key, flat, ahead, ndim=len(shape), digest=digest)
                tensor = flat.view(shape)
                if not gs._all_finite(tensor) or (
                        ahead is not None and not gs._all_finite(ahead)):
                    raise gs.NonFiniteContribution(
                        f"tensor {key!r} is not finite at round {snapshot.target}")
                trails[key] = [(digest, ahead_digest)] + steps
                stats[key] = (float(tensor.norm()), _peak(tensor))
                return key, tensor, (ahead.view(shape) if ahead is not None else None)

            def write(name: str, tensor: torch.Tensor, ahead: torch.Tensor | None) -> None:
                if writer is not None:
                    writer.add(name, tensor)
                if momentum_writer is not None:
                    momentum_writer.add(name, ahead)

            pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pww-fold")
            pending: deque = deque()
            for key in base.keys:
                pending.append(pool.submit(fold, key))
                if len(pending) >= workers + 1:
                    write(*pending.popleft().result())
            while pending:
                write(*pending.popleft().result())
            if self._stop.is_set():
                raise _Stopped()
            if momentum_writer is not None:
                momentum_writer.close()
            if writer is not None:
                writer.close()
            finished = True
        finally:
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            if not finished:
                for staged in (writer, momentum_writer):
                    if staged is not None:
                        staged.abort()
            base.close()
            if momentum_base is not None:
                momentum_base.close()
            for update in updates:
                update.close()

        keys = list(trails)
        with self.lock:
            if self.generation != snapshot.generation \
                    or self.base_round != snapshot.base_round or not self.active:
                target.unlink(missing_ok=True)
                momentum_target.unlink(missing_ok=True)
                return False
            digests = {key: trails[key][-1][0] for key in keys}
            momentum_digests = None
            if keys and trails[keys[0]][-1][1] is not None:
                momentum_digests = {key: trails[key][-1][1] for key in keys}
            self.dir.mkdir(exist_ok=True)
            record = {"round": snapshot.target, "digests": digests,
                      "stats": {key: list(value) for key, value in stats.items()}}
            if momentum_digests is not None:
                record["momentum_digests"] = momentum_digests
            state._write_json(self.dir / BASE_RECORD, record)
            if rewrite:
                # The iterate first. A process that stops between the two
                # renames leaves the old base beside the new iterate, and
                # `recover` finishes from the staged base, complete by then.
                if final_momentum:
                    os.replace(momentum_target, state.momentum_path)
                os.replace(target, state.global_path)
                _fsync_dir(state.dir)
                if not final_momentum:
                    state.momentum_path.unlink(missing_ok=True)
                self.base_momentum = final_momentum
            self.base_round = snapshot.target
            self.base_digests = digests
            self.base_momentum_digests = momentum_digests
            self.stats = stats
            for position, number in enumerate([snapshot.base_round] + rounds):
                self.digests[number] = sparseround.model_digest(
                    {key: trails[key][position][0] for key in keys})
                if keys and trails[keys[0]][position][1] is not None:
                    self.state_digests[number] = sparseround.state_digest(
                        {key: trails[key][position][0] for key in keys},
                        {key: trails[key][position][1] for key in keys})
            for number in rounds:
                self.rounds.pop(number, None)
            self._sweep(keep=set(self.rounds))
            self._save_digests()
            self._settle_reports()
        self.last_compaction = {
            "round": snapshot.target, "rounds": len(rounds),
            "seconds": time.monotonic() - started, "bytes": size if rewrite else 0}
        logger.info(
            "folded %d sparse round(s) into the base: the base is now round %d "
            "(%.1fs)", len(rounds), snapshot.target, self.last_compaction["seconds"])
        if rewrite and self.on_compacted is not None:
            try:
                self.on_compacted(snapshot.target)
            except Exception as exc:                               # noqa: BLE001
                logger.warning("could not publish the new base: %s", exc)
        return True


def _peak(tensor: torch.Tensor) -> float:
    if tensor.numel() == 0:
        return 0.0
    low, high = tensor.aminmax()
    return max(-float(low), float(high))
