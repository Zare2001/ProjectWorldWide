"""Blob store on the central node: where multi-gigabyte weight deltas travel.

Why this exists
---------------
The round protocol carries the *control plane* -- which round it is, who is
participating, what the metrics were -- and that is all it should carry: a few
hundred bytes per message. A parameter set is gigabytes (0.6B in float16 is
1.2 GiB; 1.7B is 3.4 GiB), so the weights move out of band, here.

This is deliberately a dumb content store, not a smart service: PUT a file, GET it
back, DELETE it when it has been merged. All the aggregation logic lives in
`globalstate.py`. That split is what lets the same code path serve a 0.6B run and a
70B run -- only the byte counts change.

It is also the right shape for the problem rather than a workaround. DiLoCo's whole
premise is that the outer exchange is *rare*: at H=100 inner steps a site uploads
once per ~15 minutes of compute. Optimising that transfer for latency would be
optimising the wrong axis; what matters is that it can carry 14 GB at 7B and 140 GB
at 70B without holding any of it in memory.

Streaming, both directions
--------------------------
Every transfer is chunked through a fixed buffer and staged to a temporary file
that is renamed into position, so a 140 GB upload costs `NET_BLOCK` bytes of RAM
and a reader can never observe a half-written blob. A server that read
`Content-Length` bytes into memory -- the obvious implementation -- would be killed
by the OOM killer on the first 7B round.

Parts, digests and resuming
---------------------------
A blob is hashed in parts of 64 MiB (`pww.blobhash`), and that is also how it moves:

    GET  /parts/<name>            the part digests of a blob (202 while a blob that
                                  arrived without one is still being hashed)
    GET  /blob/<name> + Range     one part, or any range; sent with sendfile
    POST /upload/<name>           begin or rejoin an upload: {size, part_size, algo}
                                  -> the parts the store already holds, with digests
    PUT  /upload/<name>/<index>   one part -> the digest of what arrived
    POST /upload/<name>/commit    {digest, parts} -> the blob becomes visible
    DELETE /upload/<name>         abandon it

Each side hashes a part while it passes, so there is no pass over the file before
an upload or after a download, and a part that arrives damaged is sent again alone.
An upload lives in `.uploads/<name>/` until its commit, which checks the two lists of
part digests against each other and renames; it survives a restart of this process
and a client that comes back as a new one. No request hashes more than one part's
worth of a blob: an uploaded blob gets its digest at commit, a published one before
the aggregator links it in (`publish_blob`), and both are recorded in `.digests/` so
a restart does not hash them again. `PUT /blob/<name>` in one piece is still served,
for the client of one version back.

Security
--------
Same posture as the DARL coordinator: a shared token in a header, and no TLS. This
listens on a public VM, so:

* Blob names are validated against a strict allowlist before touching the
  filesystem. Client-supplied names reaching `os.path.join` unchecked is a
  directory traversal, and this service runs where the global model lives.
* Firewall the port to the participating sites' egress addresses.
* The token stops an unauthenticated third party from replacing the global model,
  which is the actual threat -- an attacker who can PUT can poison training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .. import blobhash
from ..blobhash import DigestError, Manifest, PART_SIZE, content_hash, flat_hash  # noqa: F401
from ..logging_utils import get_logger, setup_logging

logger = get_logger("pww.central.blobstore")

DEFAULT_PORT = 29512

# What /health reports. 1 (or no field) is a store that only knows one PUT per blob
# and a single-pass digest; a client checks this before it speaks parts.
PROTOCOL = 2

# One receive buffer per connection that is uploading. 4 MiB is where a larger read
# stops helping; 64 connections (8 sites, 8 streams each) are then 256 MiB.
NET_BLOCK = 4 << 20

# Refuse an upload that would leave less than this free. A full volume on the
# central node takes the DARL coordinator down with it, so the store would rather
# fail one round than the whole run. Configurable because the right reserve for a
# 70B run and for a laptop test are different by four orders of magnitude.
DEFAULT_MIN_FREE = 1 << 30

# What one merge writes before it promotes any of it, per parameter: the global
# model (float32, 4 bytes), the momentum buffer (4), the published wire copy
# (bfloat16, 2) and the int8 global delta (1). Deltas admitted into that space are
# what made the merge fail with ENOSPC, every round, once the volume was close.
MERGE_BYTES_PER_PARAM = 11

# A socket operation (one read or one send, not a transfer) that makes no progress
# for this long has lost its peer. Without it a site that vanished mid-upload left a
# handler thread and its partial file behind for the life of the store.
DEFAULT_IO_TIMEOUT_S = 120.0

# A part-wise upload nobody has written to for this long is abandoned: its site moved
# on to another round or is gone. Under disk pressure the bound is the shorter one --
# still twenty times longer than any live client stays silent.
DEFAULT_UPLOAD_EXPIRY_S = 3600.0
PRESSURE_EXPIRY_S = 300.0

# A blob with no recorded digest is hashed inside the request only up to this size
# (a fraction of a second). Anything larger is hashed in the background and the
# request is answered at once, saying so.
INLINE_HASH_MAX = PART_SIZE

# The aggregator also records the single-pass digest of what it publishes, for
# clients one version back, up to this size: about 9 s of one core. Past it those
# clients could not wait for a HEAD anyway.
LEGACY_FLAT_MAX = 4 << 30

MAX_JSON_BODY = 8 << 20

# An upload smaller than this says nothing about a link's rate: it is over before
# TCP has opened its window.
RATE_MIN_BYTES = 64 << 20

DIGEST_DIR = ".digests"
UPLOAD_DIR = ".uploads"
ACTIVE_DIR = ".active"
PUBLISH_DIR = ".publish"
RESERVE_FILE = ".merge-reserve.json"
STATS_FILE = ".transfer-stats.json"

# Blob names come from clients over the network and are turned into paths. One
# component, no separators, no dots-only names -- anything else is rejected before
# it can escape the root directory.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}$")


class BlobStoreError(RuntimeError):
    pass


class BlobDigestError(BlobStoreError):
    """An upload whose bytes do not hash to what its sender computed."""


class UploadConflict(BlobStoreError):
    """A part or a commit that does not fit the upload it was sent to.

    `parts` are the indices the client has to send again; empty means the upload
    itself is gone or different and has to be begun again.
    """

    def __init__(self, message: str, parts: list[int] | None = None):
        super().__init__(message)
        self.parts = list(parts or [])


DIGEST_HEADER = "X-PWW-Digest"
"""Content hash of a blob. Sent by an uploader with a single PUT, so damage on the way
in is refused; the value is either the chunked digest (`blobhash`) or, from a client
one version back, a single-pass blake2b. On HEAD and a whole-blob GET it carries the
single-pass form only, and only where the store has it, because that is the form
such a client compares against. Nothing else covers the payload: the tensor format
checks its header, not its data, and one flipped bit in a 0.5 GiB delta is otherwise
merged."""

TREE_DIGEST_HEADER = "X-PWW-Tree-Digest"
"""The chunked digest of a blob, on HEAD and GET, once the store has it."""

PENDING_HEADER = "X-PWW-Digest-Pending"
"""Present on HEAD while the store is still hashing a blob it was not given a digest
for. The value is how many bytes it has hashed, so a waiting client can tell working
from stuck."""


def safe_name(name: str) -> str:
    """Validate a client-supplied blob name, or raise.

    Rejects rather than sanitises. Silently rewriting a name would mean a client
    thinks it uploaded `a/../../b` and got `a_.._.._b`, then cannot find it again --
    a confusing failure in place of a clear one.
    """
    if not _SAFE_NAME.match(name or ""):
        raise BlobStoreError(
            f"invalid blob name {name!r}: one path component matching "
            f"[A-Za-z0-9][A-Za-z0-9._-]* , at most 201 characters"
        )
    if name in (".", "..") or name.startswith("."):
        raise BlobStoreError(f"invalid blob name {name!r}")
    return name


# --- what the store and the aggregator share on disk --------------------------
#
# The aggregator is another process: it places blobs in the root by hard link and
# prunes them. Everything the two need from each other is a small file under the
# root, so neither waits on the other and both survive the other's restart.


def _stat_key(stat: os.stat_result) -> tuple[int, int]:
    return stat.st_size, stat.st_mtime_ns


def sidecar_path(root: str | os.PathLike[str], name: str) -> Path:
    return Path(root) / DIGEST_DIR / f"{name}.json"


def write_sidecar(root: str | os.PathLike[str], name: str, stat: os.stat_result,
                  manifest: Manifest, flat: str = "") -> None:
    """Record the digest of blob `name` next to it, for the file `stat` describes."""
    path = sidecar_path(root, name)
    path.parent.mkdir(exist_ok=True)
    blobhash.dump_json(path, {**manifest.to_dict(), "mtime_ns": stat.st_mtime_ns,
                              "flat": flat})


def read_sidecar(root: str | os.PathLike[str], name: str,
                 stat: os.stat_result) -> tuple[Manifest, str] | None:
    """The recorded digest of blob `name`, if it is of the file `stat` describes."""
    try:
        with open(sidecar_path(root, name)) as handle:
            raw = json.load(handle)
        if (int(raw["size"]), int(raw["mtime_ns"])) != _stat_key(stat):
            return None
        return Manifest.from_dict(raw), str(raw.get("flat") or "")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def publish_blob(root: str | os.PathLike[str], name: str,
                 source: str | os.PathLike[str], *, threads: int | None = None,
                 flat_max: int = LEGACY_FLAT_MAX) -> str:
    """Make the file `source` visible as blob `name`, digest first. Returns the digest.

    For the aggregator. The file is hashed here, on several threads, and its digest
    recorded before the name exists, so the store never has to hash a published blob
    while a site waits on the answer: at 0.45 GB/s on one core that was 20 s for a
    9 GB model and 2.5 minutes for a 64 GB one, behind a client that gives a HEAD
    15 s. Hard-linked when the two are on one filesystem, otherwise copied to a
    staging name and renamed, so the blob is complete the moment it can be seen.
    """
    root, source = Path(root), Path(source)
    target = root / safe_name(name)
    if target.is_file():
        if read_sidecar(root, name, target.stat()) is None:
            manifest = blobhash.manifest_of(target, threads=threads)
            write_sidecar(root, name, target.stat(), manifest)
            return manifest.digest
        return read_sidecar(root, name, target.stat())[0].digest
    staging_dir = root / PUBLISH_DIR
    staging_dir.mkdir(exist_ok=True)
    # One staging name per blob, not per process: an aggregator killed here
    # publishes the same round again when it restarts, and this removes the link
    # the first attempt left -- which would otherwise pin a model-sized file.
    staged = staging_dir / name
    staged.unlink(missing_ok=True)
    try:
        try:
            os.link(source, staged)
        except OSError:
            logger.warning(
                "could not hard-link %s into the blob store; copying instead. Put "
                "--state-dir and --blob-root on the same filesystem to avoid this.", name)
            shutil.copyfile(source, staged)
        before = staged.stat()
        flat_box: list[str] = []
        flat_thread = None
        if before.st_size <= flat_max:
            flat_thread = threading.Thread(
                target=lambda: flat_box.append(flat_hash(staged)), daemon=True)
            flat_thread.start()
        manifest = blobhash.manifest_of(staged, threads=threads)
        if flat_thread is not None:
            flat_thread.join()
        after = staged.stat()
        if _stat_key(after) != _stat_key(before) or manifest.size != after.st_size:
            raise BlobStoreError(f"{source} changed while it was being published as {name}")
        write_sidecar(root, name, after, manifest, flat_box[0] if flat_box else "")
        os.rename(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return manifest.digest


def forget_blob(root: str | os.PathLike[str], name: str) -> None:
    """Remove what the store keeps beside a blob that has been deleted."""
    sidecar_path(root, name).unlink(missing_ok=True)
    (Path(root) / ACTIVE_DIR / name).unlink(missing_ok=True)


def seconds_since_read(root: str | os.PathLike[str], name: str) -> float | None:
    """How long ago the store last served part of blob `name`; None if never."""
    try:
        return max(0.0, time.time() - (Path(root) / ACTIVE_DIR / name).stat().st_mtime)
    except OSError:
        return None


def seconds_since_upload_progress(root: str | os.PathLike[str], name: str) -> float | None:
    """How long ago bytes last arrived for a part-wise upload of `name` still in
    flight; None if there is none."""
    newest = None
    for leaf in ("data", "journal"):
        try:
            mtime = (Path(root) / UPLOAD_DIR / name / leaf).stat().st_mtime
        except OSError:
            continue
        newest = mtime if newest is None else max(newest, mtime)
    return None if newest is None else max(0.0, time.time() - newest)


def write_merge_reserve(root: str | os.PathLike[str], nbytes: int,
                        detail: dict | None = None) -> None:
    """Tell the store how much room the next merge needs (the aggregator calls this)."""
    blobhash.dump_json(Path(root) / RESERVE_FILE,
                       {"merge_bytes": int(nbytes), "detail": detail or {},
                        "time": time.time()})


def observed_upload_rate(root: str | os.PathLike[str]) -> float | None:
    """Bytes/s of the slowest recent upload the store completed; None if none yet."""
    try:
        with open(Path(root) / STATS_FILE) as handle:
            rate = float(json.load(handle)["upload_rate_min"])
        return rate if rate > 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _boot_id() -> str:
    """Identifies this boot of the machine; '' where the kernel does not say."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def _start_writeback(fd: int, offset: int, length: int) -> None:
    """Ask the kernel to begin writing a range out, without waiting for it.

    So the one flush at commit finds almost nothing left to do. Best effort: where
    the call does not exist the flush at commit simply takes longer.
    """
    global _SYNC_FILE_RANGE
    if _SYNC_FILE_RANGE is None:
        try:
            import ctypes

            call = ctypes.CDLL(None, use_errno=True).sync_file_range
            call.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
            _SYNC_FILE_RANGE = call
        except (OSError, AttributeError):
            _SYNC_FILE_RANGE = False
    if _SYNC_FILE_RANGE:
        _SYNC_FILE_RANGE(fd, offset, length, 2)        # SYNC_FILE_RANGE_WRITE


_SYNC_FILE_RANGE: Any = None


def _pwrite_all(fd: int, view: memoryview, offset: int) -> None:
    """os.pwrite until every byte is down: a short write is legal and was never
    checked."""
    done = 0
    while done < len(view):
        done += os.pwrite(fd, view[done:], offset + done)


# --- the store -----------------------------------------------------------------


class _Record:
    """The digest of one version of one blob."""

    __slots__ = ("key", "manifest", "flat")

    def __init__(self, key: tuple[int, int], manifest: Manifest, flat: str = ""):
        self.key, self.manifest, self.flat = key, manifest, flat


class _HashJob:
    """One hashing of one blob, shared by every request that asks meanwhile."""

    def __init__(self, key: tuple[int, int]):
        self.key = key
        self.hashed = 0
        self.done = threading.Event()
        self.record: _Record | None = None

    def advance(self, count: int) -> None:
        self.hashed += count


class _Upload:
    """A part-wise upload in progress: a preallocated file and a journal of parts.

    On disk under `.uploads/<name>/`:
      meta.json   size, part size, algorithm -- what the client said it will send
      data        the blob, allocated in full when the upload begins, written in place
      journal     one line per part that is on disk: `<index> <digest>`, or
                  `<index> -` when a part is about to be overwritten

    A restarted store picks the upload up from these three files alone. The parts
    are flushed to disk once, at commit, and until then live in the page cache --
    which outlives this process but not the machine. So meta.json records the boot
    the journal was written in, and a journal from an earlier boot is not believed:
    after a crash of the node the upload starts over, after a restart of the store
    it continues. (Flushing every part instead was measured at 0.60 against
    0.74 GB/s on the same volume, each flush waiting on the other streams' pages.)
    Nothing here is visible as a blob until `commit_upload` renames it.
    """

    def __init__(self, directory: Path, name: str, size: int, part_size: int, algo: str):
        self.dir, self.name = directory, name
        self.size, self.part_size, self.algo = int(size), int(part_size), algo
        self.count = blobhash.part_count(self.size, self.part_size)
        self.parts: dict[int, str] = {}
        self.owners: dict[int, object] = {}
        self.part_locks: dict[int, threading.Lock] = {}
        self.lock = threading.Lock()
        self.closed = False
        self.first_byte_at: float | None = None
        self.received = 0

    @property
    def data(self) -> Path:
        return self.dir / "data"

    @property
    def journal(self) -> Path:
        return self.dir / "journal"

    def matches(self, size: int, part_size: int, algo: str) -> bool:
        return (self.size, self.part_size, self.algo) == (int(size), int(part_size), algo)

    def note(self, line: str) -> None:
        fd = os.open(self.journal, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)


class BlobStore:
    """Files under one directory, with atomic writes and size accounting."""

    def __init__(self, root: str | os.PathLike[str], *, hash_threads: int | None = None,
                 fsync: bool = True):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tmp = self.root / ".incoming"
        self.tmp.mkdir(exist_ok=True)
        self.uploads = self.root / UPLOAD_DIR
        self.uploads.mkdir(exist_ok=True)
        (self.root / DIGEST_DIR).mkdir(exist_ok=True)
        (self.root / ACTIVE_DIR).mkdir(exist_ok=True)
        self.hash_threads = hash_threads or blobhash.hash_threads()
        self.fsync = fsync
        self.boot = _boot_id()
        self._lock = threading.Lock()
        self.bytes_in = 0
        self.bytes_out = 0
        self.puts = 0
        self.gets = 0
        self.hashes = 0
        self._records: dict[str, _Record] = {}
        self._hashing: dict[str, _HashJob] = {}
        self._uploads: dict[str, _Upload] = {}
        self._read_marks: dict[str, float] = {}
        self._rates: deque[float] = deque(maxlen=16)
        self._reserve_cache: tuple[int, int] = (-1, 0)

    # --- housekeeping ---------------------------------------------------------

    def clear_incoming(self) -> tuple[int, int]:
        """Delete staged single-PUT uploads no process is writing. Call once, at start.

        Such an upload is staged under a name carrying the pid of the store that
        received it, so after that store is gone the file can never be completed or
        renamed -- and nothing else removed it: a store killed mid-upload left half
        a delta behind for good, on the disk whose free space decides whether the
        next merge fits. Part-wise uploads are not here and are not cleared: they
        resume, and `expire_uploads` removes the ones nobody comes back for.
        """
        removed = freed = 0
        for entry in self.tmp.iterdir():
            try:
                size = entry.stat().st_size
                entry.unlink()
            except OSError:
                continue
            removed += 1
            freed += size
        return removed, freed

    def expire_uploads(self, max_idle_s: float) -> tuple[int, int]:
        """Remove part-wise uploads idle for longer than `max_idle_s`.

        By age, not at start: an upload interrupted by a restart of this store is
        the one case where resuming matters most.
        """
        removed = freed = 0
        now = time.time()
        try:
            entries = list(self.uploads.iterdir())
        except OSError:
            return 0, 0
        for entry in entries:
            newest = 0.0
            for leaf in ("data", "journal", "meta.json"):
                try:
                    newest = max(newest, (entry / leaf).stat().st_mtime)
                except OSError:
                    continue
            if now - newest <= max_idle_s:
                continue
            with self._lock:
                session = self._uploads.get(entry.name)
                if session is not None and session.owners:
                    continue
                self._uploads.pop(entry.name, None)
            if session is not None:
                with session.lock:
                    session.closed = True
            try:
                freed += (entry / "data").stat().st_blocks * 512
            except OSError:
                pass
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
        return removed, freed

    def sweep_orphans(self, older_than_s: float = 300.0) -> int:
        """Remove digests and read marks whose blob is gone.

        The age guard is for a blob being published: its digest is written first.
        """
        removed = 0
        now = time.time()
        for directory, strip in ((self.root / DIGEST_DIR, ".json"),
                                 (self.root / ACTIVE_DIR, "")):
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                name = entry.name[:-len(strip)] if strip else entry.name
                try:
                    if (self.root / name).is_file():
                        continue
                    if now - entry.stat().st_mtime < older_than_s:
                        continue
                    entry.unlink()
                    removed += 1
                except OSError:
                    continue
        with self._lock:
            for name in [n for n in self._records if not (self.root / n).is_file()]:
                del self._records[name]
        return removed

    # --- plain files ------------------------------------------------------------

    def path(self, name: str) -> Path:
        return self.root / safe_name(name)

    def exists(self, name: str) -> bool:
        return self.path(name).is_file()

    def size(self, name: str) -> int:
        target = self.path(name)
        return target.stat().st_size if target.is_file() else -1

    def open_read(self, name: str):
        target = self.path(name)
        if not target.is_file():
            raise FileNotFoundError(name)
        return target.open("rb")

    # --- digests ----------------------------------------------------------------

    def lookup(self, name: str, wait: bool = False) -> tuple[_Record | None, _HashJob | None]:
        """(record, None) when the digest of `name` is known, (None, job) while it
        is being hashed, (None, None) when there is no such blob.

        Never hashes more than INLINE_HASH_MAX bytes in the caller's thread unless
        `wait` is set. The digest of an uploaded blob is recorded when it is
        committed and that of a published one before it is linked in, so the
        background job is for a blob that reached the directory some other way.
        Records are files beside the blobs: a restarted store reads them back
        instead of hashing tens of gigabytes again.
        """
        target = self.path(name)
        try:
            stat = target.stat()
        except OSError:
            return None, None
        key = _stat_key(stat)
        with self._lock:
            known = self._records.get(name)
        if known is not None and known.key == key:
            return known, None
        stored = read_sidecar(self.root, name, stat)
        if stored is not None:
            record = _Record(key, stored[0], stored[1])
            with self._lock:
                self._records[name] = record
            return record, None
        with self._lock:
            job = self._hashing.get(name)
            if job is None or job.key != key:
                # One job per version of a blob, however many requests arrive
                # before it is done.
                job = self._hashing[name] = _HashJob(key)
                self.hashes += 1
                threading.Thread(target=self._hash, args=(name, target, job),
                                 name="pww-blob-hash", daemon=True).start()
        if wait or stat.st_size <= INLINE_HASH_MAX:
            job.done.wait()
            return job.record, None
        return None, job

    def _hash(self, name: str, target: Path, job: _HashJob) -> None:
        try:
            manifest = blobhash.manifest_of(target, threads=self.hash_threads,
                                            progress=job.advance)
            stat = target.stat()
            if _stat_key(stat) != job.key or manifest.size != stat.st_size:
                return                      # replaced meanwhile; the next request retries
            write_sidecar(self.root, name, stat, manifest)
            job.record = _Record(job.key, manifest)
            with self._lock:
                self._records[name] = job.record
        except (OSError, DigestError) as exc:
            logger.warning("could not hash %s: %s", name, exc)
        finally:
            with self._lock:
                if self._hashing.get(name) is job:
                    del self._hashing[name]
            job.done.set()

    def digest(self, name: str) -> str:
        """Chunked digest of blob `name`, '' if it does not exist. Waits for it."""
        record, _ = self.lookup(name, wait=True)
        return record.manifest.digest if record is not None else ""

    def _remember(self, name: str, stat: os.stat_result, manifest: Manifest,
                  flat: str = "") -> None:
        with self._lock:
            self._records[name] = _Record(_stat_key(stat), manifest, flat)

    # --- admission ----------------------------------------------------------------

    def merge_reserve(self) -> int:
        """Bytes the aggregator said its next merge needs; 0 if it has not."""
        path = self.root / RESERVE_FILE
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return 0
        if self._reserve_cache[0] != mtime:
            try:
                with open(path) as handle:
                    value = max(0, int(json.load(handle)["merge_bytes"]))
            except (OSError, ValueError, KeyError, TypeError):
                value = 0
            self._reserve_cache = (mtime, value)
        return self._reserve_cache[1]

    def staged_bytes(self, name: str, size: int) -> int:
        """Bytes already allocated to an upload of `name` of this size."""
        try:
            stat = (self.uploads / safe_name(name) / "data").stat()
        except OSError:
            return 0
        return min(size, stat.st_blocks * 512) if stat.st_size == size else 0

    # --- single-PUT upload --------------------------------------------------------

    def receive(self, name: str, stream, length: int, digest: str = "") -> int:
        """Stream `length` bytes from `stream` into blob `name`. Returns bytes written.

        With `digest` (the sender's content hash, chunked or single-pass) a blob
        that does not match is refused instead of stored. Either way the bytes are
        hashed into parts as they arrive, so the blob has its digest the moment it
        exists.

        Staged then renamed: a reader either sees the previous blob or the complete
        new one, never a prefix. `os.replace` is atomic within a filesystem, which
        is why the staging directory lives under the same root.
        """
        target = self.path(name)
        staging = self.tmp / f"{name}.{os.getpid()}.{threading.get_ident()}"
        parsed = blobhash.parse_digest(digest)
        algo, part_size = parsed or (blobhash.preferred_algo(), blobhash.PART_SIZE)
        flat = hashlib.blake2b(digest_size=16) if digest and parsed is None else None
        parts: list[bytes] = []
        hasher, in_part = blobhash.new_hasher(algo), 0
        view = memoryview(bytearray(min(NET_BLOCK, max(1, length))))
        written = 0
        try:
            with staging.open("wb", buffering=0) as out:
                self._allocate(out.fileno(), length)
                while written < length:
                    got = stream.readinto(view[:min(len(view), length - written)])
                    if not got:
                        raise BlobStoreError(
                            f"client disconnected after {written} of {length} bytes"
                        )
                    block = view[:got]
                    _pwrite_all(out.fileno(), block, written)
                    if flat is not None:
                        flat.update(block)
                    offset = 0
                    while offset < got:
                        take = min(got - offset, part_size - in_part)
                        hasher.update(block[offset:offset + take])
                        offset += take
                        in_part += take
                        if in_part == part_size:
                            parts.append(blobhash.finish(hasher))
                            hasher, in_part = blobhash.new_hasher(algo), 0
                    written += got
                if in_part:
                    parts.append(blobhash.finish(hasher))
                # The blob is about to become the input to an aggregation that
                # cannot be undone, so make sure it is really on the platter before
                # anyone is told it landed.
                if self.fsync:
                    os.fsync(out.fileno())
            manifest = Manifest.build(algo, length, part_size, parts)
            got_digest = flat.hexdigest() if flat is not None else manifest.digest
            if digest and digest != got_digest:
                raise BlobDigestError(
                    f"{name} arrived damaged: content hash {got_digest}, sender "
                    f"computed {digest} ({written} bytes)")
            stat = staging.stat()
            write_sidecar(self.root, name, stat, manifest,
                          flat.hexdigest() if flat is not None else "")
            os.replace(staging, target)
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
        self._remember(name, stat, manifest, flat.hexdigest() if flat is not None else "")
        with self._lock:
            self.bytes_in += written
            self.puts += 1
        return written

    @staticmethod
    def _allocate(fd: int, length: int) -> None:
        """Reserve `length` bytes for `fd` now, so a full disk is an error before
        the first byte instead of after the last, and concurrent uploads cannot
        each be admitted into the same free space."""
        if length <= 0:
            return
        if not hasattr(os, "posix_fallocate"):
            os.ftruncate(fd, length)
            return
        try:
            os.posix_fallocate(fd, 0, length)
        except OSError as exc:
            import errno

            if exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
                raise
            os.ftruncate(fd, length)          # a filesystem without fallocate

    # --- part-wise upload ---------------------------------------------------------

    def _load_upload(self, name: str) -> _Upload | None:
        """An upload a previous store process left on disk, or None."""
        directory = self.uploads / name
        try:
            with open(directory / "meta.json") as handle:
                meta = json.load(handle)
            session = _Upload(directory, name, int(meta["size"]),
                              int(meta["part_size"]), str(meta["algo"]))
            if session.data.stat().st_size != session.size:
                return None
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not self.boot or meta.get("boot") != self.boot:
            # Written before a reboot: what the journal names may never have
            # reached the disk. Keep the allocation, forget the parts.
            try:
                os.truncate(session.journal, 0)
                blobhash.dump_json(directory / "meta.json", {**meta, "boot": self.boot})
            except OSError:
                return None
            return session
        try:
            with open(session.journal) as handle:
                lines = handle.read().split("\n")
        except OSError:
            lines = []
        # The last element is '' after a complete final line, or a torn line.
        for line in lines[:-1]:
            fields = line.split()
            try:
                index = int(fields[0])
                if not 0 <= index < session.count:
                    continue
                if fields[1] == "-":
                    session.parts.pop(index, None)
                elif len(bytes.fromhex(fields[1])) == 16:
                    session.parts[index] = fields[1]
            except (IndexError, ValueError):
                continue
        return session

    def find_upload(self, name: str) -> _Upload | None:
        safe_name(name)
        with self._lock:
            session = self._uploads.get(name)
            if session is None:
                session = self._load_upload(name)
                if session is not None:
                    self._uploads[name] = session
            return session

    def open_upload(self, name: str, size: int, part_size: int, algo: str) -> _Upload:
        """Begin the upload of `name`, or rejoin the one already under way.

        Rejoined when size, part size and algorithm are the same: the client then
        learns which parts the store holds, with their digests, and sends the rest.
        That is the whole of resuming, after a client retry and after a restart of
        this store alike.
        """
        safe_name(name)
        blobhash.new_hasher(algo)
        if part_size & (part_size - 1) or not (1 << 20) <= part_size <= (1 << 30):
            raise BlobStoreError(f"part size {part_size} is not a power of two "
                                 f"between 1 MiB and 1 GiB")
        if size < 0:
            raise BlobStoreError(f"size {size}")
        with self._lock:
            session = self._uploads.get(name) or self._load_upload(name)
            if session is not None and not session.matches(size, part_size, algo):
                with session.lock:
                    session.closed = True
                session = None
            if session is None:
                directory = self.uploads / name
                shutil.rmtree(directory, ignore_errors=True)
                directory.mkdir(parents=True)
                session = _Upload(directory, name, size, part_size, algo)
                try:
                    fd = os.open(session.data, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                    try:
                        self._allocate(fd, size)
                    finally:
                        os.close(fd)
                    session.note("")
                    blobhash.dump_json(directory / "meta.json", {
                        "size": size, "part_size": part_size, "algo": algo,
                        "boot": self.boot})
                except BaseException:
                    shutil.rmtree(directory, ignore_errors=True)
                    self._uploads.pop(name, None)
                    raise
            self._uploads[name] = session
            return session

    def write_part(self, session: _Upload, index: int, stream, length: int) -> str:
        """Receive part `index` of an upload. Returns the digest of what arrived.

        The digest is of the bytes this store read, hashed as they came in; the
        sender compares it with what it hashed as they went out, and nothing is
        committed unless every part agrees. A part sent again takes the place of
        the earlier attempt, including one whose connection is still open: the
        earlier writer stops at its next block.
        """
        if not 0 <= index < session.count:
            raise UploadConflict(f"{session.name} has no part {index}")
        offset, expected = blobhash.part_span(index, session.size, session.part_size)
        if length != expected:
            raise UploadConflict(
                f"part {index} of {session.name} is {expected} bytes, not {length}")
        token = object()
        with session.lock:
            if session.closed:
                raise UploadConflict(f"upload of {session.name} is no longer open")
            session.owners[index] = token
            part_lock = session.part_locks.setdefault(index, threading.Lock())
            if session.parts.pop(index, None) is not None:
                # Before the first byte lands on the old part: a journal that
                # still named the old digest would vouch for a mixture.
                session.note(f"{index} -\n")
        with part_lock:
            pass                                # let an earlier writer's block finish
        hasher = blobhash.new_hasher(session.algo)
        view = memoryview(bytearray(min(NET_BLOCK, max(1, length))))
        done = 0
        landed = False
        try:
            fd = os.open(session.data, os.O_WRONLY)
        except OSError:
            with session.lock:
                if session.owners.get(index) is token:
                    del session.owners[index]
            raise UploadConflict(f"upload of {session.name} is no longer open") from None
        try:
            while done < length:
                got = stream.readinto(view[:min(len(view), length - done)])
                if not got:
                    raise BlobStoreError(
                        f"client disconnected after {done} of {length} bytes of "
                        f"part {index} of {session.name}")
                hasher.update(view[:got])
                with part_lock:
                    if session.closed or session.owners.get(index) is not token:
                        raise UploadConflict(
                            f"part {index} of {session.name} was taken over by a "
                            f"newer request", [index])
                    _pwrite_all(fd, view[:got], offset + done)
                done += got
                if session.first_byte_at is None:
                    session.first_byte_at = time.monotonic()
                session.received += got
            if self.fsync:
                _start_writeback(fd, offset, length)
            landed = True
        finally:
            os.close(fd)
            if not landed:
                with session.lock:
                    if session.owners.get(index) is token:
                        del session.owners[index]
        digest = blobhash.finish(hasher).hex()
        # Giving up the part and journalling it are one step: a newer request that
        # took the part over in between must not find a line vouching for bytes it
        # is about to overwrite.
        with session.lock:
            if session.closed or session.owners.get(index) is not token:
                raise UploadConflict(
                    f"part {index} of {session.name} was taken over by a newer "
                    f"request", [index])
            del session.owners[index]
            session.note(f"{index} {digest}\n")
            session.parts[index] = digest
        with self._lock:
            self.bytes_in += done
        return digest

    def commit_upload(self, name: str, digest: str, parts: list[str]) -> int:
        """Make a finished upload visible as blob `name`. Returns its size.

        The only step that does. It hashes nothing and writes nothing large: every
        part was hashed as it arrived and flushed before it was journalled, so this
        compares two lists and renames. A part the sender hashed differently is
        named in the refusal and sent again alone.
        """
        session = self.find_upload(name)
        if session is None:
            record, _ = self.lookup(name, wait=False)
            if record is not None and record.manifest.digest == digest:
                return record.manifest.size          # a commit sent twice
            raise UploadConflict(f"no upload of {name} is open")
        with session.lock:
            if session.closed:
                raise UploadConflict(f"upload of {name} is no longer open")
            if session.owners:
                raise UploadConflict(f"parts of {name} are still arriving",
                                     sorted(session.owners))
            if len(parts) != session.count:
                raise BlobStoreError(
                    f"{name} has {session.count} part(s), commit named {len(parts)}")
            bad = [index for index in range(session.count)
                   if session.parts.get(index) != parts[index]]
            if bad:
                raise UploadConflict(
                    f"{len(bad)} part(s) of {name} are missing or arrived damaged", bad)
            try:
                manifest = Manifest.build(session.algo, session.size, session.part_size,
                                          [bytes.fromhex(part) for part in parts])
            except (ValueError, DigestError) as exc:
                raise BlobStoreError(f"commit of {name}: {exc}") from None
            if manifest.digest != digest:
                raise BlobDigestError(
                    f"{name} arrived damaged: its parts add up to {manifest.digest}, "
                    f"sender computed {digest}")
            session.closed = True
        # No writer can touch the file past this point: each checks `closed` under
        # its part lock before every write, and these wait out a write in progress.
        for part_lock in list(session.part_locks.values()):
            with part_lock:
                pass
        target = self.path(name)
        try:
            if self.fsync:
                # The blob is about to become the input to an aggregation that
                # cannot be undone, so it is on the platter before anyone is told
                # it landed. Writeback of each part began when the part ended.
                fd = os.open(session.data, os.O_RDONLY)
                try:
                    os.fdatasync(fd)
                finally:
                    os.close(fd)
            stat = session.data.stat()
            write_sidecar(self.root, name, stat, manifest)
            os.replace(session.data, target)
            if self.fsync:
                fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            with self._lock:
                self._uploads.pop(name, None)
            shutil.rmtree(session.dir, ignore_errors=True)
        self._remember(name, stat, manifest)
        with self._lock:
            self.puts += 1
        self._note_rate(session)
        return session.size

    def abort_upload(self, name: str) -> bool:
        session = self.find_upload(name)
        if session is None:
            return False
        with session.lock:
            session.closed = True
        with self._lock:
            self._uploads.pop(name, None)
        shutil.rmtree(session.dir, ignore_errors=True)
        return True

    def _note_rate(self, session: _Upload) -> None:
        """Record how fast this upload came in, for the aggregator's round timeout."""
        if session.first_byte_at is None or session.received < RATE_MIN_BYTES:
            return
        elapsed = max(1e-3, time.monotonic() - session.first_byte_at)
        with self._lock:
            self._rates.append(session.received / elapsed)
            rates = sorted(self._rates)
        try:
            blobhash.dump_json(self.root / STATS_FILE, {
                "upload_rate_min": rates[0], "upload_rate_median": rates[len(rates) // 2],
                "samples": len(rates), "time": time.time()})
        except OSError:
            pass

    # --- the rest -------------------------------------------------------------------

    def delete(self, name: str) -> bool:
        target = self.path(name)
        if target.is_file():
            target.unlink()
            forget_blob(self.root, name)
            with self._lock:
                self._records.pop(name, None)
            return True
        return False

    def note_read(self, name: str) -> None:
        """Mark blob `name` as being downloaded, at most every few seconds.

        The aggregator prunes by round; a site still pulling a 64 GB model of the
        round before would otherwise lose it between two parts.
        """
        now = time.monotonic()
        with self._lock:
            if now - self._read_marks.get(name, -1e9) < 5.0:
                return
            self._read_marks[name] = now
            if len(self._read_marks) > 1024:
                self._read_marks.clear()
        try:
            mark = self.root / ACTIVE_DIR / name
            with open(mark, "a"):
                pass
            os.utime(mark)
        except OSError:
            pass

    def note_sent(self, count: int, whole: bool = True) -> None:
        with self._lock:
            self.bytes_out += count
            if whole:
                self.gets += 1

    def prune(self, keep: set[str], older_than_s: float = 0.0) -> int:
        """Delete blobs not in `keep`. Returns how many went.

        Called after a successful merge. Without it a 7B run leaves 14 GB per site
        per round on disk and fills the VM within an hour.
        """
        removed = 0
        now = time.time()
        for entry in self.root.iterdir():
            if entry.name.startswith(".") or not entry.is_file():
                continue
            if entry.name in keep:
                continue
            if older_than_s and (now - entry.stat().st_mtime) < older_than_s:
                continue
            try:
                entry.unlink()
                forget_blob(self.root, entry.name)
                removed += 1
            except OSError as exc:
                logger.warning("could not prune %s: %s", entry.name, exc)
        return removed

    def usage(self) -> dict[str, Any]:
        total = 0
        count = 0
        for entry in self.root.iterdir():
            if entry.is_file() and not entry.name.startswith("."):
                try:
                    total += entry.stat().st_size
                    count += 1
                except FileNotFoundError:
                    continue
        free = shutil.disk_usage(self.root).free
        return {
            "blobs": count,
            "bytes": total,
            "disk_free": free,
            "puts": self.puts,
            "gets": self.gets,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
        }


def _byte_range(header: str | None, size: int) -> tuple[int | None, int]:
    """(start, stop) for a single `bytes=a-b` / `bytes=a-` range, or (None, size).

    Anything else -- no header, several ranges, a suffix range, a range outside the
    blob -- is answered with the whole blob, which every client must accept anyway.
    """
    match = re.fullmatch(r"\s*bytes=(\d+)-(\d*)\s*", header or "")
    if not match:
        return None, size
    start = int(match.group(1))
    stop = int(match.group(2)) + 1 if match.group(2) else size
    if start >= size or stop <= start:
        return None, size
    return start, min(stop, size)


def make_handler(store: BlobStore, token: str, min_free: int = DEFAULT_MIN_FREE, *,
                 merge_reserve: int = 0, io_timeout: float = DEFAULT_IO_TIMEOUT_S):
    def reserve() -> int:
        """Free space an upload must leave: the floor, or the next merge if larger.

        `merge_reserve` is the operator's number; without one it is what the
        aggregator last recorded from the size of its own state files.
        """
        return max(min_free, merge_reserve or store.merge_reserve())

    def refusal(name: str, length: int) -> str | None:
        """Why an upload of `length` bytes cannot be admitted, or None if it can."""
        needed = length - store.staged_bytes(name, length)
        held = reserve()
        free = shutil.disk_usage(store.root).free
        if needed > free - held:
            # Uploads nobody is writing hold allocated space; give that back
            # before turning a live site away.
            removed, _ = store.expire_uploads(PRESSURE_EXPIRY_S)
            if removed:
                free = shutil.disk_usage(store.root).free
        if needed <= free - held:
            return None
        return (
            f"no room for {name}: it needs {needed} bytes, the volume has {free} free "
            f"and {held} of that are reserved for the next merge (new global, "
            f"momentum, wire and delta files) -- prune old blobs, grow the volume, "
            f"or lower --merge-reserve-bytes / --min-free-bytes")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "pww-blobstore/2"
        # Per socket operation: a slow transfer keeps resetting it, a peer that
        # has gone does not.
        timeout = io_timeout

        # --- helpers ---------------------------------------------------------

        def _authorised(self) -> bool:
            if not token:
                return True
            import hmac

            return hmac.compare_digest(self.headers.get("X-DARL-Token", ""), token)

        def _route(self) -> list[str]:
            return self.path.split("?", 1)[0].strip("/").split("/")

        def _blob_name(self) -> str | None:
            path = self.path.split("?", 1)[0].strip("/")
            if not path.startswith("blob/"):
                return None
            return path[len("blob/"):]

        def _send(self, code: int, payload: dict | None = None,
                  close: bool = False) -> None:
            body = json.dumps(payload or {}).encode()
            if close:
                self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if close:
                    self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except OSError:
                # The peer is gone; there is nobody to tell.
                self.close_connection = True

        def _fail(self, code: int, message: str, close: bool = False, **extra) -> None:
            self._send(code, {"error": message, **extra}, close=close)

        def _json_body(self) -> dict | None:
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_JSON_BODY:
                self._fail(411, "a JSON body with Content-Length is required", close=True)
                return None
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, OSError):
                self._fail(400, "body is not JSON", close=True)
                return None
            if not isinstance(body, dict):
                self._fail(400, "body is not a JSON object", close=True)
                return None
            return body

        def log_message(self, fmt: str, *args: Any) -> None:
            # Default logs one line per request to stderr; a 140 GB run makes that
            # noise. Errors are logged explicitly where they happen instead.
            return

        def _digest_headers(self, name: str) -> None:
            """What is known about the digest of `name`, without waiting for it."""
            try:
                record, job = store.lookup(name)
            except BlobStoreError:
                return
            if record is not None:
                self.send_header(TREE_DIGEST_HEADER, record.manifest.digest)
                if record.flat:
                    self.send_header(DIGEST_HEADER, record.flat)
            elif job is not None:
                self.send_header(PENDING_HEADER, str(job.hashed))

        # --- routes ----------------------------------------------------------

        def do_GET(self) -> None:
            route = self.path.split("?", 1)[0].strip("/")
            if route == "health":
                usage = store.usage()
                held = reserve()
                usage["reserve"] = held
                usage["upload_room"] = max(0, usage["disk_free"] - held)
                self._send(200, {"ok": True, "protocol": PROTOCOL,
                                 "part_size": blobhash.PART_SIZE, "usage": usage})
                return
            if not self._authorised():
                self._fail(401, "bad or missing X-DARL-Token")
                return
            if route == "usage":
                self._send(200, store.usage())
                return
            if route.startswith("parts/"):
                self._get_parts(route[len("parts/"):])
                return

            name = self._blob_name()
            if name is None:
                self._fail(404, f"no route {route!r}")
                return
            try:
                handle = store.open_read(name)
            except BlobStoreError as exc:
                self._fail(400, str(exc))
                return
            except FileNotFoundError:
                self._fail(404, f"no blob {name!r}")
                return

            sent = 0
            start = None
            try:
                with handle:
                    size = os.fstat(handle.fileno()).st_size
                    # One byte range, `bytes=a-b` or `bytes=a-`. It is what lets a
                    # client fetch a blob part by part over several connections.
                    start, stop = _byte_range(self.headers.get("Range"), size)
                    if start is None:
                        self.send_response(200)
                    else:
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
                    first, last = (0, size) if start is None else (start, stop)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(last - first))
                    self.send_header("Accept-Ranges", "bytes")
                    self._digest_headers(name)
                    self.end_headers()
                    store.note_read(name)
                    # The kernel copies file to socket; the bytes never enter this
                    # process. The timeout applies to each wait for the socket.
                    while sent < last - first:
                        count = min(1 << 28, last - first - sent)
                        moved = self.connection.sendfile(handle, first + sent, count)
                        if not moved:
                            break
                        sent += moved
                        store.note_read(name)
            except OSError as exc:
                # A site killed at walltime mid-download, or one that went silent.
                # Not an error here; it will pull again when it is requeued.
                logger.info("download of %s ended by peer after %d bytes (%s)",
                            name, sent, exc)
                self.close_connection = True
                return
            store.note_sent(sent, whole=start is None or start == 0)

        def _get_parts(self, name: str) -> None:
            try:
                record, job = store.lookup(name)
            except BlobStoreError as exc:
                self._fail(400, str(exc))
                return
            if record is not None:
                self._send(200, record.manifest.to_dict())
            elif job is not None:
                self._send(202, {"pending": True, "hashed": job.hashed,
                                 "size": job.key[0]})
            else:
                self._fail(404, f"no blob {name!r}")

        def do_HEAD(self) -> None:
            if not self._authorised():
                self._fail(401, "bad or missing X-DARL-Token")
                return
            name = self._blob_name()
            try:
                size = -1 if name is None else store.size(name)
            except BlobStoreError as exc:
                self._fail(400, str(exc))
                return
            if size < 0:
                self._fail(404, "not found")
                return
            self.send_response(200)
            self.send_header("Content-Length", str(size))
            self.send_header("Accept-Ranges", "bytes")
            self._digest_headers(name)
            self.end_headers()

        def do_PUT(self) -> None:
            # close=True on every pre-body rejection: the client is mid-upload, and a
            # kept-alive connection turns a clear 4xx into a broken pipe.
            if not self._authorised():
                self._fail(401, "bad or missing X-DARL-Token", close=True)
                return
            route = self._route()
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if length < 0:
                # Chunked bodies would need de-chunking; every client here is ours
                # and sends a length, so reject rather than half-support it.
                self._fail(411, "Content-Length required (chunked upload unsupported)",
                           close=True)
                return
            if route[0] == "upload" and len(route) == 3:
                self._put_part(route[1], route[2], length)
                return
            name = self._blob_name()
            if name is None:
                self._fail(404, "PUT only to /blob/<name> or /upload/<name>/<part>",
                           close=True)
                return

            try:
                why = refusal(safe_name(name), length)
            except BlobStoreError as exc:
                self._fail(400, str(exc), close=True)
                return
            if why:
                # Refused before a byte is written. `close=True` matters: the client
                # is already streaming the body, and without closing the connection
                # it sees EPIPE on its next write instead of this message. Clients
                # also pre-flight /health so they normally never get here.
                self._fail(507, why, close=True)
                return

            try:
                written = store.receive(name, self.rfile, length,
                                        digest=self.headers.get(DIGEST_HEADER, ""))
            except BlobDigestError as exc:
                # 5xx on purpose: the client retries those, and sending it again
                # is the whole remedy for a transfer that was damaged on the way.
                logger.error("upload refused: %s", exc)
                self._fail(500, str(exc))
                return
            except BlobStoreError as exc:
                logger.warning("upload of %s failed: %s", name, exc)
                self._fail(400, str(exc), close=True)
                return
            except OSError as exc:
                logger.error("upload of %s failed: %s", name, exc)
                self._fail(500, str(exc), close=True)
                return
            logger.info("received %s (%.2f GiB)", name, written / 2**30)
            self._send(201, {"name": name, "bytes": written})

        def _put_part(self, name: str, index_text: str, length: int) -> None:
            try:
                index = int(index_text)
                session = store.find_upload(name)
                if session is None:
                    raise UploadConflict(f"no upload of {name} is open")
                digest = store.write_part(session, index, self.rfile, length)
            except UploadConflict as exc:
                # 409: begin again (no parts named) or send these parts again.
                self._fail(409, str(exc), close=True, parts=exc.parts)
                return
            except (BlobStoreError, ValueError) as exc:
                logger.warning("part %s of %s failed: %s", index_text, name, exc)
                self._fail(400, str(exc), close=True)
                return
            except OSError as exc:
                # Includes the socket timeout of a peer that stopped sending. The
                # part is not journalled, so its space is simply written again.
                logger.warning("part %s of %s failed: %s", index_text, name, exc)
                self._fail(500, str(exc), close=True)
                return
            self._send(200, {"index": index, "digest": digest})

        def do_POST(self) -> None:
            if not self._authorised():
                self._fail(401, "bad or missing X-DARL-Token", close=True)
                return
            route = self._route()
            if route[0] != "upload" or len(route) not in (2, 3) or (
                    len(route) == 3 and route[2] != "commit"):
                self._fail(404, "POST only to /upload/<name> and /upload/<name>/commit",
                           close=True)
                return
            body = self._json_body()
            if body is None:
                return
            name = route[1]
            try:
                if len(route) == 2:
                    size = int(body["size"])
                    why = refusal(safe_name(name), size)
                    if why:
                        self._fail(507, why)
                        return
                    session = store.open_upload(
                        name, size, int(body.get("part_size", blobhash.PART_SIZE)),
                        str(body.get("algo", "b2")))
                    with session.lock:
                        have = {str(index): digest
                                for index, digest in session.parts.items()}
                    self._send(200, {"name": name, "size": session.size,
                                     "part_size": session.part_size,
                                     "algo": session.algo, "have": have})
                    return
                written = store.commit_upload(
                    name, str(body["digest"]), [str(part) for part in body["parts"]])
            except UploadConflict as exc:
                self._fail(409, str(exc), parts=exc.parts)
                return
            except BlobDigestError as exc:
                logger.error("upload refused: %s", exc)
                self._fail(500, str(exc))
                return
            except (BlobStoreError, DigestError, KeyError, TypeError, ValueError) as exc:
                self._fail(400, f"{type(exc).__name__}: {exc}")
                return
            except OSError as exc:
                import errno

                logger.error("upload of %s failed: %s", name, exc)
                full = exc.errno in (errno.ENOSPC, errno.EDQUOT)
                self._fail(507 if full else 500, str(exc))
                return
            logger.info("received %s (%.2f GiB)", name, written / 2**30)
            self._send(201, {"name": name, "bytes": written,
                             "digest": str(body["digest"])})

        def do_DELETE(self) -> None:
            if not self._authorised():
                self._fail(401, "bad or missing X-DARL-Token")
                return
            route = self._route()
            try:
                if route[0] == "upload" and len(route) == 2:
                    gone = store.abort_upload(route[1])
                    self._send(200 if gone else 404, {"deleted": gone})
                    return
                name = self._blob_name()
                if name is None:
                    self._fail(404, "DELETE only to /blob/<name> or /upload/<name>")
                    return
                gone = store.delete(name)
            except BlobStoreError as exc:
                self._fail(400, str(exc))
                return
            self._send(200 if gone else 404, {"deleted": gone})

    return Handler


class _Server(ThreadingHTTPServer):
    # The stdlib default is 5. A round start is every replica opening four ranged
    # connections plus a HEAD at the same instant; past the backlog the kernel drops
    # the SYN and the client sits in its retransmit timer. Seen as connections "far
    # slower than the others", as a total of 40 MiB/s to six replicas from a store
    # that serves 500 MiB/s, and as a HEAD that hung for its full 60 s timeout.
    request_queue_size = 256

    store: BlobStore | None = None
    upload_expiry_s = DEFAULT_UPLOAD_EXPIRY_S
    _swept_at = 0.0

    def handle_error(self, request, client_address) -> None:
        # A site killed at walltime resets its kept-alive connections, and the
        # stdlib prints a traceback for each. That is the normal end of a
        # connection here; anything else still gets the traceback.
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            logger.info("connection from %s ended: %s", client_address[0], exc)
            return
        super().handle_error(request, client_address)

    def service_actions(self) -> None:
        # Called between requests by serve_forever: housekeeping needs no thread.
        now = time.monotonic()
        if self.store is None or now - self._swept_at < 60.0:
            return
        self._swept_at = now
        try:
            removed, freed = self.store.expire_uploads(self.upload_expiry_s)
            if removed:
                logger.warning("removed %d abandoned upload(s), %.2f GiB", removed,
                               freed / 2**30)
            self.store.sweep_orphans()
        except OSError as exc:
            logger.warning("housekeeping failed: %s", exc)


def make_server(store: BlobStore, host: str = "0.0.0.0", port: int = DEFAULT_PORT,
                token: str = "", min_free: int = DEFAULT_MIN_FREE, *,
                merge_reserve: int = 0, io_timeout: float = DEFAULT_IO_TIMEOUT_S,
                upload_expiry_s: float = DEFAULT_UPLOAD_EXPIRY_S) -> ThreadingHTTPServer:
    handler = make_handler(store, token, min_free, merge_reserve=merge_reserve,
                           io_timeout=io_timeout)
    httpd = _Server((host, port), handler)
    httpd.daemon_threads = True
    httpd.store = store
    httpd.upload_expiry_s = upload_expiry_s
    httpd._swept_at = time.monotonic()
    return httpd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PWW central blob store for weight deltas")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--root", required=True,
                   help="directory for blobs -- must be on a volume with room for "
                        "the global model, the momentum buffer and one delta per site")
    p.add_argument("--token", default=os.environ.get("DARL_TOKEN", ""),
                   help="shared secret; clients send it as X-DARL-Token")
    p.add_argument("--min-free-bytes", type=int, default=DEFAULT_MIN_FREE,
                   help="refuse an upload that would leave less than this free")
    p.add_argument("--merge-reserve-bytes", type=int, default=0,
                   help="refuse an upload that would leave less than this free for the "
                        "next merge. 0 (default) uses --model-params if given, else "
                        "what the aggregator records in the blob root from the size "
                        "of its own state files")
    p.add_argument("--model-params", type=float, default=0,
                   help=f"model size in parameters; reserves {MERGE_BYTES_PER_PARAM} "
                        "bytes per parameter for the merge (new global and momentum "
                        "in float32, the bfloat16 wire copy, the int8 global delta)")
    p.add_argument("--io-timeout-s", type=float, default=DEFAULT_IO_TIMEOUT_S,
                   help="drop a connection after one read or send has made no "
                        "progress for this long")
    p.add_argument("--upload-expiry-s", type=float, default=DEFAULT_UPLOAD_EXPIRY_S,
                   help="remove a part-wise upload nobody has written to for this long")
    p.add_argument("--hash-threads", type=int, default=0,
                   help="threads for hashing a blob that arrived without a digest "
                        "(default: cores, at most 8)")
    p.add_argument("--no-fsync", action="store_true",
                   help="do not flush uploads to disk before acknowledging them. For "
                        "benchmarks and tests on scratch volumes only: a machine "
                        "crash can then leave an acknowledged blob incomplete")
    args = p.parse_args(argv)

    setup_logging(rank=0)
    store = BlobStore(args.root, hash_threads=args.hash_threads or None,
                      fsync=not args.no_fsync)
    removed, freed = store.clear_incoming()
    if removed:
        logger.warning(
            "removed %d partial upload(s) (%.2f GiB) left in %s by a previous store "
            "process; their clients retry", removed, freed / 2**30, store.tmp)
    removed, freed = store.expire_uploads(args.upload_expiry_s)
    if removed:
        logger.warning("removed %d abandoned part-wise upload(s) (%.2f GiB)",
                       removed, freed / 2**30)
    usage = store.usage()
    merge_reserve = args.merge_reserve_bytes or int(
        args.model_params * MERGE_BYTES_PER_PARAM)
    logger.info(
        "blob store at %s | %d blob(s), %.2f GiB used, %.2f GiB free, %.2f GiB kept "
        "free for the merge%s",
        store.root, usage["blobs"], usage["bytes"] / 2**30, usage["disk_free"] / 2**30,
        max(args.min_free_bytes, merge_reserve or store.merge_reserve()) / 2**30,
        "" if merge_reserve else " (follows the aggregator's state files)",
    )
    if not args.token:
        logger.warning(
            "no token set -- anyone who can reach this port can replace the global "
            "model. Set --token (or DARL_TOKEN) and firewall the port."
        )
    httpd = make_server(store, args.host, args.port, args.token, args.min_free_bytes,
                        merge_reserve=merge_reserve, io_timeout=args.io_timeout_s,
                        upload_expiry_s=args.upload_expiry_s)
    logger.info("listening on %s:%d", args.host, args.port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
