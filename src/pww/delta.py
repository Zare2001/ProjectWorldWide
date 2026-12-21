"""Out-of-band weight exchange: the cluster side.

The round protocol carries the control plane; the weights travel beside it as a
file. This module is the client half -- streaming HTTP to the central blob store,
and a per-tensor gather/scatter that never materialises a whole model.

Deliberately free of any torchtitan dependency -- it needs only torch and
`pww.tensorio` -- so the transport can be tested without a model, and the central
node can reuse `BlobClient` without pulling in a trainer.

Why per-tensor and not `get_model_state_dict(full_state_dict=True)`
------------------------------------------------------------------
That call all-gathers the *entire* model onto **every** rank. In bfloat16 that is
14 GB per rank at 7B, so 112 GB of host RAM across a LUMI node -- survivable -- and
140 GB per rank at 70B, so 1.1 TB across the node, which is not.

`stream_gather_delta` instead walks the parameters one at a time, calling
`DTensor.full_tensor()` on each, so peak host memory is a small multiple of the
*largest single tensor* (the embedding: ~2 GiB at 7B, ~4 GiB at 70B). Symmetric with
how `central/globalstate.py` merges, and for the same reason.

Every rank calls `full_tensor()` on every parameter in the same order, because it is
a collective. Only rank 0 writes bytes.

Parameters, not buffers
-----------------------
Only `named_parameters()` is exchanged. Qwen3's buffers are RoPE frequency tables,
recomputed deterministically from the config at init -- averaging them across sites
would be a no-op, and one of them is complex-dtyped, which the file format does not
carry. A model with *learned* buffer state (BatchNorm running statistics, say) would
need them included, and that is exactly why the ResNet path pins outer momentum to
zero; Qwen3 is RMSNorm with learned weights and has no such state.

Do not "fix" this by widening it to `named_buffers()`. The inline path's equivalent
did include buffers on the *apply* side, and because the wire never carried them it
filled the RoPE table with uninitialised memory on every round -- silently zeroing
RoPE when the allocator handed back fresh pages, and producing a first-microbatch nan
when it handed back dirty ones. See `titan/params.py::keys_to_load`.

Pipeline parallelism is refused rather than half-supported: with PP each rank holds a
different subset of layers, so a naive walk over `model_parts` has ranks entering
different collectives and the job deadlocks instead of failing.
"""

from __future__ import annotations

import contextlib
import errno
import http.client
import io
import json
import math
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from . import blobhash
from .logging_utils import get_logger
from .tensorio import TensorFile, TensorWriter

logger = get_logger("pww.delta")

CHUNK = 8 << 20
DIGEST_HEADER = "X-PWW-Digest"        # single-pass digest; same names as central/blobstore.py
TREE_DIGEST_HEADER = "X-PWW-Tree-Digest"
PENDING_HEADER = "X-PWW-Digest-Pending"
# A HEAD, a manifest, the begin and the commit of an upload: requests the store
# answers without touching the blob's bytes, so this does not grow with the blob. It
# used to be 15 s around a HEAD that hashed the whole file -- every blob over 6 GB.
CONTROL_TIMEOUT_S = 30.0
STALL_TIMEOUT_S = 15.0                # a data connection silent this long is resumed
STALL_RESTARTS = 4                    # ...this many times IN A ROW with nothing received
# One send on an upload connection, or the wait for a part to be acknowledged (the
# store flushes it to disk first, and eight sites flush at once).
ACK_TIMEOUT_S = 300.0
PART_RETRIES = 3                      # a part that arrives damaged is sent this often again
PENDING_STALL_S = 60.0                # a store hashing a blob must advance this often
NET_BLOCK = 4 << 20                   # upload read/hash/send block
SEND_SLICE = 64 << 10                 # what one socket timeout covers on an upload
SLOW_NOTE_S = 60.0                    # how often a slow upload says that it is moving
PARTIAL_KEEP_S = 6 * 3600.0           # an unfinished download nobody resumed is removed
# Shared cache. The lock is alive while its holder refreshes it, which the holder
# does only while bytes arrive; a fixed allowance for "a download" was right for
# 1 GiB and declared a live 64 GB download dead after ten minutes.
SHARED_LOCK_BEAT_S = 5.0
SHARED_LOCK_DEAD_S = 60.0
# Entries are hard links once taken, so the cache only has to bridge replicas that
# start within minutes of each other: an hour of 64 GB models was 270 GB.
SHARED_CACHE_KEEP_S = 900.0
SHARED_CACHE_KEEP_N = 4


def content_hash(path: str | os.PathLike[str]) -> str:
    """The blob store's content hash of a file: the chunked digest of `blobhash`."""
    return blobhash.content_hash(path)


# 1 MiB reads, so a slow connection is noticed within its window, and at most
# SLOW_RESTARTS resumes per part -- a path that really is slow is then simply used
# as it is. RANGED_MIN_BYTES and RANGED_MIN_PART sized the ranges of the download
# before it went part-wise (parts are `blobhash.PART_SIZE` now, because that is what
# the digest is defined over); nothing reads them, they remain for callers that
# save and restore them.
RANGED_MIN_BYTES = 64 << 20
RANGED_MIN_PART = 16 << 20
RANGED_READ = 1 << 20
SLOW_WINDOW_S = 10.0
SLOW_RESTARTS = 4
SLOW_FRACTION = 0.3


class BlobTransportError(RuntimeError):
    pass


class _Restart(Exception):
    """The store no longer has the upload a part was sent to; begin it again."""


_UNREACHABLE_ERRNOS = frozenset({
    errno.ECONNREFUSED, errno.EHOSTUNREACH, errno.ENETUNREACH, errno.ETIMEDOUT,
    errno.ECONNRESET, errno.EPIPE, errno.ECONNABORTED,
})


def _unreachable(exc: BaseException) -> bool:
    """Whether `exc` means the store could not be reached, as opposed to it answering."""
    seen = 0
    while exc is not None and seen < 4:
        if isinstance(exc, (ConnectionRefusedError, ConnectionResetError,
                            BrokenPipeError, ConnectionAbortedError, socket.timeout,
                            socket.gaierror, http.client.RemoteDisconnected)):
            return True
        if isinstance(exc, OSError) and exc.errno in _UNREACHABLE_ERRNOS:
            return True
        exc = getattr(exc, "reason", None) if isinstance(
            getattr(exc, "reason", None), BaseException) else exc.__cause__
        seen += 1
    return False


def _parse_json(body: bytes, what: str) -> dict:
    """A JSON object from the store, or a ConnectionError the retry loop handles."""
    try:
        parsed = json.loads(body or b"{}")
    except ValueError:
        parsed = None
    if not isinstance(parsed, dict):
        raise ConnectionError(f"{what}: the store's answer is not a JSON object")
    return parsed


class _Wire:
    """One kept-alive connection to the store, for the bytes of a blob.

    `urllib` opens a connection per request and sends a file body 8 KiB at a time
    (measured: 0.17 GB/s on loopback). A part every 64 MiB on a fresh connection
    would also pay TCP slow start a thousand times per blob; this keeps one open
    per stream and moves megabytes per call.
    """

    def __init__(self, client: "BlobClient", timeout: float):
        self.client, self.timeout = client, timeout
        self.conn: http.client.HTTPConnection | None = None
        self.view = memoryview(bytearray(NET_BLOCK))

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except OSError:
                pass
            self.conn = None

    def request(self, method: str, path: str, headers: dict[str, str],
                send_body=None) -> http.client.HTTPResponse:
        """Send one request and return its response, headers read, body not.

        A connection the store closed while it sat idle fails on first use; that
        is retried once on a new one. `send_body(sock)` must be able to run twice.
        """
        while True:
            reused = self.conn is not None
            if self.conn is None:
                self.conn = self.client._connection(self.timeout)
            try:
                self.conn.putrequest(method, self.client._target(path),
                                     skip_accept_encoding=True)
                for key, value in {**self.client._headers(), **headers}.items():
                    self.conn.putheader(key, value)
                self.conn.endheaders()
                if send_body is not None:
                    try:
                        send_body(self.conn.sock)
                    except (BrokenPipeError, ConnectionResetError):
                        # The store refused before the body ended and closed. Its
                        # reason is usually still readable, and worth more than
                        # "broken pipe".
                        if reused:
                            raise
                        try:
                            return self.conn.getresponse()
                        except (OSError, http.client.HTTPException):
                            pass
                        raise
                return self.conn.getresponse()
            except (TimeoutError, socket.timeout):
                self.close()
                raise
            except (ConnectionError, http.client.HTTPException) as exc:
                self.close()
                if reused:
                    continue
                if isinstance(exc, http.client.HTTPException) and not isinstance(
                        exc, ConnectionError):
                    raise ConnectionError(f"{type(exc).__name__}: {exc}") from exc
                raise
            except OSError:
                self.close()
                raise


class BlobClient:
    """Streaming HTTP client for the central blob store.

    A blob moves in parts of `blobhash.PART_SIZE` over `streams` connections, each
    part hashed while it is sent or received and checked on its own, so a transfer
    costs megabytes of RAM whatever its size, a damaged part is repeated alone, and
    a transfer interrupted on either side continues from the parts already done.
    Retries with jittered backoff, like the DARL client and for the same reason: a
    WAN hop from an HPC compute node to a cloud VM fails transiently often enough
    that a run without retries will not finish.
    """

    def __init__(
        self,
        url: str,
        token: str = "",
        *,
        timeout: float = 1800.0,
        retries: int = 5,
        backoff: float = 2.0,
        use_proxy: bool = False,
        budget: float = 900.0,
        streams: int = 4,
        slow_rate: float = 20.0 * 2**20,
    ):
        if not url:
            raise ValueError("blob store URL is required for out-of-band transport")
        self.url = url.rstrip("/")
        self.token = token or os.environ.get("DARL_TOKEN", "")
        # An upper bound on every socket timeout below, never a bound on a transfer:
        # a transfer lasts as long as it keeps making progress. (It was the timeout
        # of one whole-blob request, and 30 minutes is 17 GB at 10 MiB/s.)
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.backoff = float(backoff)
        # How long a transfer keeps retrying a store that cannot be REACHED (refused,
        # reset, timed out), in seconds. `retries` alone was about half a minute, so a
        # blob store restarted on the central node -- under two minutes down -- ended
        # every site that was uploading at the time, while the round protocol next to
        # it rode the same outage out on its own 900 s budget. An HTTP error status is
        # an answer, not an outage, and still gets `retries` attempts. Both counts
        # start again whenever an attempt completed at least one more part.
        self.budget = float(budget)
        # A transfer runs over `streams` connections, and a download connection that
        # falls well behind its siblings (under SLOW_FRACTION of the fastest one over
        # a 10 s window, and under `slow_rate` bytes/s) is dropped and resumed on a
        # new one. Relative, because an absolute floor alone fires on every
        # connection when several sites share the central node's uplink -- twenty
        # connections on a 1 Gbit/s link are about 6 MiB/s each and none of them is
        # at fault -- and reconnecting then only adds churn. One flow from the central node has repeatedly crawled
        # at 3-8 MiB/s while flows next to it ran at 100 -- once for 219 s on a
        # 0.5 GiB file, with every other site idle at the round barrier behind it.
        self.streams = max(1, int(streams))
        self.slow_rate = float(slow_rate)
        self.use_proxy = bool(use_proxy)
        handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)
        self.bytes_up = 0
        self.bytes_down = 0
        # Bumped whenever bytes move; the shared-cache lock is refreshed from it.
        self._activity = 0

    def _headers(self) -> dict[str, str]:
        return {"X-DARL-Token": self.token} if self.token else {}

    # --- connections ------------------------------------------------------------

    def _route(self) -> tuple[str, str, int, str, tuple[str, int] | None]:
        """(scheme, host, port, path prefix, proxy) for the store's URL."""
        parts = urllib.parse.urlsplit(self.url)
        scheme = parts.scheme or "http"
        host = parts.hostname or ""
        port = parts.port or (443 if scheme == "https" else 80)
        proxy = None
        if self.use_proxy and not urllib.request.proxy_bypass(host):
            configured = urllib.request.getproxies().get(scheme, "")
            if configured:
                via = urllib.parse.urlsplit(
                    configured if "//" in configured else f"//{configured}")
                if via.hostname:
                    proxy = (via.hostname, via.port or 80)
        return scheme, host, port, parts.path.rstrip("/"), proxy

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        scheme, host, port, _, proxy = self._route()
        factory = (http.client.HTTPSConnection if scheme == "https"
                   else http.client.HTTPConnection)
        if proxy is None:
            return factory(host, port, timeout=timeout)
        if scheme == "https":
            conn = factory(proxy[0], proxy[1], timeout=timeout)
            conn.set_tunnel(host, port)
            return conn
        return http.client.HTTPConnection(proxy[0], proxy[1], timeout=timeout)

    def _target(self, path: str) -> str:
        scheme, _, _, prefix, proxy = self._route()
        if proxy is not None and scheme != "https":
            return f"{self.url}{path}"          # a plain proxy wants the whole URL
        return f"{prefix}{path}"

    def _call(self, method: str, path: str, payload: dict | None = None,
              timeout: float = CONTROL_TIMEOUT_S) -> tuple[int, Any, bytes]:
        """One small request. Returns (status, headers, body); raises on 4xx/5xx."""
        data = None if payload is None else json.dumps(payload).encode()
        headers = self._headers()
        if data is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, method=method, headers=headers)
        with self._opener.open(request, timeout=min(self.timeout, timeout)) as response:
            return response.status, response.headers, response.read()

    def _beat(self) -> None:
        self._activity += 1

    def _attempt(self, description: str, action, progress=None) -> Any:
        """Run `action` until it succeeds or stops being worth repeating.

        `progress()` is how far the transfer has come. An attempt that failed
        further along than the one before it is a transfer that is alive, and the
        attempt and outage counts start again: giving up after five failures was
        fine for 1 GiB and ends a 64 GB transfer on a link that drops every ten
        minutes, with nine tenths of it done.
        """
        last: Exception | None = None
        started = since = time.monotonic()
        attempt = answered = total = 0
        mark = progress() if progress is not None else None
        while True:
            unreachable = False
            try:
                result = action()
                if total:
                    logger.info("%s succeeded after %d retr%s, %.0fs", description,
                                total, "y" if total == 1 else "ies",
                                time.monotonic() - started)
                return result
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")[:400]
                missing = exc.code == 404 and description.startswith("download")
                if 400 <= exc.code < 500 and exc.code != 429 and not missing:
                    # A 4xx is our fault (bad name, bad token, disk full at 507) and
                    # retrying it just wastes the round.
                    raise BlobTransportError(
                        f"{description} rejected ({exc.code}): {body}"
                    ) from None
                # A blob that is not there yet gets the ordinary retries. The server
                # publishes a model before it announces the round, so this is rare,
                # but a store that had just been restarted answered 404 for a model
                # that appeared seconds later, and the site exited on it.
                last = BlobTransportError(
                    f"{description} rejected ({exc.code}): {body}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = exc
                unreachable = _unreachable(exc)
            if progress is not None:
                now_at = progress()
                if now_at != mark:
                    mark, attempt, answered, since = now_at, 0, 0, time.monotonic()
            attempt += 1
            total += 1
            elapsed = time.monotonic() - since
            if unreachable:
                # Nobody answered: an outage, waited out against the time budget.
                if attempt >= self.retries and elapsed >= self.budget:
                    break
            else:
                # The store answered and the transfer still failed (an error status,
                # a truncated body): that gets `retries` attempts, as before.
                answered += 1
                if answered >= self.retries:
                    break
            # Capped AFTER the jitter, and low: once the store is back, the wait still
            # in progress is pure idle GPU time for a whole site (measured at up to
            # 46 s with a 30 s cap applied before the jitter).
            delay = min(10.0, self.backoff ** min(attempt - 1, 16) * (0.5 + random.random()))
            logger.warning(
                "%s failed (%s), retry %d in %.1fs (%.0fs of %.0fs budget)",
                description, last, attempt, delay, elapsed, self.budget,
            )
            time.sleep(delay)
        raise BlobTransportError(
            f"{description} failed after {total} attempts over "
            f"{time.monotonic() - started:.0f}s: {last}")

    # --- download -----------------------------------------------------------------

    def _head(self, name: str) -> dict[str, Any]:
        """What the store says about `name` without sending it. Raises HTTPError."""
        _, headers, _ = self._call("HEAD", f"/blob/{name}")
        return {
            "size": int(headers.get("Content-Length") or 0),
            "tree": headers.get(TREE_DIGEST_HEADER) or "",
            "flat": headers.get(DIGEST_HEADER) or "",
            "pending": headers.get(PENDING_HEADER) is not None,
        }

    def _manifest(self, name: str) -> blobhash.Manifest:
        """The part digests of `name`.

        A store that was handed a blob without a digest hashes it in the background
        and answers 202 with how far it is. That is waited for as long as the count
        moves -- minutes for a model placed by an older aggregator -- and not at
        all otherwise.
        """
        seen, seen_at, polls = -1, time.monotonic(), 0
        while True:
            status, _, body = self._call("GET", f"/parts/{name}")
            reply = _parse_json(body, f"manifest of {name}")
            if status == 200:
                try:
                    return blobhash.Manifest.from_dict(reply)
                except blobhash.DigestError as exc:
                    raise ConnectionError(f"manifest of {name}: {exc}") from None
            hashed = int(reply.get("hashed", 0) or 0)
            if hashed != seen:
                seen, seen_at = hashed, time.monotonic()
                self._beat()
            elif time.monotonic() - seen_at > PENDING_STALL_S:
                raise ConnectionError(
                    f"the store has not finished hashing {name} and has not advanced "
                    f"for {PENDING_STALL_S:.0f}s")
            polls += 1
            time.sleep(min(2.0, 0.1 * 1.5 ** polls))

    @staticmethod
    def _resumable(staging: Path, state: Path, manifest: blobhash.Manifest) -> set[int]:
        """Parts of `manifest` an earlier process already put in `staging`.

        The state file only says which parts to look at; each is hashed again here
        (several GB/s, against a network that is not) and kept only if it matches,
        so a file that lost pages in a crash, or belongs to another version of the
        blob, costs a re-download of those parts and nothing else.
        """
        try:
            with open(state) as handle:
                raw = json.load(handle)
            if raw.get("digest") != manifest.digest:
                return set()
            if staging.stat().st_size != manifest.size:
                return set()
            claimed = sorted({int(i) for i in raw.get("done", [])
                              if 0 <= int(i) < len(manifest.parts)})
            found = blobhash.hash_parts(staging, manifest.size, algo=manifest.algo,
                                        part_size=manifest.part_size, indices=claimed)
        except (OSError, ValueError, TypeError, AttributeError):
            return set()
        return {i for i, digest in found.items() if digest == manifest.parts[i]}

    def _get_parts(self, name: str, staging: Path, session: dict[str, Any],
                   expect: str = "") -> int:
        """Download `name` into `staging` part by part, each verified as it lands.

        `session` outlives one attempt: the parts in it are not fetched again when
        the caller's retry loop comes back after a failure. Across processes the
        same is done from a state file beside `staging`.
        """
        manifest = self._manifest(name)
        if expect and manifest.digest != expect:
            raise ConnectionError(
                f"{name} is now {manifest.digest} in the store, expected {expect}")
        size, count = manifest.size, len(manifest.parts)
        state = Path(f"{staging}.state")
        if session.get("digest") != manifest.digest:
            session["digest"] = manifest.digest
            session["done"] = self._resumable(staging, state, manifest)
            if session["done"]:
                logger.info("resuming download of %s: %d of %d part(s) already here",
                            name, len(session["done"]), count)
        done: set[int] = session["done"]
        pending = deque(i for i in range(count) if i not in done)
        errors: list[BaseException] = []
        reconnects, damaged = [0], [0]
        rates: dict[int, float] = {}
        lock = threading.Lock()
        fd = os.open(staging, os.O_RDWR | os.O_CREAT, 0o644)   # never O_TRUNC: resume

        def fetch_part(wire: _Wire, worker: int, index: int) -> bytes:
            first, length = blobhash.part_span(index, size, manifest.part_size)
            last = first + length
            hasher = blobhash.new_hasher(manifest.algo)
            position, restarts, stalls = first, 0, 0
            while position < last and not errors:
                try:
                    response = wire.request(
                        "GET", f"/blob/{name}",
                        {"Range": f"bytes={position}-{last - 1}"})
                except (TimeoutError, socket.timeout):
                    stalls += 1
                    if stalls > STALL_RESTARTS:
                        raise
                    reconnects[0] += 1
                    continue
                if response.status != 206:
                    body = response.read(400)
                    wire.close()
                    raise urllib.error.HTTPError(
                        f"{self.url}/blob/{name}", response.status,
                        f"part {index} of {name}", response.headers, io.BytesIO(body))
                mark, mark_at = position, time.monotonic()
                while position < last:
                    try:
                        got = response.readinto(
                            wire.view[:min(RANGED_READ, len(wire.view), last - position)])
                    except (TimeoutError, socket.timeout):
                        # Nothing at all for STALL_TIMEOUT_S: the connection
                        # is dead, not slow. The rate check below never sees
                        # it, because it runs only when a read returns. With
                        # the transfer's own 60 s timeout this failed the
                        # whole download and started it again: the same
                        # 71 s, three times in four hours, on one path.
                        stalls += 1
                        if stalls > STALL_RESTARTS:
                            raise
                        reconnects[0] += 1
                        wire.close()
                        break                # resume this part where it stopped
                    except http.client.HTTPException as exc:
                        wire.close()
                        raise ConnectionError(
                            f"truncated download of {name}: {type(exc).__name__} "
                            f"at {position}") from exc
                    if not got:
                        wire.close()
                        raise ConnectionError(
                            f"truncated download of {name}: range ended at "
                            f"{position}, expected {last}")
                    block = wire.view[:got]
                    hasher.update(block)
                    os.pwrite(fd, block, position)
                    position += got
                    stalls = 0               # it moved: the limit is on silence in a row
                    self._beat()
                    window = time.monotonic() - mark_at
                    if window >= SLOW_WINDOW_S:
                        rate = (position - mark) / window
                        rates[worker] = rate
                        best = max(rates.values())
                        if (rate < self.slow_rate and rate < SLOW_FRACTION * best
                                and position < last
                                and restarts < SLOW_RESTARTS):
                            restarts += 1
                            reconnects[0] += 1
                            wire.close()
                            break            # resume on a new connection
                        mark, mark_at = position, time.monotonic()
            return blobhash.finish(hasher)

        def worker(number: int) -> None:
            wire = _Wire(self, min(self.timeout, STALL_TIMEOUT_S))
            try:
                while not errors:
                    with lock:
                        if not pending:
                            return
                        index = pending.popleft()
                    for _ in range(PART_RETRIES + 1):
                        got = fetch_part(wire, number, index)
                        if errors or got == manifest.parts[index]:
                            break
                        # This part alone is fetched again; the others stand.
                        damaged[0] += 1
                        logger.warning(
                            "download of %s: part %d arrived damaged (hash %s, the "
                            "store has %s); fetching it again", name, index,
                            got.hex(), manifest.parts[index].hex())
                    else:
                        raise ConnectionError(
                            f"download of {name} is damaged: part {index} hashes to "
                            f"{got.hex()}, the store has {manifest.parts[index].hex()}")
                    if errors:
                        return
                    with lock:
                        done.add(index)
                        try:
                            blobhash.dump_json(state, {
                                "digest": manifest.digest, "size": size,
                                "done": sorted(done)})
                        except OSError:
                            pass             # only costs a resume its head start
            except BaseException as exc:                              # noqa: BLE001
                errors.append(exc)
            finally:
                wire.close()

        try:
            if os.fstat(fd).st_size != size:
                os.ftruncate(fd, size)
                try:
                    # Room for all of it now: a full disk is then an error before
                    # the first part instead of after the last.
                    if hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(fd, 0, size)
                except OSError as exc:
                    if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                        raise
            threads = [threading.Thread(target=worker, args=(number,), daemon=True)
                       for number in range(min(self.streams, len(pending)))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            os.close(fd)
        if errors:
            raise errors[0]
        if reconnects[0]:
            logger.warning(
                "download of %s: %d connection(s) silent for %.0fs or far slower "
                "than the others were dropped and resumed on a new one",
                name, reconnects[0], STALL_TIMEOUT_S)
        state.unlink(missing_ok=True)
        return size

    @staticmethod
    def _verify(name: str, path: Path, expected: str) -> None:
        """Raise unless the file at `path` hashes to the single-pass digest an older
        store sent for `name`.

        A ConnectionError, so the caller's retry loop downloads it again. No digest
        from the store means no check, as before.
        """
        if not expected:
            return
        got = blobhash.flat_hash(path)
        if got != expected:
            raise ConnectionError(
                f"download of {name} is damaged: content hash {got}, the store has "
                f"{expected}")

    # --- upload ---------------------------------------------------------------------

    def put(self, name: str, path: str | os.PathLike[str]) -> int:
        source = Path(path)
        size = source.stat().st_size
        self._preflight(name, size)
        # What this upload has established so far, across attempts: the digests of
        # the parts this process has hashed, and how many bytes the store confirmed.
        session: dict[str, Any] = {"local": {}, "acked": 0, "root": ""}

        def action() -> int:
            if self._store_protocol() < 2:
                return self._put_single(name, source, size)
            return self._put_parts(name, source, size, session)

        started = time.monotonic()
        written = self._attempt(f"upload of {name}", action,
                                progress=lambda: session["acked"])
        elapsed = max(1e-6, time.monotonic() - started)
        self.bytes_up += written
        logger.info(
            "uploaded %s: %.3f GiB in %.0fs (%.0f MiB/s)",
            name, written / 2**30, elapsed, written / elapsed / 2**20,
        )
        return written

    def _store_protocol(self) -> int:
        """2 for a store that takes part-wise uploads, 1 for one that does not."""
        try:
            return int(self.health().get("protocol", 1) or 1)
        except urllib.error.HTTPError:
            return 1
        except ValueError:
            return 1

    def _put_single(self, name: str, source: Path, size: int) -> int:
        """One PUT with the single-pass digest: all a store one version back takes."""
        digest = blobhash.flat_hash(source)

        def blocks():
            view = memoryview(bytearray(min(NET_BLOCK, max(1, size))))
            with source.open("rb", buffering=0) as body:
                while True:
                    got = body.readinto(view)
                    if not got:
                        return
                    yield view[:got]

        request = urllib.request.Request(
            f"{self.url}/blob/{name}", data=blocks(), method="PUT",
            headers={**self._headers(), "Content-Length": str(size),
                     "Content-Type": "application/octet-stream",
                     DIGEST_HEADER: digest},
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            response.read()
        return size

    def _put_parts(self, name: str, source: Path, size: int,
                   session: dict[str, Any]) -> int:
        """Upload `source` as blob `name` in parts; only the commit makes it visible.

        Nothing is hashed before the first byte leaves: each part is hashed as it
        is sent, the store hashes what it receives and answers with that, and a
        part the two disagree on is sent again by itself. The store keeps the parts
        it has across its own restarts and this client's, and says which on begin;
        those are hashed locally (far faster than sending them) and skipped.
        """
        algo = session.setdefault("algo", blobhash.preferred_algo())
        part_size = blobhash.PART_SIZE
        count = blobhash.part_count(size, part_size)
        local: dict[int, str] = session["local"]
        if session["root"]:
            # A commit whose answer was lost: the blob may already be there.
            try:
                if self._head(name)["tree"] == session["root"]:
                    return size
            except urllib.error.HTTPError:
                pass
        src = os.open(source, os.O_RDONLY)
        try:
            for _ in range(PART_RETRIES + 1):
                _, _, body = self._call("POST", f"/upload/{name}", {
                    "size": size, "part_size": part_size, "algo": algo})
                have = {int(index): str(digest) for index, digest in
                        _parse_json(body, f"upload of {name}").get("have", {}).items()}
                unknown = [index for index in have if index not in local]
                if unknown:
                    hashed = blobhash.hash_parts(source, size, algo=algo,
                                                 part_size=part_size, indices=unknown)
                    local.update({index: digest.hex() for index, digest in hashed.items()})
                    kept = sum(1 for index in unknown if local[index] == have[index])
                    logger.info("resuming upload of %s: the store already holds %d of "
                                "%d part(s)", name, kept, count)
                todo = deque(index for index in range(count)
                             if index not in local or have.get(index) != local[index])
                if todo and not self._send_parts(name, src, size, algo, todo, session):
                    continue                    # the store lost the upload; begin again
                parts = [local[index] for index in range(count)]
                session["root"] = blobhash.tree_digest(
                    algo, size, part_size, (bytes.fromhex(part) for part in parts))
                try:
                    # The store flushes the blob to disk in this request.
                    self._call("POST", f"/upload/{name}/commit", {
                        "digest": session["root"], "parts": parts, "size": size},
                        timeout=ACK_TIMEOUT_S)
                    return size
                except urllib.error.HTTPError as exc:
                    if exc.code != 409:
                        raise
                    refused = _parse_json(exc.read(), f"commit of {name}")
                    logger.warning("commit of %s refused (%s); sending again what the "
                                   "store names", name, refused.get("error"))
        finally:
            os.close(src)
        raise ConnectionError(
            f"upload of {name} did not settle after {PART_RETRIES + 1} rounds of "
            f"sending the parts the store asked for")

    def _send_parts(self, name: str, src: int, size: int, algo: str,
                    todo: deque, session: dict[str, Any]) -> bool:
        """Send the parts in `todo` over `streams` connections.

        Returns False if the store answered that the upload has to be begun again.
        """
        part_size = blobhash.PART_SIZE
        local: dict[int, str] = session["local"]
        errors: list[BaseException] = []
        restart = threading.Event()
        lock = threading.Lock()

        def send(wire: _Wire, index: int) -> str | None:
            """The digest the store computed, or None if it differs from ours."""
            offset, length = blobhash.part_span(index, size, part_size)
            box: list[Any] = [None]

            def body(sock) -> None:
                hasher = box[0] = blobhash.new_hasher(algo)
                done = 0
                moved = [0]
                noted = [time.monotonic(), 0]
                while done < length:
                    got = os.preadv(
                        src, [wire.view[:min(len(wire.view), length - done)]],
                        offset + done)
                    if got <= 0:
                        raise OSError(f"{name}: source ended at {offset + done}")
                    hasher.update(wire.view[:got])
                    # In slices, because the socket timeout bounds one `sendall`
                    # as a whole, not the wait for its next byte: a 4 MiB block on
                    # a link doing 12 KiB/s takes longer than ACK_TIMEOUT_S, and
                    # the upload "timed out" while it was moving the whole time
                    # (measured: 22 MB on a degraded path at about 100 kbit/s,
                    # abandoned at 300 s, begun again from the first byte, for
                    # ever). A slice is small enough that the timeout means what
                    # it says: nothing got through for that long.
                    sent = 0
                    while sent < got:
                        step = min(SEND_SLICE, got - sent)
                        sock.sendall(wire.view[sent:sent + step])
                        sent += step
                        self._beat()
                        moved[0] = done + sent
                        now = time.monotonic()
                        if now - noted[0] >= SLOW_NOTE_S:
                            rate = (moved[0] - noted[1]) / (now - noted[0])
                            noted[0], noted[1] = now, moved[0]
                            if rate < self.slow_rate:
                                logger.warning(
                                    "upload of %s part %d is slow but moving: %s of "
                                    "%s bytes, %.0f KiB/s over the last %.0fs",
                                    name, index, f"{moved[0]:,}", f"{length:,}",
                                    rate / 1024, SLOW_NOTE_S)
                    done += got

            response = wire.request(
                "PUT", f"/upload/{name}/{index}",
                {"Content-Length": str(length),
                 "Content-Type": "application/octet-stream"}, body)
            payload = response.read()
            if response.will_close:
                wire.close()
            if response.status == 409:
                raise _Restart(payload.decode(errors="replace")[:200])
            if response.status != 200:
                raise urllib.error.HTTPError(
                    f"{self.url}/upload/{name}/{index}", response.status,
                    f"part {index} of {name}", response.headers, io.BytesIO(payload))
            mine = blobhash.finish(box[0]).hex()
            theirs = str(_parse_json(payload, f"part {index} of {name}").get("digest"))
            return mine if mine == theirs else None

        def worker() -> None:
            wire = _Wire(self, min(self.timeout, ACK_TIMEOUT_S))
            try:
                while not errors and not restart.is_set():
                    with lock:
                        if not todo:
                            return
                        index = todo.popleft()
                    for _ in range(PART_RETRIES + 1):
                        digest = send(wire, index)
                        if digest is not None:
                            break
                        logger.warning("upload of %s: part %d arrived damaged at the "
                                       "store; sending it again", name, index)
                    else:
                        raise ConnectionError(
                            f"upload of {name} is damaged: part {index} arrived "
                            f"changed {PART_RETRIES + 1} times")
                    with lock:
                        local[index] = digest
                        session["acked"] += blobhash.part_span(index, size, part_size)[1]
            except _Restart as exc:
                logger.warning("upload of %s: %s; beginning it again", name, exc)
                restart.set()
            except BaseException as exc:                              # noqa: BLE001
                errors.append(exc)
            finally:
                wire.close()

        threads = [threading.Thread(target=worker, daemon=True)
                   for _ in range(min(self.streams, len(todo)))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return not restart.is_set()

    # --- shared cache -----------------------------------------------------------------

    def _remote_digest(self, name: str) -> str:
        """The store's content hash of `name`, '' if it does not say."""
        for _ in range(2):                       # a stalled HEAD gets one more try
            try:
                head = self._head(name)
                if head["pending"]:
                    return self._manifest(name).digest
                return head["tree"] or head["flat"]
            except urllib.error.HTTPError:
                return ""
            except (urllib.error.URLError, OSError):
                continue
        return ""

    @staticmethod
    def _sweep_cache(cache: Path) -> None:
        """Remove what the shared cache no longer needs.

        Anything idle for SHARED_CACHE_KEEP_S -- entries are touched when taken, a
        download in progress writes its staging file and refreshes its lock -- and
        complete entries beyond the newest few. Replicas hold hard links, so this
        frees space only once they have moved on too, and takes nothing from them.
        """
        try:
            keep_s = float(os.environ.get("PWW_BLOB_CACHE_KEEP_S", "") or SHARED_CACHE_KEEP_S)
        except ValueError:
            keep_s = SHARED_CACHE_KEEP_S
        now = time.time()
        complete: list[tuple[float, Path]] = []
        for path in cache.iterdir():
            try:
                age = now - path.stat().st_mtime
                if age > keep_s:
                    path.unlink(missing_ok=True)
                elif not path.name.endswith((".lock", ".tmp", ".part", ".state", ".dead")):
                    complete.append((age, path))
            except OSError:
                continue
        for age, path in sorted(complete)[SHARED_CACHE_KEEP_N:]:
            if age > SHARED_LOCK_DEAD_S:
                path.unlink(missing_ok=True)

    @staticmethod
    def _break_lock(lock: Path, stamp: int) -> None:
        """Remove a lock whose holder stopped refreshing it at `stamp`.

        Renamed away first and checked: between a waiter's last look and its unlink
        another waiter may have removed the dead lock and taken a fresh one, and
        unlinking by name would have removed that one.
        """
        grave = lock.with_name(f"{lock.name}.{os.getpid()}.{threading.get_ident()}.dead")
        try:
            os.rename(lock, grave)
        except OSError:
            return
        try:
            if grave.stat().st_mtime_ns != stamp:
                try:
                    os.link(grave, lock)         # a live holder's; put it back
                except OSError:
                    pass
        except OSError:
            pass
        finally:
            grave.unlink(missing_ok=True)

    @contextlib.contextmanager
    def _holding(self, lock: Path):
        """Keep `lock` fresh for as long as this client is moving bytes."""
        stop = threading.Event()

        def beat() -> None:
            seen = self._activity
            while not stop.wait(SHARED_LOCK_BEAT_S):
                if self._activity != seen:
                    seen = self._activity
                    try:
                        os.utime(lock)
                    except OSError:
                        return

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()

    def _get_shared(self, name: str, target: Path, cache: Path) -> int | None:
        """Fetch `name` through a directory shared by the replicas of one cluster.

        Measured with six replicas of one site rejoining together: each pulled the
        same 1.07 GiB model over the same uplink, at 7-8 MiB/s apiece, 150 s of idle
        GPUs per replica where one download takes 14 s. With PWW_BLOB_CACHE set to a
        directory they all see, the first to ask downloads it there and the others
        hard-link it (or copy it, checking the copy, where a link is not possible).
        Entries are named by content hash and renamed into place after every part
        was verified, so a reader never sees a partial or a wrong file, and has no
        reason to hash it again.

        Returns None whenever the cache cannot be used (no hash from the store, the
        directory is not writable): the caller then downloads directly, exactly as
        without a cache.
        """
        digest = self._remote_digest(name)
        if not digest:
            return None
        try:
            cache.mkdir(parents=True, exist_ok=True)
            self._sweep_cache(cache)
        except OSError:
            return None
        chunked = blobhash.parse_digest(digest) is not None
        entry = cache / f"{name}.{digest}"
        lock = cache / f"{name}.{digest}.lock"
        staging = target.with_suffix(target.suffix + ".link")
        holder = False
        seen: tuple[int | None, float] = (None, time.monotonic())
        try:
            while not entry.is_file():
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
                    holder = True
                except FileExistsError:
                    # Alive while its mtime keeps changing, as watched from here on
                    # this node's own clock: the holder is on another node and the
                    # stamp comes from the file server, so neither is compared with
                    # the time of day.
                    try:
                        stamp = lock.stat().st_mtime_ns
                    except OSError:
                        continue
                    now = time.monotonic()
                    if stamp != seen[0]:
                        seen = (stamp, now)
                    elif now - seen[1] > SHARED_LOCK_DEAD_S:
                        self._break_lock(lock, stamp)
                        seen = (None, now)
                        continue
                    time.sleep(1.0)
                    continue
                if entry.is_file():
                    break
                # One staging name per entry, not per process: a holder that died
                # left verified parts there, and whoever takes the lock next
                # continues from them.
                fetched = cache / f"{name}.{digest}.tmp"
                with self._holding(lock):
                    self._get_direct(name, fetched, expect=digest if chunked else "")
                os.replace(fetched, entry)
            try:
                os.utime(entry)
            except OSError:
                pass
            staging.unlink(missing_ok=True)
            linked = False
            if os.environ.get("PWW_BLOB_CACHE_LINK", "1") != "0":
                try:
                    os.link(entry, staging)
                    linked = True
                except OSError:
                    pass                         # another filesystem, or no links
            if not linked:
                if chunked:
                    try:
                        blobhash.copy_verified(entry, staging, digest)
                    except blobhash.DigestError as exc:
                        logger.warning("shared blob cache entry %s is damaged (%s); "
                                       "removing it and downloading directly", entry, exc)
                        entry.unlink(missing_ok=True)
                        return None
                else:
                    import shutil

                    shutil.copyfile(entry, staging)
                    self._verify(name, staging, digest)
            os.replace(staging, target)
            size = target.stat().st_size
            if not holder:
                # The holder's download was counted where it happened.
                self.bytes_down += size
                logger.info("took %s from the shared cache %s (%.3f GiB, downloaded once "
                            "by another replica)", name, cache, size / 2**30)
            return size
        except OSError as exc:
            logger.warning("shared blob cache %s not usable for %s (%s); downloading "
                           "directly", cache, name, exc)
            return None
        finally:
            staging.unlink(missing_ok=True)
            if holder:
                lock.unlink(missing_ok=True)

    def get(self, name: str, path: str | os.PathLike[str]) -> int:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shared = os.environ.get("PWW_BLOB_CACHE", "")
        if shared:
            size = self._get_shared(name, target, Path(shared))
            if size is not None:
                return size
        return self._get_direct(name, target)

    @staticmethod
    def _sweep_partials(directory: Path, keep: Path) -> None:
        """Remove unfinished downloads in `directory` that nobody came back for."""
        now = time.time()
        try:
            for state in directory.glob("*.part.state"):
                staging = state.with_name(state.name[:-len(".state")])
                if staging == keep:
                    continue
                newest = max(p.stat().st_mtime for p in (state, staging) if p.exists())
                if now - newest > PARTIAL_KEEP_S:
                    staging.unlink(missing_ok=True)
                    state.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass

    def _get_direct(self, name: str, path: str | os.PathLike[str],
                    expect: str = "") -> int:
        target = Path(path)
        staging = target.with_suffix(target.suffix + ".part")
        state = Path(f"{staging}.state")
        self._sweep_partials(target.parent, staging)
        session: dict[str, Any] = {"digest": None, "done": set()}

        def action() -> int:
            try:
                head = self._head(name)
            except urllib.error.HTTPError:
                head = None      # let the plain GET report it, as it always has
            if head is not None and (head["tree"] or head["pending"]):
                size = self._get_parts(name, staging, session, expect)
                # Renamed only when every part is in and verified, so a killed job
                # cannot leave a truncated global model that the next attempt
                # happily loads.
                os.replace(staging, target)
                return size
            # A store one version back: one stream, checked against its single-pass
            # digest after the last byte.
            request = urllib.request.Request(
                f"{self.url}/blob/{name}", headers=self._headers(), method="GET"
            )
            received = 0
            with self._opener.open(request, timeout=self.timeout) as response:
                expected_hdr = response.headers.get("Content-Length")
                expected_digest = response.headers.get(DIGEST_HEADER) or ""
                with staging.open("wb") as out:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        out.write(block)
                        received += len(block)
                        self._beat()
                if expected_hdr is not None:
                    expected = int(expected_hdr)
                    if received != expected:
                        raise ConnectionError(
                            f"truncated download of {name}: received {received} bytes, "
                            f"expected {expected}"
                        )
            self._verify(name, staging, expected_digest)
            os.replace(staging, target)
            return received

        started = time.monotonic()
        try:
            received = self._attempt(f"download of {name}", action,
                                     progress=lambda: len(session["done"]))
        except BaseException:
            # Verified parts are worth keeping for the process that tries next;
            # anything else is not.
            if not session["done"] or not state.exists():
                staging.unlink(missing_ok=True)
                state.unlink(missing_ok=True)
            raise
        elapsed = max(1e-6, time.monotonic() - started)
        self.bytes_down += received
        logger.info(
            "downloaded %s: %.3f GiB in %.0fs (%.0f MiB/s)",
            name, received / 2**30, elapsed, received / elapsed / 2**20,
        )
        return received

    def _preflight(self, name: str, size: int) -> None:
        """Check there is room before streaming gigabytes at the store.

        Without this, a store that refuses the upload does so *after* the client has
        started sending the body, and the client sees a broken pipe rather than the
        reason -- which for a once-per-round 16 GiB transfer is an expensive way to
        learn the disk is full. One small GET buys a usable error message.

        Deliberately advisory: a failure to pre-flight does not stop the upload, since
        the store enforces the same limit itself and a transient failure here should
        not cost a round.
        """
        try:
            usage = self.health().get("usage", {})
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not pre-flight %s (%s); uploading anyway", name, exc)
            return
        free = int(usage.get("disk_free", 0) or 0)
        if free and size > free:
            raise BlobTransportError(
                f"cannot upload {name}: it is {size / 2**30:.2f} GiB and the blob "
                f"store has {free / 2**30:.2f} GiB free. The central node needs room "
                f"for the global model, the momentum buffer and one delta per site -- "
                f"see the disk budget logged at startup."
            )

    def exists(self, name: str) -> bool:
        request = urllib.request.Request(
            f"{self.url}/blob/{name}", headers=self._headers(), method="HEAD"
        )
        try:
            with self._opener.open(request, timeout=60.0):
                return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            return False

    def health(self) -> dict[str, Any]:
        request = urllib.request.Request(f"{self.url}/health", method="GET")
        with self._opener.open(request, timeout=30.0) as response:
            return json.loads(response.read() or b"{}")


# --- per-tensor gather / scatter -------------------------------------------


def reshard_fsdp_modules(model_parts: list[nn.Module]) -> int:
    """Put every FSDP2 module back in its sharded state. Returns how many were not.

    Call this before reading or writing parameters from outside a forward/backward.
    Between rounds, `named_parameters()` is not guaranteed to hand back the model's
    real weights, and the exception is not an edge case -- it is where the model
    keeps `norm.weight` and `output.weight`.

    torchtitan's `apply_fsdp` gives the last group `reshard_after_forward=False`
    ("do not reshard_after_forward the last layers ... since FSDP would prefetch them
    immediately after the forward pass"), which is a real speed win in a training
    loop, where the backward reshards for free. Validation has no backward: it is
    `@torch.no_grad()`, so FSDP2 registers no post-backward hook, `post_forward`
    early-returns out of `reshard()`, and the group is left UNSHARDED once the
    validator finishes. In that state `module.norm.weight` is FSDP2's
    `_unsharded_param` -- a bfloat16 view aliasing the all-gather output buffer --
    instead of the float32 DTensor that owns the weights.

    Two things then go wrong on the outer round that follows a validation, and only
    one of them is loud:
    -   scatter writes the incoming global weights into that buffer. The write
        appears to work and reads back correctly, and then the next forward
        all-gathers the buffer from the sharded parameters it never touched, so the
        aggregated weights are silently discarded for exactly those two tensors.
        Measured on 2 ranks: write 3.5, read 3.5, forward, read 1.0.
    -   the copy can also fail outright with `CUDA error: invalid argument`
        (`hipErrorInvalidValue` on LUMI) when that buffer's storage is not live --
        FSDP2 frees an unsharded parameter by resizing its storage to zero while
        leaving the tensor's sizes intact, so the copy targets a pointer that is no
        longer backed.

    `reshard()` is per-module and not recursive, hence the walk. It is local -- no
    collective -- so it needs no rank ordering, and it is a no-op on a group that is
    already sharded, which is every group in a run that has not validated yet.

    Do not call this from inside a forward or between forward and backward: the
    unsharded parameters are live there and freeing them is what FSDP's own
    pre-backward unshard exists to undo.
    """
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:  # torch built without FSDP2; nothing is sharded
        return 0

    unsharded = 0
    for part in model_parts:
        for module in part.modules():
            if not isinstance(module, FSDPModule):
                continue
            # `to_local` is the DTensor marker used throughout this codebase; its
            # absence on an FSDP-managed parameter means the module is unsharded.
            if any(
                not hasattr(param, "to_local")
                for param in module.parameters(recurse=False)
            ):
                unsharded += 1
            module.reshard()
    if unsharded:
        logger.debug(
            "resharded %d FSDP module(s) left unsharded by a no-grad forward before "
            "touching parameters", unsharded,
        )
    return unsharded


_WRAPPER_PREFIXES = ("_checkpoint_wrapped_module.", "_orig_mod.")


def canonical_param_key(name: str) -> str:
    """Strip transparent PyTorch wrapper prefixes from a parameter/state-dict key.

    Activation checkpointing wraps blocks under ``_checkpoint_wrapped_module.`` and
    ``torch.compile`` wraps blocks under ``_orig_mod.``. Removing both guarantees that
    sites running different AC or compile settings emit identical canonical tensor keys
    on the wire and in global state.
    """
    for prefix in _WRAPPER_PREFIXES:
        name = name.replace(prefix, "")
    return name


def _named_parameters(model_parts: list[nn.Module]) -> Iterator[tuple[str, torch.Tensor]]:
    """Every learned tensor, in an order identical on all ranks.

    Sorted, not insertion-ordered: `full_tensor()` is a collective, so a rank that
    walked the parameters in a different order would deadlock against the others. A
    sort makes the order a property of the names rather than of module construction.
    """
    if len(model_parts) != 1:
        raise BlobTransportError(
            f"out-of-band transport does not support pipeline parallelism "
            f"({len(model_parts)} model parts). With PP each rank holds different "
            f"layers, so a shared walk over parameters would have ranks entering "
            f"different collectives and deadlocking. Use "
            f"parallelism.pipeline_parallel_degree = 1."
        )
    # Strip activation-checkpoint and torch.compile wrapper prefixes (matching
    # titan/params.py::owned_tensors) so sites with different AC/compile settings
    # produce identical tensor keys.
    named = {
        canonical_param_key(key): param
        for key, param in model_parts[0].named_parameters()
    }
    for key in sorted(named):
        yield key, named[key]


def _full(tensor: torch.Tensor) -> torch.Tensor:
    """The unsharded value of one parameter. Collective when sharded."""
    full_tensor = getattr(tensor, "full_tensor", None)
    if full_tensor is None:
        return tensor.detach()
    return full_tensor().detach()


def _write_shard_into(param: torch.Tensor, full_value: torch.Tensor) -> None:
    """Copy the slice of `full_value` this rank owns into `param`, in place.

    Device as well as dtype, and the device half is not optional: `full_value` reaches
    here from a TensorFile, which builds every tensor with torch.frombuffer and so
    always hands back CPU -- its `dtype` argument does not touch device. `param` under
    FSDP2 is a DTensor on a CUDA mesh, and distribute_tensor requires its input on that
    mesh, raising "Expected all tensors to be on the same device" otherwise.

    The inline path resolves the target device exactly this way (see
    titan/params.py: `incoming.to(dtype=..., device=target_device)`); this one converted
    dtype alone, so it could only ever work on a CPU-only model. It stayed invisible
    until blob transport carried a real run for the first time.
    """
    target = param.to_local().device if hasattr(param, "to_local") else param.device
    value = full_value.to(dtype=param.dtype, device=target)
    if not hasattr(param, "device_mesh"):
        param.detach().copy_(value)
        return
    from torch.distributed.tensor import distribute_tensor

    sharded = distribute_tensor(value, param.device_mesh, param.placements)
    param.detach().to_local().copy_(sharded.to_local())


def stream_apply_global(
    model_parts: list[nn.Module], path: str | os.PathLike[str]
) -> int:
    """Load a global model from a local file into the sharded model, tensor by tensor.

    Every rank reads the same local file -- no broadcast. Cheaper than one: the file
    is already on this node's disk after the download, and reading a tensor from page
    cache beats an all-ranks broadcast of the whole model.
    """
    reshard_fsdp_modules(model_parts)
    applied = 0
    with TensorFile(path) as source:
        for key, param in _named_parameters(model_parts):
            if key not in source:
                raise BlobTransportError(
                    f"global model at {path} has no tensor {key!r} -- it was built "
                    f"from a different model.flavor or tokenizer"
                )
            _write_shard_into(param, source.get(key, torch.float32))
            applied += 1
    return applied


def stream_write_full(
    model_parts: list[nn.Module],
    out_path: str | os.PathLike[str],
    *,
    meta: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.float32,
    is_writer: bool = True,
) -> Path | None:
    """Write the whole model, tensor by tensor. Used to seed a cold-start run.

    float32 by default, unlike the delta: this becomes the durable global model that
    every later round is built on, so it is the one artefact worth storing at higher
    precision than the compute dtype.
    """
    reshard_fsdp_modules(model_parts)
    writer = TensorWriter(out_path, meta={"kind": "full", **(meta or {})}) if is_writer else None
    try:
        for key, param in _named_parameters(model_parts):
            full_value = _full(param)
            if writer is not None:
                writer.add(key, full_value.to(dtype))
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    return writer.close() if writer is not None else None


EF_STAGED_SUFFIX = ".next"
EF_PENDING_SUFFIX = ".pending"
# Elements per step of the chunked helpers below. Small on purpose: a temporary of
# this size is reused from the allocator's cache, where one of 64 MB is mapped and
# page-faulted afresh on every step -- measured 10-25x slower per element on CPU.
_STREAM_CHUNK = 1 << 22


class ErrorFeedbackState:
    """One cluster's sparse-upload residual on disk, and the rule for when it counts.

    The residual `e = u - Q(u)` is only the right thing to carry forward if `Q(u)`
    actually reached the global model. That is decided on the central node, rounds
    after the delta was encoded, and it can go either way: the upload can fail, the
    result can arrive after the round closed, the merge can drop the contribution
    (stale base round, non-finite, diverged), or the site can be asked to train the
    same round again. Replacing the residual at encode time gets every one of those
    wrong -- the sent part is lost for good, or the old residual is added twice.

    So there are three files, and a residual moves forward one step at a time:

      `<path>.next`     written by `stream_gather_delta` while it encodes. Its delta
                        has not been uploaded. Never read; deleted at the next round.
      `<path>.pending`  the delta was uploaded (`mark_uploaded`). Whether it was
                        merged is not known yet.
      `<path>`          committed: the residual of the last delta known to be merged.
                        The only file an encode ever reads.

    `begin_round` settles `.pending` at the start of the next fit: promoted if the
    central node merged that delta, deleted if not -- in which case the committed
    residual is still the one from before, exactly as if the lost round had never
    been trained, which is also what happens to a dense delta that is not merged.

    Every file carries the base round of the delta it came from, and the state is
    nothing but these files, so a restarted site process resolves it the same way.

    Identity. A residual is only meaningful to the run, cluster, model and encoding
    that produced it, and a file name says none of that reliably: production leaves
    the run id at its default, so a new run started in a dump folder an older one
    used found that run's residual under its own name and added it to its first
    delta. `identity` is what this process is (see `ef_identity`); every file is
    stamped with it by `stream_gather_delta` and one that does not carry exactly
    the same values is deleted, never added -- a pending one counts as not merged.
    """

    def __init__(self, path: str | os.PathLike[str], *, max_age: int = 8,
                 identity: dict[str, Any] | None = None):
        self.identity = dict(identity or {})
        self.path = Path(path)
        self.staged = self.path.with_suffix(self.path.suffix + EF_STAGED_SUFFIX)
        self.pending = self.path.with_suffix(self.path.suffix + EF_PENDING_SUFFIX)
        # A residual is an update measured against a global model `age` merges old.
        # The merge refuses a stale delta outright; a residual that old is the same
        # thing arriving by another door. 0 disables the limit.
        self.max_age = int(max_age)

    @staticmethod
    def round_of(path: Path) -> int | None:
        """Base round of the delta a residual file belongs to; None if unusable."""
        if not path.is_file():
            return None
        try:
            with TensorFile(path) as handle:
                return int(handle.meta["round"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    ADVISORY = frozenset({"model", "k", "block"})
    """Identity fields that are stamped and reported but do not gate a residual."""

    def foreign(self, path: Path) -> str:
        """Why the residual at `path` is not this process's to use; '' if it is."""
        if not self.identity:
            return ""
        try:
            with TensorFile(path) as handle:
                meta = dict(handle.meta)
        except (OSError, ValueError, KeyError, TypeError):
            return "unreadable"
        if meta.get("kind") != "error_feedback":
            return f"kind is {meta.get('kind')!r}"
        for key, want in self.identity.items():
            got = meta.get(key)
            if key in self.ADVISORY:
                # Recorded, not required. A residual tensor of another shape is
                # refused where it would be added (`stream_gather_delta`), which is
                # the check that matters; a whole-file gate on a hash of the live
                # model's parameter list depends on that list reading the same at
                # the start of every round, and one that did not would discard
                # every residual of a healthy run.
                if got != want:
                    logger.warning(
                        "the residual at %s records %s %r, this process has %r; "
                        "kept (tensors of another shape are ignored one by one)",
                        path.name, key, got, want)
                continue
            if key == "run" and got != want and isinstance(got, str) \
                    and isinstance(want, str):
                # "<run id>|<instance>". The instance comes from the central node,
                # and a side that did not learn it has "". Unknown is not
                # "another run": only two known, different instances are.
                got_run, _, got_instance = got.partition("|")
                want_run, _, want_instance = want.partition("|")
                if got_run == want_run and (not got_instance or not want_instance):
                    continue
            if got != want:
                return f"its {key} is {got!r}, this process has {want!r}"
        return ""

    def begin_round(self, base_round: int, merged_round: int | None = None) -> int | None:
        """Settle what the previous round left behind. Returns the base round of the
        committed residual this round should add in, or None if there is none.

        `merged_round` is the central node's word on it: the base round of the last
        merge that included this cluster's delta (negative for none). When the
        central node does not say (None), a pending residual is taken as merged if
        the merge counter has moved past its round -- right whenever the site was
        merged or the round did not merge at all, wrong when the round merged
        without this site.
        """
        base_round = int(base_round)
        for leftover in (self.staged, self.staged.with_suffix(self.staged.suffix + ".tmp")):
            leftover.unlink(missing_ok=True)

        if self.pending.is_file():
            pending_round = self.round_of(self.pending)
            # Which rule decided is part of the message: "not merged" alone could
            # not be told apart from "merged, and the residual refused for another
            # reason", and the second is a fault to be found, not a normal event.
            why_not = ""
            if pending_round is None:
                why_not = "its residual file cannot be read"
            elif pending_round >= base_round:
                # The round it was uploaded for is being trained again (or the
                # merge counter went backwards): it was not merged.
                why_not = (f"round {pending_round} is being trained again "
                           f"(the model is at round {base_round})")
            else:
                foreign = self.foreign(self.pending)
                if foreign:
                    # Another run's, cluster's or encoding's upload: not ours.
                    why_not = f"its residual is not this process's ({foreign})"
                elif merged_round is not None and int(merged_round) != pending_round:
                    why_not = (f"the central node says this cluster's last merged "
                               f"delta is of round {int(merged_round)}")
            if not why_not:
                os.replace(self.pending, self.path)
            else:
                logger.warning(
                    "the delta for round %s was not merged; dropping its residual "
                    "and keeping the previous one: %s", pending_round, why_not)
                self.pending.unlink(missing_ok=True)

        if not self.path.is_file():
            return None
        committed_round = self.round_of(self.path)
        if committed_round is None or committed_round >= base_round:
            logger.warning(
                "discarding the error-feedback residual at %s: %s", self.path,
                "unreadable" if committed_round is None else
                f"it is from round {committed_round}, not before round {base_round}")
            self.path.unlink(missing_ok=True)
            return None
        why = self.foreign(self.path)
        if why:
            logger.warning(
                "discarding the error-feedback residual at %s: %s. It belongs to "
                "another run, cluster, model or encoding and is not added.",
                self.path, why)
            self.path.unlink(missing_ok=True)
            return None
        if self.max_age > 0 and base_round - committed_round > self.max_age:
            logger.warning(
                "discarding the error-feedback residual from round %d: %d merges old "
                "at round %d (limit %d)", committed_round, base_round - committed_round,
                base_round, self.max_age)
            self.path.unlink(missing_ok=True)
            return None
        return committed_round

    def mark_uploaded(self) -> None:
        """The delta this round's residual belongs to is in the blob store."""
        if self.staged.is_file():
            os.replace(self.staged, self.pending)

    def discard_staged(self) -> None:
        """This round's delta is not being uploaded; its residual never applies."""
        self.staged.unlink(missing_ok=True)

    def reset(self) -> None:
        """No residual at all: this cluster is uploading dense deltas (a warm-up
        announced by the central node), and whatever an earlier sparse round left
        must not be added when sparse uploads begin."""
        for path in (self.staged, self.pending, self.path):
            path.unlink(missing_ok=True)

    def discard_pending(self) -> None:
        """The central node said the uploaded delta will not be merged (the result
        arrived after its round closed): its residual never applies either."""
        if self.pending.is_file():
            logger.warning(
                "the uploaded delta was not accepted for merging; dropping its "
                "residual and keeping the previous one")
            self.pending.unlink(missing_ok=True)


def ef_identity(model_parts: list[nn.Module], *, run: str, cluster: str,
                block: int, k: int, beta: float = 1.0,
                ef_dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """What a residual file must say about itself to be added to a delta here.

    `model` is a hash over every parameter's canonical name and full shape, so a
    residual left by another model flavor, vocabulary or layer count is refused as
    a whole rather than tensor by tensor (a tensor that merely broadcasts, or a
    file that lacks half the keys, used to be taken). Shapes come from the
    parameter objects; nothing is gathered.
    """
    import hashlib

    digest = hashlib.blake2b(digest_size=12)
    for key, param in _named_parameters(model_parts):
        digest.update(f"{key}:{tuple(int(d) for d in param.shape)};".encode())
    return {
        "format": "sparseloco_2bit",
        "run": str(run),
        "cluster": str(cluster),
        "model": digest.hexdigest(),
        "block": int(block),
        "k": int(k),
        "ef_dtype": str(ef_dtype).replace("torch.", ""),
    }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


EF_HISTORY = 8
"""How many recent delta norms a residual file remembers."""
EF_MIN_HISTORY = 3
"""Fewer than this and the bounds below have nothing to compare with; they are off."""


def _sum_sq(tensor: torch.Tensor) -> float:
    """Sum of squares, a chunk at a time.

    `tensor.pow(2).sum()` builds a second copy of the tensor to reduce it, which for
    an embedding is gigabytes. Non-finite if any element is.
    """
    flat = tensor.reshape(-1)
    total = 0.0
    for start in range(0, flat.numel(), _STREAM_CHUNK):
        chunk = flat[start:start + _STREAM_CHUNK].to(torch.float32)
        total += float(chunk.square().sum())
    return total


def _add_into(target: torch.Tensor, source: torch.Tensor, alpha: float = 1.0) -> None:
    """`target += alpha * source` in place, a chunk at a time.

    `source` may be another dtype and on another device; converting it whole would
    be one more full-size float32 copy on the device.
    """
    flat = target.view(-1)
    src = source.reshape(-1)
    for start in range(0, flat.numel(), _STREAM_CHUNK):
        stop = start + _STREAM_CHUNK
        flat[start:stop].add_(
            src[start:stop].to(device=flat.device, dtype=flat.dtype), alpha=alpha)


def stream_gather_delta(
    model_parts: list[nn.Module],
    reference_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    base_round: int,
    cluster: str,
    tokens: int,
    dtype: torch.dtype | str = torch.bfloat16,
    ef_path: str | os.PathLike[str] | None = None,
    ef_beta: float = 1.0,
    sparse_block: int = 256,
    sparse_k: int = 8,
    ef_out_path: str | os.PathLike[str] | None = None,
    ef_dtype: torch.dtype = torch.bfloat16,
    ef_meta: dict[str, Any] | None = None,
    ef_max_ratio: float = 0.0,
    ef_outlier_factor: float = 0.0,
    is_writer: bool = True,
    device_reference: Any = None,
) -> tuple[Path | None, dict[str, float]]:
    """Write `local - reference` per tensor. Returns (path on the writer, drift stats).

    `base_round` is stamped into the file and the central node refuses any delta whose
    base round is not current -- which is what stops a cluster killed at walltime and
    requeued hours later from contributing an update computed against a global model
    that has since moved on.

    Supported `dtype` modes:
      - `torch.bfloat16` (default): dense bf16 delta (2 bytes/param)
      - `"int8"`: per-tensor symmetric int8 quantization (~1 byte/param)
      - `"sparseloco"`: SparseLoCo block Top-k (`k/block`, default 8/256 = 3.125%)
        + 2-bit symmetric quantization (~0.039 bytes/param, ~51x smaller than bf16)
        with streaming per-replica error feedback.

    Error feedback (`"sparseloco"` only). The residual at `ef_path` is added to the
    delta before encoding, scaled by `ef_beta` once per merge since it was produced
    (its `round`), so a site that sat out rounds decays it as if it had been there.
    `ef_path` is only ever read. The new residual goes to `ef_out_path` (default
    `ef_path` + ".next") and it is the caller's to promote, once it knows the delta
    was merged -- see `ErrorFeedbackState`. Committing it here, before the upload,
    loses the sent part of the update whenever the delta is then not merged.

    A non-finite delta is never encoded, in any format: nothing is written, no
    residual is produced, and the path returned is None. The walk still visits every
    parameter, because the other ranks are in the same collectives. A residual with
    a NaN in it would be added to every later delta, which is the end of that site's
    contribution for the rest of the run; and the int8 encoder used to turn a tensor
    holding a NaN into all zeros (`absmax > 0` is false for NaN), which the central
    node then merged as "this site did not move that tensor".

    Bounding the residual (`"sparseloco"` only; both off at 0, the default here --
    the round client turns them on). The residual holds 97% of every delta, and
    with nothing to bound it one bad round is not one bad upload as it is for a
    dense delta: it is banked whole and re-sent, largest entries first, for tens of
    rounds (measured: a site with one diverged phase uploaded 50x a normal delta's
    norm 4 rounds later and 14x 18 rounds later). Each residual file remembers the
    norms of the last `EF_HISTORY` deltas that were banked, and against their median:

      `ef_outlier_factor`  a delta whose norm is more than this many times the median
                           is still uploaded -- whether to merge it is the central
                           node's decision, as for any format -- but its residual is
                           not banked: the file written for this round is empty.
      `ef_max_ratio`       a carried residual whose norm is more than this many
                           times the median is scaled down to that before it is
                           added (a damaged file with finite values, or one that
                           grew past anything a healthy run produces).

    Neither does anything until `EF_MIN_HISTORY` norms are known, and in a healthy
    run neither ever fires: the residual settles at a few times the delta norm and
    consecutive delta norms differ by a small factor. `stats` says when one did.
    `ef_meta` is stamped into the residual file; see `ErrorFeedbackState`.
    """
    # `device_reference` (`pww.sparsedevice.DeviceShards`): the reference is held
    # on the devices, each rank its own rows, and `reference_path` is not read.
    # Each rank subtracts on its own rows and the difference is gathered where the
    # parameter used to be; the writer gets the same float32 values it formed from
    # the file, so what is encoded and written is the same bytes.
    reshard_fsdp_modules(model_parts)
    use_int8 = dtype == "int8"
    use_sparseloco = dtype == "sparseloco"
    writer: TensorWriter | None = None
    ef_in: TensorFile | None = None
    ef_out: TensorWriter | None = None
    ef_scale = float(ef_beta)
    ef_history: list[float] = []
    ef_capped = 0.0
    ef_carried_norm = 0.0
    ef_target = Path(ef_path) if (use_sparseloco and ef_path is not None and is_writer) else None
    if ef_target is not None and ef_out_path is None:
        ef_out_path = ef_target.with_suffix(ef_target.suffix + EF_STAGED_SUFFIX)
    if not (use_sparseloco and is_writer):
        ef_out_path = None
    if is_writer:
        writer = TensorWriter(
            out_path,
            meta={
                "kind": "delta",
                "base_round": int(base_round),
                "cluster": cluster,
                "tokens": int(tokens),
                "dtype": (
                    "sparseloco_2bit" if use_sparseloco
                    else ("int8_sym" if use_int8 else str(dtype).replace("torch.", ""))
                ),
            },
        )
        try:
            if ef_target is not None and ef_target.is_file():
                try:
                    ef_in = TensorFile(ef_target)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    # Damaged since the round began (`ErrorFeedbackState.begin_round`
                    # had read it). Losing the residual costs one round's remainder;
                    # raising here cost the whole phase that had just been trained.
                    logger.error("the error-feedback residual at %s cannot be opened "
                                 "(%s); encoding this round without it", ef_target, exc)
                    ef_in = None
            if ef_in is not None:
                try:
                    age = int(base_round) - int(ef_in.meta["round"])
                except (KeyError, TypeError, ValueError):
                    age = 1
                ef_scale = float(ef_beta) ** max(1, age)
                try:
                    ef_history = [float(x) for x in ef_in.meta.get("delta_norms", [])
                                  if math.isfinite(float(x)) and float(x) > 0.0][-EF_HISTORY:]
                    ef_carried_norm = float(ef_in.meta.get("norm", 0.0) or 0.0)
                except (TypeError, ValueError):
                    ef_history, ef_carried_norm = [], 0.0
                if (ef_max_ratio > 0.0 and len(ef_history) >= EF_MIN_HISTORY
                        and math.isfinite(ef_carried_norm)):
                    limit = float(ef_max_ratio) * _median(ef_history)
                    if ef_carried_norm * ef_scale > limit > 0.0:
                        logger.warning(
                            "the error-feedback residual of round %s has norm %.4g, "
                            "more than %gx the median delta norm of the last %d "
                            "rounds (%.4g); scaling it to that before adding it",
                            ef_in.meta.get("round"), ef_carried_norm * ef_scale,
                            ef_max_ratio, len(ef_history), _median(ef_history))
                        ef_scale *= limit / (ef_carried_norm * ef_scale)
                        ef_capped = 1.0
            if ef_out_path is not None:
                ef_out = TensorWriter(
                    ef_out_path,
                    meta={"kind": "error_feedback", "round": int(base_round),
                          "cluster": cluster, "block": int(sparse_block),
                          "k": int(sparse_k), "beta": float(ef_beta),
                          **(ef_meta or {})},
                )
        except BaseException:
            writer.abort()
            if ef_in is not None:
                ef_in.close()
            raise
    delta_sq = 0.0
    base_sq = 0.0
    residual_sq = 0.0
    nonfinite_key: str | None = None
    try:
        with (contextlib.nullcontext() if device_reference is not None
              else TensorFile(reference_path)) as reference:
            for key, param in _named_parameters(model_parts):
                if device_reference is not None:
                    # Collective on every rank like `_full` below, and in its place.
                    difference, shard_sq = device_reference.difference(key, param)
                    base_sq += shard_sq
                    if writer is None:
                        continue
                else:
                    # Collective on every rank, in the same order, regardless of who
                    # writes -- skipping it on non-writers would deadlock.
                    local_full = _full(param)
                    if writer is None:
                        continue
                    base = reference.get(key, torch.float32).to(local_full.device)
                    base_sq += _sum_sq(base)
                    # `base` is done with, so the difference is built in its storage:
                    # one float32 copy of the tensor on the device, not three.
                    difference = base.neg_()
                    _add_into(difference, local_full)
                    del base
                tensor_sq = _sum_sq(difference)
                delta_sq += tensor_sq
                if nonfinite_key is not None:
                    continue
                if not math.isfinite(tensor_sq):
                    nonfinite_key = key
                    writer.abort()
                    if ef_out is not None:
                        ef_out.abort()
                    continue
                if use_sparseloco:
                    carried = None
                    if ef_in is not None and key in ef_in:
                        try:
                            carried = ef_in.get(key)
                        except (OSError, ValueError, RuntimeError, KeyError) as exc:
                            # A file whose footer is whole and whose data is not. It
                            # raised here every round, after the phase had trained,
                            # until someone deleted the file by hand.
                            logger.error(
                                "error-feedback residual for %r cannot be read (%s); "
                                "ignoring it", key, exc)
                    if carried is not None:
                        if tuple(carried.shape) != tuple(difference.shape):
                            logger.warning(
                                "error-feedback residual for %r has shape %s, the "
                                "parameter %s; ignoring it", key,
                                tuple(carried.shape), tuple(difference.shape))
                        elif not math.isfinite(_sum_sq(carried)):
                            logger.error(
                                "error-feedback residual for %r is non-finite; "
                                "ignoring it", key)
                        else:
                            _add_into(difference, carried, alpha=ef_scale)
                        del carried
                    residual = writer.add_sparseloco_2bit(
                        key, difference, block=sparse_block, k=sparse_k, inplace=True,
                    )
                    if ef_out is not None:
                        stored = residual.to(ef_dtype)
                        residual_sq += _sum_sq(stored)
                        ef_out.add(key, stored)
                        del stored
                elif use_int8:
                    writer.add_quantized_int8(key, difference)
                else:
                    writer.add(key, difference.to(dtype))
    except BaseException:
        if writer is not None:
            writer.abort()
        if ef_out is not None:
            ef_out.abort()
        raise
    finally:
        if ef_in is not None:
            ef_in.close()

    if device_reference is not None:
        # Every rank summed its own rows of the reference. Collective.
        base_sq = device_reference.total(base_sq)
    delta_norm = delta_sq**0.5
    base_norm = base_sq**0.5
    stats = {
        "delta_norm": delta_norm,
        "param_norm": base_norm,
        "drift_ratio": delta_norm / base_norm if base_norm > 0 else 0.0,
    }
    if writer is None:
        return None, stats
    if nonfinite_key is not None:
        logger.error(
            "the delta is non-finite (first at %r); no delta and no residual "
            "were written", nonfinite_key)
        return None, stats
    path = writer.close()
    if ef_out is not None:
        outlier = (
            ef_outlier_factor > 0.0 and len(ef_history) >= EF_MIN_HISTORY
            and delta_norm > float(ef_outlier_factor) * _median(ef_history))
        if outlier:
            # Uploaded like any delta; not banked. The file still exists, empty, so
            # the history the next rounds are judged against survives this one.
            logger.error(
                "this round's delta has norm %.4g, more than %gx the median of the "
                "last %d rounds (%.4g): its unsent remainder is NOT carried into "
                "later rounds, and the remainder carried so far is dropped with it",
                delta_norm, ef_outlier_factor, len(ef_history), _median(ef_history))
            meta = dict(ef_out.meta)
            ef_out.abort()
            ef_out = TensorWriter(ef_out_path, meta=meta)
            ef_out.meta.update({"delta_norms": ef_history, "norm": 0.0,
                                "outlier_round": int(base_round)})
            stats["ef_outlier"] = 1.0
        else:
            ef_out.meta.update({
                "delta_norms": (ef_history + [delta_norm])[-EF_HISTORY:],
                "norm": residual_sq**0.5})
        ef_out.close()
        stats["ef_norm"] = 0.0 if outlier else residual_sq**0.5
        stats["ef_carried_norm"] = ef_carried_norm * ef_scale if ef_in is not None else 0.0
        if ef_capped:
            stats["ef_capped"] = 1.0
    return path, stats


def blob_names(run_id: str, round_index: int, cluster: str = "") -> dict[str, str]:
    """Blob names for one round.

    Flat and predictable rather than content-addressed, so an operator can see at a
    glance what a round produced, and so a re-upload after a retry overwrites rather
    than accumulating. The blob store validates these against a strict allowlist, so
    they must stay `[A-Za-z0-9._-]`.
    """
    safe_run = "".join(c if c.isalnum() or c in "._-" else "-" for c in run_id) or "run"
    safe_cluster = "".join(c if c.isalnum() or c in "._-" else "-" for c in cluster)
    names = {"global": f"{safe_run}-global-r{round_index}.pww"}
    if safe_cluster:
        names["delta"] = f"{safe_run}-delta-r{round_index}-{safe_cluster}.pww"
    return names
