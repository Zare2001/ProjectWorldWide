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

import errno
import http.client
import os
import random
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from .logging_utils import get_logger
from .tensorio import TensorFile, TensorWriter

logger = get_logger("pww.delta")

CHUNK = 8 << 20
DIGEST_HEADER = "X-PWW-Digest"        # same name as central/blobstore.py
STALL_TIMEOUT_S = 15.0                # a ranged connection silent this long is resumed
STALL_RESTARTS = 4                    # ...this many times per part before the download fails
SHARED_CACHE_WAIT_S = 600.0           # how long to wait for another replica's download
SHARED_CACHE_KEEP_S = 3600.0          # entries older than this are removed


def content_hash(path: str | os.PathLike[str]) -> str:
    """The blob store's content hash of a file (blake2b-128, hex)."""
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()
# Ranged downloads: not worth it below 64 MiB, parts of at least 16 MiB, 1 MiB reads so
# a slow connection is noticed within its window, and at most this many resumes per
# part -- a path that really is slow is then simply used as it is.
RANGED_MIN_BYTES = 64 << 20
RANGED_MIN_PART = 16 << 20
RANGED_READ = 1 << 20
SLOW_WINDOW_S = 10.0
SLOW_RESTARTS = 4
SLOW_FRACTION = 0.3


class BlobTransportError(RuntimeError):
    pass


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


class BlobClient:
    """Streaming HTTP client for the central blob store.

    Uploads and downloads are chunked through a fixed buffer, so a 14 GB transfer
    costs `CHUNK` bytes of RAM. Retries with jittered backoff, like the DARL client
    and for the same reason: a WAN hop from an HPC compute node to a cloud VM fails
    transiently often enough that a run without retries will not finish.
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
        # Generous: a 14 GB upload over a shared WAN link is minutes, not seconds,
        # and a timeout mid-transfer costs a whole DiLoCo round of GPU time.
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.backoff = float(backoff)
        # How long a transfer keeps retrying a store that cannot be REACHED (refused,
        # reset, timed out), in seconds. `retries` alone was about half a minute, so a
        # blob store restarted on the central node -- under two minutes down -- ended
        # every site that was uploading at the time, while the round protocol next to
        # it rode the same outage out on its own 900 s budget. An HTTP error status is
        # an answer, not an outage, and still gets `retries` attempts.
        self.budget = float(budget)
        # A download is split over `streams` connections, and a connection that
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
        handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)
        self.bytes_up = 0
        self.bytes_down = 0

    def _headers(self) -> dict[str, str]:
        return {"X-DARL-Token": self.token} if self.token else {}

    def _attempt(self, description: str, action) -> Any:
        last: Exception | None = None
        started = time.monotonic()
        attempt = answered = 0
        while True:
            unreachable = False
            try:
                result = action()
                if attempt:
                    logger.info("%s succeeded after %d retr%s, %.0fs", description,
                                attempt, "y" if attempt == 1 else "ies",
                                time.monotonic() - started)
                return result
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")[:200]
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
                last = exc if not missing else BlobTransportError(
                    f"{description} rejected ({exc.code}): {body}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = exc
                unreachable = _unreachable(exc)
            attempt += 1
            elapsed = time.monotonic() - started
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
            f"{description} failed after {attempt} attempts over "
            f"{time.monotonic() - started:.0f}s: {last}")

    def _get_ranged(self, name: str, staging: Path) -> int | None:
        """Download `name` into `staging` over several ranged connections.

        Returns the size, or None when the store does not serve byte ranges (an older
        store) or the blob is too small to be worth splitting -- the caller then does
        the plain single-stream download. A transfer error propagates, and the caller's
        retry loop starts the download again.
        """
        head = urllib.request.Request(
            f"{self.url}/blob/{name}", headers=self._headers(), method="HEAD")
        try:
            with self._opener.open(
                    head, timeout=min(self.timeout, STALL_TIMEOUT_S)) as response:
                size = int(response.headers.get("Content-Length") or 0)
                ranged = "bytes" in (response.headers.get("Accept-Ranges") or "")
                expected_digest = response.headers.get(DIGEST_HEADER) or ""
        except urllib.error.HTTPError:
            return None          # let the plain GET report it, as it always has
        if not ranged or size < RANGED_MIN_BYTES:
            return None

        count = min(self.streams, max(1, size // RANGED_MIN_PART))
        step = -(-size // count)
        parts = [(i * step, min(size, (i + 1) * step)) for i in range(count)]
        errors: list[BaseException] = []
        unsupported = threading.Event()
        reconnects = [0]
        rates: dict[int, float] = {}
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

        def fetch(first: int, last: int) -> None:
            position, restarts, stalls = first, 0, 0
            try:
                while position < last and not errors and not unsupported.is_set():
                    request = urllib.request.Request(
                        f"{self.url}/blob/{name}", method="GET",
                        headers={**self._headers(),
                                 "Range": f"bytes={position}-{last - 1}"})
                    try:
                        response = self._opener.open(
                            request, timeout=min(self.timeout, STALL_TIMEOUT_S))
                    except (TimeoutError, socket.timeout):
                        stalls += 1
                        if stalls > STALL_RESTARTS:
                            raise
                        reconnects[0] += 1
                        continue
                    with response:
                        if response.status != 206:
                            unsupported.set()
                            return
                        mark, mark_at = position, time.monotonic()
                        while position < last:
                            try:
                                block = response.read(min(RANGED_READ, last - position))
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
                                break            # resume this part where it stopped
                            if not block:
                                raise ConnectionError(
                                    f"truncated download of {name}: range ended at "
                                    f"{position}, expected {last}")
                            os.pwrite(fd, block, position)
                            position += len(block)
                            window = time.monotonic() - mark_at
                            if window >= SLOW_WINDOW_S:
                                rate = (position - mark) / window
                                rates[first] = rate
                                best = max(rates.values())
                                if (rate < self.slow_rate and rate < SLOW_FRACTION * best
                                        and position < last
                                        and restarts < SLOW_RESTARTS):
                                    restarts += 1
                                    reconnects[0] += 1
                                    break        # resume on a new connection
                                mark, mark_at = position, time.monotonic()
            except BaseException as exc:                              # noqa: BLE001
                errors.append(exc)

        try:
            threads = [threading.Thread(target=fetch, args=part, daemon=True)
                       for part in parts]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            os.close(fd)
        if errors:
            raise errors[0]
        if unsupported.is_set():
            return None
        if reconnects[0]:
            logger.warning(
                "download of %s: %d connection(s) far slower than the others for %.0fs "
                "were dropped and resumed on a new one",
                name, reconnects[0], SLOW_WINDOW_S)
        self._verify(name, staging, expected_digest)
        return size

    @staticmethod
    def _verify(name: str, path: Path, expected: str) -> None:
        """Raise unless the file at `path` hashes to what the store says `name` is.

        A ConnectionError, so the caller's retry loop downloads it again. No digest
        from the store (an older one) means no check, as before.
        """
        if not expected:
            return
        got = content_hash(path)
        if got != expected:
            raise ConnectionError(
                f"download of {name} is damaged: content hash {got}, the store has "
                f"{expected}")

    def put(self, name: str, path: str | os.PathLike[str]) -> int:
        source = Path(path)
        size = source.stat().st_size
        self._preflight(name, size)
        # Hashed from the file before it is sent, so the store can refuse a body
        # that was damaged on the way. About a second per GiB.
        digest = content_hash(source)

        def action() -> int:
            with source.open("rb") as body:
                request = urllib.request.Request(
                    f"{self.url}/blob/{name}", data=body, method="PUT",
                    headers={**self._headers(), "Content-Length": str(size),
                             "Content-Type": "application/octet-stream",
                             DIGEST_HEADER: digest},
                )
                with self._opener.open(request, timeout=self.timeout) as response:
                    response.read()
            return size

        started = time.monotonic()
        written = self._attempt(f"upload of {name}", action)
        elapsed = max(1e-6, time.monotonic() - started)
        self.bytes_up += written
        logger.info(
            "uploaded %s: %.3f GiB in %.0fs (%.0f MiB/s)",
            name, written / 2**30, elapsed, written / elapsed / 2**20,
        )
        return written

    def _remote_digest(self, name: str) -> str:
        """The store's content hash of `name`, '' if it does not say."""
        head = urllib.request.Request(
            f"{self.url}/blob/{name}", headers=self._headers(), method="HEAD")
        for _ in range(2):                       # a stalled HEAD gets one more try
            try:
                with self._opener.open(
                        head, timeout=min(self.timeout, STALL_TIMEOUT_S)) as response:
                    return response.headers.get(DIGEST_HEADER) or ""
            except urllib.error.HTTPError:
                return ""
            except (urllib.error.URLError, OSError):
                continue
        return ""

    def _get_shared(self, name: str, target: Path, cache: Path) -> int | None:
        """Fetch `name` through a directory shared by the replicas of one cluster.

        Measured with six replicas of one site rejoining together: each pulled the
        same 1.07 GiB model over the same uplink, at 7-8 MiB/s apiece, 150 s of idle
        GPUs per replica where one download takes 14 s. With PWW_BLOB_CACHE set to a
        directory they all see, the first to ask downloads it there and the others
        copy it. Entries are named by content hash, written by rename after their
        hash was checked, so a reader never sees a partial or a wrong file.

        Returns None whenever the cache cannot be used (no hash from the store, the
        directory is not writable, the holder of the lock is too slow): the caller
        then downloads directly, exactly as without a cache.
        """
        digest = self._remote_digest(name)
        if not digest:
            return None
        try:
            cache.mkdir(parents=True, exist_ok=True)
            now = time.time()
            for stale in cache.iterdir():                 # nothing here is needed twice
                if now - stale.stat().st_mtime > SHARED_CACHE_KEEP_S:
                    stale.unlink(missing_ok=True)
        except OSError:
            return None
        entry = cache / f"{name}.{digest}"
        lock = cache / f"{name}.{digest}.lock"
        staging = target.with_suffix(target.suffix + ".part")
        deadline = time.monotonic() + SHARED_CACHE_WAIT_S
        holder = False
        try:
            while not entry.is_file():
                try:
                    os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
                    holder = True
                except FileExistsError:
                    try:
                        if time.time() - lock.stat().st_mtime > SHARED_CACHE_WAIT_S:
                            lock.unlink(missing_ok=True)   # its holder died
                            continue
                    except OSError:
                        continue
                    if time.monotonic() > deadline:
                        return None
                    time.sleep(1.0)
                    continue
                if entry.is_file():
                    break
                fetched = cache / f"{name}.{digest}.{os.getpid()}.tmp"
                try:
                    self._get_direct(name, fetched)
                    os.replace(fetched, entry)
                finally:
                    fetched.unlink(missing_ok=True)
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

    def _get_direct(self, name: str, path: str | os.PathLike[str]) -> int:
        target = Path(path)
        staging = target.with_suffix(target.suffix + ".part")

        def action() -> int:
            if self.streams > 1:
                size = self._get_ranged(name, staging)
                if size is not None:
                    os.replace(staging, target)
                    return size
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
                if expected_hdr is not None:
                    expected = int(expected_hdr)
                    if received != expected:
                        raise ConnectionError(
                            f"truncated download of {name}: received {received} bytes, "
                            f"expected {expected}"
                        )
            self._verify(name, staging, expected_digest)
            # Renamed only on a complete transfer, so a killed job cannot leave a
            # truncated global model that the next attempt happily loads.
            os.replace(staging, target)
            return received

        started = time.monotonic()
        try:
            received = self._attempt(f"download of {name}", action)
        finally:
            staging.unlink(missing_ok=True)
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
        import json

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
    is_writer: bool = True,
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
        with streaming per-replica error feedback stored at `ef_path`.
    """
    reshard_fsdp_modules(model_parts)
    use_int8 = dtype == "int8"
    use_sparseloco = dtype == "sparseloco"
    writer: TensorWriter | None = None
    ef_in: TensorFile | None = None
    ef_out: TensorWriter | None = None
    ef_target = Path(ef_path) if (use_sparseloco and ef_path is not None and is_writer) else None
    ef_next = ef_target.with_suffix(ef_target.suffix + ".next") if ef_target is not None else None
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
        if ef_target is not None:
            if ef_target.is_file():
                ef_in = TensorFile(ef_target)
            assert ef_next is not None
            ef_out = TensorWriter(ef_next, meta={"kind": "error_feedback", "round": int(base_round)})
    delta_sq = 0.0
    base_sq = 0.0
    try:
        with TensorFile(reference_path) as reference:
            for key, param in _named_parameters(model_parts):
                # Collective on every rank, in the same order, regardless of who
                # writes -- skipping it on non-writers would deadlock.
                local_full = _full(param)
                if writer is None:
                    continue
                base = reference.get(key, torch.float32).to(local_full.device)
                difference = local_full.to(torch.float32) - base
                delta_sq += float(difference.pow(2).sum())
                base_sq += float(base.pow(2).sum())
                if use_sparseloco:
                    if ef_in is not None and key in ef_in:
                        u = difference + ef_beta * ef_in.get(key, torch.float32).to(local_full.device)
                    else:
                        u = difference
                    residual = writer.add_sparseloco_2bit(
                        key, u, block=sparse_block, k=sparse_k,
                    )
                    if ef_out is not None:
                        ef_out.add(key, residual.to(torch.bfloat16))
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

    if ef_out is not None and ef_target is not None and ef_next is not None:
        ef_out.close()
        os.replace(ef_next, ef_target)

    delta_norm = delta_sq**0.5
    base_norm = base_sq**0.5
    stats = {
        "delta_norm": delta_norm,
        "param_norm": base_norm,
        "drift_ratio": delta_norm / base_norm if base_norm > 0 else 0.0,
    }
    if writer is None:
        return None, stats
    return writer.close(), stats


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
