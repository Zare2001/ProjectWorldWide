"""Token shards read from an object store, for a corpus no single site can hold.

`shards.ShardedTokenCorpus` memory-maps every shard from local disk, which is the
one place the training path assumes the whole corpus is staged on the site. DARL
itself never did: it leases *positions*, and a site maps position -> block ->
window range -> (shard, byte offset) on its own (`darl/space.py`). So streaming is
a reader change, and this module is that reader.

The unit is the chunk
---------------------
A chunk is ``chunk_windows`` consecutive windows -- set to the DARL block size, so
one leased block is exactly one chunk. No window straddles a shard, so a chunk is
one contiguous byte range per shard it touches: one HTTP range request, or two when
it crosses a shard boundary. At block_size 1024, seq_len 2048 and uint32 that is
~8.4 MB, the size object stores are comfortable serving.

A chunk is downloaded into a local cache file and memory-mapped from there, so
`window_tokens` costs what it costs on the local reader once the chunk is present.
Only the chunks of the lease in hand (and the prefetched next one) are on disk; the
cache is evicted as phases pass (`evict`).

Sharing a cache between ranks
-----------------------------
Every data-parallel rank reads windows from every block of a phase, so every rank
needs every chunk. When the cache directory is on a shared filesystem the ranks
would each download the same bytes; a per-chunk lock file (``O_EXCL``) makes one of
them fetch and the rest wait for the file to appear. A node-local cache directory
works too -- each node then fetches its own copy, which is unavoidable there.

Two kinds of failure, kept apart on purpose
-------------------------------------------
`StreamFetchError.corrupt` distinguishes "the store did not answer" from "the store
answered with bytes that cannot be tokens". DARL quarantines a block that fails
`max_attempts` times, which is the right response to corrupt data and exactly the
wrong one to a flaky network: three bad minutes on a WAN link would retire good
blocks from the epoch permanently. The caller (`darl_dataloader`) releases a lease
with `count_attempt` set only for the corrupt kind.

The only content check available without per-chunk checksums in the manifest is
that every token id is below ``vocab_size``. It is cheap and it catches the real
failure -- a truncated or mis-offset object read as uint32 is noise, and noise is
out of range almost immediately. A missing object (404) is deliberately *not*
treated as corrupt: a mistyped URL would otherwise quarantine the entire corpus.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ..logging_utils import get_logger
from .shards import DTYPES, MANIFEST_NAME, Manifest

logger = get_logger("pww.titan.stream")


class StreamFetchError(RuntimeError):
    """A chunk could not be staged. `corrupt` says whose fault it is."""

    def __init__(self, message: str, *, corrupt: bool = False, chunk: int | None = None):
        super().__init__(message)
        self.corrupt = corrupt
        self.chunk = chunk


# --- where the bytes come from ---------------------------------------------------


class FileBackend:
    """A directory. For tests, and for staging from a parallel filesystem that holds
    the corpus onto node-local NVMe."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)

    def read_all(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def read_range(self, path: str, start: int, length: int) -> bytes:
        with open(self.root / path, "rb") as fh:
            fh.seek(start)
            return fh.read(length)

    def describe(self) -> str:
        return f"file://{self.root}"


class HttpBackend:
    """Plain HTTP(S) range requests against ``<base>/<shard path>``.

    Covers a public-read bucket, a presigned-prefix gateway, or any static file
    server. stdlib only, like `darl.client`, and with the same proxy rule: the
    environment's http_proxy is ignored unless `use_proxy` is set.
    """

    def __init__(self, base_url: str, *, headers: dict[str, str] | None = None,
                 use_proxy: bool = False, timeout: float = 60.0):
        self.base = base_url.rstrip("/")
        self.headers = dict(headers or {})
        self.timeout = float(timeout)
        handlers = [] if use_proxy else [urllib.request.ProxyHandler({})]
        self._opener = urllib.request.build_opener(*handlers)

    def _get(self, path: str, extra: dict[str, str] | None = None) -> tuple[int, bytes]:
        request = urllib.request.Request(f"{self.base}/{path}",
                                         headers={**self.headers, **(extra or {})})
        with self._opener.open(request, timeout=self.timeout) as response:
            return response.status, response.read()

    def read_all(self, path: str) -> bytes:
        return self._get(path)[1]

    def read_range(self, path: str, start: int, length: int) -> bytes:
        status, body = self._get(path, {"Range": f"bytes={start}-{start + length - 1}"})
        if status != 206:
            # A server that ignores Range answers 200 with the whole multi-GB shard.
            # Reading that per chunk would look like a slow network, not a bug.
            raise StreamFetchError(
                f"{self.base}/{path}: expected 206 Partial Content for a range "
                f"request, got {status} -- the store does not honour Range"
            )
        return body

    def describe(self) -> str:
        return self.base


class S3Backend:
    """``s3://bucket/prefix`` through boto3, for a private bucket that needs SigV4.

    boto3 is imported here and not at module scope, so it stays an optional
    dependency. Credentials and the endpoint come from the usual AWS_* environment
    (``AWS_ENDPOINT_URL`` for a non-AWS store such as Ceph).
    """

    def __init__(self, url: str):
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError(
                "an s3:// stream URL needs boto3 (pip install boto3); alternatively "
                "use an https:// URL for a public-read or gateway-fronted bucket"
            ) from exc
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket, self.prefix = bucket, prefix.strip("/")
        self._client = boto3.client("s3")
        self._url = url.rstrip("/")

    def _key(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path

    def read_all(self, path: str) -> bytes:
        return self._client.get_object(Bucket=self.bucket, Key=self._key(path))["Body"].read()

    def read_range(self, path: str, start: int, length: int) -> bytes:
        reply = self._client.get_object(Bucket=self.bucket, Key=self._key(path),
                                        Range=f"bytes={start}-{start + length - 1}")
        return reply["Body"].read()

    def describe(self) -> str:
        return self._url


def open_backend(url: str, *, use_proxy: bool = False, timeout: float = 60.0) -> Any:
    if url.startswith("s3://"):
        return S3Backend(url)
    if url.startswith(("http://", "https://")):
        return HttpBackend(url, use_proxy=use_proxy, timeout=timeout)
    if url.startswith("file://"):
        return FileBackend(url[len("file://"):])
    return FileBackend(url)


def default_cache_dir() -> str:
    """$PWW_STREAM_CACHE, else node-local scratch where Slurm provides it."""
    explicit = os.environ.get("PWW_STREAM_CACHE")
    if explicit:
        return explicit
    base = os.environ.get("TMPDIR") or "/tmp"
    return os.path.join(base, f"pww-stream-{os.environ.get('USER', 'user')}")


# --- the corpus ------------------------------------------------------------------


class StreamingTokenCorpus:
    """`ShardedTokenCorpus`'s interface over a remote store and a local chunk cache.

    ``window_tokens(i)`` reads from the cached chunk holding window *i*, fetching it
    first if it is not there. The intended use is that it *is* there: the dataloader
    calls `ensure` for a phase's chunks before reading, and `prefetch` for the next
    lease while the current one trains.
    """

    # Seconds after which a lock file whose holder has not refreshed it is taken to
    # belong to a dead process. A holder refreshes on every attempt.
    STALE_LOCK_S = 120.0

    def __init__(
        self,
        backend: Any,
        manifest: Manifest,
        cache_dir: str | os.PathLike[str],
        *,
        chunk_windows: int,
        threads: int = 16,
        retries: int = 4,
        max_open: int = 512,
    ):
        if chunk_windows < 1:
            raise ValueError(f"chunk_windows must be >= 1, got {chunk_windows}")
        if manifest.dtype not in DTYPES:
            raise ValueError(f"unknown shard dtype {manifest.dtype!r}")
        self.backend = backend
        self.manifest = manifest
        self.chunk_windows = int(chunk_windows)
        self.retries = max(1, int(retries))
        self._dtype = np.dtype(DTYPES[manifest.dtype])
        self._window_bytes = manifest.window * self._dtype.itemsize

        self._offsets: list[int] = []
        total = 0
        for shard in manifest.shards:
            self._offsets.append(total)
            total += shard.windows
        self._total = total
        self.num_chunks = -(-total // self.chunk_windows)

        # Keyed by the manifest digest and the chunk size: a cache left behind by a
        # run over a different corpus or block size must not be read as this one's.
        self.cache_dir = Path(cache_dir) / f"{manifest.digest()[:12]}-k{self.chunk_windows}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._pool = ThreadPoolExecutor(max_workers=max(1, int(threads)),
                                        thread_name_prefix="pww-stream")
        self._lock = threading.Lock()
        self._inflight: dict[int, Future] = {}
        self._maps: OrderedDict[int, np.memmap] = OrderedDict()
        self._max_open = max(1, int(max_open))
        self._me = f"{socket.gethostname()}.{os.getpid()}"
        self._warned_unstaged = False
        self.bytes_fetched = 0
        self.chunks_fetched = 0

    @classmethod
    def open(cls, url: str, cache_dir: str | os.PathLike[str] | None = None, *,
             chunk_windows: int, use_proxy: bool = False, **kwargs: Any,
             ) -> "StreamingTokenCorpus":
        """Fetch the manifest from the store and build the corpus around it."""
        backend = open_backend(url, use_proxy=use_proxy)
        try:
            manifest = Manifest.from_dict(json.loads(backend.read_all(MANIFEST_NAME)))
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(
                f"cannot read {MANIFEST_NAME} from {backend.describe()} ({exc}) -- "
                f"check the stream URL and that this node can reach the store"
            ) from exc
        return cls(backend, manifest, cache_dir or default_cache_dir(),
                   chunk_windows=chunk_windows, **kwargs)

    # --- geometry ----------------------------------------------------------

    def __len__(self) -> int:
        return self._total

    @property
    def window(self) -> int:
        return self.manifest.window

    def chunk_window_count(self, chunk: int) -> int:
        start = chunk * self.chunk_windows
        return min(start + self.chunk_windows, self._total) - start

    def chunk_ranges(self, chunk: int) -> list[tuple[str, int, int]]:
        """``(shard path, byte offset, byte length)`` pieces making up one chunk."""
        if not 0 <= chunk < self.num_chunks:
            raise IndexError(f"chunk {chunk} outside [0, {self.num_chunks})")
        first = chunk * self.chunk_windows
        last = first + self.chunk_window_count(chunk)
        pieces: list[tuple[str, int, int]] = []
        shard_index = bisect_right(self._offsets, first) - 1
        while first < last:
            shard = self.manifest.shards[shard_index]
            local = first - self._offsets[shard_index]
            take = min(last - first, shard.windows - local)
            if take > 0:
                pieces.append((shard.path, local * self._window_bytes,
                               take * self._window_bytes))
                first += take
            shard_index += 1
        return pieces

    def _path(self, chunk: int) -> Path:
        return self.cache_dir / f"{chunk}.bin"

    def is_cached(self, chunk: int) -> bool:
        return self._path(chunk).exists()

    # --- fetching ----------------------------------------------------------

    def prefetch(self, chunks: Iterable[int]) -> None:
        """Start downloading chunks in the background. Never raises: a failure here
        resurfaces from the `ensure` that later needs the chunk."""
        for chunk in chunks:
            self._submit(int(chunk))

    def ensure(self, chunks: Iterable[int], timeout: float | None = None) -> None:
        """Block until every chunk is in the cache, or raise `StreamFetchError`.

        A corrupt chunk wins over a network failure when both occur, because it is
        the one the caller must act on differently.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        futures = [(c, self._submit(int(c))) for c in dict.fromkeys(chunks)]
        failure: StreamFetchError | None = None
        for chunk, future in futures:
            if future is None:
                continue
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                future.result(timeout=remaining)
            except FutureTimeout:
                error = StreamFetchError(
                    f"chunk {chunk} not staged within {timeout:.0f}s", chunk=chunk)
            except StreamFetchError as exc:
                error = exc
            else:
                continue
            if failure is None or (error.corrupt and not failure.corrupt):
                failure = error
        if failure is not None:
            raise failure

    def _submit(self, chunk: int) -> Future | None:
        if self.is_cached(chunk):
            return None
        with self._lock:
            future = self._inflight.get(chunk)
            # A finished future is never reused. The chunk is not in the cache (checked
            # above), so either that fetch failed and this is the retry, or it
            # succeeded and the chunk has been evicted since.
            if future is None or future.done():
                future = self._pool.submit(self._fetch, chunk)
                self._inflight[chunk] = future
            return future

    def _fetch(self, chunk: int) -> None:
        final = self._path(chunk)
        lock = final.with_suffix(".lock")
        last_error: Exception | None = None
        for attempt in range(self.retries):
            if final.exists():
                return
            if not self._claim(lock):
                # Another rank (or node, on a shared cache) is fetching it.
                if self._wait_for(final, lock):
                    return
                continue
            try:
                self._download(chunk, final)
                return
            except StreamFetchError as exc:
                if exc.corrupt:
                    raise
                last_error = exc
            except (OSError, urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
            finally:
                _unlink(lock)
            if attempt + 1 < self.retries:
                time.sleep(min(8.0, 1.0 * 2 ** attempt))
        raise StreamFetchError(
            f"chunk {chunk}: could not fetch from {self.backend.describe()} after "
            f"{self.retries} attempt(s): {last_error}", chunk=chunk)

    def _claim(self, lock: Path) -> bool:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stale = time.time() - lock.stat().st_mtime > self.STALE_LOCK_S
            except FileNotFoundError:
                return False                       # released just now; next pass claims
            if stale:
                # Its holder died mid-download. Removing a lock that a slow but live
                # holder still owns costs one duplicate download, not correctness:
                # both write private temp files and rename atomically.
                _unlink(lock)
            return False
        os.write(fd, self._me.encode())
        os.close(fd)
        return True

    def _wait_for(self, final: Path, lock: Path) -> bool:
        while lock.exists():
            if final.exists():
                return True
            try:
                if time.time() - lock.stat().st_mtime > self.STALE_LOCK_S:
                    return False
            except FileNotFoundError:
                break
            time.sleep(0.2)
        return final.exists()

    def _download(self, chunk: int, final: Path) -> None:
        parts: list[bytes] = []
        for path, start, length in self.chunk_ranges(chunk):
            data = self.backend.read_range(path, start, length)
            if len(data) != length:
                raise StreamFetchError(
                    f"chunk {chunk}: {path} returned {len(data):,} of {length:,} bytes "
                    f"at offset {start:,} -- short read", chunk=chunk)
            parts.append(data)
        blob = b"".join(parts)

        tokens = np.frombuffer(blob, dtype=self._dtype)
        vocab = self.manifest.vocab_size
        if vocab > 0 and tokens.size and int(tokens.max()) >= vocab:
            raise StreamFetchError(
                f"chunk {chunk}: token id {int(tokens.max())} is outside the vocabulary "
                f"({vocab:,}) -- the object at {self.backend.describe()} is corrupt or "
                f"is not the corpus this manifest describes", corrupt=True, chunk=chunk)

        # Private temp name, then an atomic rename: a reader never sees a partial
        # chunk, and two writers racing after a stale lock cannot interleave.
        tmp = final.with_suffix(f".{self._me}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(blob)
            os.replace(tmp, final)
        finally:
            _unlink(tmp)
        with self._lock:
            self.bytes_fetched += len(blob)
            self.chunks_fetched += 1

    # --- reading -----------------------------------------------------------

    def _map(self, chunk: int) -> np.memmap:
        with self._lock:
            mapped = self._maps.get(chunk)
            if mapped is not None:
                self._maps.move_to_end(chunk)
                return mapped
        path = self._path(chunk)
        if not path.exists():
            if not self._warned_unstaged:
                self._warned_unstaged = True
                logger.warning(
                    "stream: window read hit chunk %d before it was staged; fetching "
                    "inline (further occurrences are not logged)", chunk)
            self.ensure([chunk])
        expected = self.chunk_window_count(chunk) * self.manifest.window
        mapped = np.memmap(path, dtype=self._dtype, mode="r", shape=(expected,))
        with self._lock:
            self._maps[chunk] = mapped
            while len(self._maps) > self._max_open:
                self._maps.popitem(last=False)
        return mapped

    def window_tokens(self, index: int) -> np.ndarray:
        """Window ``index`` as a ``window``-length int64 array, copied out of the map."""
        if not 0 <= index < self._total:
            raise IndexError(f"window {index} outside [0, {self._total})")
        chunk, local = divmod(index, self.chunk_windows)
        span = self.manifest.window
        start = local * span
        return np.asarray(self._map(chunk)[start : start + span], dtype=np.int64)

    # --- eviction ----------------------------------------------------------

    def evict(self, keep: Iterable[int], *, older_than: float) -> int:
        """Delete cached chunks not in `keep` and last written before `older_than`.

        The time bound is what protects a chunk someone else just prefetched: on a
        shared cache the leader downloads the *next* lease while every rank is still
        on the current one, and those chunks are in nobody else's `keep` yet. The
        caller passes the wall-clock start of its previous phase, which every
        prefetched-ahead chunk postdates. Returns chunks removed.
        """
        keep = set(int(c) for c in keep)
        removed = 0
        try:
            entries = list(os.scandir(self.cache_dir))
        except FileNotFoundError:
            return 0
        for entry in entries:
            name = entry.name
            if not name.endswith(".bin"):
                continue
            try:
                chunk = int(name[:-4])
                if chunk in keep or entry.stat().st_mtime >= older_than:
                    continue
            except (ValueError, FileNotFoundError):
                continue
            with self._lock:
                self._maps.pop(chunk, None)
            _unlink(Path(entry.path))
            removed += 1
        return removed

    def cache_bytes(self) -> int:
        total = 0
        try:
            for entry in os.scandir(self.cache_dir):
                if entry.name.endswith(".bin"):
                    try:
                        total += entry.stat().st_size
                    except FileNotFoundError:
                        pass
        except FileNotFoundError:
            pass
        return total

    def close(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)
        with self._lock:
            self._maps.clear()

    def describe(self) -> str:
        chunk_mb = self.chunk_windows * self._window_bytes / 1e6
        return (f"streaming from {self.backend.describe()} | cache {self.cache_dir} | "
                f"{self.num_chunks:,} chunks of {chunk_mb:.1f} MB")


def chunks_for_spans(space: Any, spans: Sequence[tuple[Any, int, int]],
                     epoch: int) -> list[int]:
    """The physical blocks -- i.e. chunks -- behind leased spans of positions.

    Valid because the corpus is built with ``chunk_windows == space.block_size``.
    """
    return [space.physical_block(position, epoch)
            for _lease, start, end in spans
            for position in range(int(start), int(end))]


def _unlink(path: Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
