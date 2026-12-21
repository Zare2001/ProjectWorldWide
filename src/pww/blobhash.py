"""Chunked content digest of a blob, shared by the blob store and its client.

Why not one hash over the file
------------------------------
A single blake2b over a blob runs on one core, at about 0.45 GB/s on the central
node. That is 2.5 minutes for a 64 GB global model, paid four times per round (the
uploader before sending, the store while receiving, the store again for a blob the
aggregator placed, the downloader after receiving), and it can only say "the whole
file is wrong", so one damaged megabyte costs the whole transfer.

The digest here is defined over fixed-size parts instead:

    part digest i  = H(bytes [i * P, min(size, (i + 1) * P)))          16 bytes
    blob digest    = "<algo>-<log2 P>-" + hex(H(b"pww-tree\\0" + u64le(size)
                                                + u64le(P) + d_0 + d_1 + ...))

Parts are independent, so they are hashed on as many cores as are free (hashlib
releases the GIL), a transfer verifies each part as it arrives and re-sends that part
alone, and both ends can hash while the bytes move instead of in a pass of their own.
The string names its algorithm and part size, so a reader never has to guess how a
digest was made and either can change without a flag day.

Part size: 64 MiB
-----------------
Small enough that a 0.5 GiB delta is still eight parts (so six hash threads and four
connections all have work), that a damaged or interrupted part costs under a second
of a 1 Gbit/s link to repeat, and that a part is never worth resuming inside. Large
enough that a 64 GB blob is 1024 parts: a 33 KiB manifest, and one request per
64 MiB on a kept-alive connection, which is not measurable. A quarter of the blob --
what the ranged download used before -- is 16 GB at 32B: one stall repeats 16 GB.

Algorithms
----------
`b2` is blake2b-128, what the store has always used. `s2` is SHA-256 truncated to 128
bits: twice as fast as blake2b where the CPU has SHA extensions (EPYC Milan, Neoverse)
and half as fast where it has not, so whoever hashes a blob first picks the faster of
the two on its own CPU and everyone else follows the name in the digest. Both are
far past what detecting transfer damage needs; neither is here for secrecy.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable

PART_SIZE = 64 << 20

# Read size while hashing. 1 MiB stays inside the L2 cache between the copy out of
# the page cache and the hash; larger reads measured no faster.
IO_BLOCK = 1 << 20

_ALGOS: dict[str, Callable[[], "hashlib._Hash"]] = {
    "b2": lambda: hashlib.blake2b(digest_size=16),
    "s2": hashlib.sha256,
}
_PREFERRED: str | None = None
_TREE_TAG = b"pww-tree\0"


class DigestError(ValueError):
    """A digest string or a manifest that is not one this code can check."""


def new_hasher(algo: str):
    try:
        return _ALGOS[algo]()
    except KeyError:
        raise DigestError(f"unknown digest algorithm {algo!r}") from None


def finish(hasher) -> bytes:
    """The 16-byte part digest of what `hasher` was fed."""
    return hasher.digest()[:16]


def preferred_algo() -> str:
    """The faster of the supported algorithms on this CPU (PWW_HASH_ALGO overrides)."""
    global _PREFERRED
    if _PREFERRED is None:
        forced = os.environ.get("PWW_HASH_ALGO", "")
        if forced in _ALGOS:
            _PREFERRED = forced
        else:
            sample = bytes(2 << 20)
            best, best_s = "b2", float("inf")
            for name in _ALGOS:
                hasher = new_hasher(name)
                started = time.perf_counter()
                hasher.update(sample)
                elapsed = time.perf_counter() - started
                # blake2b unless the other is clearly ahead: a tie should not
                # depend on which one a busy core happened to favour.
                if elapsed < best_s * (0.8 if name != "b2" else 1.0):
                    best, best_s = name, elapsed
            _PREFERRED = best
    return _PREFERRED


def hash_threads() -> int:
    """Threads for hashing a file (PWW_HASH_THREADS overrides).

    Capped at 8: past that the page cache copy, not the hash, is the limit, and the
    central node also has a merge to run.
    """
    try:
        forced = int(os.environ.get("PWW_HASH_THREADS", "0"))
    except ValueError:
        forced = 0
    if forced > 0:
        return forced
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    return max(1, min(8, cores))


def part_count(size: int, part_size: int) -> int:
    return -(-int(size) // int(part_size))


def part_span(index: int, size: int, part_size: int) -> tuple[int, int]:
    """(offset, length) of part `index`."""
    offset = index * part_size
    return offset, max(0, min(part_size, size - offset))


def tree_digest(algo: str, size: int, part_size: int, parts: Iterable[bytes]) -> str:
    if part_size <= 0 or part_size & (part_size - 1):
        raise DigestError(f"part size {part_size} is not a power of two")
    hasher = new_hasher(algo)
    hasher.update(_TREE_TAG + int(size).to_bytes(8, "little")
                  + int(part_size).to_bytes(8, "little"))
    for part in parts:
        hasher.update(part)
    return f"{algo}-{part_size.bit_length() - 1}-{finish(hasher).hex()}"


def parse_digest(digest: str) -> tuple[str, int] | None:
    """(algo, part_size) of a chunked digest; None for anything else.

    Anything else includes the single-pass hash of older peers, 32 hex characters
    with no dashes, which is how the two are told apart on the wire.
    """
    fields = (digest or "").split("-")
    if len(fields) != 3 or fields[0] not in _ALGOS:
        return None
    try:
        shift = int(fields[1])
        bytes.fromhex(fields[2])
    except ValueError:
        return None
    if not 12 <= shift <= 40 or len(fields[2]) != 32:
        return None
    return fields[0], 1 << shift


@dataclass(frozen=True)
class Manifest:
    """The part digests of one blob and the blob digest they add up to."""

    algo: str
    size: int
    part_size: int
    parts: tuple[bytes, ...]
    digest: str

    @classmethod
    def build(cls, algo: str, size: int, part_size: int,
              parts: Iterable[bytes]) -> "Manifest":
        parts = tuple(parts)
        if len(parts) != part_count(size, part_size):
            raise DigestError(
                f"{len(parts)} part digest(s) for {size} bytes in parts of {part_size}")
        return cls(algo, int(size), int(part_size), parts,
                   tree_digest(algo, size, part_size, parts))

    def to_dict(self) -> dict:
        return {"algo": self.algo, "size": self.size, "part_size": self.part_size,
                "parts": [part.hex() for part in self.parts], "digest": self.digest}

    @classmethod
    def from_dict(cls, raw: dict) -> "Manifest":
        """Rebuild and check a manifest received as JSON.

        The blob digest is recomputed from the parts, so a manifest whose list and
        digest disagree -- damaged in transit, or on disk -- is refused here rather
        than trusted part by part.
        """
        try:
            parts = tuple(bytes.fromhex(part) for part in raw["parts"])
            built = cls.build(str(raw["algo"]), int(raw["size"]),
                              int(raw["part_size"]), parts)
        except (KeyError, TypeError, ValueError) as exc:
            raise DigestError(f"unusable manifest: {exc}") from None
        if any(len(part) != 16 for part in parts) or built.digest != raw.get("digest"):
            raise DigestError("manifest does not add up to its own digest")
        return built


_LOCAL = threading.local()


def _buffer() -> memoryview:
    view = getattr(_LOCAL, "view", None)
    if view is None:
        view = _LOCAL.view = memoryview(bytearray(IO_BLOCK))
    return view


def hash_span(fd: int, offset: int, length: int, algo: str,
              progress: Callable[[int], None] | None = None) -> bytes:
    """Part digest of `length` bytes of `fd` at `offset`. Raises on a short file."""
    hasher = new_hasher(algo)
    view = _buffer()
    done = 0
    while done < length:
        got = os.preadv(fd, [view[:min(len(view), length - done)]], offset + done)
        if got <= 0:
            raise OSError(f"file ended at {offset + done}, expected {offset + length}")
        hasher.update(view[:got])
        done += got
        if progress is not None:
            progress(got)
    return finish(hasher)


def hash_parts(path: str | os.PathLike[str], size: int, *, algo: str,
               part_size: int, indices: Iterable[int] | None = None,
               threads: int | None = None,
               progress: Callable[[int], None] | None = None) -> dict[int, bytes]:
    """Part digests of the file at `path`, hashed on `threads` threads.

    `indices` limits it to some parts: a resumed transfer checks only what it
    already holds.
    """
    wanted = list(range(part_count(size, part_size)) if indices is None else indices)
    if not wanted:
        return {}
    fd = os.open(path, os.O_RDONLY)
    try:
        def one(index: int) -> tuple[int, bytes]:
            offset, length = part_span(index, size, part_size)
            return index, hash_span(fd, offset, length, algo, progress)

        workers = max(1, min(threads or hash_threads(), len(wanted)))
        if workers == 1:
            return dict(one(index) for index in wanted)
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="pww-hash") as pool:
            return dict(pool.map(one, wanted))
    finally:
        os.close(fd)


def manifest_of(path: str | os.PathLike[str], *, algo: str | None = None,
                part_size: int | None = None, threads: int | None = None,
                progress: Callable[[int], None] | None = None) -> Manifest:
    """Hash the file at `path` into a manifest."""
    algo = algo or preferred_algo()
    part_size = part_size or PART_SIZE
    size = os.stat(path).st_size
    parts = hash_parts(path, size, algo=algo, part_size=part_size, threads=threads,
                       progress=progress)
    return Manifest.build(algo, size, part_size, [parts[i] for i in range(len(parts))])


def content_hash(path: str | os.PathLike[str]) -> str:
    """The chunked digest of a file, as the blob store reports it."""
    return manifest_of(path).digest


def flat_hash(path: str | os.PathLike[str]) -> str:
    """The single-pass blake2b-128 older stores and clients exchange."""
    hasher = hashlib.blake2b(digest_size=16)
    view = memoryview(bytearray(IO_BLOCK))
    with open(path, "rb", buffering=0) as handle:
        while True:
            got = handle.readinto(view)
            if not got:
                break
            hasher.update(view[:got])
    return hasher.hexdigest()


def copy_verified(source: str | os.PathLike[str], target: str | os.PathLike[str],
                  digest: str, *, threads: int | None = None) -> int:
    """Copy `source` to `target`, checking it against `digest` in the same pass.

    Returns the size. Raises DigestError if what was copied does not hash to
    `digest`; `target` is then not to be used. Each part is read once, hashed and
    written, on several threads, so a verified copy costs one read of the file
    instead of a copy followed by a hash.
    """
    parsed = parse_digest(digest)
    if parsed is None:
        raise DigestError(f"not a chunked digest: {digest!r}")
    algo, part_size = parsed
    size = os.stat(source).st_size
    count = part_count(size, part_size)
    src = os.open(source, os.O_RDONLY)
    try:
        dst = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            os.ftruncate(dst, size)

            def one(index: int) -> bytes:
                offset, length = part_span(index, size, part_size)
                hasher = new_hasher(algo)
                view = _buffer()
                done = 0
                while done < length:
                    got = os.preadv(src, [view[:min(len(view), length - done)]],
                                    offset + done)
                    if got <= 0:
                        raise OSError(f"{source} ended at {offset + done}")
                    hasher.update(view[:got])
                    os.pwrite(dst, view[:got], offset + done)
                    done += got
                return finish(hasher)

            workers = max(1, min(threads or hash_threads(), count or 1))
            with ThreadPoolExecutor(max_workers=workers,
                                    thread_name_prefix="pww-copy") as pool:
                parts = list(pool.map(one, range(count)))
        finally:
            os.close(dst)
    finally:
        os.close(src)
    got = tree_digest(algo, size, part_size, parts)
    if got != digest:
        raise DigestError(f"copy of {source} hashes to {got}, expected {digest}")
    return size


def dump_json(path: str | os.PathLike[str], payload: dict) -> None:
    """Write a small JSON file so a reader sees the old one or the new one."""
    staged = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(staged, "w") as out:
        json.dump(payload, out)
    os.replace(staged, path)
