"""CPU-only tests for streaming token shards from an object store (titan/stream.py).

    source env.sh && pww_run python3 tests/test_stream.py

Same shape as tests/test_titan.py. Two groups:

  reader     `StreamingTokenCorpus` on its own -- chunk geometry across shard
             boundaries, HTTP range requests, the two failure kinds, the lock that
             stops ranks sharing a cache from downloading the same chunk twice, and
             eviction
  leasing    the DARL dataloader over a streamed corpus against a real coordinator:
             exactly-once coverage with a bounded cache, a store outage that must not
             cost any block an attempt, and a corrupt block that must be quarantined
             without stopping the run

No object store is needed: the reader group serves shards from a local HTTP server
with Range support, and the rest use a directory through the same backend interface.

Where torchtitan is not importable (a node without its dependencies), a stand-in for
the one base class `darl_dataloader` takes from it is installed, and `pww.titan` is
loaded without its package __init__, so the dataset logic under test is still the real
code. On a site with torchtitan installed nothing is replaced.
"""

from __future__ import annotations

import http.server
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

try:
    from torchtitan.components.dataloader import BaseDataLoader  # noqa: F401
    TORCHTITAN = "real"
except Exception:  # noqa: BLE001 -- ImportError, or a missing dependency of it
    for name in [m for m in sys.modules if m.split(".")[0] == "torchtitan"]:
        del sys.modules[name]
    for name in ("torchtitan", "torchtitan.components", "torchtitan.components.dataloader"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["torchtitan.components.dataloader"].BaseDataLoader = type(
        "BaseDataLoader", (), {})
    import pww  # noqa: E402

    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    TORCHTITAN = "stand-in"

PASSED, FAILED = [], []
CHECK_TIMEOUT_S = 60


def check(name: str):
    def decorator(fn):
        import signal

        def on_timeout(signum, frame):
            raise TimeoutError(f"exceeded {CHECK_TIMEOUT_S}s")

        previous = signal.signal(signal.SIGALRM, on_timeout)
        signal.alarm(CHECK_TIMEOUT_S)
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        return fn

    return decorator


from pww.titan.shards import (  # noqa: E402
    Manifest,
    ShardedTokenCorpus,
    ShardInfo,
    read_manifest,
    write_manifest,
)
from pww.titan.stream import (  # noqa: E402
    FileBackend,
    HttpBackend,
    StreamFetchError,
    StreamingTokenCorpus,
    chunks_for_spans,
)

VOCAB = 100_000


def make_corpus(directory: Path, *, seq_len: int, windows_per_shard: list[int]) -> Manifest:
    """Window i is filled with the value i, so a wrong offset is caught by value."""
    window = seq_len + 1
    shards, global_index = [], 0
    for shard_index, count in enumerate(windows_per_shard):
        name = f"tokens-{shard_index:05d}.bin"
        block = np.empty((count, window), dtype=np.uint32)
        for local in range(count):
            block[local, :] = global_index
            global_index += 1
        (directory / name).write_bytes(block.tobytes())
        shards.append(ShardInfo(path=name, windows=count))
    manifest = Manifest(seq_len=seq_len, window=window, dtype="uint32", vocab_size=VOCAB,
                        tokenizer_repo="test", tokenizer_sha256="deadbeef",
                        shards=tuple(shards))
    write_manifest(directory, manifest)
    return manifest


class CountingBackend(FileBackend):
    """A directory backend that counts range reads and can be told to fail."""

    def __init__(self, root, *, fail_first: int = 0, delay: float = 0.0):
        super().__init__(root)
        self.reads = 0
        self.fail_first = fail_first
        self.delay = delay
        self._lock = threading.Lock()

    def read_range(self, path, start, length):
        with self._lock:
            self.reads += 1
            failing = self.fail_first > 0
            if failing:
                self.fail_first -= 1
        if failing:
            raise OSError("store unreachable (injected)")
        if self.delay:
            time.sleep(self.delay)
        return super().read_range(path, start, length)


def no_sleep(module):
    """Replace a module's `time` so retry backoff does not slow the suite."""
    module.time = types.SimpleNamespace(time=time.time, monotonic=time.monotonic,
                                        sleep=lambda _s: None)


import pww.titan.stream as stream_module  # noqa: E402

no_sleep(stream_module)


# --- reader -----------------------------------------------------------------------


@check("streamed windows equal the local reader's, across shard boundaries")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        # 7 does not divide any shard, so chunks straddle every boundary; the last
        # chunk is short.
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[10, 3, 1, 17])
        local = ShardedTokenCorpus(store)
        streamed = StreamingTokenCorpus(FileBackend(store), manifest, cache, chunk_windows=7)
        assert len(streamed) == len(local) == 31 and streamed.num_chunks == 5
        assert [len(streamed.chunk_ranges(c)) for c in range(5)] == [1, 3, 1, 1, 1]
        assert streamed.chunk_window_count(4) == 3
        for index in range(len(local)):
            assert np.array_equal(streamed.window_tokens(index), local.window_tokens(index))
        assert streamed.chunks_fetched == 5


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler plus single-range support, like an object store."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        header = self.headers.get("Range")
        if not header:
            return super().do_GET()
        path = self.translate_path(self.path)
        first, last = (int(v) for v in header.split("=")[1].split("-"))
        with open(path, "rb") as fh:
            fh.seek(first)
            body = fh.read(last - first + 1)
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _Http:
    def __init__(self, directory: Path, handler):
        self.httpd = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), lambda *a: handler(*a, directory=str(directory)))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


class _QuietSimple(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@check("HTTP: manifest and range requests against a store")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        make_corpus(store, seq_len=8, windows_per_shard=[10, 6])
        local = ShardedTokenCorpus(store)
        with _Http(store, _RangeHandler) as server:
            streamed = StreamingTokenCorpus.open(server.url, cache, chunk_windows=4)
            assert streamed.manifest.digest() == read_manifest(store).digest()
            streamed.ensure(range(streamed.num_chunks))
            for index in range(len(local)):
                assert np.array_equal(streamed.window_tokens(index),
                                      local.window_tokens(index))


@check("HTTP: a store that ignores Range is an error, not a full-shard download")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        make_corpus(store, seq_len=8, windows_per_shard=[10])
        with _Http(store, _QuietSimple) as server:
            streamed = StreamingTokenCorpus.open(server.url, cache, chunk_windows=4, retries=2)
            try:
                streamed.ensure([0])
            except StreamFetchError as exc:
                assert "Range" in str(exc) and not exc.corrupt
            else:
                raise AssertionError("expected StreamFetchError")
            assert not streamed.is_cached(0)


@check("a store outage is retried, and reported as not-corrupt when it persists")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[12])
        backend = CountingBackend(store, fail_first=2)
        streamed = StreamingTokenCorpus(backend, manifest, cache, chunk_windows=4, retries=4)
        streamed.ensure([0])                           # third attempt succeeds
        assert streamed.is_cached(0) and backend.reads == 3

        backend.fail_first = 10**6
        try:
            streamed.ensure([1])
        except StreamFetchError as exc:
            assert not exc.corrupt and exc.chunk == 1
        else:
            raise AssertionError("expected StreamFetchError")
        assert not streamed.is_cached(1)
        leftovers = [p.name for p in streamed.cache_dir.iterdir() if p.name != "0.bin"]
        assert not leftovers, f"lock or temp files left behind: {leftovers}"

        backend.fail_first = 0
        streamed.ensure([1])                           # the failed future is replaced
        assert streamed.is_cached(1)


@check("out-of-vocabulary bytes are reported as corrupt and never cached")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[12])
        shard = np.memmap(store / "tokens-00000.bin", dtype=np.uint32, mode="r+")
        shard[5 * 9 + 2] = VOCAB + 7                   # one bad id in window 5 (chunk 1)
        shard.flush()
        del shard
        streamed = StreamingTokenCorpus(FileBackend(store), manifest, cache, chunk_windows=4)
        streamed.ensure([0, 2])
        try:
            streamed.ensure([0, 1, 2])
        except StreamFetchError as exc:
            assert exc.corrupt and exc.chunk == 1
        else:
            raise AssertionError("expected StreamFetchError")
        assert not streamed.is_cached(1)


@check("ranks sharing a cache download each chunk once; a dead holder's lock is broken")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[40])
        backend = CountingBackend(store, delay=0.05)
        # Separate objects, as separate ranks would have; one cache directory.
        ranks = [StreamingTokenCorpus(backend, manifest, cache, chunk_windows=4)
                 for _ in range(4)]
        threads = [threading.Thread(target=r.ensure, args=(range(10),)) for r in ranks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert all(r.is_cached(c) for r in ranks for c in range(10))
        assert backend.reads == 10, f"{backend.reads} range reads for 10 chunks"

        # A lock whose holder died: old mtime, no chunk file.
        victim = ranks[0]
        os.unlink(victim.cache_dir / "3.bin")
        lock = victim.cache_dir / "3.lock"
        lock.write_text("dead-host.1")
        old = time.time() - 10 * victim.STALE_LOCK_S
        os.utime(lock, (old, old))
        ranks[1].ensure([3])
        assert ranks[1].is_cached(3) and not lock.exists()


@check("evict removes only chunks outside `keep` and older than the bound")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[24])
        streamed = StreamingTokenCorpus(FileBackend(store), manifest, cache, chunk_windows=4)
        streamed.ensure(range(6))
        old = time.time() - 1000
        for chunk in (0, 1, 2, 3):
            os.utime(streamed.cache_dir / f"{chunk}.bin", (old, old))
        streamed.window_tokens(0)                      # an open map on an evicted chunk
        removed = streamed.evict({1}, older_than=time.time() - 500)
        # 0, 2, 3 are old and unkept; 1 is kept; 4, 5 are recent (prefetched ahead).
        assert removed == 3
        assert [streamed.is_cached(c) for c in range(6)] == [False, True, False, False,
                                                             True, True]
        assert np.array_equal(streamed.window_tokens(0),
                              ShardedTokenCorpus(store).window_tokens(0))   # refetched


# --- leasing ----------------------------------------------------------------------

from pww.darl.client import LeaseClient, LeaseSession  # noqa: E402
from pww.darl.server import Coordinator, make_server  # noqa: E402
from pww.darl.space import BlockSpace  # noqa: E402
from pww.darl.table import BlockState, LeaseTable  # noqa: E402
from pww.darl.torch_data import DARLDataSource  # noqa: E402
import pww.titan.darl_dataloader as dataloader_module  # noqa: E402
from pww.titan.darl_dataloader import DARLWindowDataset  # noqa: E402

no_sleep(dataloader_module)


class _Server:
    """A real coordinator on an ephemeral port (as in tests/test_titan.py)."""

    def __init__(self, blocks: int, **kwargs):
        kwargs.setdefault("min_ttl", 600.0)
        kwargs.setdefault("first_grant_fraction", 1.0)
        self.coordinator = Coordinator(LeaseTable(blocks, **kwargs), None)
        self.httpd = make_server(self.coordinator, host="127.0.0.1", port=0, token="")
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def table(self) -> LeaseTable:
        return self.coordinator.table

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _run(corpus: StreamingTokenCorpus, space: BlockSpace, url: str, world_size: int,
         on_window=None, evict_margin_s: float | None = None,
         ) -> tuple[list[list[int]], list[DARLWindowDataset]]:
    """Drive `world_size` ranks in one process over one shared cache.

    The broadcast is the ordered log tests/test_titan.py uses. The prefetch hook is
    wired the way `build_darl_dataloader` wires it.
    """
    log: list[object] = []
    positions = [0] * world_size

    def broadcast_for(rank: int):
        def broadcast(payload, is_leader):
            if is_leader:
                log.append(payload)
            index = positions[rank]
            positions[rank] += 1
            return log[index]

        return broadcast

    client = LeaseClient(url, "test-cluster", retries=2, timeout=5.0)
    session = LeaseSession(client, space, blocks_per_phase=2, ranks=world_size,
                           heartbeat=False)
    session.on_prefetch = lambda acquisition: corpus.prefetch(chunks_for_spans(
        space, [(s.lease_id, s.start, s.end) for s in acquisition.spans],
        acquisition.epoch))

    datasets = [
        DARLWindowDataset(
            corpus,
            DARLDataSource(space, session if rank == 0 else None, rank=rank,
                           world_size=world_size, broadcast=broadcast_for(rank),
                           seed=space.seed, blocks_per_phase=2),
            commit_policy="consumption",
            stream_timeout_s=20.0,
        )
        for rank in range(world_size)
    ]
    if evict_margin_s is not None:
        for dataset in datasets:
            dataset.evict_margin_s = evict_margin_s
    iterators = [iter(d) for d in datasets]
    per_rank: list[list[int]] = [[] for _ in range(world_size)]
    live = list(range(world_size))
    while live:
        for rank in list(live):
            try:
                tokens, _labels = next(iterators[rank])
            except StopIteration:
                live.remove(rank)
                continue
            per_rank[rank].append(int(tokens["input"][0]))
            if on_window is not None:
                on_window()
    session.close(release=False)
    return per_rank, datasets


@check("streamed DARL dataloader covers every window exactly once, cache stays bounded")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[50, 30, 48])
        space = BlockSpace(num_samples=128, block_size=4, seed=7)      # 32 blocks
        backend = CountingBackend(store)
        corpus = StreamingTokenCorpus(backend, manifest, cache, chunk_windows=4)
        peak = [0]

        def watch():
            peak[0] = max(peak[0], sum(1 for p in corpus.cache_dir.iterdir()
                                       if p.suffix == ".bin"))
            # Phases here would otherwise last microseconds. Eviction is bounded by
            # wall-clock time, so give a phase a duration well above the margin below.
            time.sleep(0.01)

        with _Server(space.num_blocks, digest=space.digest(0)) as server:
            per_rank, datasets = _run(corpus, space, server.url, world_size=2,
                                      on_window=watch, evict_margin_s=0.02)
            seen = sorted(w for rank in per_rank for w in rank)
            assert seen == list(range(128)), "coverage is not exactly-once"
            assert server.table.committed == space.num_blocks
            assert server.table.quarantined == 0
        corpus.close(wait=True)                # no download still writing into tmp
        assert all(d.phases_abandoned == 0 for d in datasets)
        # Each chunk read from the store once, although two ranks needed every one.
        assert corpus.chunks_fetched == space.num_blocks, corpus.chunks_fetched
        # Two phases (2 blocks each) plus a prefetched lease, with slack -- not 32.
        assert peak[0] <= 8, f"cache peaked at {peak[0]} chunks"


@check("a store outage hands the phase back without costing any block an attempt")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[64])
        space = BlockSpace(num_samples=64, block_size=4, seed=3)       # 16 blocks
        # Enough failures to exhaust the reader's own retries for more than one phase.
        backend = CountingBackend(store, fail_first=9)
        corpus = StreamingTokenCorpus(backend, manifest, cache, chunk_windows=4,
                                      retries=2, threads=1)
        with _Server(space.num_blocks, digest=space.digest(0)) as server:
            per_rank, datasets = _run(corpus, space, server.url, world_size=1)
            assert datasets[0].phases_abandoned >= 1, "the outage was never noticed"
            assert sorted(per_rank[0]) == list(range(64)), "coverage is not exactly-once"
            assert server.table.committed == space.num_blocks
            assert server.table.quarantined == 0
            assert not server.table._attempts, (
                f"blocks were charged attempts for a network failure: "
                f"{server.table._attempts}")


@check("a corrupt block is quarantined and the run carries on without it")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        store, cache = Path(tmp) / "store", Path(tmp) / "cache"
        store.mkdir()
        manifest = make_corpus(store, seq_len=8, windows_per_shard=[64])
        space = BlockSpace(num_samples=64, block_size=4, seed=3)
        bad_block = 5
        shard = np.memmap(store / "tokens-00000.bin", dtype=np.uint32, mode="r+")
        shard[bad_block * 4 * 9] = VOCAB + 1
        shard.flush()
        del shard
        corpus = StreamingTokenCorpus(FileBackend(store), manifest, cache, chunk_windows=4)
        with _Server(space.num_blocks, digest=space.digest(0), max_attempts=3) as server:
            per_rank, datasets = _run(corpus, space, server.url, world_size=1)
            table = server.table
            quarantined = {space.physical_block(p, 0) for p in range(space.num_blocks)
                           if table._state[p] == BlockState.QUARANTINED}
            assert bad_block in quarantined, f"quarantined {quarantined}"
            # The lease is the unit of release, so the corrupt block's span-mates go
            # with it -- at most one phase's worth, here 2 blocks.
            assert len(quarantined) <= 2, f"quarantined {quarantined}"
            lost = {w for b in quarantined for w in range(b * 4, b * 4 + 4)}
            assert sorted(per_rank[0]) == sorted(set(range(64)) - lost)
            assert table.committed + table.quarantined == space.num_blocks
        assert datasets[0].phases_abandoned == 3


def main() -> int:
    print()
    print(f"torchtitan: {TORCHTITAN}")
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print()
        for name, exc in FAILED:
            print(f"FAILED  {name}")
            print(f"        {type(exc).__name__}: {exc}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
