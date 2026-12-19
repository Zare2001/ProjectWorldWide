"""CPU-only DARL tests -- runnable on a login node, no allocation, no GPUs.

    source env.sh && pww_run python3 tests/test_darl.py
    python3 tests/test_darl.py          # torch is only needed for 4 of the checks

Three layers, in increasing cost:

  state machine   `LeaseTable` with an injected clock, so expiry, stealing and
                  quarantine are exercised deterministically in microseconds
                  rather than by waiting out real timeouts
  transport       a real coordinator on an ephemeral port with concurrent client
                  threads, which is what actually tests that two clusters cannot
                  be granted the same block
  trainer         the sharding maths in `torch_data`, with the broadcast stubbed

`python3 -m pww.darl.simulate` goes one further -- separate processes, real
crashes -- and is the end-to-end audit; this file is what you run after every
edit.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pww.darl.client import ClusterBusy as ClientClusterBusy  # noqa: E402
from pww.darl.client import LeaseClient, LeaseSession  # noqa: E402
from pww.darl.server import Coordinator, make_server  # noqa: E402
from pww.darl.space import BlockSpace, blocks_for_phase  # noqa: E402
from pww.darl.table import (  # noqa: E402
    TTL_ALPHA,
    TTL_BETA,
    ClusterBusy,
    DoubleFreeError,
    IntervalSet,
    LeaseTable,
    compute_ttl,
)

PASSED, FAILED = [], []


def check(name: str):
    def decorator(fn):
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn

    return decorator


def expect_raises(exc_type, fn, *, contains: str = ""):
    """Assert `fn` raises `exc_type`, and that the message says something useful.

    The `contains` check is the point as often as the type is: a refusal whose message
    does not name the fix leaves the next person guessing.
    """
    try:
        fn()
    except exc_type as exc:
        if contains and contains not in str(exc):
            raise AssertionError(
                f"raised {exc_type.__name__} but message lacked {contains!r}: {exc}"
            ) from None
        return
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


class Clock:
    """Injectable time, so a 15-minute TTL expires in a microsecond."""

    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += seconds
        return self.t


def table(blocks: int = 100, **kwargs) -> tuple[LeaseTable, Clock]:
    clock = Clock()
    kwargs.setdefault("min_ttl", 10.0)
    # Grants are honoured in full here so that each check exercises one mechanism;
    # the first-grant halving has its own check below.
    kwargs.setdefault("first_grant_fraction", 1.0)
    return LeaseTable(blocks, clock=clock, **kwargs), clock


def drain(lease_table: LeaseTable, cluster: str, blocks: int = 8,
          limit: int | None = None) -> int:
    """Acquire and commit until this epoch is exhausted, or `limit` blocks are done.

    Stops at an epoch boundary and hands back what it was granted there, so a
    multi-epoch table can be driven one epoch at a time.
    """
    epoch = lease_table.epoch
    total = 0
    while limit is None or total < limit:
        grant = lease_table.acquire(cluster, blocks, ttl=100.0)
        if grant.status != "granted":
            break
        if grant.epoch != epoch:
            for lease in list(grant.leases):
                lease_table.release(cluster, lease.lease_id)
            break
        for lease in list(grant.leases):
            lease_table.commit(cluster, lease.lease_id, lease.end)
            total += lease.blocks
    return total


# --- the index space -------------------------------------------------------


@check("block space geometry, including a short final block")
def _():
    space = BlockSpace(num_samples=1000, block_size=100)
    assert space.num_blocks == 10, space.num_blocks
    ragged = BlockSpace(num_samples=1005, block_size=100)
    assert ragged.num_blocks == 11, ragged.num_blocks
    counts = [len(ragged.block_samples(p)) for p in range(11)]
    assert sum(counts) == 1005, counts
    assert sorted(counts)[0] == 5, "exactly one block should be short"


@check("global permutation is a bijection and covers every sample once")
def _():
    space = BlockSpace(num_samples=997, block_size=10, seed=3)
    positions = [space.physical_block(p) for p in range(space.num_blocks)]
    assert sorted(positions) == list(range(space.num_blocks)), "not a permutation"
    seen = [i for p in range(space.num_blocks) for i in space.block_samples(p)]
    assert sorted(seen) == list(range(997)), "sample coverage is not exactly once"


@check("digest pins the permutation and changes with the seed")
def _():
    a = BlockSpace(num_samples=10_000, block_size=100, seed=1)
    b = BlockSpace(num_samples=10_000, block_size=100, seed=1)
    c = BlockSpace(num_samples=10_000, block_size=100, seed=2)
    assert a.digest() == b.digest(), "same config must give the same digest"
    assert a.digest() != c.digest(), "a different seed must be visible in the digest"
    assert a.digest(epoch=1) != a.digest(epoch=0), "epochs must reshuffle"


@check("lease granularity derives from H, batch and ranks")
def _():
    space = BlockSpace(num_samples=10_000_000, block_size=1000)
    # 100 steps x 8 batch x 4 ranks = 3200 samples = 3.2 blocks -> 4
    assert blocks_for_phase(space, inner_steps=100, batch_size=8, ranks=4) == 4
    # Exactly divisible stays exact.
    assert blocks_for_phase(space, inner_steps=100, batch_size=10, ranks=1) == 1
    assert blocks_for_phase(space, inner_steps=500, batch_size=16, ranks=8,
                            grad_accum=2) == 128


@check("TTL follows alpha*step + beta*rtt and clamps")
def _():
    assert compute_ttl(100.0, 0.05, floor=0) == TTL_ALPHA * 100 + TTL_BETA * 0.05
    assert compute_ttl(0.0, 0.0, floor=30.0) == 30.0, "floor applies"
    assert compute_ttl(1e9, 0.0) <= 6 * 3600, "ceiling applies"


# --- the free pool ---------------------------------------------------------


@check("interval set merges, splits and accounts exactly")
def _():
    pool = IntervalSet([(0, 10)])
    assert pool.total == 10
    taken = pool.take_near(0, 4)
    assert taken == [(0, 4)], taken
    assert pool.total == 6
    pool.add(0, 4)                        # give it back; must merge into one run
    assert pool.total == 10 and len(pool) == 1, pool.intervals()
    pool.take_near(0, 10)
    assert pool.total == 0 and not pool


@check("interval set refuses a double free")
def _():
    pool = IntervalSet([(0, 10)])
    pool.take_near(0, 5)
    pool.add(0, 5)
    try:
        pool.add(2, 4)
    except DoubleFreeError:
        return
    raise AssertionError("overlapping add must raise: it means two leases shared a block")


@check("allocation prefers the cursor, wraps, and bounds the span count")
def _():
    pool = IntervalSet([(0, 10), (20, 30), (40, 50)])
    assert pool.take_near(20, 5) == [(20, 25)], "should start at the cursor"
    # 12 blocks cannot come from one 5-block fragment, so it spills into the next.
    pool = IntervalSet([(0, 5), (10, 15), (20, 25)])
    spans = pool.take_near(0, 12, max_spans=2)
    assert len(spans) == 2 and sum(e - s for s, e in spans) == 10, spans
    assert pool.total == 5


# --- disjointness and completeness ----------------------------------------


@check("two clusters never receive the same block")
def _():
    # Stealing off for this one: it deliberately *transfers* unstarted blocks
    # between clusters, so ownership moves and the "handed out once" model below
    # would not hold. Stealing has its own checks further down.
    lease_table, _clock = table(60, allow_stealing=False)
    seen: set[int] = set()
    handed = 0
    for _ in range(10):
        for cluster in ("lumi", "snellius"):
            grant = lease_table.acquire(cluster, 5, ttl=100.0)
            for lease in grant.leases:
                blocks = set(range(lease.start, lease.end))
                assert not (blocks & seen), f"{cluster} got blocks already handed out"
                seen |= blocks
                handed += len(blocks)
    assert handed == len(seen) == 60, (handed, len(seen))
    lease_table.verify()


@check("an epoch drains to exactly M committed blocks")
def _():
    lease_table, _clock = table(97)
    total = drain(lease_table, "a", 7) + drain(lease_table, "b", 13)
    assert total == 97, total
    assert lease_table.committed == 97
    assert lease_table.epoch_complete
    counts = lease_table.verify()
    assert counts["committed"] == 97 and counts["unassigned"] == 0, counts


@check("a completed epoch keeps saying so, and does not roll into the next")
def _():
    lease_table, _clock = table(20)
    drain(lease_table, "a", 20)
    for _ in range(3):
        grant = lease_table.acquire("a", 10)
        assert grant.status == "epoch_complete", grant.status
        assert not grant.leases


@check("multi-epoch mode advances and reshuffles")
def _():
    lease_table, _clock = table(20, max_epochs=2)
    drain(lease_table, "a", 20)
    grant = lease_table.acquire("a", 5)
    assert grant.status == "granted" and grant.epoch == 1, (grant.status, grant.epoch)
    assert lease_table.committed == 0, "the new epoch starts from nothing committed"
    lease_table.verify()


@check("commits are monotonic and idempotent")
def _():
    lease_table, _clock = table(30)
    lease = lease_table.acquire("a", 10, ttl=100.0).leases[0]
    lease_table.commit("a", lease.lease_id, 5)
    assert lease_table.committed == 5
    lease_table.commit("a", lease.lease_id, 5)                 # replayed
    assert lease_table.committed == 5, "a retried commit must not double-count"
    lease_table.commit("a", lease.lease_id, 3)                 # older watermark
    assert lease_table.committed == 5, "commits must not go backwards"
    result = lease_table.commit("a", lease.lease_id, 10)
    assert result["lease_closed"] and lease_table.committed == 10
    lease_table.verify()


@check("a foreign cluster cannot commit someone else's lease")
def _():
    lease_table, _clock = table(30)
    lease = lease_table.acquire("a", 10, ttl=100.0).leases[0]
    try:
        lease_table.commit("b", lease.lease_id, 5)
    except PermissionError:
        lease_table.verify()
        return
    raise AssertionError("expected PermissionError")


# --- expiry ----------------------------------------------------------------


@check("a silent cluster's uncommitted blocks return to the pool")
def _():
    lease_table, clock = table(40)
    lease = lease_table.acquire("dead", 20, ttl=60.0).leases[0]
    assert lease_table._free.total == 20
    clock.advance(61)
    assert lease_table.reap() == 20
    assert lease_table._free.total == 40, "the whole lease should be reclaimed"
    assert lease_table.clusters["dead"].blocks_lost == 20
    lease_table.verify()
    # And the blocks are grantable again, to someone else.
    grant = lease_table.acquire("alive", 40, ttl=60.0)
    assert sum(l.blocks for l in grant.leases) == 40


@check("expiry keeps the committed prefix and reclaims only the tail")
def _():
    lease_table, clock = table(40)
    lease = lease_table.acquire("half", 20, ttl=60.0).leases[0]
    lease_table.commit("half", lease.lease_id, lease.start + 12)
    clock.advance(61)
    assert lease_table.reap() == 8, "only the uncommitted 8 should come back"
    assert lease_table.committed == 12
    counts = lease_table.verify()
    assert counts["committed"] == 12 and counts["leased"] == 0, counts


@check("heartbeats renew, and report a reclaimed lease as invalid")
def _():
    lease_table, clock = table(40)
    lease = lease_table.acquire("a", 10, ttl=60.0).leases[0]
    clock.advance(40)
    reply = lease_table.heartbeat("a", {lease.lease_id: lease.start + 3}, ttl=60.0)
    assert reply["leases"][lease.lease_id]["valid"]
    clock.advance(40)
    assert not lease_table.leases or lease_table.leases[lease.lease_id].deadline > clock.t, \
        "the heartbeat should have pushed the deadline out"
    clock.advance(61)
    reply = lease_table.heartbeat("a", {lease.lease_id: lease.start + 3})
    assert reply["leases"][lease.lease_id]["valid"] is False, reply
    lease_table.verify()


@check("release returns the tail immediately, without waiting for the TTL")
def _():
    lease_table, _clock = table(40)
    grant = lease_table.acquire("leaving", 20, ttl=3600.0)
    lease_table.commit("leaving", grant.leases[0].lease_id, grant.leases[0].start + 5)
    returned = lease_table.release("leaving")
    assert returned == 15, returned
    assert lease_table._free.total == 35
    lease_table.verify()


# --- work stealing ---------------------------------------------------------


@check("an idle cluster steals the unstarted tail of a straggler")
def _():
    lease_table, clock = table(40)
    slow = lease_table.acquire("slow", 40, ttl=600.0).leases[0]
    assert slow.blocks == 40, "the slow cluster should hold the whole space"
    lease_table.heartbeat("slow", {slow.lease_id: slow.start + 4}, ttl=600.0)

    grant = lease_table.acquire("fast", 20, ttl=600.0)
    assert grant.status == "granted", grant.reason
    stolen = sum(l.blocks for l in grant.leases)
    assert stolen > 0, "nothing was stolen"
    assert lease_table.leases[slow.lease_id].end == grant.leases[0].start, \
        "the victim's end must be exactly where the thief's span begins"
    assert lease_table.leases[slow.lease_id].end > 4, "must not cut below progress"
    lease_table.verify()


@check("a steal never crosses the victim's progress watermark")
def _():
    lease_table, _clock = table(20)
    victim = lease_table.acquire("slow", 20, ttl=600.0).leases[0]
    assert victim.blocks == 20
    # The victim is 12 blocks in; only [12, 20) may be taken.
    lease_table.heartbeat("slow", {victim.lease_id: 12}, ttl=600.0)
    grant = lease_table.acquire("fast", 20, ttl=600.0)
    assert grant.leases, "there were 8 unstarted blocks to steal"
    for lease in grant.leases:
        assert lease.start >= 12, f"stole in-flight work at {lease.start}"
    lease_table.verify()


@check("stealing off, and the pool simply drains")
def _():
    lease_table, _clock = table(20, allow_stealing=False)
    lease_table.acquire("slow", 20, ttl=600.0)
    grant = lease_table.acquire("fast", 10, ttl=600.0)
    assert grant.status == "drain", grant.status
    assert grant.retry_after > 0, "a drained client needs a retry hint"


# --- quarantine ------------------------------------------------------------


@check("a block that keeps expiring is quarantined, and the epoch still ends")
def _():
    lease_table, clock = table(10, max_attempts=2)
    for _ in range(2):
        lease_table.acquire("cursed", 10, ttl=10.0)
        clock.advance(11)
        lease_table.reap()
    assert lease_table.quarantined == 10, lease_table.quarantined
    assert lease_table.epoch_complete, "quarantine has to let the epoch terminate"
    grant = lease_table.acquire("cursed", 10)
    assert grant.status == "epoch_complete"
    assert "QUARANTINED" in grant.reason, grant.reason
    lease_table.verify()


@check("max_attempts=0 never quarantines")
def _():
    lease_table, clock = table(10, max_attempts=0)
    for _ in range(5):
        lease_table.acquire("cursed", 10, ttl=10.0)
        clock.advance(11)
        lease_table.reap()
    assert lease_table.quarantined == 0
    assert not lease_table.epoch_complete
    lease_table.verify()


# --- grant sizing ----------------------------------------------------------


@check("a cluster's first grant is smaller than what it asked for")
def _():
    lease_table, _clock = table(1000, first_grant_fraction=0.5)
    first = lease_table.acquire("new", 100, ttl=600.0)
    assert sum(l.blocks for l in first.leases) == 50, first.leases
    for lease in first.leases:
        lease_table.commit("new", lease.lease_id, lease.end)
    second = lease_table.acquire("new", 100, ttl=600.0)
    assert sum(l.blocks for l in second.leases) == 100, "measured clusters get the full ask"


@check("a scarce pool is split in proportion to measured throughput")
def _():
    lease_table, clock = table(1000)
    # Give both clusters a throughput history: 'fast' commits 10x as quickly.
    for cluster, seconds in (("fast", 1.0), ("slow", 10.0)):
        lease = lease_table.acquire(cluster, 100, ttl=600.0).leases[0]
        lease_table.commit(cluster, lease.lease_id, lease.end)
        clock.advance(seconds)
        lease = lease_table.acquire(cluster, 100, ttl=600.0).leases[0]
        clock.advance(seconds)
        lease_table.commit(cluster, lease.lease_id, lease.end)
    assert lease_table.clusters["fast"].rate > 5 * lease_table.clusters["slow"].rate

    free = lease_table._free.total
    fast = sum(l.blocks for l in lease_table.acquire("fast", free, ttl=600.0).leases)
    slow = sum(l.blocks for l in lease_table.acquire("slow", free, ttl=600.0).leases)
    assert fast > slow, f"fast got {fast}, slow got {slow}"
    lease_table.verify()


# --- durability ------------------------------------------------------------


@check("snapshot round-trips state, free pool and leases")
def _():
    lease_table, clock = table(100)
    drain(lease_table, "a", 10, limit=30)
    held = lease_table.acquire("b", 20, ttl=600.0).leases[0]
    lease_table.commit("b", held.lease_id, held.start + 5)

    snapshot = json.loads(json.dumps(lease_table.snapshot()))   # must be JSON-clean
    restored = LeaseTable.restore(snapshot, clock=clock, grace_s=300.0)
    assert restored.committed == lease_table.committed
    assert restored._free.total == lease_table._free.total
    assert set(restored.leases) == set(lease_table.leases)
    assert restored.leases[held.lease_id].deadline >= clock.t + 300, "grace not applied"
    counts = restored.verify()
    assert counts == lease_table.verify(), (counts, lease_table.verify())


@check("coordinator recovers committed blocks from snapshot plus journal")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        first = Coordinator(LeaseTable(60, min_ttl=10.0, first_grant_fraction=1.0),
                            tmp, snapshot_interval=0.0)
        first.register({"cluster": "a", "ranks": 4})
        grant = first.acquire({"cluster": "a", "blocks": 20, "ttl": 600.0,
                               "request_id": "r1"})
        lease = grant["leases"][0]
        first.save_snapshot(force=True)          # snapshot, then more work
        first.commit({"cluster": "a", "lease": lease["lease_id"], "through": lease["end"]})
        second_grant = first.acquire({"cluster": "a", "blocks": 10, "ttl": 600.0,
                                      "request_id": "r2"})
        assert second_grant["status"] == "granted"

        recovered = Coordinator.load(tmp, expect_blocks=60, grace_s=600.0)
        assert recovered is not None
        assert recovered.table.committed == 20, recovered.table.committed
        held = sum(l.outstanding for l in recovered.table.leases.values())
        assert held == 10, f"the post-snapshot lease should come back, got {held}"
        recovered.table.verify()


@check("a coordinator restart keeps the incumbent's incarnation, from snapshot or journal")
def _():
    """Otherwise the concurrent-job guard silently switches itself off.

    `register` only refuses a second live process when it knows the incumbent's
    incarnation, and a live client registers exactly once -- at session start -- and
    never again. So if a restart lost that field, the guard would be disabled for the
    rest of the run, and the failure it prevents is silent to begin with.

    Both orderings matter, because the value can be recovered from either half of
    Psi: in the snapshot if the register happened before the last one, in the
    write-ahead journal if after. Journal replay deliberately skips the liveness test
    (`check_conflict=False`, since re-testing it against a historic timestamp is
    meaningless) but must still record the value, which is exactly what this pins.
    """
    for snapshot_before_register in (False, True):
        where = "journal" if snapshot_before_register else "snapshot"
        with tempfile.TemporaryDirectory() as tmp:
            first = Coordinator(LeaseTable(60, min_ttl=600.0, first_grant_fraction=1.0),
                                tmp, snapshot_interval=0.0)
            if snapshot_before_register:
                first.save_snapshot(force=True)
            first.register({"cluster": "lumi", "ranks": 4, "incarnation": "job-1"})
            first.acquire({"cluster": "lumi", "blocks": 20, "ttl": 600.0,
                           "request_id": "r1"})
            if not snapshot_before_register:
                first.save_snapshot(force=True)

            recovered = Coordinator.load(tmp, expect_blocks=60, grace_s=600.0)
            assert recovered is not None, where
            record = recovered.table.clusters.get("lumi")
            assert record is not None, f"cluster record lost via {where}"
            assert record.incarnation == "job-1", (
                f"incarnation lost via {where}: {record.incarnation!r}. The guard "
                f"against a second concurrent job is now disabled for this run."
            )
            expect_raises(
                ClusterBusy,
                lambda: recovered.register({"cluster": "lumi", "incarnation": "job-2"}),
                contains="--replica",
            )


@check("replaying the journal twice does not double-count")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        coordinator = Coordinator(LeaseTable(40, min_ttl=10.0, first_grant_fraction=1.0),
                                  tmp, snapshot_interval=0.0)
        coordinator.register({"cluster": "a"})
        grant = coordinator.acquire({"cluster": "a", "blocks": 20, "ttl": 600.0,
                                     "request_id": "x"})
        lease = grant["leases"][0]
        coordinator.commit({"cluster": "a", "lease": lease["lease_id"],
                            "through": lease["end"]})
        coordinator.save_snapshot(force=True)
        # Replay the pre-snapshot journal on top of the snapshot by re-appending it.
        journal = Path(tmp) / "journal.jsonl"
        journal.write_text(json.dumps({"op": "acquire", "now": time.time(),
                                       "payload": {"cluster": "a", "leases": [lease]}}) + "\n")
        recovered = Coordinator.load(tmp, expect_blocks=40)
        assert recovered.table.committed == 20, recovered.table.committed
        recovered.table.verify()


# --- transport: a real coordinator, concurrent clients ---------------------


class _Server:
    """A real coordinator on an ephemeral port, for the duration of a `with`."""

    def __init__(self, blocks: int, token: str = "", **kwargs):
        kwargs.setdefault("min_ttl", 5.0)
        self.coordinator = Coordinator(LeaseTable(blocks, **kwargs), None)
        self.httpd = make_server(self.coordinator, host="127.0.0.1", port=0, token=token)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_Server":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


@check("HTTP: concurrent clusters cover the space exactly once")
def _():
    space = BlockSpace(num_samples=4000, block_size=10)      # 400 blocks
    with _Server(space.num_blocks, digest=space.digest()) as server:
        owner: dict[int, str] = {}
        duplicates: list[int] = []
        lock = threading.Lock()

        def cluster(name: str) -> None:
            client = LeaseClient(server.url, name, retries=2, timeout=5.0)
            session = LeaseSession(client, space, blocks_per_phase=7, min_ttl=5.0,
                                   heartbeat=False)
            while True:
                result = session.acquire(wait=False)
                if not result.granted:
                    if result.epoch_complete:
                        return
                    continue
                for span in result.spans:
                    session.note_consumed(span.lease_id, span.end)
                    if session.commit(span.lease_id, span.end):
                        with lock:
                            for position in range(span.start, span.end):
                                if position in owner:
                                    duplicates.append(position)
                                owner[position] = name

        threads = [threading.Thread(target=cluster, args=(f"c{i}",)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(t.is_alive() for t in threads), "a client thread hung"
        assert not duplicates, f"{len(duplicates)} duplicated blocks"
        missing = set(range(space.num_blocks)) - set(owner)
        assert not missing, f"{len(missing)} blocks never committed"
        server.coordinator.table.verify()
        assert len({v for v in owner.values()}) > 1, "the work should have been shared"


@check("HTTP: a retried acquire returns the same grant, not a second one")
def _():
    with _Server(100) as server:
        client = LeaseClient(server.url, "retrier", retries=1)
        first = client.acquire(10, ttl=600.0, request_id="same-key")
        second = client.acquire(10, ttl=600.0, request_id="same-key")
        assert [s.lease_id for s in first.spans] == [s.lease_id for s in second.spans]
        held = sum(l.outstanding for l in server.coordinator.table.leases.values())
        granted = sum(s.blocks for s in first.spans)
        assert held == granted, f"the retry leaked a second lease: {held} vs {granted}"


@check("HTTP: a drain is not waited out when this session's own prefetch holds the blocks")
def _():
    """The deadlock this pins down, observed intermittently in the titan dataloader.

    A phase's foreground acquire and the previous phase's prefetch are in flight at
    the same time; the prefetch wins the last blocks in the pool; the foreground is
    told `drain` and settles in to wait. Nothing can ever release it -- the only
    thread that would consume and commit those blocks is the one asleep in
    `acquire`, and the heartbeat keeps renewing the lease, so the TTL never expires
    either. The pool looks drained from the outside while the session is sitting on
    exactly the span it is waiting for.

    Two blocks, one per phase, so there is precisely one winner to hand out.
    """
    space = BlockSpace(num_samples=8, block_size=4)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        client = LeaseClient(server.url, "solo", retries=1, timeout=5.0)
        session = LeaseSession(client, space, blocks_per_phase=1, heartbeat=False)

        first = session.acquire(wait=False)
        assert first.granted, first
        # Stage the next span the way next_phase() does, and let it land.
        session.start_prefetch()
        assert session._prefetch_done.wait(10.0), "the prefetch never finished"
        assert session._prefetch is not None and session._prefetch.granted

        # Retire the first span, so the only uncommitted blocks anywhere in the
        # coordinator are the ones this session's own prefetch is holding.
        for span in first.spans:
            session.note_consumed(span.lease_id, span.end)
        session.commit_all()
        assert server.coordinator.table.committed == 1

        # timeout=0.0 makes this an assertion about *ordering* rather than about the
        # wall clock: the pending grant has to be adopted before the deadline is
        # consulted. Before the fix this returned the drain reply, and with the
        # production timeout=None it never returned at all.
        result = session.acquire(wait=True, timeout=0.0)
        assert result.granted, (
            f"waited on a drain instead of consuming the span this session already "
            f"holds: {result.status} ({result.reason})"
        )
        session.close(release=True)


@check("HTTP: a caller collects the prefetch in flight instead of racing it")
def _():
    """The other half of the fix: don't create the race in the first place.

    Two acquires from one cluster queued at the coordinator at once is what put the
    session in the state above. `take_prefetched(wait=...)` closes it -- a caller
    that wants the next span joins the request already in flight rather than issuing
    a competing one. Here the prefetch is held mid-RPC, so waiting is the only thing
    that can produce a span, and the acquire count proves nothing raced it.
    """
    space = BlockSpace(num_samples=40, block_size=4)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        client = LeaseClient(server.url, "gated", retries=1, timeout=5.0)
        session = LeaseSession(client, space, blocks_per_phase=1, heartbeat=False)

        inflight, release = threading.Event(), threading.Event()
        acquires = []
        real_acquire = client.acquire

        def gated(*args, **kwargs):
            acquires.append(1)
            inflight.set()
            release.wait(10.0)
            return real_acquire(*args, **kwargs)

        client.acquire = gated
        session.start_prefetch()
        assert inflight.wait(10.0), "the prefetch never issued its RPC"

        # A non-blocking peek has nothing yet, which is exactly the moment a caller
        # used to go off and acquire in parallel.
        assert session.take_prefetched(wait=0.0) is None
        release.set()

        result = session.take_prefetched(wait=10.0)
        assert result is not None and result.granted, result
        assert len(acquires) == 1, f"{len(acquires)} acquires reached the coordinator"
        assert len(server.coordinator.table.leases) == 1, "a second lease was taken"
        session.close(release=True)


@check("HTTP: a drain on this session's own uncommitted blocks is returned, not waited on")
def _():
    """REGRESSION: the end of passes 1 and 2 of the v2-28b run.

    The last job of a pass held the final 7 blocks -- trained, but under the
    checkpoint/pending policy committed only when the round is merged -- and asked for
    more. The coordinator said 'drained', because the only outstanding blocks were its
    own, and the session slept on it until the NCCL watchdog killed the job. With
    `yield_when_self_held` the drain comes back at once, flagged, so the round can end.
    Without it the old behaviour (wait) is kept for callers that do not end rounds.
    """
    space = BlockSpace(num_samples=8, block_size=4)            # 2 blocks
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        client = LeaseClient(server.url, "tail", retries=1, timeout=5.0)
        session = LeaseSession(client, space, blocks_per_phase=2, heartbeat=False)
        grant = session.acquire()
        assert grant.granted and grant.blocks == 2, grant
        for span in grant.spans:                                 # handed to a phase
            session.note_consumed(span.lease_id, span.end)
        assert session.uncommitted_blocks() == 2

        started = time.monotonic()
        drained = session.acquire(yield_when_self_held=True)
        assert time.monotonic() - started < 5.0, "it waited on its own blocks"
        assert drained.status == "drain" and drained.self_held, drained

        # The default still waits: bounded here by `timeout`, and not flagged.
        waited = session.acquire(timeout=1.5)
        assert waited.status == "drain" and not waited.self_held, waited

        # Once committed, nothing is held: the next ask sees the pass complete.
        assert session.commit_all() == 2
        assert session.uncommitted_blocks() == 0
        done = session.acquire(yield_when_self_held=True)
        assert done.epoch_complete and not done.self_held, done
        session.close(release=False)


@check("HTTP: releasing drops an uncollected prefetch as well as the held spans")
def _():
    """Otherwise a released span can still be handed to a phase.

    `release` returns every lease this cluster holds, including whatever the
    prefetcher won. If the session kept serving that grant afterwards, the cluster
    would train blocks another cluster is now free to lease -- a duplicate, and one
    nothing downstream would catch, because from the trainer's side the span looks
    perfectly valid.
    """
    space = BlockSpace(num_samples=40, block_size=4)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        client = LeaseClient(server.url, "quitter", retries=1, timeout=5.0)
        session = LeaseSession(client, space, blocks_per_phase=1, heartbeat=False)
        session.start_prefetch()
        assert session._prefetch_done.wait(10.0)
        assert session._prefetch is not None and session._prefetch.granted

        session.release_all()
        assert session.take_prefetched(wait=0.0) is None, (
            "a released span was still on offer"
        )
        assert not server.coordinator.table.leases


@check("a second concurrent process is refused the cluster id a live one holds")
def _():
    """Both HPCs allow partial-node allocations, so two jobs submitted to one site can
    run at once -- and the cluster id defaults to the site name alone.

    That default is deliberate: excluding SLURM_JOB_ID is what lets a requeued job keep
    the measured throughput that sizes its grants. The cost used to be that two
    *concurrent* jobs were indistinguishable here, and the damage was silent -- release
    is scoped by cluster id, so the first to exit handed back the other's live leases
    and it went on training blocks that were back in the free pool.

    The incarnation is what separates the two cases, by liveness rather than identity.
    """
    lease_table, clock = table(400, min_ttl=600.0)
    lease_table.register("lumi", incarnation="job-1")
    lease_table.acquire("lumi", 4, ttl=600.0)

    try:
        lease_table.register("lumi", incarnation="job-2")
    except ClusterBusy as exc:
        # The message has to name the fix, or the next person has a mystery.
        assert "--replica" in str(exc), exc
    else:
        raise AssertionError("a second live process must not take the id")

    # And the incumbent is untouched: still its incarnation, still holding its leases.
    assert lease_table.clusters["lumi"].incarnation == "job-1"
    assert all(l.cluster == "lumi" for l in lease_table.leases.values())
    assert sum(l.blocks for l in lease_table.leases.values()) == 4


@check("a requeue after a clean exit takes the id back, keeping its throughput history")
def _():
    """The normal walltime path, and the reason this cannot simply refuse a second
    registration outright (option (c) in TODO.md).

    A job killed at walltime releases on SIGTERM and comes back with a new incarnation.
    It must be recognised as the same cluster -- the ClusterRecord carries the committed
    count, the EWMA rate and the cursor, and `_grant_size` halves the first grant of a
    cluster with no measured throughput. Losing that would make every requeue start
    from scratch.
    """
    lease_table, clock = table(400, min_ttl=10.0)
    lease_table.register("lumi", incarnation="job-1")
    grant = lease_table.acquire("lumi", 4, ttl=10.0)
    for lease in grant.leases:
        lease_table.commit("lumi", lease.lease_id, lease.end)
    before = lease_table.clusters["lumi"]
    committed, cursor = before.blocks_committed, before.cursor
    assert committed == 4

    # Clean exit: releases what it holds, so nothing is outstanding.
    lease_table.release("lumi", incarnation="job-1")
    clock.advance(60.0)                      # past the liveness window

    lease_table.register("lumi", incarnation="job-2")
    after = lease_table.clusters["lumi"]
    assert after.incarnation == "job-2"
    assert after.incarnations == 2, after.incarnations
    assert after.blocks_committed == committed, "requeue lost the committed count"
    assert after.cursor == cursor, "requeue lost the locality cursor"
    assert not after.is_new, "requeue must not be treated as a cluster with no history"


@check("a requeue after a hard crash waits out the dead job's leases, then takes over")
def _():
    """The case that makes this a wait rather than a rejection.

    A job that dies without SIGTERM -- OOM kill, node failure -- leaves leases behind,
    and the coordinator cannot tell dead from merely slow until they expire. So the
    requeued job is refused meanwhile, which is a bounded wait of one TTL, and then
    succeeds. That is the price of the check, and it is worth stating plainly: it
    replaces silent duplicate training with a delay the operator can avoid entirely by
    passing --replica.
    """
    lease_table, clock = table(400, min_ttl=10.0)
    lease_table.register("lumi", incarnation="job-1")
    lease_table.acquire("lumi", 4, ttl=10.0)

    # Hard crash: no release, no heartbeat. The leases are still on the books.
    clock.advance(5.0)
    expect_raises(ClusterBusy,
                  lambda: lease_table.register("lumi", incarnation="job-2"),
                  contains="outstanding")

    # Past the deadline the leases are reapable, and reap() runs at the top of every
    # mutating RPC -- so by the time an acquire happens the id is free again.
    clock.advance(120.0)
    lease_table.reap()
    lease_table.register("lumi", incarnation="job-2")
    assert lease_table.clusters["lumi"].incarnation == "job-2"
    assert not lease_table.leases, "the dead job's leases should have been reaped"


@check("release-everything is scoped to the process that holds the id, not the name")
def _():
    """Belt and braces on the one operation whose blast radius is a whole cluster id.

    `register` normally stops two live processes sharing an id, but a client from before
    that check -- or one that registered while the incumbent looked stale and then raced
    it -- must not be able to hand back leases it never held.
    """
    lease_table, clock = table(400, min_ttl=600.0)
    lease_table.register("lumi", incarnation="job-1")
    grant = lease_table.acquire("lumi", 4, ttl=600.0)
    held = {lease.lease_id for lease in grant.leases}

    # A stranger claiming the same name gets nowhere.
    assert lease_table.release("lumi", incarnation="job-2") == 0
    assert {lid for lid in lease_table.leases} == held, "a stranger released real leases"

    # The incumbent still can.
    assert lease_table.release("lumi", incarnation="job-1") == 4
    assert not lease_table.leases


@check("a blameless release does not quarantine the blocks")
def _():
    # DARL quarantines a position reclaimed max_attempts times, because a block that fails
    # under several clusters is a corrupt shard. A site handing spans back because its own
    # phase produced a non-finite loss is the opposite case: the data is fine and the
    # participant is broken. Counting those attempts would retire good positions
    # permanently after three such rounds -- worse than the wasted tokens it replaced.
    # ONE block, so every acquire returns the same position. With two the allocator's
    # cursor alternates and `first_grant_fraction` halves the grant, so after three rounds
    # each position has only two attempts and nothing is quarantined -- which would make
    # the blameful half of this check pass for the wrong reason.
    space = BlockSpace(num_samples=10, block_size=10, seed=1)

    # Blameful releases still quarantine: that behaviour is the point of the counter.
    blameful = LeaseTable(space.num_blocks, digest=space.digest(), max_attempts=3)
    for _ in range(3):
        grant = blameful.acquire("sick", 1)
        assert grant.leases, grant.status
        blameful.release("sick", grant.leases[0].lease_id)
    assert blameful.quarantined > 0, "a blameful release must still be able to quarantine"

    # Blameless ones do not, and the blocks come back to the pool.
    blameless = LeaseTable(space.num_blocks, digest=space.digest(), max_attempts=3)
    for _ in range(3):
        grant = blameless.acquire("sick", 1)
        assert grant.leases, grant.status
        blameless.release("sick", grant.leases[0].lease_id, count_attempt=False)
    assert blameless.quarantined == 0, (
        f"a blameless release quarantined {blameless.quarantined} block(s); the phase "
        f"failed, not the data"
    )
    assert blameless.committed == 0
    blameless.verify()


@check("HTTP: distinct replica ids keep two jobs at one site isolated")
def _():
    """What --replica buys, over HTTP with real sessions: no refusal at all, and each
    job's release confined to its own leases.

    This is the path an operator should be on -- the incarnation check is the safety
    net for forgetting it, not a substitute for it, because a refusal still costs a
    queue slot.
    """
    space = BlockSpace(num_samples=400, block_size=10)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        lease_table = server.coordinator.table
        job_a = LeaseSession(LeaseClient(server.url, "lumi-a", retries=1, timeout=5.0),
                             space, blocks_per_phase=2, heartbeat=False)
        job_b = LeaseSession(LeaseClient(server.url, "lumi-b", retries=1, timeout=5.0),
                             space, blocks_per_phase=2, heartbeat=False)
        assert job_a.acquire(wait=False).granted
        assert job_b.acquire(wait=False).granted

        job_a.release_all()

        for lease_id in job_b.spans:
            assert lease_id in lease_table.leases, (
                f"job A's release took lease {lease_id} from job B despite distinct "
                f"cluster ids"
            )
        assert all(l.cluster == "lumi-b" for l in lease_table.leases.values())


@check("HTTP: a second concurrent session is refused, and says how to fix it")
def _():
    """The same refusal end to end, so the 503 -> ClusterBusy mapping is covered.

    503 rather than 409 on purpose: this clears on a timer, so the client's existing
    retry loop should keep trying rather than give up. `retries=1` here only to keep
    the check fast.
    """
    space = BlockSpace(num_samples=400, block_size=10)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        first = LeaseSession(LeaseClient(server.url, "lumi", retries=1, timeout=5.0),
                             space, blocks_per_phase=2, heartbeat=False)
        assert first.acquire(wait=False).granted

        def second() -> None:
            LeaseSession(LeaseClient(server.url, "lumi", retries=1, timeout=5.0),
                         space, blocks_per_phase=2, heartbeat=False)

        expect_raises(ClientClusterBusy, second, contains="--replica")
        # The incumbent kept everything.
        assert all(l.cluster == "lumi" for l in server.coordinator.table.leases.values())
        assert first.spans


@check("HTTP: the token is enforced")
def _():
    from pww.darl.client import DarlError

    with _Server(20, token="secret") as server:
        good = LeaseClient(server.url, "ok", token="secret", retries=1)
        assert good.status()["num_blocks"] == 20
        bad = LeaseClient(server.url, "no", token="wrong", retries=1)
        try:
            bad.status()
        except DarlError:
            return
        raise AssertionError("an unauthenticated client must be refused")


@check("HTTP: a digest mismatch is refused at registration")
def _():
    from pww.darl.client import DarlError

    space = BlockSpace(num_samples=1000, block_size=10, seed=1)
    other = BlockSpace(num_samples=1000, block_size=10, seed=999)
    with _Server(space.num_blocks, digest=space.digest()) as server:
        client = LeaseClient(server.url, "skewed", retries=1)
        try:
            client.register(other)
        except DarlError as exc:
            assert "digest" in str(exc), exc
            return
    raise AssertionError("a client with a different permutation must be refused")


# --- commits settled by the merge server -----------------------------------
#
# Under a merge server a cluster marks its blocks pending and the server decides:
# committed if it merged the cluster's update, back to the pool if it did not.


def _mark(lease_table: LeaseTable, cluster: str, tag: int, blocks: int = 10) -> list[tuple[int, int]]:
    """Acquire `blocks`, train them (so to speak) and mark them pending under `tag`."""
    grant = lease_table.acquire(cluster, blocks, ttl=100.0)
    assert grant.status == "granted", grant.reason
    spans = []
    for lease in list(grant.leases):
        spans.append((lease.start, lease.end))
        lease_table.commit(cluster, lease.lease_id, lease.end, pending=True, tag=tag)
    return spans


@check("pending: blocks are committed only when the server merges the update")
def _():
    lease_table, _ = table(100)
    _mark(lease_table, "a", tag=1)
    assert lease_table.committed == 0, "a pending block is not committed yet"
    assert lease_table.clusters["a"].blocks_committed == 0
    assert lease_table.verify()["pending"] == 10

    result = lease_table.settle(1, ["a"])
    assert result == {"committed": 10, "returned": 0}, result
    assert lease_table.committed == 10 and lease_table.clusters["a"].blocks_committed == 10
    counts = lease_table.verify()
    assert counts["pending"] == 0 and counts["committed"] == 10, counts
    assert lease_table.settle(1, ["a"]) == {"committed": 0, "returned": 0}, "settle is idempotent"


@check("pending: an update that is not merged returns its blocks, and they are granted again")
def _():
    lease_table, _ = table(100)
    spans_a = _mark(lease_table, "a", tag=1)
    _mark(lease_table, "b", tag=1)
    # The server merged b only: a failed after it marked, or its update was dropped.
    result = lease_table.settle(1, ["b"])
    assert result == {"committed": 10, "returned": 10}, result
    assert lease_table.clusters["a"].blocks_unmerged == 10
    assert lease_table.clusters["a"].blocks_committed == 0
    counts = lease_table.verify()
    assert counts["unassigned"] == 90 and counts["committed"] == 10, counts
    assert all(lease_table._state[p] == 0 for start, end in spans_a for p in range(start, end)), \
        "a's blocks are free again"

    # b trains the rest of the epoch, a's returned blocks included, and every block
    # ends up committed exactly once.
    tag = 1
    while not lease_table.epoch_complete:
        tag += 1
        grant = lease_table.acquire("b", 10, ttl=100.0)
        assert grant.status == "granted", grant.reason
        for lease in list(grant.leases):
            lease_table.commit("b", lease.lease_id, lease.end, pending=True, tag=tag)
        lease_table.settle(tag, ["b"])
    assert lease_table.committed == 100
    assert lease_table.clusters["b"].blocks_committed == 100, "nothing was committed twice"
    lease_table.verify()


@check("pending: blocks marked in an earlier round are not committed by a later merge")
def _():
    lease_table, _ = table(40)
    # Round 3 timed out for a before it reported; it marked its blocks afterwards and
    # its late update was dropped. Round 4 it trains again and is merged.
    _mark(lease_table, "a", tag=3)
    _mark(lease_table, "a", tag=4)
    result = lease_table.settle(4, ["a"])
    assert result == {"committed": 10, "returned": 10}, result
    lease_table.verify()


@check("pending: a site that dies after marking keeps its blocks until the server decides")
def _():
    lease_table, clock = table(30)
    _mark(lease_table, "a", tag=1)
    grant = lease_table.acquire("a", 5, ttl=20.0)          # the next phase's lease
    clock.advance(500)                                       # the job is gone
    assert lease_table.reap() == 5, "only the unmarked lease expires"
    assert lease_table.verify()["pending"] == 10
    lease_table.register("a", incarnation="requeued")
    assert lease_table.verify()["pending"] == 10, "a requeue does not touch pending blocks"
    # The update had been uploaded before the job died, and the server merges it.
    assert lease_table.settle(1, ["a"])["committed"] == 10
    lease_table.verify()
    assert grant.leases[0].lease_id not in lease_table.leases


@check("pending: without a verdict the blocks return to the pool on their deadline")
def _():
    lease_table, clock = table(10, pending_ttl=600.0)
    _mark(lease_table, "a", tag=1)
    clock.advance(599)
    assert lease_table.reap() == 0
    clock.advance(2)
    assert lease_table.reap() == 10
    counts = lease_table.verify()
    assert counts["unassigned"] == 10 and counts["pending"] == 0, counts
    assert lease_table.clusters["a"].blocks_unmerged == 10


@check("pending: the epoch is not complete while blocks wait for the server")
def _():
    lease_table, _ = table(10)
    _mark(lease_table, "a", tag=1)
    assert not lease_table.epoch_complete
    grant = lease_table.acquire("b", 5, ttl=100.0)
    assert grant.status == "drain", grant.status       # wait, do not call the epoch done
    lease_table.settle(1, [])                           # not merged: back to the pool
    assert lease_table.acquire("b", 5, ttl=100.0).status == "granted"
    lease_table.verify()


@check("pending: a snapshot carries pending blocks across a coordinator restart")
def _():
    lease_table, clock = table(30)
    _mark(lease_table, "a", tag=7)
    restored = LeaseTable.restore(json.loads(json.dumps(lease_table.snapshot())), clock=clock)
    assert restored.verify()["pending"] == 10
    assert restored.settle(7, ["a"]) == {"committed": 10, "returned": 0}
    restored.verify()


@check("pending: stealing and release leave marked blocks alone")
def _():
    lease_table, _ = table(20)
    grant = lease_table.acquire("slow", 20, ttl=100.0)
    lease = grant.leases[0]
    lease_table.commit("slow", lease.lease_id, lease.start + 6, pending=True, tag=1)
    stolen = lease_table.acquire("fast", 20, ttl=100.0)     # steals from the tail
    assert all(l.start >= lease.start + 6 for l in stolen.leases), stolen.leases
    lease_table.release("slow")
    counts = lease_table.verify()
    assert counts["pending"] == 6, counts
    assert lease_table.settle(1, ["slow"])["committed"] == 6
    lease_table.verify()


@check("HTTP: a client under a merge server marks pending, and /settle commits")
def _():
    space = BlockSpace(num_samples=400, block_size=10)       # 40 blocks
    with _Server(space.num_blocks, digest=space.digest(), first_grant_fraction=1.0) as server:
        coordinator = server.coordinator

        def train(name: str, tag: int | None) -> int:
            client = LeaseClient(server.url, name, retries=2, timeout=5.0)
            client.pending_tag = tag
            session = LeaseSession(client, space, blocks_per_phase=8, min_ttl=5.0,
                                   heartbeat=False)
            result = session.acquire(wait=False)
            assert result.granted
            for span in result.spans:
                session.note_consumed(span.lease_id, span.end)
            return session.commit_all()

        assert train("a", 1) == 8 and train("b", 1) == 8
        assert coordinator.table.committed == 0
        assert coordinator.status()["pending"] == 16
        reply = coordinator.settle({"tag": 1, "merged": ["a"]})
        assert reply["committed"] == 8 and reply["returned"] == 8, reply
        # A client with no tag commits by itself, as it always did.
        assert train("c", None) == 8
        assert coordinator.table.committed == 16
        coordinator.table.verify()


@check("HTTP: a drain on another site's blocks that wait for the merge ends the round")
def _():
    """REGRESSION: the end of the pass in the five-site no-flower test, round 61.

    One site trained the last two blocks, marked them pending and reported its round.
    The four others had found nothing to lease, so they held nothing of their own and
    slept on the drain. The merge that would commit the two blocks waited for those
    four round results: every heartbeat alive, no progress, for good. A drain where
    nothing is leased and the rest waits for a merge now comes back flagged, so a
    site with nothing to train closes its round. While a lease is still being
    trained the wait is kept: that one does end by itself.
    """
    space = BlockSpace(num_samples=40, block_size=10)        # 4 blocks
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0, allow_stealing=False) as server:
        coordinator = server.coordinator
        last = LeaseClient(server.url, "last", retries=1, timeout=5.0)
        last.pending_tag = 7
        holder = LeaseSession(last, space, blocks_per_phase=4, heartbeat=False)
        grant = holder.acquire(wait=False)
        assert grant.granted and grant.blocks == 4, grant

        idle = LeaseSession(LeaseClient(server.url, "idle", retries=1, timeout=5.0),
                            space, blocks_per_phase=4, heartbeat=False)
        # Still being trained by the other site: an ordinary drain, waited on.
        waited = idle.acquire(yield_when_self_held=True, timeout=1.5)
        assert waited.status == "drain" and not waited.self_held, waited
        assert waited.leased == 4 and waited.pending == 0, waited

        for span in grant.spans:
            holder.note_consumed(span.lease_id, span.end)
        assert holder.commit_all() == 4
        assert coordinator.status()["pending"] == 4

        started = time.monotonic()
        drained = idle.acquire(yield_when_self_held=True)
        assert time.monotonic() - started < 5.0, "it waited for a merge that waits for it"
        assert drained.status == "drain" and drained.self_held, drained
        assert drained.leased == 0 and drained.pending == 4, drained

        coordinator.settle({"tag": 7, "merged": ["last"]})
        done = idle.acquire(yield_when_self_held=True)
        assert done.epoch_complete and not done.self_held, done
        holder.close(release=False)
        idle.close(release=False)


@check("HTTP: starting on a lease is reported at once, so its tail cannot be stolen")
def _():
    """REGRESSION: 'steal cut below the consumed watermark' at the end of a pass.

    The coordinator steals only beyond the progress it was last told, and it was
    told at the periodic heartbeat, a third of the TTL apart. A site that handed a
    whole lease to its loader between two beats could still lose the tail to another
    site for that long: two blocks were trained twice. The watermark moving now
    wakes the heartbeat thread, so the coordinator knows within one request.
    """
    space = BlockSpace(num_samples=80, block_size=10)         # 8 blocks
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        table = server.coordinator.table
        holder = LeaseSession(LeaseClient(server.url, "holder", retries=1, timeout=5.0),
                              space, blocks_per_phase=8, heartbeat=True)
        try:
            grant = holder.acquire(wait=False)
            assert grant.granted and grant.blocks == 8, grant
            lease_id = grant.spans[0].lease_id
            assert table.leases[lease_id].progress_end < grant.spans[0].end
            holder.note_consumed(lease_id, grant.spans[0].end)   # the loader took it all
            deadline = time.monotonic() + 5.0                    # the periodic beat is 200 s away
            while (table.leases[lease_id].progress_end < grant.spans[0].end
                   and time.monotonic() < deadline):
                time.sleep(0.05)
            assert table.leases[lease_id].progress_end == grant.spans[0].end, \
                "the coordinator was not told until the next periodic heartbeat"

            thief = LeaseSession(LeaseClient(server.url, "thief", retries=1, timeout=5.0),
                                 space, blocks_per_phase=4, heartbeat=False)
            got = thief.acquire(wait=False)
            assert not got.granted, "blocks already being trained were handed to another site"
            thief.close(release=False)
        finally:
            holder.close(release=False)


@check("HTTP: a heartbeat that crosses the closing commit does not report the lease lost")
def _():
    """A site warned "lease was reclaimed ... work must not be counted" at a round end.

    Nothing had been reclaimed. The round's commit closed the lease, and a heartbeat
    in flight at that moment came back saying the lease is unknown, which is what a
    fully committed lease is. A span whose own commit covers it is left alone; one
    that is really gone is still reported.
    """
    space = BlockSpace(num_samples=80, block_size=10)
    with _Server(space.num_blocks, digest=space.digest(), min_ttl=600.0,
                 first_grant_fraction=1.0) as server:
        session = LeaseSession(LeaseClient(server.url, "site", retries=1, timeout=5.0),
                               space, blocks_per_phase=4, heartbeat=False)
        grant = session.acquire(wait=False)
        span = grant.spans[0]
        session.note_consumed(span.lease_id, span.end)
        gone = {"epoch": 0, "leases": {span.lease_id: {"valid": False, "end": 0,
                                                     "reason": "expired or unknown"}}}
        # The commit is on the wire when the crossed heartbeat's reply is applied.
        span.committing = span.end
        session._apply(gone)
        assert span.valid and session.blocks_lost == 0, (span, session.blocks_lost)
        span.committing = 0
        assert session.commit(span.lease_id) == 4

        # A lease that is gone without any commit of ours is still a loss.
        other = session.acquire(wait=False).spans[0]
        session.note_consumed(other.lease_id, other.end)
        session._apply({"epoch": 0, "leases": {other.lease_id: {"valid": False, "end": 0}}})
        assert not other.valid and session.blocks_lost == 4
        session.close(release=False)


@check("a damaged snapshot is rebuilt from the previous one and both journals")
def _():
    """An unreadable snapshot.json used to stop the coordinator at every start.

    Found by starting a coordinator on a copy of live state with the snapshot
    emptied: a JSON traceback, and no site can lease data until someone repairs the
    file by hand. One previous generation is now kept, and it plus the journal that
    led to the lost snapshot plus the current journal give the same table. With
    both generations gone it refuses with instructions; it never starts empty.
    """
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        first = Coordinator(LeaseTable(40, min_ttl=600.0, first_grant_fraction=1.0), state)

        def train(name: str, blocks: int) -> None:
            first.register({"cluster": name, "ranks": 1})
            grant = first.acquire({"cluster": name, "blocks": blocks, "ttl": 600.0})
            for lease in grant["leases"]:
                first.commit({"cluster": name, "lease": lease["lease_id"],
                              "through": lease["end"]})

        train("a", 8)
        first.save_snapshot(force=True)                 # generation 1
        train("b", 8)
        first.save_snapshot(force=True)                 # generation 2; 1 becomes .prev
        train("a", 4)                                   # in the current journal only
        assert first.table.committed == 20
        first._journal.close()

        for damage in (b"", b"\x80\x81 not json", b'{"num_blocks": 40, "trunc'):
            (state / "snapshot.json").write_bytes(damage)
            again = Coordinator.load(state, expect_blocks=40)
            assert again is not None and again.table.committed == 20, again.table.committed
            again.table.verify()
            # It rewrote a good current snapshot, so the next start is ordinary.
            assert json.loads((state / "snapshot.json").read_text())["num_blocks"] == 40
            again._journal.close()

        (state / "snapshot.json").write_bytes(b"")
        (state / "snapshot.json.prev").write_bytes(b"")
        try:
            Coordinator.load(state, expect_blocks=40)
            raise AssertionError("started from nothing with both snapshots unreadable")
        except RuntimeError as exc:
            assert "--fresh" in str(exc), exc


@check("journal: pending marks and the server's verdict survive a coordinator restart")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        first = Coordinator(LeaseTable(40, first_grant_fraction=1.0), tmp)
        first.save_snapshot(force=True)
        for name in ("a", "b"):
            grant = first.acquire({"cluster": name, "blocks": 8, "ttl": 600.0})
            for lease in grant["leases"]:
                first.commit({"cluster": name, "lease": lease["lease_id"],
                              "through": lease["end"], "pending": True, "tag": 5})
        first._journal.close()

        # Restart before the verdict: the marks are still there.
        second = Coordinator.load(tmp, grace_s=60.0)
        assert second.table.verify()["pending"] == 16
        second.settle({"tag": 5, "merged": ["b"]})
        second._journal.close()

        # Restart after it: the verdict is replayed from the journal.
        third = Coordinator.load(tmp, grace_s=60.0)
        counts = third.table.verify()
        assert counts["committed"] == 8 and counts["pending"] == 0, counts
        assert third.table.clusters["b"].blocks_committed == 8
        assert third.table.clusters["a"].blocks_committed == 0
        third._journal.close()


# --- the trainer side ------------------------------------------------------


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


if not _torch_available():
    print("  SKIP  torch_data checks (torch not importable)")
else:
    from pww.darl.torch_data import DARLDataSource, LeasedSampler  # noqa: E402

    class _FakeSession:
        """Enough of a LeaseSession to drive DARLDataSource in one process."""

        def __init__(self, lease_table: LeaseTable, cluster: str = "sim"):
            self.table = lease_table
            self.cluster = cluster
            self.consumed: dict[str, int] = {}
            self.client = type("C", (), {"cluster_id": cluster})()
            self.epoch_complete = False

        def take_prefetched(self):
            return None

        def acquire(self, blocks=None, *, wait=True, timeout=None):
            from pww.darl.client import Acquisition, Span

            grant = self.table.acquire(self.cluster, blocks or 4, ttl=600.0)
            self.epoch_complete = grant.status == "epoch_complete"
            return Acquisition(
                status=grant.status, epoch=grant.epoch,
                spans=[Span(lease_id=l.lease_id, epoch=l.epoch, start=l.start, end=l.end,
                            ttl=l.ttl, deadline=l.deadline) for l in grant.leases],
            )

        def note_consumed(self, lease_id, through):
            self.consumed[lease_id] = through

        def start_prefetch(self, blocks=None):
            pass

        def note_phase_time(self, seconds):
            pass

        def commit_all(self):
            return sum(self.table.commit(self.cluster, lease_id, through)["committed_end"]
                       for lease_id, through in self.consumed.items()
                       if lease_id in self.table.leases)

    def _sources(lease_table: LeaseTable, space: BlockSpace, world: int):
        """One DARLDataSource per rank, sharing a stubbed broadcast."""
        box: dict[str, object] = {}

        def broadcast(payload, is_leader):
            if is_leader:
                box["payload"] = payload
            return box.get("payload")

        session = _FakeSession(lease_table)
        return [
            DARLDataSource(space, session if rank == 0 else None, rank=rank,
                           world_size=world, blocks_per_phase=4, broadcast=broadcast,
                           seed=11)
            for rank in range(world)
        ]

    @check("a phase is split across ranks with no overlap and equal counts")
    def _():
        space = BlockSpace(num_samples=800, block_size=10)
        lease_table, _clock = table(space.num_blocks)
        sources = _sources(lease_table, space, world=4)
        phases = [source.next_phase() for source in sources]
        assert all(p is not None for p in phases)
        counts = {len(p.indices) for p in phases}
        assert len(counts) == 1, f"ranks got different sample counts: {counts}"
        flat = [i for p in phases for i in p.indices]
        assert len(flat) == len(set(flat)), "two ranks were handed the same sample"
        expected = space.span_indices(*phases[0].spans[0][1:], epoch=0)
        assert set(flat) == set(expected), "the phase must cover exactly its span"

    @check("the per-phase remainder is carried, not dropped")
    def _():
        # 3 blocks of 10 samples over 4 ranks: 30 samples, 2 left over.
        space = BlockSpace(num_samples=120, block_size=10)
        lease_table, _clock = table(space.num_blocks)
        sources = _sources(lease_table, space, world=4)
        for source in sources:
            source.blocks_per_phase = 3
        seen: list[int] = []
        for _ in range(4):
            phases = [source.next_phase() for source in sources]
            if any(p is None for p in phases):
                break
            seen += [i for p in phases for i in p.indices]
        assert len(seen) == len(set(seen)), "carried samples were handed out twice"
        assert len(seen) >= 108, f"only {len(seen)} of 120 samples reached a rank"

    @check("a leader without a session, or a follower with one, is refused")
    def _():
        space = BlockSpace(num_samples=100, block_size=10)
        lease_table, _clock = table(space.num_blocks)
        try:
            DARLDataSource(space, None, rank=0, world_size=2)
        except ValueError:
            pass
        else:
            raise AssertionError("a leader must hold the session")
        try:
            DARLDataSource(space, _FakeSession(lease_table), rank=1, world_size=2)
        except ValueError:
            return
        raise AssertionError("a follower must not hold a session")

    @check("the sampler yields exactly the indices it was given")
    def _():
        sampler = LeasedSampler([5, 3, 1])
        assert list(sampler) == [5, 3, 1] and len(sampler) == 3
        sampler.set_indices(range(4))
        assert list(sampler) == [0, 1, 2, 3], "set_indices must replace, not append"


print()
print(f"{len(PASSED)} passed, {len(FAILED)} failed")
for name, exc in FAILED:
    print(f"  {name}: {type(exc).__name__}: {exc}")
sys.exit(1 if FAILED else 0)
