"""A torchtitan dataloader whose data partition comes from DARL leases.

Slots into torchtitan through `TrainSpec.build_dataloader_fn`, so from the
Trainer's point of view this is an ordinary `BaseDataLoader` -- iterable,
`Stateful`, and checkpointed by the same DCP call as everything else. What differs
is where the indices come from: instead of `split_dataset_by_node` handing each
rank a fixed stripe of a stream, each *cluster* leases spans of a permuted window
index space from the DARL coordinator, and only then shards them across its own
data-parallel ranks.

That is the property the fixed-stripe approach cannot offer: clusters that join
late, run at different speeds, or die at walltime still cover the corpus exactly
once, because the partition is decided at run time by a coordinator that knows who
is still alive.

Rank topology
-------------
One process holds the `LeaseSession` -- global rank 0 -- and broadcasts each
acquired span over the default process group. Every rank then derives its own
indices locally from the shared `BlockSpace`, so nothing but three integers per
span crosses the network and a 512-rank job makes the same number of RPCs as a
4-rank one.

The broadcast is over WORLD rather than the dp mesh on purpose. Under tensor or
pipeline parallelism, ranks that share a ``dp_rank`` must see *identical* data;
broadcasting globally and then striding by ``dp_rank`` gives exactly that, and
degenerates to the obvious thing when dp is the only parallelism.

Batches never straddle a step boundary unevenly
-----------------------------------------------
`__iter__` is one continuous generator across phases, not one iteration per phase.
So a batch may draw from two leases and there are no partial batches at phase
boundaries -- which matters because a partial batch would leave data-parallel ranks
disagreeing about how many steps a phase contains, and a DiLoCo outer step is a
collective: ranks that disagree hang in the all-reduce instead of failing.

Epoch exhaustion is a stop, not a no-op
---------------------------------------
When the coordinator says the epoch is complete and no further epoch is
configured, this raises `StopIteration`, which torchtitan turns into
`DataloaderExhaustedError` and a clean end of training. It deliberately does *not*
keep returning empty work: an earlier trainer did that and a run silently
continued for 23 outer rounds reporting loss 0.0 while the global model sat
frozen.

Anything still held at that point is released rather than left to expire, because a
slower site may be waiting on precisely those blocks to finish its own epoch. The
harder version of that problem -- a lease the *prefetcher* won that no phase will
ever ask for -- is handled in `darl.client.LeaseSession`, not here: a dataloader-side
release cannot fix it, because by the time the coordinator reports the epoch
complete there is by definition nothing uncommitted left to give back.
"""

from __future__ import annotations

import atexit
import signal
import time
from typing import Any, Iterator

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset
from torchtitan.components.dataloader import BaseDataLoader

from ..darl.client import CommitPolicy, DarlError, LeaseClient, LeaseSession
from ..darl.space import BlockSpace, blocks_for_phase
from ..darl.torch_data import DARLDataSource, cluster_identity
from ..logging_utils import get_logger
from .shards import ShardedTokenCorpus, read_manifest, verify_compatible
from .stream import StreamFetchError, StreamingTokenCorpus, chunks_for_spans

logger = get_logger("pww.titan.darl_dataloader")


def _release_on_exit(session: LeaseSession) -> None:
    """Hand uncommitted spans back when the process ends by itself, error or not.

    SIGTERM was the only exit that released. A site that died of an ordinary Python
    exception -- observed: an upload that ran out of retries while the blob store was
    down -- left its lease to run out its full TTL, and the relaunch of the same
    cluster then sat in `wait_darl_free` for 14 minutes with eight idle GPUs while the
    other site trained alone. `atexit` covers every exit the interpreter unwinds: an
    uncaught exception, `sys.exit`, and the normal end of a run. It does not cover
    SIGKILL, which nothing can.

    Bounded like the SIGTERM path, and for the same reason: an unreachable coordinator
    must not turn a finished job into one that hangs at exit.
    """
    done = {"ran": False}

    def release() -> None:
        if done["ran"]:
            return
        done["ran"] = True
        client = session.client
        saved = (client.retries, client.timeout)
        client.retries, client.timeout = 1, 5.0
        try:
            # Not counted as an attempt on the blocks: the process ending is this
            # site's fault, not the data's, and three such exits must not quarantine it.
            session.release_all(count_attempt=False)
            session.close(release=False)
        except Exception as exc:                                      # noqa: BLE001
            get_logger().warning("exit: could not release DARL leases (%s); they will "
                                 "expire on their TTL instead", exc)
        finally:
            client.retries, client.timeout = saved

    atexit.register(release)


def _release_on_sigterm(session: LeaseSession) -> None:
    """Hand uncommitted spans back on SIGTERM instead of waiting out their TTL.

    Slurm sends SIGTERM before the walltime SIGKILL, and at walltime a long DiLoCo run
    ends normally rather than exceptionally -- so this is the common path, not an edge
    case. Releasing here returns the tail to the pool in milliseconds; without it the
    other site waits out a full lease TTL before it can pick those blocks up.

    It was previously not wired at all, and worse, both job scripts printed
    "SIGTERM -- releasing DARL leases" before forwarding the signal. `release_all()` is
    only reachable through `LeaseSession.close()`, i.e. `__exit__` or an explicit call,
    and Python's default SIGTERM handler terminates the process without unwinding: no
    `__exit__`, no `finally`, no release. The log asserted something that never happened,
    which is worse than the gap it described.

    Leader only, because only the leader holds a session; the other ranks have nothing to
    return.

    Two honest limits:

    * If the main thread is inside a C-level collective (RCCL/NCCL) when the signal
      arrives, the handler does not run until that collective returns. A kill landing
      mid-all-reduce therefore still falls back to TTL expiry. Between phases -- which is
      where a walltime kill usually lands, since a phase is minutes -- it runs.
    * The previous handler is chained rather than replaced. torchrun and torchtitan
      install their own, and swallowing the termination would turn a walltime kill into a
      hang.
    """
    previous = signal.getsignal(signal.SIGTERM)

    def handler(signum, frame):
        # Bounded, because this runs inside the SIGTERM/SIGKILL grace period.
        #
        # The client defaults are timeout 30s with 6 retries and 1.5x backoff -- about
        # 200 seconds worst case. Slurm's grace is typically 30-60s, so an unreachable
        # coordinator would make the handler burn the entire window retrying and the ranks
        # would be SIGKILLed instead of exiting cleanly. That is worse than not releasing
        # at all, and the fallback for a failed release is TTL expiry either way: a
        # release that needs six attempts was never going to land in time.
        client = session.client
        saved = (client.retries, client.timeout)
        client.retries, client.timeout = 1, 5.0
        try:
            # close() rather than release_all(): it also stops the heartbeat thread, which
            # would otherwise keep renewing spans that have just been handed back.
            session.close(release=True)
            get_logger().warning(
                "SIGTERM: released this cluster's uncommitted DARL blocks back to the "
                "pool; the other site can take them immediately rather than after a "
                "lease TTL"
            )
        except Exception as exc:                                      # noqa: BLE001
            # Never let cleanup convert a clean shutdown into a traceback: the blocks
            # expire on their TTL anyway, which is exactly the old behaviour.
            get_logger().warning("SIGTERM: could not release DARL leases (%s); they will "
                                 "expire on their TTL instead", exc)
        finally:
            client.retries, client.timeout = saved
        if callable(previous) and previous not in (signal.SIG_DFL, signal.SIG_IGN):
            previous(signum, frame)
        else:
            # os._exit, not SystemExit. SystemExit has to unwind a main thread that may
            # be inside a collective and then wait for every non-daemon thread at
            # interpreter exit. Measured on LUMI with SIGTERM to the leader alone: the
            # release above ran in under a second and the process then never exited
            # -- its round heartbeat kept telling the central node the site was
            # alive, the other ranks spun in the next collective, torchrun saw no
            # child exit, and the whole federation waited at the round barrier for
            # 20 minutes. The leases are back and there is nothing left to save, so
            # leave now; the launcher tears the other ranks down when this one is gone.
            import logging
            import os
            import sys

            logging.shutdown()
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:                                     # noqa: BLE001
                    pass
            os._exit(128 + signal.SIGTERM)

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:
        # Not the main thread. Nothing is lost -- this is an optimisation over TTL expiry.
        get_logger().debug("not on the main thread; leaving SIGTERM to its default")



class DARLWindowDataset(IterableDataset, Stateful):
    """Yields ``({"input": x[:-1]}, x[1:])`` for DARL-leased windows.

    The tuple shape is torchtitan's own (see
    `torchtitan.hf_datasets.text_datasets.HuggingFaceTextDataset`), so the stock
    `forward_backward_step` consumes it unchanged.
    """

    def __init__(
        self,
        corpus: ShardedTokenCorpus | StreamingTokenCorpus,
        source: DARLDataSource,
        *,
        max_epochs: int = 1,
        commit_policy: str = CommitPolicy.CHECKPOINT,
        stream_timeout_s: float = 300.0,
        stream_max_failures: int = 5,
    ) -> None:
        if commit_policy not in CommitPolicy.ALL:
            raise ValueError(f"commit_policy must be one of {CommitPolicy.ALL}")
        self.corpus = corpus
        self.source = source
        self.commit_policy = commit_policy
        self.max_epochs = max(1, int(max_epochs))
        # Counters for the round client's honest reporting: a round that trained
        # nothing has to be distinguishable from a round that trained badly.
        self.windows_yielded = 0
        self.phases_started = 0
        self.exhausted = False
        # The leader ended this round early (see DARLDataSource.round_break). Not
        # exhaustion: the trainer closes the round, clears this, and iterates again.
        self.round_break = False
        # Streaming state (titan/stream.py). Inert for the local reader.
        self.streaming = isinstance(corpus, StreamingTokenCorpus)
        self.stream_timeout_s = float(stream_timeout_s)
        self.stream_max_failures = max(1, int(stream_max_failures))
        self.stage_failures = 0
        self.phases_abandoned = 0
        self._prev_chunks: set[int] = set()
        self._prev_stage_wall = 0.0
        # Slack on the eviction bound. File mtimes come from another clock than
        # time.time() -- the kernel's coarse one locally, the file server's on a shared
        # cache -- and an mtime that reads a little early must not get a block that was
        # just prefetched for the next phase deleted.
        self.evict_margin_s = 30.0

    def __iter__(self) -> Iterator[tuple[dict[str, torch.Tensor], torch.Tensor]]:
        while True:
            phase = self.source.next_phase()

            if phase is None and self.source.round_break:
                # Fewer blocks left in the pass than this round needs, and the rest
                # are this cluster's own, uncommitted until the round is merged. End
                # the round here so they can be; the next round asks again and finds
                # either more data or the pass complete.
                self.round_break = True
                logger.info(
                    "darl: ending this round early after %d phase(s); the blocks it "
                    "trained are committed when the round is merged",
                    self.phases_started,
                )
                return

            if phase is None:
                if not self._advance_epoch():
                    self.exhausted = True
                    # Anything still held is of no use to this cluster now, and a
                    # slower site may be waiting on precisely those blocks to finish
                    # its own epoch. Returning them takes milliseconds; letting them
                    # expire takes a full TTL.
                    self.source.release_unused()
                    logger.info(
                        "darl: corpus exhausted after %s windows in %d phase(s); "
                        "ending iteration",
                        f"{self.windows_yielded:,}", self.phases_started,
                    )
                    return
                continue

            if self.streaming and not self._stage(phase):
                # Handed back on every rank; ask the coordinator again.
                continue

            self.phases_started += 1
            for index in phase.indices:
                tokens = torch.from_numpy(self.corpus.window_tokens(index))
                self.windows_yielded += 1
                yield {"input": tokens[:-1]}, tokens[1:]

            # Records the phase duration so the lease TTL tracks how slow this
            # cluster actually is, instead of it being declared dead mid-phase.
            self.source.end_phase()

            if self.commit_policy == CommitPolicy.CONSUMPTION:
                # Recycles the span now rather than waiting for a checkpoint. Under
                # the 'checkpoint' policy this is the trainer's job instead -- see
                # `commit` and titan/trainer.py -- and the span stays held until a
                # checkpoint is actually on disk.
                self.source.commit()

    def _stage(self, phase: Any) -> bool:
        """Make this phase's blocks local. False means the phase was handed back.

        Each rank stages on its own, then all ranks take one verdict, so they train
        the phase together or skip it together -- a rank skipping alone would leave
        the others waiting in the next all-reduce. The lease stays alive meanwhile:
        the session's heartbeat thread does not depend on the training thread.

        On failure only this phase's leases go back, and how depends on why:

        * the store did not answer -- released without counting an attempt. Counting
          would let a bad network quarantine good blocks after `max_attempts` tries.
        * the bytes are not tokens -- the lease holding that block is released *with*
          an attempt counted, which is what quarantine exists for. The cost is that a
          lease is the unit of release, so the corrupt block's neighbours in the same
          span are counted with it. Narrowing that needs a per-block report on the
          coordinator, which does not exist yet.

        Spans trained earlier in this round are untouched; they are still waiting for
        their commit.
        """
        corpus = self.corpus
        # From the indices, not the spans: the indices include the carried remainder
        # of the previous phase, whose blocks may come from before a restart.
        chunks = sorted({index // corpus.chunk_windows for index in phase.indices})
        started_wall, started = time.time(), time.monotonic()
        code, bad_chunk = 0, 0
        try:
            corpus.ensure(chunks, timeout=self.stream_timeout_s)
        except StreamFetchError as exc:
            code = 2 if exc.corrupt else 1
            if exc.corrupt and exc.chunk is not None:
                bad_chunk = exc.chunk + 1                  # 0 means "none"
            logger.warning("stream: could not stage phase %d: %s", phase.index, exc)

        code = self.source.agree_max(code)
        if code == 0:
            self.stage_failures = 0
            if self.source.is_leader:
                logger.info("stream: phase %d staged, %d block(s) in %.1fs",
                            phase.index, len(chunks), time.monotonic() - started)
            if self._prev_stage_wall:
                # Everything older than the previous phase and in neither phase. The
                # previous phase's blocks stay for the carried remainder.
                corpus.evict(self._prev_chunks | set(chunks),
                             older_than=self._prev_stage_wall - self.evict_margin_s)
            self._prev_chunks, self._prev_stage_wall = set(chunks), started_wall
            return True

        counted: list[str] = []
        if code == 2:
            bad_chunk = self.source.agree_max(bad_chunk)
            if bad_chunk:
                counted = [
                    lease_id for lease_id, start, end in phase.spans
                    if bad_chunk - 1 in chunks_for_spans(
                        self.source.space, [(lease_id, start, end)], phase.epoch)
                ]
        released = self.source.abandon_phase(phase, counted=counted)
        self.stage_failures += 1
        self.phases_abandoned += 1
        if self.source.is_leader:
            logger.warning(
                "stream: phase %d handed back (%s), %d block(s) released; "
                "%d consecutive failure(s)", phase.index,
                "corrupt data, attempt counted" if code == 2 else "store unreachable, "
                "no attempt counted", released, self.stage_failures,
            )
        if self.stage_failures >= self.stream_max_failures:
            # The job is about to die. Give everything back as this cluster's fault
            # first; otherwise it all expires on its TTL with an attempt counted.
            self.source.release_unused(count_attempt=False)
            raise RuntimeError(
                f"stream: {self.stage_failures} consecutive phases could not be "
                f"staged from {corpus.backend.describe()}; giving up"
            )
        # Same on every rank, so they re-enter the span broadcast together.
        time.sleep(min(60.0, 10.0 * self.stage_failures))
        return False

    def _advance_epoch(self) -> bool:
        """True if another epoch was opened and iteration should continue.

        The leader advances the coordinator and broadcasts the boolean verdict so
        every rank agrees on whether to keep looping or exit -- otherwise a leader
        failure would leave followers blocked in `next_phase`'s broadcast.
        """
        next_epoch = self.source.epoch + 1
        if next_epoch >= self.max_epochs:
            return False

        advanced = True
        if self.source.is_leader:
            logger.info("darl: epoch %d complete, advancing", self.source.epoch)
            try:
                self.source.session.client.advance_epoch()
            except DarlError as exc:
                logger.error("darl: advance_epoch failed (%s); stopping", exc)
                advanced = False
        advanced = bool(self.source._broadcast(advanced))
        if not advanced:
            return False

        self.source.epoch_complete = False
        self.source.epoch = next_epoch
        self.source.phase_index = 0
        self.source._carry = []
        # The coordinator recycles blocks asynchronously; a brief pause avoids an
        # immediate acquire racing the epoch flip and coming back drained.
        time.sleep(1.0)
        return True

    def release(self) -> int:
        """Hand every held span back, committing nothing.

        The counterpart of `commit` for a phase that produced nothing usable -- a
        non-finite loss, say. Committing there would retire tokens no model learned from:
        the central node drops such a contribution, but DARL would have marked the blocks
        durable, so they are never re-issued and quietly vanish from the epoch while the
        coverage counter says otherwise.
        """
        # count_attempt=False: the phase failed, not the data. See
        # LeaseTable._reclaim -- otherwise three such rounds quarantine good blocks.
        return self.source.release_unused(count_attempt=False)

    def commit(self) -> int:
        """Tell the coordinator the held spans are durably in a checkpoint.

        Checkpoint-gated on purpose (`darl.client.CommitPolicy.CHECKPOINT`): the
        model state and the coordinator's committed map then fail together, so a
        crash loses the same work from both sides and the epoch stays exactly-once.
        """
        return self.source.commit()

    def set_pending_tag(self, tag: int | None) -> None:
        self.source.set_pending_tag(tag)

    def state_dict(self) -> dict[str, Any]:
        """Where this cluster is in its phase sequence.

        Note what is *not* here: the offset within the current phase. On a restart
        the leases this cluster held have expired and their uncommitted blocks are
        back in the pool for anyone to take, so replaying a phase prefix from a
        saved offset would double-train blocks that another cluster may already
        have. The correct resume is to acquire afresh, which is what omitting the
        offset produces.
        """
        return {
            "darl": self.source.state_dict(),
            "windows_yielded": self.windows_yielded,
            "phases_started": self.phases_started,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        self.source.load_state_dict(state_dict.get("darl", {}))
        self.windows_yielded = int(state_dict.get("windows_yielded", 0))
        self.phases_started = int(state_dict.get("phases_started", 0))


class DARLDataLoader(torch.utils.data.DataLoader, BaseDataLoader):
    """`BaseDataLoader`-shaped wrapper: batches windows, forwards DARL state.

    Inherits `BaseDataLoader` so the type `CheckpointManager` annotates its
    `dataloader` argument with is actually satisfied, the same way torchtitan's own
    `ParallelAwareDataloader` does it. Nothing enforces it at runtime -- DCP only
    needs `state_dict`/`load_state_dict` -- but an untruthful annotation is how the
    next person ends up debugging a silently unsaved dataloader.

    Not `ParallelAwareDataloader`: that one keys its state by ``dp_rank`` because
    each rank owns an independent stream position. Here the stream position is
    cluster-level state owned by the leader's `LeaseSession`, and every rank
    reconstructs its own share from the broadcast span, so keying per rank would
    save the same thing many times and restore it inconsistently after a
    world-size change.
    """

    def __init__(self, dataset: DARLWindowDataset, batch_size: int, dp_rank: int) -> None:
        # num_workers stays 0: `DARLWindowDataset.__iter__` runs a collective
        # (the span broadcast), which in a forked worker would either deadlock or
        # hand different ranks different data.
        super().__init__(dataset, batch_size=batch_size, num_workers=0, drop_last=True)
        self.darl_dataset = dataset
        self.dp_rank = dp_rank

    def state_dict(self) -> dict[str, Any]:
        return self.darl_dataset.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.darl_dataset.load_state_dict(state_dict)

    def commit(self) -> int:
        return self.darl_dataset.commit()

    def set_pending_tag(self, tag: int | None) -> None:
        self.darl_dataset.set_pending_tag(tag)

    def release(self) -> int:
        return self.darl_dataset.release()

    @property
    def exhausted(self) -> bool:
        return self.darl_dataset.exhausted

    @property
    def round_break(self) -> bool:
        return self.darl_dataset.round_break

    def clear_round_break(self) -> None:
        self.darl_dataset.round_break = False


def darl_broadcast_group(job_config: Any, dp_world_size: int) -> Any | None:
    """A gloo process group for the DARL span broadcast, or None for the default.

    The leader (rank 0) can legitimately sit in `LeaseSession.acquire` for minutes:
    "pool drained" at the end of a pass while another site finishes the last blocks
    mid-round. The followers wait for it inside the span broadcast. On the default
    NCCL group that wait is bounded by the CUDA watchdog (comm.init_timeout_seconds,
    300 s -- train_timeout_seconds does not extend it, see titan/train.py), so a
    5-minute drain SIGABRTs ranks 1..N: the crash seen at the end of passes 1 and 2
    of the v2-28b run. gloo has no watchdog and carries this small CPU-side payload
    without touching a GPU; its own timeout still bounds a genuinely dead leader. The
    same reasoning, and the same budget, as the command broadcast's control group in
    titan/train.py, which could not be reused here only because the dataloader is
    built inside Trainer(), before that group exists.

    Only when the data-parallel ranks are the whole world, which is every layout this
    codebase runs today (pure FSDP: dp == world). Otherwise the ranks of this replica's
    DP group are not known here, and a group over the wrong ranks would hang, so it
    falls back to the default group and says so.

    Collective (`new_group`): called on every rank at the same point, as the
    dataloader is.
    """
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return None
    if dp_world_size != dist.get_world_size():
        logger.warning(
            "darl: data-parallel size %d != world size %d; the span broadcast stays on "
            "the default (NCCL) group, so a leader wait over the CUDA watchdog "
            "(comm.init_timeout_seconds) still aborts the followers",
            dp_world_size, dist.get_world_size(),
        )
        return None
    from datetime import timedelta

    wait_budget = 4 * int(getattr(getattr(job_config, "comm", None),
                                  "train_timeout_seconds", 1800) or 1800)
    group = dist.new_group(backend="gloo", timeout=timedelta(seconds=wait_budget))
    logger.info("darl: span broadcasts on gloo (timeout %ds), not the NCCL watchdog",
                wait_budget)
    return group


def build_darl_dataloader(
    dp_world_size: int,
    dp_rank: int,
    tokenizer: Any,
    job_config: Any,
    infinite: bool = True,
) -> DARLDataLoader:
    """`TrainSpec.build_dataloader_fn` for DARL-leased pre-tokenised shards.

    Reads its federation settings from the ``[darl]`` config section that
    `pww.titan.config` adds to torchtitan's JobConfig.
    """
    darl_cfg = job_config.darl
    training = job_config.training

    corpus: ShardedTokenCorpus | StreamingTokenCorpus
    if darl_cfg.stream_url:
        # The corpus stays in the object store; only leased blocks come here. The
        # manifest is read from the store, and the same compatibility and digest
        # checks run against it as against a local copy.
        corpus = StreamingTokenCorpus.open(
            darl_cfg.stream_url,
            darl_cfg.stream_cache_dir or None,
            chunk_windows=darl_cfg.block_size,
            use_proxy=darl_cfg.stream_use_proxy,
            threads=darl_cfg.stream_threads,
        )
        manifest = corpus.manifest
        corpus_dir = corpus.describe()
        verify_compatible(
            manifest, seq_len=training.seq_len,
            assets_path=job_config.model.hf_assets_path,
        )
    else:
        corpus_dir = training.dataset_path
        if not corpus_dir:
            raise ValueError(
                "training.dataset_path must point at a pww token shard directory when "
                "training.dataset is 'pww_tokens' -- build one with "
                "`python3 -m pww.titan.tokenize_corpus` -- or set darl.stream_url to "
                "read the shards from an object store"
            )
        manifest = read_manifest(corpus_dir)
        verify_compatible(
            manifest, seq_len=training.seq_len,
            assets_path=job_config.model.hf_assets_path,
        )
        corpus = ShardedTokenCorpus(corpus_dir, manifest)

    space = BlockSpace(
        num_samples=len(corpus),
        block_size=darl_cfg.block_size,
        seed=darl_cfg.space_seed,
        shuffle=darl_cfg.shuffle,
    )

    global_rank = dist.get_rank() if dist.is_initialized() else 0
    is_leader = global_rank == 0

    # Mirrors how torchtitan's own Trainer derives it: global_batch_size < 0 means
    # "one accumulation step", otherwise it is how many local batches make up a
    # global one.
    local_global = max(1, training.local_batch_size * dp_world_size)
    grad_accum = (
        max(1, training.global_batch_size // local_global)
        if training.global_batch_size > 0
        else 1
    )

    # One lease per inner phase, sized from H and the batch geometry rather than a
    # constant. An earlier trainer hardcoded 5 blocks per phase and committed
    # whole phases after consuming a fraction of them, which is how ~90% of the
    # WikiText run's blocks got marked trained without ever being read.
    blocks = darl_cfg.blocks_per_phase or blocks_for_phase(
        space,
        inner_steps=darl_cfg.inner_steps,
        batch_size=training.local_batch_size,
        ranks=dp_world_size,
        grad_accum=grad_accum,
    )

    session: LeaseSession | None = None
    if is_leader:
        cluster = darl_cfg.cluster_id or cluster_identity(darl_cfg.site or "pww")
        client = LeaseClient(
            darl_cfg.url,
            cluster,
            token=darl_cfg.token,
            use_proxy=darl_cfg.use_proxy,
        )
        logger.info(
            "darl: corpus %s | %s | space digest %s",
            corpus_dir, manifest.describe(), space.digest(0),
        )
        session = LeaseSession(
            client,
            space,
            blocks_per_phase=blocks,
            ranks=dp_world_size,
            commit_policy=darl_cfg.commit_policy,
        )
        _release_on_sigterm(session)
        _release_on_exit(session)
        if isinstance(corpus, StreamingTokenCorpus):
            # Download the next lease's blocks while the current one trains. On a
            # cache shared by all ranks this stages them for everyone; with node-local
            # caches the other nodes fetch at the start of the phase instead.
            def _stage_ahead(acquisition: Any, _corpus: StreamingTokenCorpus = corpus) -> None:
                _corpus.prefetch(chunks_for_spans(
                    space,
                    [(span.lease_id, span.start, span.end) for span in acquisition.spans],
                    acquisition.epoch,
                ))

            session.on_prefetch = _stage_ahead

    source = DARLDataSource(
        space,
        session,
        rank=dp_rank,
        world_size=dp_world_size,
        group=darl_broadcast_group(job_config, dp_world_size),
        leader_global_rank=0,
        seed=darl_cfg.space_seed,
        blocks_per_phase=blocks,
        shuffle=darl_cfg.shuffle,
        end_round_when_self_held=True,
    )

    dataset = DARLWindowDataset(
        corpus,
        source,
        max_epochs=darl_cfg.epochs if infinite else 1,
        commit_policy=darl_cfg.commit_policy,
        stream_timeout_s=darl_cfg.stream_timeout_s,
        stream_max_failures=darl_cfg.stream_max_failures,
    )
    return DARLDataLoader(dataset, training.local_batch_size, dp_rank)
