"""A site's reference model on the devices it trains on.

Following sparse rounds through a file (`sparseround.SiteReference`) costs a site
4 bytes a parameter of disk, the whole of it written back every round because
every page holds an entry the round changed, and read again by every rank to
load the model. Here each rank keeps its own rows of the float32 reference on
its own device instead:

    reference[key]   the rows of tensor `key` this rank's shard of the parameter
                     covers, flat, float32 -- the model the central node would
                     publish, to the bit
    momentum[key]    the same rows of the outer step's look-ahead iterate, kept
                     only while it differs from the model (`sparseround.OuterStep`)

A round is applied to those tensors where they are. Every rank reads, from the
uploads in the shared staging directory, the rows of the blocks that overlap
its range -- between them the ranks read each upload once, nobody waits for
rank 0 and no collective is entered -- and adds the entries with the arithmetic
of `sparseround.RoundUpdate.apply`. The live parameters are then set from the
reference by a copy on the device, and the delta of a phase is `live -
reference`, formed per rank and gathered, with no file in either direction.

Bit identity with the central node and with the file path
----------------------------------------------------------
The result has to be the same bits as `RoundUpdate.apply` on a CPU. What a
device could do differently, and why it cannot here:

  a fused multiply-add    nothing is multiplied on the device when entries are
                          added. The four values a site's code can stand for are
                          multiplied by its scalar on the CPU, in float32
                          (`sparseround._SiteTensor.terms`); the device gathers,
                          adds two float32 tensors and scatters.
  scatter with repeats    every scatter is `index_copy_` with indices that occur
                          once: repeats inside a block are found on the CPU and
                          split into passes (`_SiteTensor.passes`), and sites are
                          applied one after the other, in manifest order.
  another rounding of     the scalar is rounded on the CPU, once
  the scalar              (`sparseround._site_scale`).
  the dense half of an    `sparseround.outer_dense_`: the same function the
  outer step              central node runs, single float32 multiplies and
                          subtractions with every intermediate stored.

What remains is the device's own float32 add, multiply and cast, and its int64
arithmetic for the digest. Those are exercised against the CPU when the mode
starts (`self_check`), on every rank, before anything is trusted to them; and
after every round the ranks' digests, summed as Python integers, are what the
site reports and compares with the central node's.

Nothing here imports the trainer framework: the tests run it on CPU tensors and
on real distributed tensors over several gloo ranks.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist

from . import sparseround
from .logging_utils import get_logger
from .sparseround import OuterStepNotKept, SparseRoundError
from .tensorio import DTYPES, TensorFile, TensorWriter

logger = get_logger("pww.sparsedevice")

DEVICE_SUFFIX = ".device"
"""Ends the name a round client uses, in place of a file's, for a reference that
is held on the devices."""

SNAPSHOT_FORMAT = "pww-device-snapshot-v1"
# Elements per step of the digest of a whole shard: three int64 temporaries.
DIGEST_CHUNK = 1 << 22
# Blocks decoded per step when a round is applied: about half a million entries,
# 6 MiB to hand to the device.
PASS_BLOCKS = 1 << 16
# With no budget configured, a CUDA device is used when reference and outer-step
# state together take no more than this share of its memory.
AUTO_SHARE = 0.25
_MASK = sparseround._MASK


class DeviceUnsupported(RuntimeError):
    """This job cannot hold its reference on its devices; the file path is used."""


# --- digest of a shard ----------------------------------------------------------


def _weights_at(index: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """`sparseround._position_weights` on the device `index` is on."""
    return rows[index & (sparseround._DIGEST_ROW - 1)] * sparseround._mix(index >> 8)


def shard_digest(flat: torch.Tensor, offset: int) -> int:
    """This shard's part of `sparseround.tensor_digest`: the sum over its
    entries, which are elements `offset ...` of the tensor. The parts of all
    shards add up, modulo 2^64, to the digest of the tensor.

    Integer arithmetic throughout, wrapping at 64 bits on every device, so the
    value does not depend on where or in how many pieces it is computed.
    """
    rows = sparseround._row_weights().to(flat.device)
    total = torch.zeros((), dtype=torch.int64, device=flat.device)
    for start in range(0, flat.numel(), DIGEST_CHUNK):
        part = flat[start:start + DIGEST_CHUNK]
        index = torch.arange(offset + start, offset + start + part.numel(),
                             dtype=torch.int64, device=flat.device)
        total += (_weights_at(index, rows) * part.view(torch.int32).to(torch.int64)).sum()
    return int(total) & _MASK


def read_rows(source: TensorFile, key: str, lo: int, hi: int) -> torch.Tensor:
    """Elements `lo ... hi` of the flattened tensor `key` as float32 (CPU).

    From a plain float entry only those bytes are read, so the ranks of a job
    read a model file once between them where each used to read all of it.
    """
    entry = source.spec(key)
    dtype = DTYPES.get(entry["dtype"])
    if entry.get("quant") is None and not source.is_sparse(key) \
            and dtype is not None and dtype.is_floating_point:
        raw = bytearray((hi - lo) * dtype.itemsize)
        if raw:
            source._read_into(raw, entry["offsets"][0] + lo * dtype.itemsize, key)
            values = torch.frombuffer(raw, dtype=dtype)
        else:
            values = torch.empty(0, dtype=dtype)
        return values if dtype == torch.float32 else values.to(torch.float32)
    return source.get(key, torch.float32).reshape(-1)[lo:hi].clone()


# --- what a device must get right -------------------------------------------------


def self_check(device: torch.device) -> str:
    """Why `device` cannot be trusted with the reference; '' when it can.

    The operations the device-resident reference is built from, on values
    chosen to show a difference if there is one, against the same operations on
    the CPU: the gather-add-scatter of a round, the dense half of an outer
    step, the cast to the training dtypes and the integer digest. Compared as
    bit patterns. A tenth of a second, once per process.
    """
    generator = torch.Generator().manual_seed(20240229)
    count = 1 << 14
    values = torch.randn(count, generator=generator, dtype=torch.float32)
    # Magnitudes from denormal to large, both zeros, and neighbours whose sum is
    # a tie in float32: where a different rounding, a flushed denormal or a
    # fused operation would show.
    values[:64] = torch.tensor([0.0, -0.0, 1e-45, -1e-45, 1e-39, 1.17549435e-38,
                                1.0, 1.0 + 2 ** -23, 16777216.0, 3.4e38, -3.4e38,
                                2 ** -24, 1 - 2 ** -24, 0.1, 0.7, 1e-8] * 4)
    values[64:4096] *= torch.logspace(-30, 30, 4032)
    terms = torch.randn(count, generator=generator) * values.abs() * 2 ** -12
    terms[:64] = torch.tensor([1e-45, 2 ** -24, -2 ** -24, 2 ** -25, 2 ** -149,
                               1.0, -1.0, 3.4e38] * 8)
    index = torch.randperm(count, generator=generator)[:count // 2]
    try:
        there = values.clone().to(device)
        was = there.index_select(0, index.to(device))
        now = torch.add(was, terms[:index.numel()].to(device))
        there.index_copy_(0, index.to(device), now)
        here = values.clone()
        here.index_copy_(0, index, torch.add(here.index_select(0, index),
                                             terms[:index.numel()]))
        if not torch.equal(there.cpu().view(torch.int32), here.view(torch.int32)):
            return "adding a round's entries gives other bits than on the CPU"

        step = sparseround.OuterStep(eta=0.7, beta=0.9, decay=1.0 - 3e-4)
        previous = torch.randn(count, generator=generator) * values.abs()
        on_cpu = sparseround.outer_dense_(here.clone(), previous.clone(), step, 2, chunk=4096)
        on_device = sparseround.outer_dense_(
            here.to(device), previous.to(device), step, 2, chunk=4096)
        for mine, theirs in zip(on_device, on_cpu):
            if not torch.equal(mine.cpu().view(torch.int32), theirs.view(torch.int32)):
                return "the dense half of an outer step gives other bits than on the CPU"

        for dtype in (torch.bfloat16, torch.float16):
            finite = here.clamp(-6e4, 6e4)
            if not torch.equal(finite.to(device).to(dtype).cpu().view(torch.int16),
                               finite.to(dtype).view(torch.int16)):
                return f"the cast to {dtype} rounds differently from the CPU's"

        offset = 1000003
        want = (sparseround._wrapped_sum(
            sparseround._position_weights(torch.arange(offset, offset + count))
            * sparseround._bits(here)))
        if shard_digest(here.to(device), offset) != want:
            return "the integer digest differs from the CPU's"
    except Exception as exc:                                       # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return ""


# --- one rank's shards -----------------------------------------------------------


class DeviceShards:
    """One rank's rows of the reference (and of the outer step's iterate).

    Built from the live parameters, which say what this rank holds: for every
    parameter the local tensor of its shard and where that lies in the whole
    tensor (`sparseround.shard_span`). A parameter placed any other way than
    whole or split along its first dimension raises `DeviceUnsupported`.
    """

    def __init__(self, named_params: list[tuple[str, Any]], *, outer: bool = False,
                 budget_bytes: int = 0):
        self.outer = bool(outer)
        self.keys: list[str] = []
        self.offsets: dict[str, int] = {}
        self.counts: dict[str, int] = {}
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.device: torch.device | None = None
        self.reference: dict[str, torch.Tensor] = {}
        self.momentum: dict[str, torch.Tensor] | None = None
        self.digests: dict[str, int] = {}
        self.momentum_digests: dict[str, int] | None = None
        self.round: int | None = None
        self.instance = ""
        self._snapshot: threading.Thread | None = None
        self.snapshot_error = ""
        # The process group small CPU-side exchanges go over (`total`); the round
        # client's control group, which has no accelerator watchdog.
        self.group: Any = None
        for key, param in named_params:
            span = sparseround.shard_span(param)
            if span is None:
                raise DeviceUnsupported(
                    f"parameter {key!r} is not held whole or split along its first "
                    f"dimension (placements "
                    f"{getattr(param, 'placements', None)!r})")
            local, offset = span
            if not local.is_contiguous():
                raise DeviceUnsupported(f"this rank's part of {key!r} is not contiguous")
            if self.device is None:
                self.device = local.device
            elif local.device != self.device:
                raise DeviceUnsupported(
                    f"parameters are on {self.device} and {local.device}")
            self.keys.append(key)
            self.offsets[key] = int(offset)
            self.counts[key] = int(local.numel())
            self.shapes[key] = tuple(int(d) for d in param.shape)
        if self.device is None:
            raise DeviceUnsupported("the model has no parameters")
        self._check_budget(int(budget_bytes))

    # -- memory ---------------------------------------------------------------

    @property
    def local_numel(self) -> int:
        return sum(self.counts.values())

    def needed_bytes(self) -> int:
        """Device memory the mode holds on this rank at its largest."""
        return 4 * self.local_numel * (2 if self.outer else 1)

    def held_bytes(self) -> int:
        held = sum(4 * t.numel() for t in self.reference.values())
        if self.momentum is not None:
            held += sum(4 * t.numel() for t in self.momentum.values())
        return held

    def _check_budget(self, budget: int) -> None:
        needed = self.needed_bytes()
        what = ("the float32 reference and the outer-step iterate" if self.outer
                else "the float32 reference")
        if budget > 0:
            if needed > budget:
                raise DeviceUnsupported(
                    f"{what} of this rank's shards need {needed / 2**30:.2f} GiB on "
                    f"{self.device}, more than sparse_device_budget_gib allows "
                    f"({budget / 2**30:.2f} GiB)")
            return
        if self.device.type != "cuda":
            return
        free, total = torch.cuda.mem_get_info(self.device)
        if needed > AUTO_SHARE * total or needed > free:
            raise DeviceUnsupported(
                f"{what} of this rank's shards need {needed / 2**30:.2f} GiB on "
                f"{self.device} ({total / 2**30:.1f} GiB, {free / 2**30:.1f} GiB free): "
                f"more than {AUTO_SHARE:.0%} of the device, which is as far as it is "
                f"taken without being told to. Set flower.sparse_device_budget_gib "
                f"to allow it.")

    # -- building ---------------------------------------------------------------

    def _check_file(self, source: TensorFile, what: str) -> None:
        for key in self.keys:
            if key not in source:
                raise SparseRoundError(f"{what} at {source.path} has no tensor {key!r}")
            if tuple(source.spec(key)["shape"]) != self.shapes[key]:
                raise SparseRoundError(
                    f"{what} at {source.path}: {key!r} has shape "
                    f"{tuple(source.spec(key)['shape'])}, the model has {self.shapes[key]}")

    def _read(self, source: TensorFile) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        tensors: dict[str, torch.Tensor] = {}
        digests: dict[str, int] = {}
        for key in self.keys:
            lo = self.offsets[key]
            flat = read_rows(source, key, lo, lo + self.counts[key]).to(self.device)
            tensors[key] = flat
            digests[key] = shard_digest(flat, lo)
        return tensors, digests

    def load_base(self, path: str, round_index: int, instance: str,
                  momentum: str | None = None) -> None:
        """Take this rank's rows from the model file at `path` (any float dtype;
        the float32 values a reader gets), and those of the look-ahead iterate
        from `momentum` when the central node holds one for this round."""
        self.drop()
        with TensorFile(path) as source:
            self._check_file(source, "the model")
            reference, digests = self._read(source)
        held, held_digests = None, None
        if momentum and self.outer:
            with TensorFile(momentum) as source:
                self._check_file(source, "the look-ahead iterate")
                held, held_digests = self._read(source)
        self.reference, self.digests = reference, digests
        self.momentum, self.momentum_digests = held, held_digests
        self.round, self.instance = int(round_index), str(instance)

    def drop(self) -> None:
        self.join_snapshot()
        self.reference, self.momentum = {}, None
        self.digests, self.momentum_digests = {}, None
        self.round = None

    # -- one round ----------------------------------------------------------------

    def _add_entries(self, update: sparseround.RoundUpdate, key: str,
                     target: torch.Tensor, track: bool) -> int:
        """`RoundUpdate.apply` for this rank's rows of `key`, on the device.
        Returns what this shard's part of the digest changed by (0 unless
        `track`)."""
        lo = self.offsets[key]
        hi = lo + self.counts[key]
        numel = 1
        for dim in self.shapes[key]:
            numel *= dim
        factor = update.scales.get(key, 1.0)
        eta = update.outer.eta if update.outer is not None else 1.0
        device = self.device
        rows = sparseround._row_weights().to(device) if track else None
        change = torch.zeros((), dtype=torch.int64, device=device)

        def add(local: torch.Tensor, term: torch.Tensor) -> None:
            nonlocal change
            was = target.index_select(0, local)
            now = torch.add(was, term)
            target.index_copy_(0, local, now)
            if track:
                moved = now.view(torch.int32).to(torch.int64) \
                    - was.view(torch.int32).to(torch.int64)
                change += (moved * _weights_at(local + lo, rows)).sum()

        for _, weight, source in update._sites:
            scale = sparseround._site_scale(weight, factor, eta)
            if source.is_sparse(key):
                site = sparseround._SiteTensor(source, key, scale, numel)
                for group in site.passes(lo, hi, PASS_BLOCKS):
                    for index, term in group:
                        if index.numel():
                            add((index - lo).to(device), term.to(device))
            else:
                # Small and sent whole (`sparseround.DENSE_NUMEL_MAX`). Scaled on
                # the CPU as `sparseround._apply_dense` scales it; this rank's
                # rows of the product are added here.
                values = source.get(key, torch.float32).reshape(-1)
                if values.numel() != numel:
                    raise SparseRoundError(
                        f"{key!r}: the upload holds {values.numel()} elements, the "
                        f"model has {numel}")
                term = (values * scale)[lo:hi].to(device)
                add(torch.arange(hi - lo, dtype=torch.int64, device=device), term)
        return int(change) & _MASK

    def apply(self, manifest: dict[str, Any], files: dict[str, str]) -> None:
        """Advance this rank's shards by one round. On any failure the shards are
        dropped: a rank must never keep a mixture of two rounds."""
        if self.round is None:
            raise SparseRoundError("no reference on the device to apply a round to")
        self.join_snapshot()
        try:
            update = sparseround.RoundUpdate(manifest, files, shapes=self.shapes)
        except BaseException:
            self.drop()
            raise
        try:
            if update.round != self.round + 1:
                raise SparseRoundError(
                    f"round {update.round} does not follow this rank's round {self.round}")
            step = update.outer
            if step is not None and not self.outer:
                raise SparseRoundError(
                    f"round {update.round} carries an outer step and this site does "
                    f"not keep the state for one (flower.sparse_device_outer)")
            momentum: dict[str, torch.Tensor] | None = (
                {} if step is not None and step.beta != 0.0 else None)
            for key in self.keys:
                target = self.reference[key]
                if step is None:
                    change = self._add_entries(update, key, target, True)
                    self.digests[key] = (self.digests[key] + change) & _MASK
                    continue
                previous = None
                if step.beta != 0.0:
                    previous = (self.momentum[key] if self.momentum is not None
                                else target.clone())
                self._add_entries(update, key, target, False)
                model, ahead = sparseround.outer_dense_(
                    target, previous, step, len(self.shapes[key]))
                self.reference[key] = model
                if ahead is not None:
                    momentum[key] = ahead
                # Every entry moved: the digest is taken again, on the device.
                self.digests[key] = shard_digest(model, self.offsets[key])
            self.momentum = momentum
            self.momentum_digests = None if momentum is None else {
                key: shard_digest(momentum[key], self.offsets[key]) for key in self.keys}
            self.round = update.round
        except BaseException:
            self.drop()
            raise
        finally:
            update.close()

    def verify(self) -> str:
        """Recompute this rank's digests from the values on the device. Returns
        what differs from the ones kept round by round; '' if nothing does."""
        for key in self.keys:
            if shard_digest(self.reference[key], self.offsets[key]) != self.digests[key]:
                return f"the reference of {key!r} no longer has the digest it was given"
            if self.momentum is not None and shard_digest(
                    self.momentum[key], self.offsets[key]) != self.momentum_digests[key]:
                return f"the look-ahead iterate of {key!r} no longer has its digest"
        return ""

    # -- the live parameters ----------------------------------------------------------

    def _span(self, key: str, param: Any) -> torch.Tensor:
        span = sparseround.shard_span(param)
        if span is None or span[1] != self.offsets[key] \
                or span[0].numel() != self.counts[key]:
            raise SparseRoundError(
                f"this rank's part of {key!r} is not where it was when the "
                f"reference was built")
        return span[0]

    def load_params(self, named_params: list[tuple[str, Any]]) -> int:
        """Set the live parameters to the reference, in their own dtype: a copy
        on the device, no file and no collective."""
        if self.round is None:
            raise SparseRoundError("no reference on the device to load")
        for key, param in named_params:
            local = self._span(key, param)
            local.copy_(self.reference[key].view(local.shape))
        return len(self.keys)

    def difference(self, key: str, param: Any) -> tuple[torch.Tensor, float]:
        """`live - reference` for the whole tensor `key`, float32, and the sum
        of squares of this rank's rows of the reference.

        The subtraction is per rank, on its own rows; what is gathered is the
        difference. Collective when the parameter is sharded, like the
        `full_tensor()` of the parameter it replaces, and to be entered by
        every rank in the same order. `fl(live - reference)` is the value the
        file path forms as `fl(-reference + live)`, to the bit.
        """
        if self.round is None:
            raise SparseRoundError("no reference on the device to take a delta against")
        local = self._span(key, param)
        base = self.reference[key]
        base_sq = 0.0
        for start in range(0, base.numel(), DIGEST_CHUNK):
            base_sq += float(base[start:start + DIGEST_CHUNK].square().sum())
        mine = torch.sub(local.to(torch.float32), base.view(local.shape))
        if not hasattr(param, "full_tensor"):
            return mine, base_sq
        from torch.distributed.tensor import DTensor

        shape = torch.Size(self.shapes[key])
        stride = tuple(int(torch.Size(shape[i + 1:]).numel()) for i in range(len(shape)))
        wrapped = DTensor.from_local(
            mine.contiguous(), param.device_mesh, param.placements,
            run_check=False, shape=shape, stride=stride)
        return wrapped.full_tensor(), base_sq

    def total(self, value: float) -> float:
        """The sum of `value` over the ranks. Collective."""
        if not dist.is_initialized() or dist.get_world_size(self.group) <= 1:
            return float(value)
        box = torch.tensor([float(value)], dtype=torch.float64)
        dist.all_reduce(box, op=dist.ReduceOp.SUM, group=self.group)
        return float(box[0])

    # -- a copy on disk, for a restart ---------------------------------------------------

    def _snapshot_path(self, directory: str, stem: str, rank: int, world: int) -> Path:
        return Path(directory) / f"{stem}-snap-r{rank}of{world}.pww"

    def write_snapshot(self, directory: str, stem: str, rank: int, world: int) -> None:
        """Write this rank's shards as they are now. The values are copied off
        the device a tensor at a time."""
        target = self._snapshot_path(directory, stem, rank, world)
        meta = {
            "kind": "device_snapshot", "format": SNAPSHOT_FORMAT, "round": self.round,
            "instance": self.instance, "rank": rank, "world": world,
            "offsets": [self.offsets[key] for key in self.keys],
            "digests": [self.digests[key] for key in self.keys],
            "momentum": None if self.momentum is None else [
                self.momentum_digests[key] for key in self.keys],
        }
        reference, momentum = dict(self.reference), self.momentum
        with TensorWriter(target, meta=meta) as out:
            for key in self.keys:
                out.add(key, reference[key])
                if momentum is not None:
                    out.add(sparseround.MOMENTUM_PREFIX + key, momentum[key])

    def start_snapshot(self, directory: str, stem: str, rank: int, world: int) -> None:
        """`write_snapshot` on a thread of its own, beside the training phase.
        The reference does not change during a phase; whatever changes it next
        waits for the thread first (`join_snapshot`)."""
        self.join_snapshot()
        if self.round is None:
            return
        self.snapshot_error = ""

        def work() -> None:
            try:
                self.write_snapshot(directory, stem, rank, world)
            except BaseException as exc:                           # noqa: BLE001
                self.snapshot_error = f"{type(exc).__name__}: {exc}"
                logger.warning("could not write the reference snapshot: %s",
                               self.snapshot_error)

        self._snapshot = threading.Thread(target=work, name="pww-device-snapshot",
                                          daemon=True)
        self._snapshot.start()

    def join_snapshot(self) -> None:
        thread, self._snapshot = self._snapshot, None
        if thread is not None and thread.is_alive():
            thread.join()

    def load_snapshot(self, directory: str, stem: str, rank: int, world: int) -> None:
        """Take the shards a previous process of this rank wrote. Raises unless
        the file is this rank's part of this model in this job's layout."""
        self.drop()
        path = self._snapshot_path(directory, stem, rank, world)
        if not path.is_file():
            raise SparseRoundError(f"no snapshot at {path}")
        with TensorFile(path) as source:
            meta = source.meta
            if meta.get("format") != SNAPSHOT_FORMAT or meta.get("rank") != rank \
                    or meta.get("world") != world \
                    or meta.get("offsets") != [self.offsets[key] for key in self.keys]:
                raise SparseRoundError(f"{path} is not this rank's snapshot of this model")
            reference: dict[str, torch.Tensor] = {}
            momentum: dict[str, torch.Tensor] | None = (
                {} if meta.get("momentum") is not None and self.outer else None)
            if meta.get("momentum") is not None and not self.outer:
                raise SparseRoundError(
                    f"{path} holds an outer-step iterate this site no longer keeps")
            for key in self.keys:
                count = self.counts[key]
                for name, into in ((key, reference),
                                   (sparseround.MOMENTUM_PREFIX + key, momentum)):
                    if into is None:
                        continue
                    if name not in source or source.spec(name)["dtype"] != "float32" \
                            or source.spec(name)["shape"] != [count]:
                        raise SparseRoundError(f"{path}: {name!r} is not as it was written")
                    into[key] = source.get(name).to(self.device)
            digests = dict(zip(self.keys, (int(d) for d in meta["digests"])))
            held = None if momentum is None else dict(
                zip(self.keys, (int(d) for d in meta["momentum"])))
        self.reference, self.momentum = reference, momentum
        self.digests, self.momentum_digests = digests, held
        self.round, self.instance = int(meta["round"]), str(meta["instance"])
        # A file is only as good as the disk it sat on: the values are digested
        # again and must be the ones recorded.
        problem = self.verify()
        if problem:
            self.drop()
            raise SparseRoundError(f"{path}: {problem}")


# --- running a plan on every rank ----------------------------------------------------


class DeviceHolder:
    """What one process holds of the device-resident reference. One per trainer;
    rank 0's round client and every worker loop have their own."""

    def __init__(self) -> None:
        self.shards: DeviceShards | None = None
        self.checked: dict[str, str] = {}

    def self_check(self, device: torch.device) -> str:
        name = str(device)
        if name not in self.checked:
            self.checked[name] = self_check(device)
        return self.checked[name]


def _world(group: Any) -> tuple[int, int]:
    if not dist.is_initialized():
        return 0, 1
    return int(dist.get_rank(group)), int(dist.get_world_size(group))


def _probe_layout(shards: DeviceShards, named_params: list[tuple[str, Any]]) -> str:
    """Whether the rows this rank believes it holds are the rows torch's own
    gather puts in that place. Collective; every rank enters the same gathers.

    For every way a parameter is split, a vector holding the number of each row
    is assembled from every rank's local part by `full_tensor()` and must come
    out as 0, 1, 2, ... A layout derived wrongly would otherwise load another
    rank's rows into this one's parameters with nothing to show for it but a
    bad loss.
    """
    from torch.distributed.tensor import DTensor

    seen: set[tuple[int, str]] = set()
    problem = ""
    for key, param in named_params:
        if not hasattr(param, "full_tensor"):
            continue
        shape = shards.shapes[key]
        signature = (shape[0] if shape else 1, repr(tuple(param.placements)))
        if signature in seen or not shape:
            continue
        seen.add(signature)
        row = 1
        for dim in shape[1:]:
            row *= dim
        first = shards.offsets[key] // row
        count = shards.counts[key] // row
        local = torch.arange(first, first + count, dtype=torch.int64, device=shards.device)
        whole = DTensor.from_local(
            local, param.device_mesh, param.placements, run_check=False,
            shape=torch.Size((shape[0],)), stride=(1,)).full_tensor()
        if not problem and not torch.equal(
                whole.cpu(), torch.arange(shape[0], dtype=torch.int64)):
            problem = (f"the rows of {key!r} do not gather in the order this rank "
                       f"derived for them")
    return problem


def run_plan(holder: DeviceHolder, model_parts: list[Any], plan: list[dict[str, Any]],
             group: Any = None) -> list[dict[str, Any]]:
    """Carry out `plan` on this rank and exchange the outcome with the others.

    Every rank of the job calls this with the same plan (rank 0 broadcasts it).
    The steps are local -- files read, tensors changed on this rank's device --
    except `probe`; then every rank reports, in one collective that is entered
    whatever happened, so a rank that failed is known to all and nobody is left
    waiting. Returns the reports in rank order.
    """
    from .delta import _named_parameters, reshard_fsdp_modules

    rank, world = _world(group)
    started = time.monotonic()
    report: dict[str, Any] = {"rank": rank, "ok": True, "error": ""}
    try:
        for step in plan:
            op = step["op"]
            if op == "init":
                if holder.shards is not None:
                    holder.shards.drop()
                holder.shards = None
                reshard_fsdp_modules(model_parts)
                shards = DeviceShards(
                    list(_named_parameters(model_parts)),
                    outer=bool(step.get("outer")), budget_bytes=int(step.get("budget", 0)))
                problem = holder.self_check(shards.device)
                if problem:
                    raise DeviceUnsupported(f"self-check on {shards.device}: {problem}")
                shards.group = group
                holder.shards = shards
                report["layout"] = [(shards.offsets[k], shards.counts[k]) for k in shards.keys]
                report["numel"] = {k: _numel(shards.shapes[k]) for k in shards.keys}
                report["device"] = str(shards.device)
                report["needed"] = shards.needed_bytes()
            elif op == "probe":
                reshard_fsdp_modules(model_parts)
                problem = _probe_layout(holder.shards, list(_named_parameters(model_parts)))
                if problem:
                    raise DeviceUnsupported(problem)
            elif op == "drop":
                if holder.shards is not None:
                    holder.shards.drop()
            elif holder.shards is None:
                raise SparseRoundError("this rank holds no device reference")
            elif op == "base":
                # A snapshot written before this is of a state that was given
                # up, perhaps because it was wrong: it must not come back.
                holder.shards._snapshot_path(
                    step["dir"], step["stem"], rank, world).unlink(missing_ok=True)
                holder.shards.load_base(step["path"], step["round"], step["instance"],
                                        step.get("momentum"))
            elif op == "round":
                manifest = sparseround.parse_manifest(step["manifest"].encode())
                holder.shards.apply(manifest, step["files"])
            elif op == "verify":
                problem = holder.shards.verify()
                if problem:
                    holder.shards.drop()
                    raise SparseRoundError(problem)
            elif op == "snapshot_load":
                holder.shards.load_snapshot(step["dir"], step["stem"], rank, world)
            else:
                raise ValueError(f"unknown step {op!r}")
    except Exception as exc:                                       # noqa: BLE001
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
        # A job's first start has no snapshot; that is not worth a warning.
        quiet = any(step["op"] == "snapshot_load" for step in plan)
        logger.log(20 if quiet else 30, "device reference, rank %d: %s",
                   rank, report["error"])
    shards = holder.shards
    if shards is not None and shards.round is not None:
        report["round"] = shards.round
        report["instance"] = shards.instance
        report["digests"] = [shards.digests[key] for key in shards.keys]
        report["momentum"] = None if shards.momentum is None else [
            shards.momentum_digests[key] for key in shards.keys]
        report["held"] = shards.held_bytes()
    report["seconds"] = time.monotonic() - started
    if world <= 1:
        return [report]
    reports: list[Any] = [None] * world
    dist.all_gather_object(reports, report, group=group)
    return reports


def _numel(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def _flush(path: str | os.PathLike[str]) -> None:
    """Have a file rank 0 wrote or downloaded reach the disk before the other
    ranks are told to read it. They may sit on other nodes, and on a shared
    filesystem what one node wrote is only certain to be what another reads
    once it has been flushed (`sparseround._sync_data`, and the same switch:
    a site whose ranks are all on one node can turn it off). The files are a
    round's uploads, megabytes; the base only when a reference is built."""
    if not sparseround._sync_data():
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# --- rank 0: the reference as `sync_reference` sees it ----------------------------------


class DeviceReference:
    """The device-resident reference of a whole site, driven from rank 0.

    It has the interface of `sparseround.SiteReference`, so
    `sparseround.sync_reference` brings it to a round exactly as it brings a
    file there -- the same order of attempts, the same use of the site's own
    uploads, the same comparison with the central node's digest -- and what
    differs is where a round lands: `sync(plan)` hands the plan to every rank
    (`run_plan`) and returns their reports.

    `path` names no file. It is what the round client passes around in place of
    one, and what tells its ranks to use the device.

    A restarted process has nothing on its devices. With `snapshot_every` the
    ranks write their shards to the staging directory every so many rounds,
    beside the training phase, and `load` takes them back; without, or when the
    snapshots are not usable, the reference is built from the base again.
    """

    def __init__(self, directory: str | os.PathLike[str], stem: str,
                 sync: Callable[[list[dict[str, Any]]], list[dict[str, Any]]], *,
                 outer: bool = False, budget_bytes: int = 0, snapshot_every: int = 0,
                 verify_every: int = 0):
        self.directory = Path(directory)
        self.stem = stem
        self.path = self.directory / f"{stem}{DEVICE_SUFFIX}"
        self._sync = sync
        self.holds_outer_state = bool(outer)
        self.budget_bytes = int(budget_bytes)
        self.snapshot_every = max(0, int(snapshot_every))
        self.verify_every = max(0, int(verify_every))
        self.round: int | None = None
        self.instance = ""
        self.digests: dict[str, int] = {}
        self.momentum: dict[str, int] | None = None
        self.history: dict[int, str] = {}
        self.last_manifest = ""
        self.keys: list[str] = []
        self.ready = False
        self.snapshot_round: int | None = None
        self._snapshot_tried = False
        self._since_verify = 0
        self.info: dict[str, Any] = {}

    # -- plans ----------------------------------------------------------------

    def _run(self, plan: list[dict[str, Any]], what: str) -> list[dict[str, Any]]:
        reports = self._sync(plan)
        failed = [r for r in reports if not r.get("ok")]
        if failed:
            self.round = None
            raise SparseRoundError(
                f"{what} failed on rank(s) {[r['rank'] for r in failed]}: "
                f"{failed[0].get('error', '')}")
        return reports

    def setup(self) -> str:
        """Start the mode on every rank. Returns why it cannot be used; ''."""
        self.ready = False
        try:
            reports = self._run([{"op": "init", "outer": self.holds_outer_state,
                                  "budget": self.budget_bytes}], "starting it")
            numel = reports[0]["numel"]
            self.keys = list(numel)
            # The ranks' parts of every tensor must be the tensor, once.
            for position, key in enumerate(self.keys):
                at = 0
                for lo, count in sorted(tuple(r["layout"][position]) for r in reports
                                        if r["layout"][position][1]):
                    if lo != at:
                        raise SparseRoundError(
                            f"the ranks' parts of {key!r} do not tile it: one starts "
                            f"at element {lo} where {at} was expected (replicated "
                            f"parameters, or a split this code does not know)")
                    at += count
                if at != numel[key]:
                    raise SparseRoundError(
                        f"the ranks hold {at} of the {numel[key]} elements of {key!r}")
            self._run([{"op": "probe"}], "checking the layout")
        except SparseRoundError as exc:
            self._drop_quietly()
            return str(exc)
        self.ready = True
        needed = [r["needed"] for r in reports]
        self.info = {"ranks": len(reports), "device": reports[0]["device"],
                     "needed_max": max(needed), "needed_total": sum(needed)}
        return ""

    def _drop_quietly(self) -> None:
        try:
            self._sync([{"op": "drop"}])
        except Exception:                                          # noqa: BLE001
            pass

    def _adopt_reports(self, reports: list[dict[str, Any]], what: str) -> None:
        rounds = {(r.get("round"), r.get("instance")) for r in reports}
        if len(rounds) != 1 or reports[0].get("round") is None:
            self.round = None
            raise SparseRoundError(f"{what}: the ranks do not hold one round ({rounds})")
        with_momentum = {r["momentum"] is not None for r in reports}
        if len(with_momentum) != 1:
            self.round = None
            raise SparseRoundError(f"{what}: the ranks disagree about the outer-step state")
        self.digests = {
            key: sum(r["digests"][position] for r in reports) & _MASK
            for position, key in enumerate(self.keys)}
        self.momentum = None if not with_momentum.pop() else {
            key: sum(r["momentum"][position] for r in reports) & _MASK
            for position, key in enumerate(self.keys)}
        self.round = int(reports[0]["round"])
        self.instance = str(reports[0]["instance"])

    # -- the interface `sync_reference` uses ---------------------------------------

    def digest(self) -> str:
        return sparseround.state_digest(self.digests, self.momentum)

    def load(self) -> bool:
        if self.round is not None:
            return True
        if not self.ready or not self.snapshot_every or self._snapshot_tried:
            return False
        # Once per process: what a previous process of this job left behind.
        self._snapshot_tried = True
        started = time.monotonic()
        try:
            reports = self._run([{"op": "snapshot_load", "dir": str(self.directory),
                                  "stem": self.stem}], "loading the snapshot")
            self._adopt_reports(reports, "the snapshot")
        except SparseRoundError as exc:
            logger.info("no usable snapshot of the device reference (%s)", exc)
            self._drop_quietly()
            return False
        self.history = {self.round: self.digest()}
        self.last_manifest = ""
        self.snapshot_round = self.round
        logger.info("took the device reference of round %d from this job's snapshot "
                    "in %.1fs", self.round, time.monotonic() - started)
        return True

    def discard(self) -> None:
        self.round = None
        self._drop_quietly()

    def adopt(self, source: str | os.PathLike[str], round_index: int, instance: str,
              *, consume: bool = False, workers: int | None = None,
              momentum: str | os.PathLike[str] | None = None) -> None:
        """Make the model file `source` (and the iterate `momentum`) the
        reference: every rank reads its own rows. The files are not kept when
        `consume`; nothing of the model stays on disk."""
        try:
            _flush(source)
            if momentum is not None:
                _flush(momentum)
            reports = self._run([{
                "op": "base", "path": str(source), "round": int(round_index),
                "instance": str(instance), "dir": str(self.directory), "stem": self.stem,
                "momentum": str(momentum) if momentum is not None else None}],
                "reading the base")
            self._adopt_reports(reports, "the base")
        finally:
            if consume:
                Path(source).unlink(missing_ok=True)
            if momentum is not None:
                Path(momentum).unlink(missing_ok=True)
        self.history = {self.round: self.digest()}
        self.last_manifest = ""
        self.snapshot_round = None

    def apply(self, manifest: dict[str, Any], files: dict[str, str | os.PathLike[str]],
              *, raw: bytes | None = None, workers: int | None = None,
              verify: bool = True) -> None:
        if self.round is None:
            raise SparseRoundError("no reference on the devices to apply a round to")
        sparseround.check_manifest(manifest)
        if manifest["round"] != self.round + 1:
            raise SparseRoundError(
                f"round {manifest['round']} does not follow the reference's round "
                f"{self.round}")
        if manifest["instance"] != self.instance:
            raise SparseRoundError("the round belongs to another run")
        if self.last_manifest and manifest["prev"] and manifest["prev"] != self.last_manifest:
            raise SparseRoundError(
                f"round {manifest['round']} does not follow the round this reference "
                f"applied last (its predecessor is {manifest['prev']})")
        if manifest.get("outer") is not None and not self.holds_outer_state:
            raise OuterStepNotKept(
                f"round {manifest['round']} carries an outer step and this site does "
                f"not keep the state for one (flower.sparse_device_outer)")
        if verify:
            # Once, here: the ranks check sizes and read what this rank hashed.
            sparseround.RoundUpdate(manifest, files, verify=True).close()
        raw = raw if raw is not None else sparseround.encode_manifest(manifest)
        for path in files.values():
            _flush(path)
        # The manifest travels with the plan; the uploads are read by every
        # rank from the staging directory.
        plan: list[dict[str, Any]] = [{
            "op": "round", "manifest": raw.decode(),
            "files": {cluster: str(path) for cluster, path in files.items()}}]
        self._since_verify += 1
        if self.verify_every and self._since_verify >= self.verify_every:
            plan.append({"op": "verify"})
            self._since_verify = 0
        reports = self._run(plan, f"applying round {manifest['round']}")
        self._adopt_reports(reports, f"round {manifest['round']}")
        self.history[self.round] = self.digest()
        for old in sorted(self.history)[:-sparseround.HISTORY_ROUNDS]:
            del self.history[old]
        self.last_manifest = sparseround.manifest_id(raw)

    def verify(self, *, workers: int | None = None) -> bool:
        """Whether the values on the devices still have the digests kept round by
        round: every entry digested again, on every rank. A failed check drops
        the reference; the next round builds it again."""
        if self.round is None:
            return False
        try:
            self._run([{"op": "verify"}], "checking the reference")
        except SparseRoundError:
            return False
        return True

    # -- snapshots -----------------------------------------------------------------

    def snapshot_request(self) -> dict[str, str] | None:
        """What to hand every rank with the round's phase when a snapshot is
        due: they write it while they train."""
        if not self.snapshot_every or self.round is None:
            return None
        if self.snapshot_round is not None \
                and 0 <= self.round - self.snapshot_round < self.snapshot_every:
            return None
        self.snapshot_round = self.round
        return {"dir": str(self.directory), "stem": self.stem}
