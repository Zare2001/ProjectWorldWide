"""Sparse rounds: one outer step applied as the uploads themselves, entry by entry.

A round of plain averaging (eta = 1, no momentum, no outer weight decay) whose
uploads are all `sparseloco_2bit` changes at most `sites * k / block` of the
model's entries. This module is the arithmetic of such a round and nothing else,
because that arithmetic has to be carried out twice -- by the central node when it
folds its log into a new base, and by every site on its own copy -- and the two
results have to be the same bits.

The round
---------
A round is described by a manifest (`build_manifest`): the contributing clusters
in sorted order, each with its weight and the digest of its upload, and a factor
per clipped tensor. The model after the round is, for every entry `j` of every
tensor and for the sites `1..M` in that order,

    w[j] = fl32(fl32(... fl32(w[j] + t_1[j]) ...) + t_M[j])
    t_i[j] = fl32(s_i * d_i[j])        s_i = fl32(weight_i) [* fl32(factor)]

with a term skipped where site `i` did not send entry `j`. `d_i[j]` is one of the
four levels of the site's 2-bit code, so `t_i` takes four values per tensor and
they are computed once (`_site_scale`, `_SiteTensor`). Every step is a single
IEEE-754 float32 operation issued as its own torch call: nothing a build could
contract into a fused multiply-add, and no reduction whose result depends on how
many threads ran it. The entries one site sends in one tensor are applied slot by
slot (the first entry of every block, then the second, ...), so indices are
distinct within a step and an upload that repeats an index inside a block -- no
writer does -- still has one defined result.

Why the model is float32 here
-----------------------------
Sites used to hold the model in bfloat16. A bfloat16 value has 8 significant
bits, so the gap between neighbours is 2^-7 of the value and anything smaller
than half of that -- 0.4% -- added to it rounds back to the value it started
from. An averaged sparse update is 1e-4 to 1e-3 of the weight it lands on:
added to a bfloat16 model in place, nearly all of every round would vanish
(`tests/test_sparse_rounds.py` measures it). The dense path avoids this by
sending an int8 delta of a float32 master against the bfloat16 copy, which
re-sends what rounding removed; that needs the whole tensor every round. So in
sparse rounds the model is float32 on both sides, 4 bytes a parameter on a
site's disk, and a site trains from exactly the central node's values.

Checking that both sides agree
------------------------------
`tensor_digest` is a position-weighted sum of the bit patterns of a tensor,
modulo 2^64. Being a sum, it can be brought up to date from the entries a round
changed alone (`RoundUpdate.apply(..., digest=True)` returns the change), so a
site knows the digest of its model after every round without reading it, and
`model_digest` folds the per-tensor values into one string. The central node
computes the same thing when it compacts. It detects damage and disagreement; it
is not a cryptographic commitment -- the blobs themselves are covered by the
transport's digests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import torch

from . import blobhash
from .tensorio import (
    SPARSE_CHUNK_BLOCKS,
    TensorFile,
    TensorWriter,
    _code_table,
)

MANIFEST_FORMAT = "pww-sparse-round-v1"
# Bumped whenever `RoundUpdate.apply` could produce different bits for the same
# manifest. A site that does not implement the version a round was made with must
# not apply it.
ARITHMETIC = 1
# A round that carries an outer step (`OuterStep`): the entries are applied as in
# version 1, with the step size folded into each site's scalar, and are followed
# by `outer_dense_` on the whole tensor. Its own version, so that code from before
# it existed refuses such a round instead of applying half of it.
ARITHMETIC_OUTER = 2

# The largest tensor an upload may carry dense for its round to stay sparse: norm
# gains and other 1-d tensors, which the encoder never sparsifies. They are applied
# whole, so the bound is what keeps "work proportional to what changed" true.
DENSE_NUMEL_MAX = 1 << 20

_MASK = (1 << 64) - 1
_CLUSTER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


class SparseRoundError(ValueError):
    """A manifest or an upload that cannot be applied as a sparse round."""


class OuterStepNotKept(SparseRoundError):
    """A round with an outer step, offered to a copy that holds the model alone.
    Nothing is wrong with the copy; it cannot go past this round by the log."""


# --- digest ---------------------------------------------------------------


def _signed(value: int) -> int:
    value &= _MASK
    return value - (1 << 64) if value >> 63 else value


_K1 = _signed(0x9E3779B97F4A7C15)
_K2 = _signed(0xBF58476D1CE4E5B9)
_K3 = _signed(0x94D049BB133111EB)
_DIGEST_ROW = 256


def _mix(values: torch.Tensor) -> torch.Tensor:
    """An odd pseudo-random int64 per input, by wrapping 64-bit arithmetic."""
    z = values * _K1
    z ^= z >> 32
    z *= _K2
    z ^= z >> 29
    z *= _K3
    z |= 1
    return z


_ROW_WEIGHTS: torch.Tensor | None = None


def _row_weights() -> torch.Tensor:
    global _ROW_WEIGHTS
    if _ROW_WEIGHTS is None:
        _ROW_WEIGHTS = _mix(torch.arange(_DIGEST_ROW, dtype=torch.int64) + (1 << 40))
    return _ROW_WEIGHTS


def _position_weights(index: torch.Tensor) -> torch.Tensor:
    """The weight of each flat position: odd, so one changed entry always shows.

    A product of a weight for the position inside its row of 256 and one for the
    row, so a whole tensor is digested a row at a time (`tensor_digest`) and a
    handful of entries directly, with the same result.
    """
    return _row_weights()[index & (_DIGEST_ROW - 1)] * _mix(index >> 8)


def _bits(values: torch.Tensor) -> torch.Tensor:
    return values.contiguous().view(torch.int32).to(torch.int64)


def _wrapped_sum(values: torch.Tensor) -> int:
    return int(values.sum()) & _MASK


def tensor_digest(tensor: torch.Tensor, *, chunk_rows: int = 1 << 12) -> int:
    """Sum over entries of weight(position) * bit pattern, modulo 2^64.

    `tensor` is float32; its shape does not matter, only the flattened order.
    """
    if tensor.dtype != torch.float32:
        raise ValueError("the digest is defined on float32 values")
    flat = tensor.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    numel = flat.numel()
    rows = numel // _DIGEST_ROW
    weights = _row_weights()
    total = 0
    # One buffer per thread, reused: see `_Workspace`.
    buffer = _digest_buffer(chunk_rows)
    as_int = flat.view(torch.int32)
    for first in range(0, rows, chunk_rows):
        stop = min(rows, first + chunk_rows)
        block = buffer[:stop - first]
        block.copy_(as_int[first * _DIGEST_ROW:stop * _DIGEST_ROW].view(-1, _DIGEST_ROW))
        block.mul_(weights)
        per_row = block.sum(dim=1)
        per_row.mul_(_mix(torch.arange(first, stop, dtype=torch.int64)))
        total += _wrapped_sum(per_row)
    if rows * _DIGEST_ROW < numel:
        index = torch.arange(rows * _DIGEST_ROW, numel, dtype=torch.int64)
        total += _wrapped_sum(_position_weights(index) * _bits(flat[rows * _DIGEST_ROW:]))
    return total & _MASK


def _digest_change(index: torch.Tensor, old: torch.Tensor, new: torch.Tensor) -> int:
    """What `tensor_digest` changes by when the entries at `index` go old -> new."""
    return _wrapped_sum(_position_weights(index) * (_bits(new) - _bits(old)))


def model_digest(digests: dict[str, int]) -> str:
    """One string for a whole model, from its per-tensor digests."""
    hasher = hashlib.sha256(b"pww-model-digest-v1\0")
    for key in sorted(digests):
        hasher.update(key.encode() + b"\0" + (int(digests[key]) & _MASK).to_bytes(8, "little"))
    return hasher.hexdigest()[:32]


MOMENTUM_PREFIX = "momentum|"


def state_digest(digests: dict[str, int], momentum: dict[str, int] | None = None) -> str:
    """One string for the model and, where it is a tensor of its own, the
    look-ahead iterate of the outer step. With no such tensor (`momentum` None:
    the round had no momentum, so the iterate is the model) it is `model_digest`
    of the model, which is what sites and central node compared before outer
    steps were replicated."""
    if momentum is None:
        return model_digest(digests)
    return model_digest({**digests,
                         **{MOMENTUM_PREFIX + key: value for key, value in momentum.items()}})


def file_digests(path: str | os.PathLike[str], *, workers: int = 4) -> dict[str, int]:
    """Per-tensor digests of a model file, read once. Any float dtype; taken on the
    float32 values a reader gets."""
    with TensorFile(path) as source:
        keys = list(source.keys)

        def one(key: str) -> int:
            torch.set_num_threads(1)
            return tensor_digest(source.get(key, torch.float32))

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            return dict(zip(keys, pool.map(one, keys)))


# --- the arithmetic ---------------------------------------------------------


def _site_scale(weight: float, factor: float, eta: float = 1.0) -> torch.Tensor:
    """The float32 scalar one site's entries of one tensor are multiplied by.

    Always computed here, on the CPU, as float32 products in this order: the
    share, the tensor's clip factor, the round's step size. Whoever applies the
    round -- the central node, a site's file, a site's GPUs -- gets the same bits
    to start from, and never multiplies anywhere else.
    """
    scale = torch.tensor(float(weight), dtype=torch.float32)
    if factor != 1.0:
        scale = scale * torch.tensor(float(factor), dtype=torch.float32)
    if eta != 1.0:
        scale = scale * torch.tensor(float(eta), dtype=torch.float32)
    return scale


# --- the outer step ---------------------------------------------------------

OUTER_FORM = "nesterov"
# Elements per step of `outer_dense_`: its two temporaries are this long.
OUTER_CHUNK = 1 << 22


class OuterStep:
    """What a round announces about its outer step, beyond the uploads.

    The round moves the pair (w, v) -- the model and the look-ahead iterate -- by

        v_next = w + eta * mean_delta          entry by entry, `RoundUpdate.apply`
        w_next = (1 + beta) * v_next - beta * v        `outer_dense_`
        (w_next, v_next) *= decay              tensors of two or more dimensions

    Everything a site cannot compute to the bit by itself is a number here or
    a per-tensor factor in the manifest's `scales`: no norm, sum or other
    reduction is ever taken on a site. `extra` is whatever else the manifest's
    `outer` object holds, kept so that another form of step can add fields; a
    `form` this code does not implement is refused by `check_manifest`.
    """

    __slots__ = ("eta", "beta", "decay", "form", "extra")

    def __init__(self, eta: float = 1.0, beta: float = 0.0, decay: float = 1.0,
                 form: str = OUTER_FORM, extra: dict[str, Any] | None = None):
        self.eta, self.beta, self.decay = float(eta), float(beta), float(decay)
        self.form = str(form)
        self.extra = dict(extra or {})

    @property
    def plain(self) -> bool:
        """Whether this is plain averaging, which a version 1 manifest describes."""
        return self.eta == 1.0 and self.beta == 0.0 and self.decay == 1.0 \
            and not self.extra

    def to_manifest(self) -> dict[str, Any]:
        return {**self.extra, "form": self.form, "eta": self.eta, "beta": self.beta,
                "decay": self.decay}

    @classmethod
    def from_manifest(cls, manifest: dict[str, Any]) -> "OuterStep | None":
        raw = manifest.get("outer")
        if raw is None:
            return None
        extra = {key: value for key, value in raw.items()
                 if key not in ("form", "eta", "beta", "decay")}
        return cls(raw["eta"], raw["beta"], raw["decay"], raw["form"], extra)

    def constants(self, device: Any = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """float32 scalars (1 + beta, beta, decay), made on the CPU and then moved:
        the one place they are rounded, whatever device uses them."""
        made = (torch.tensor(1.0 + self.beta, dtype=torch.float32),
                torch.tensor(self.beta, dtype=torch.float32),
                torch.tensor(self.decay, dtype=torch.float32))
        return made if device is None else tuple(one.to(device) for one in made)


def outer_dense_(v_next: torch.Tensor, v_prev: torch.Tensor | None, step: OuterStep,
                 ndim: int, *, chunk: int = OUTER_CHUNK
                 ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The part of an outer step that touches every entry. Returns (w_next, v).

    `v_next` is the flat float32 look-ahead iterate of this round (the model with
    the round's entries added); `v_prev` is the previous one, or None when it is
    the model the round started from and beta is 0. Both are overwritten: with
    momentum the storage of `v_prev` receives the new model and that of `v_next`
    stays the look-ahead iterate; without, `v_next` is the new model and the
    second value returned is None (the two are then the same values).

    THE arithmetic of that part, for the central node and for every site alike,
    on any device. Each line is one elementwise float32 operation whose result
    is stored before the next one reads it -- never `add(alpha=)`, `addcmul` or
    `lerp`, which a build may evaluate as one fused multiply-add and round once
    where this rounds twice -- and nothing is reduced, so the result cannot
    depend on a thread count or a device's summation order.
    """
    up, down, decay = step.constants(v_next.device)
    decays = step.decay != 1.0 and ndim >= 2
    if step.beta == 0.0:
        if decays:
            for start in range(0, v_next.numel(), chunk):
                part = v_next[start:start + chunk]
                torch.mul(part, decay, out=part)
        return v_next, None
    if v_prev is None or v_prev.shape != v_next.shape or v_prev.dtype != torch.float32 \
            or v_next.dtype != torch.float32:
        raise ValueError("an outer step with momentum needs both float32 iterates")
    for start in range(0, v_next.numel(), chunk):
        ahead, behind = v_next[start:start + chunk], v_prev[start:start + chunk]
        raised = torch.mul(ahead, up)
        lowered = torch.mul(behind, down)
        torch.sub(raised, lowered, out=behind)
        if decays:
            torch.mul(behind, decay, out=behind)
            torch.mul(ahead, decay, out=ahead)
    return v_prev, v_next


# Blocks handled per step of `_SiteTensor.apply_range`: enough that each torch call
# of the loop runs for most of a millisecond. Several tensors are applied at once
# on threads, and calls much shorter than that spend their time handing the
# interpreter lock to each other (measured: six threads slower than one).
APPLY_BLOCKS = 1 << 15


def _mix_range(first: int, count: int, out: torch.Tensor, spare: torch.Tensor) -> torch.Tensor:
    """`_mix(arange(first, first + count))` into `out[:count]`, with no temporary
    but `spare`."""
    z, t = out[:count], spare[:count]
    torch.arange(first, first + count, out=z)
    z.mul_(_K1)
    torch.bitwise_right_shift(z, 32, out=t)
    z.bitwise_xor_(t).mul_(_K2)
    torch.bitwise_right_shift(z, 29, out=t)
    z.bitwise_xor_(t).mul_(_K3).bitwise_or_(1)
    return z


class _Workspace:
    """Every temporary of one step of `_SiteTensor.apply_range`, for one thread.

    Kept per thread and reused from tensor to tensor. A buffer of this size
    taken and returned each time is a map and an unmap, and with several
    tensors being applied on other threads each unmap interrupts all of them:
    measured, six threads were slower than one. Pages a small tensor never
    reaches are never touched, so sizing for the largest step costs nothing.
    """

    def __init__(self, step: int, block: int, k: int, code_bytes: int):
        row_bytes = k + code_bytes
        self.raw = bytearray(step * row_bytes)
        self.packed = torch.frombuffer(self.raw, dtype=torch.uint8).view(step, row_bytes)
        self.inside = torch.empty((step, k), dtype=torch.int64)
        self.position = torch.empty((step, k), dtype=torch.int64)
        self.lookup = torch.empty((step, code_bytes, 4), dtype=torch.int64)
        self.values = torch.empty(step * k, dtype=torch.float32)
        self.old = torch.empty(step * k, dtype=torch.float32)
        self.new = torch.empty(step * k, dtype=torch.float32)
        self.offsets = torch.arange(step, dtype=torch.int64).mul_(block).unsqueeze(1)
        self.slot_of_code = torch.arange(4, dtype=torch.int64)
        # For telling whether a step repeats an index inside a block.
        self.marks = torch.empty(step * block, dtype=torch.uint8)
        self.slot_ids = torch.arange(k, dtype=torch.uint8).expand(step, k).contiguous().view(-1)
        self.seen = torch.empty(step * k, dtype=torch.uint8)
        self.weight = torch.empty((step, k), dtype=torch.int64)
        self.delta = torch.empty(step * k, dtype=torch.int64)
        self.row_weight = torch.empty(step, dtype=torch.int64)
        self.spare = torch.empty(step, dtype=torch.int64)


_LOCAL = threading.local()


def _workspace(step: int, block: int, k: int, code_bytes: int) -> _Workspace:
    held = getattr(_LOCAL, "workspace", None)
    wanted = (step, block, k, code_bytes)
    if held is None or held[0] != wanted:
        held = (wanted, _Workspace(*wanted))
        _LOCAL.workspace = held
    return held[1]


def _digest_buffer(rows: int) -> torch.Tensor:
    held = getattr(_LOCAL, "digest_buffer", None)
    if held is None or held.shape[0] < rows:
        held = torch.empty((rows, _DIGEST_ROW), dtype=torch.int64)
        _LOCAL.digest_buffer = held
    return held


def _segment_buffer(elements: int) -> tuple[bytearray, torch.Tensor]:
    """A float32 buffer of `elements`, this thread's, for a stretch of a file."""
    held = getattr(_LOCAL, "segment", None)
    if held is None or held[1].numel() < elements:
        raw = bytearray(elements * 4)
        held = (raw, torch.frombuffer(raw, dtype=torch.float32))
        _LOCAL.segment = held
    return held


class _SiteTensor:
    """One site's entries of one sparse tensor, applied a stretch at a time."""

    def __init__(self, source: TensorFile, key: str, scale: torch.Tensor, numel: int):
        spec = source.sparse_spec(key)
        if spec.numel != numel:
            raise SparseRoundError(
                f"{key!r}: the upload describes {spec.numel} elements, the model has "
                f"{numel}")
        self.source, self.key, self.spec = source, key, spec
        self.empty = spec.lo == 0.0 and spec.hi == 0.0
        # The four values a code can stand for, already multiplied by the site's
        # scale: one float32 product each, then looked up, never recomputed.
        self.terms = (_code_table(spec.lo, spec.hi) * scale).reshape(-1)
        self.data_start = source.spec(key)["offsets"][0]

    def apply_range(self, stretch: torch.Tensor, origin: int, digest: bool,
                    max_blocks: int) -> int:
        """Apply the blocks that make up `stretch`: elements `origin ...` of the
        tensor, starting on a block boundary and ending on one or with the tensor.
        Returns the change of the tensor's digest."""
        if self.empty:
            return 0
        spec, source, key, terms = self.spec, self.source, self.key, self.terms
        numel, block, k = stretch.numel(), spec.block, spec.k
        code_bytes = spec.row_bytes - k
        step = max(1, int(max_blocks))
        first_block = origin // block
        blocks = -(-numel // block)
        aligned = digest and block == _DIGEST_ROW
        space = _workspace(step, block, k, code_bytes)
        raw, packed = space.raw, space.packed
        inside, position, lookup = space.inside, space.position, space.lookup
        values, old, new = space.values, space.old, space.new
        offsets, slot_of_code = space.offsets, space.slot_of_code
        marks, slot_ids, seen = space.marks, space.slot_ids, space.seen
        weight, delta = space.weight, space.delta
        row_weight, spare = space.row_weight, space.spare
        change = 0
        for done in range(0, blocks, step):
            count = min(step, blocks - done)
            first = first_block + done
            entries = count * k
            source._read_into(memoryview(raw)[:count * spec.row_bytes],
                              self.data_start + first * spec.row_bytes, key)
            rows = packed[:count]
            if block < 256 and int(rows[:, :k].max()) >= block:
                raise ValueError(
                    f"{source.path}: {key!r} has an index outside its block of {block}")
            start = done * block
            window = stretch[start:min(numel, start + count * block)]
            padded = start + count * block > numel
            ins, pos = inside[:count], position[:count]
            ins.copy_(rows[:, :k])
            torch.add(ins, offsets[:count], out=pos)
            # Code byte b holds the codes of slots 4b .. 4b+3, two bits each,
            # lowest first; the index into `terms` (256 x 4, flattened) is
            # 4 * byte + slot.
            look = lookup[:count]
            look.copy_(rows[:, k:].unsqueeze(2))
            look.mul_(4).add_(slot_of_code)
            chosen = look.view(count, code_bytes * 4)
            chosen = chosen.view(-1) if k == code_bytes * 4 else chosen[:, :k].reshape(-1)
            vals = values[:entries]
            torch.index_select(terms, 0, chosen, out=vals)
            if aligned:
                # With rows of the digest's own width the row part of a
                # position's weight is the same for a whole block.
                wgt = weight[:count]
                torch.index_select(_row_weights(), 0, ins.view(-1), out=wgt.view(-1))
                wgt.mul_(_mix_range(first, count, row_weight, spare).unsqueeze(1))

            # All k slots of the step in one go when no block of it names an
            # index twice, which is every step of every upload a site writes:
            # the entries are then distinct positions, and one gather, one add
            # and one scatter are the same single operation per entry as going
            # slot by slot. Whether that holds is checked, not assumed: each
            # entry writes its slot number at its position and must read it
            # back. (Three long calls. Comparing the slots of a block with each
            # other touches less memory and is many short calls, which threads
            # cannot share: measured slower from the third thread on.)
            every = pos.view(-1)
            distinct = False
            if not padded:
                marks.index_copy_(0, every, slot_ids[:entries])
                torch.index_select(marks, 0, every, out=seen[:entries])
                distinct = bool(torch.equal(seen[:entries], slot_ids[:entries]))
            if distinct:
                was, now = old[:entries], new[:entries]
                torch.index_select(window, 0, every, out=was)
                torch.add(was, vals, out=now)
                window.index_copy_(0, every, now)
                if aligned:
                    dlt = delta[:entries]
                    dlt.copy_(now.view(torch.int32))
                    dlt.sub_(was.view(torch.int32)).mul_(wgt.view(-1))
                    change += int(dlt.sum())
                elif digest:
                    change += _digest_change(every + (origin + start), was, now)
                continue

            # Slot by slot: the first entry of every block, then the second, ...
            # so that an index a block repeats is applied in a defined order.
            # Also the step that holds the last, short block of a tensor.
            by_slot = vals.view(count, k)
            for slot in range(k):
                index, term = pos[:, slot], by_slot[:, slot]
                slot_weight = wgt[:, slot] if aligned else None
                if padded:
                    # Entries a writer placed in the padding of the last, short
                    # block are not part of the tensor.
                    keep = index < window.numel()
                    index, term = index[keep], term[keep]
                    if slot_weight is not None:
                        slot_weight = slot_weight[keep]
                before = window.index_select(0, index)
                after = before + term
                window.index_copy_(0, index, after)
                if slot_weight is not None:
                    change += _wrapped_sum(slot_weight * (_bits(after) - _bits(before)))
                elif digest:
                    change += _digest_change(index + (origin + start), before, after)
        return change & _MASK


    def passes(self, lo: int, hi: int, max_blocks: int = APPLY_BLOCKS
               ) -> Iterator[list[tuple[torch.Tensor, torch.Tensor]]]:
        """This site's entries among elements `lo ... hi` of the tensor, for
        somebody who holds only that part of it (`pww.sparsedevice`).

        Yields lists of (index, term): flat int64 positions in the whole tensor
        and the float32 values to add there. Within one pair every position
        occurs once, so a gather, an add and a scatter apply it whatever the
        device does with repeated indices; the pairs are to be applied in the
        order given, which is the order `apply_range` uses -- all slots at once
        when no block repeats an index, slot by slot otherwise. The terms are
        the ones `apply_range` adds, looked up in the same table.

        Only the rows of the blocks that overlap the range are read, so the
        ranks of a job read each upload once between them.
        """
        spec = self.spec
        hi = min(int(hi), spec.numel)
        lo = int(lo)
        if self.empty or hi <= lo:
            return
        block, k = spec.block, spec.k
        code_bytes = spec.row_bytes - k
        first_block, last_block = lo // block, (hi - 1) // block
        step = max(1, min(int(max_blocks), last_block + 1 - first_block))
        slot_of_code = torch.arange(4, dtype=torch.int64)
        slot_ids = torch.arange(k, dtype=torch.uint8).expand(step, k).contiguous().view(-1)
        marks = torch.empty(step * block, dtype=torch.uint8)
        for first in range(first_block, last_block + 1, step):
            count = min(step, last_block + 1 - first)
            raw = bytearray(count * spec.row_bytes)
            self.source._read_into(raw, self.data_start + first * spec.row_bytes, self.key)
            rows = torch.frombuffer(raw, dtype=torch.uint8).view(count, spec.row_bytes)
            if block < 256 and int(rows[:, :k].max()) >= block:
                raise ValueError(
                    f"{self.source.path}: {self.key!r} has an index outside its block "
                    f"of {block}")
            inside = rows[:, :k].to(torch.int64)
            local = inside + torch.arange(count, dtype=torch.int64).mul_(block).unsqueeze(1)
            look = rows[:, k:].to(torch.int64).unsqueeze(2).mul(4) + slot_of_code
            chosen = look.view(count, code_bytes * 4)[:, :k]
            values = self.terms.index_select(0, chosen.reshape(-1)).view(count, k)
            # Whether a block names an index twice, found as `apply_range` finds
            # it: each entry writes its slot number and must read it back.
            every = local.view(-1)
            entries = count * k
            marks.index_copy_(0, every, slot_ids[:entries])
            distinct = bool(torch.equal(marks.index_select(0, every), slot_ids[:entries]))
            position = local + first * block
            inside_range = (position >= lo) & (position < hi)
            if distinct:
                keep = inside_range.view(-1)
                yield [(position.view(-1)[keep], values.reshape(-1)[keep])]
            else:
                yield [(position[:, slot][inside_range[:, slot]],
                        values[:, slot][inside_range[:, slot]]) for slot in range(k)]


def _apply_dense(flat: torch.Tensor, source: TensorFile, key: str,
                 scale: torch.Tensor, digest: bool) -> int:
    update = source.get(key, torch.float32).reshape(-1)
    if update.numel() != flat.numel():
        raise SparseRoundError(
            f"{key!r}: the upload holds {update.numel()} elements, the model has "
            f"{flat.numel()}")
    before = tensor_digest(flat) if digest else 0
    term = update * scale
    new = flat + term
    flat.copy_(new)
    return (tensor_digest(flat) - before) & _MASK if digest else 0


def site_file_problem(source: TensorFile, shapes: dict[str, tuple[int, ...]]) -> str:
    """Why `source` cannot take part in a sparse round on a model of `shapes`; ''
    if it can. Reads the index only."""
    if set(source.keys) != set(shapes):
        missing = sorted(set(shapes) - set(source.keys))[:3]
        extra = sorted(set(source.keys) - set(shapes))[:3]
        return f"tensors differ from the model (missing {missing}, unexpected {extra})"
    for key, shape in shapes.items():
        entry = source.spec(key)
        if tuple(entry["shape"]) != tuple(shape):
            return f"{key} has shape {tuple(entry['shape'])}, the model has {tuple(shape)}"
        if source.is_sparse(key):
            continue
        numel = 1
        for dim in shape:
            numel *= dim
        if numel > DENSE_NUMEL_MAX:
            return f"{key} ({numel} elements) is sent dense"
        if not (entry["dtype"].startswith("float") or entry["dtype"] == "bfloat16"
                or entry.get("quant") == "int8_sym"):
            return f"{key} is stored as {entry['dtype']}"
    return ""


def check_site_payload(source: TensorFile, key: str,
                       max_blocks: int = SPARSE_CHUNK_BLOCKS) -> None:
    """Raise ValueError if the stored rows of sparse tensor `key` cannot be applied.

    With a block of 256 every byte is a valid index and every code a valid value,
    so there is nothing to read. Below that an index can point outside its block.
    """
    spec = source.sparse_spec(key)
    if spec.block >= 256:
        return
    for _ in source._sparse_rows(key, max_blocks):
        pass


# --- manifest ---------------------------------------------------------------


def encode_manifest(manifest: dict[str, Any]) -> bytes:
    """The bytes of a manifest: what is stored, published and hashed."""
    return (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()


def manifest_id(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:32]


def build_manifest(*, round_index: int, instance: str, prev: str,
                   sites: list[dict[str, Any]], scales: dict[str, float] | None = None,
                   server: dict[str, Any] | None = None,
                   outer: "OuterStep | None" = None) -> dict[str, Any]:
    """The description of one sparse round.

    `sites`: one dict per contributing cluster with `cluster`, `weight` (its share,
    the shares summing to 1), `digest` and `size` of its upload, and whatever else
    the central node records (`tokens`, `steps`). Put in cluster order here, which
    is the order the round is applied in everywhere.

    `outer`: the round's outer step when it is more than plain averaging. A
    manifest without one is what it always was, bytes and version, so sites
    that know nothing of outer steps follow plain rounds as before.
    """
    ordered = sorted(sites, key=lambda site: site["cluster"])
    manifest = {
        "format": MANIFEST_FORMAT,
        "arithmetic": ARITHMETIC,
        "instance": str(instance),
        "round": int(round_index),
        "base_round": int(round_index) - 1,
        "prev": str(prev),
        "sites": ordered,
        "scales": {key: float(value) for key, value in (scales or {}).items()
                   if float(value) != 1.0},
    }
    if outer is not None and not outer.plain:
        manifest["arithmetic"] = ARITHMETIC_OUTER
        manifest["outer"] = outer.to_manifest()
    if server is not None:
        manifest["server"] = server
    check_manifest(manifest)
    return manifest


def check_manifest(manifest: Any) -> dict[str, Any]:
    """Raise SparseRoundError unless `manifest` describes a round this code can apply.

    A manifest arrives over a network like any blob. Everything the arithmetic
    takes from it is checked here: a weight that is not a finite share, a factor
    that is not, clusters out of order or repeated (the order IS the result).
    """
    if not isinstance(manifest, dict) or manifest.get("format") != MANIFEST_FORMAT:
        found = manifest.get("format") if isinstance(manifest, dict) else type(manifest).__name__
        raise SparseRoundError(f"not a sparse-round manifest (format {found!r})")
    if manifest.get("arithmetic") not in (ARITHMETIC, ARITHMETIC_OUTER):
        raise SparseRoundError(
            f"round made with arithmetic version {manifest.get('arithmetic')!r}; "
            f"this code implements {ARITHMETIC} and {ARITHMETIC_OUTER}")
    outer = manifest.get("outer")
    if (outer is not None) != (manifest["arithmetic"] == ARITHMETIC_OUTER):
        raise SparseRoundError(
            "an outer step and arithmetic version "
            f"{ARITHMETIC_OUTER} go together; this manifest has one without the other")
    if outer is not None:
        if not isinstance(outer, dict) or outer.get("form") != OUTER_FORM:
            found = outer.get("form") if isinstance(outer, dict) else type(outer).__name__
            raise SparseRoundError(
                f"outer step of form {found!r}; this code implements {OUTER_FORM!r}")
        eta, beta, decay = outer.get("eta"), outer.get("beta"), outer.get("decay")
        # Comparisons that are false for nan, like the ones below.
        if not _is_real(eta) or not 0.0 < eta <= 16.0:
            raise SparseRoundError(f"outer step size {str(eta)[:40]} is not usable")
        if not _is_real(beta) or not 0.0 <= beta < 1.0:
            raise SparseRoundError(f"outer momentum {str(beta)[:40]} is not in [0, 1)")
        if not _is_real(decay) or not 0.5 <= decay <= 1.0:
            raise SparseRoundError(f"outer decay {str(decay)[:40]} is not in [0.5, 1]")
    round_index, base = manifest.get("round"), manifest.get("base_round")
    if not _is_int(round_index) or round_index < 1 or base != round_index - 1:
        raise SparseRoundError(f"round {round_index!r} on base {base!r} is not a round")
    if not isinstance(manifest.get("instance"), str) or not isinstance(manifest.get("prev"), str):
        raise SparseRoundError("manifest names no run instance or predecessor")
    sites = manifest.get("sites")
    if not isinstance(sites, list) or not sites:
        raise SparseRoundError("manifest lists no contributing cluster")
    previous = None
    for site in sites:
        if not isinstance(site, dict):
            raise SparseRoundError("a site entry is not an object")
        cluster, weight = site.get("cluster"), site.get("weight")
        if not isinstance(cluster, str) or not _CLUSTER.match(cluster):
            raise SparseRoundError(f"cluster name {cluster!r} is not usable")
        if previous is not None and cluster <= previous:
            raise SparseRoundError("clusters are not in strictly ascending order")
        previous = cluster
        # The comparison is false for nan, and exact for an integer of any size.
        if not _is_real(weight) or not 0.0 < weight <= 1.0:
            raise SparseRoundError(
                f"weight {str(weight)[:40]} of {cluster!r} is not a share")
        if not isinstance(site.get("digest"), str) or not _is_int(site.get("size")) \
                or site["size"] < 0:
            raise SparseRoundError(f"upload of {cluster!r} has no digest or size")
    scales = manifest.get("scales")
    if not isinstance(scales, dict):
        raise SparseRoundError("manifest has no table of factors")
    for key, factor in scales.items():
        if not isinstance(key, str) or not _is_real(factor) or not 0.0 < factor <= 1.0:
            raise SparseRoundError(
                f"factor {str(factor)[:40]} of {key!r} is not in (0, 1]")
    return manifest


def parse_manifest(raw: bytes) -> dict[str, Any]:
    if len(raw) > (16 << 20):
        raise SparseRoundError(f"manifest of {len(raw)} bytes is implausible")
    try:
        manifest = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise SparseRoundError(f"unreadable manifest ({type(exc).__name__})") from None
    return check_manifest(manifest)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def upload_digest(path: str | os.PathLike[str], like: str = "") -> str:
    """The chunked digest of an upload, made the way `like` was if that is given."""
    parsed = blobhash.parse_digest(like) if like else None
    if parsed is None:
        return blobhash.manifest_of(path).digest
    return blobhash.manifest_of(path, algo=parsed[0], part_size=parsed[1]).digest


class RoundUpdate:
    """One sparse round, ready to be applied: a manifest and its uploads, opened.

    `files` maps cluster -> path of that cluster's upload. `apply` is THE
    arithmetic of a sparse round; the central node and the sites both call it and
    nothing else touches a model on a round's behalf.
    """

    def __init__(self, manifest: dict[str, Any], files: dict[str, str | os.PathLike[str]],
                 *, shapes: dict[str, tuple[int, ...]] | None = None,
                 verify: bool = False):
        self.manifest = check_manifest(manifest)
        self.round = int(manifest["round"])
        self.scales: dict[str, float] = manifest["scales"]
        # None for plain averaging. With one, `apply` gives the look-ahead
        # iterate and `outer_dense_` has to follow; `advance_state` does both.
        self.outer = OuterStep.from_manifest(manifest)
        self._sites: list[tuple[str, float, TensorFile]] = []
        try:
            for site in manifest["sites"]:
                cluster = site["cluster"]
                if cluster not in files:
                    raise SparseRoundError(f"no upload of {cluster!r} for round {self.round}")
                path = Path(files[cluster])
                if path.stat().st_size != site["size"]:
                    raise SparseRoundError(
                        f"upload of {cluster!r} is {path.stat().st_size} bytes, the "
                        f"manifest says {site['size']}")
                if verify and upload_digest(path, site["digest"]) != site["digest"]:
                    raise SparseRoundError(
                        f"upload of {cluster!r} does not match the manifest's digest")
                handle = TensorFile(path)
                self._sites.append((cluster, float(site["weight"]), handle))
                if shapes is not None:
                    problem = site_file_problem(handle, shapes)
                    if problem:
                        raise SparseRoundError(f"upload of {cluster!r}: {problem}")
        except BaseException:
            self.close()
            raise

    @property
    def clusters(self) -> list[str]:
        return [cluster for cluster, _, _ in self._sites]

    def _stretches(self, key: str, numel: int, max_blocks: int
                   ) -> tuple[list[Any], int]:
        """The sites of `key` ready to be applied, and the stretch to apply them by.

        A stretch is a run of elements every site's blocks tile exactly. All the
        sites are applied to one stretch before the next is touched, so the
        stretch is read and written once however many sites the round has -- and
        an entry still receives the sites in their order. A tensor a site sends
        dense is small and is one stretch.
        """
        factor = self.scales.get(key, 1.0)
        eta = self.outer.eta if self.outer is not None else 1.0
        prepared: list[Any] = []
        stretch = max(1, int(max_blocks)) * 256
        for _, weight, source in self._sites:
            scale = _site_scale(weight, factor, eta)
            if source.is_sparse(key):
                one = _SiteTensor(source, key, scale, numel)
                if stretch % one.spec.block:
                    stretch = numel
                prepared.append(one)
            else:
                stretch = numel
                prepared.append((source, scale))
        return prepared, max(1, min(stretch, numel)) if numel else 1

    def _apply_stretch(self, key: str, prepared: list[Any], window: torch.Tensor,
                       origin: int, digest: bool, max_blocks: int) -> int:
        change = 0
        for one in prepared:
            if isinstance(one, _SiteTensor):
                change += one.apply_range(window, origin, digest, max_blocks)
            else:
                change += _apply_dense(window, one[0], key, one[1], digest)
        return change

    def apply(self, key: str, flat: torch.Tensor, *, digest: bool = False,
              max_blocks: int = APPLY_BLOCKS) -> int:
        """Apply this round to tensor `key`, held as the flat float32 `flat`, in
        place. Returns what `tensor_digest(flat)` changed by (0 unless `digest`).

        For a round with an outer step this is its first half: `flat` becomes
        the look-ahead iterate, and `outer_dense_` makes the model of it.
        """
        if flat.dtype != torch.float32 or flat.dim() != 1 or not flat.is_contiguous():
            raise ValueError(f"{key!r}: needs a flat contiguous float32 tensor")
        numel = flat.numel()
        prepared, stretch = self._stretches(key, numel, max_blocks)
        change = 0
        for origin in range(0, numel, stretch):
            change += self._apply_stretch(
                key, prepared, flat[origin:origin + stretch], origin, digest, max_blocks)
        return change & _MASK

    def apply_file(self, key: str, fd: int, offset: int, numel: int, *,
                   digest: bool = False, max_blocks: int = APPLY_BLOCKS) -> int:
        """`apply` to the `numel` float32 values stored at byte `offset` of the
        file open as `fd`: each stretch is read, changed and written back.

        Read and written with positioned calls into a buffer this thread keeps,
        not through a mapping of the file: mapped, a 9B-shaped model costs a page
        fault for every 4 KiB of it, twice (measured 29 s against the copies'
        few).
        """
        prepared, stretch = self._stretches(key, numel, max_blocks)
        raw, buffer = _segment_buffer(stretch)
        view = memoryview(raw)
        change = 0
        for origin in range(0, numel, stretch):
            count = min(stretch, numel - origin)
            nbytes, position = count * 4, offset + origin * 4
            done = 0
            while done < nbytes:
                got = os.preadv(fd, [view[done:nbytes]], position + done)
                if got <= 0:
                    raise ValueError(f"{key!r}: the model file ends inside the tensor")
                done += got
            change += self._apply_stretch(
                key, prepared, buffer[:count], origin, digest, max_blocks)
            done = 0
            while done < nbytes:
                done += os.pwrite(fd, view[done:nbytes], position + done)
        return change & _MASK

    def touched(self, key: str, numel: int,
                max_blocks: int = SPARSE_CHUNK_BLOCKS) -> Iterator[torch.Tensor]:
        """Flat positions of `key` this round writes, in runs (int64, repeats
        possible across sites). A tensor a site sends dense is touched whole."""
        whole = False
        for _, _, source in self._sites:
            if not source.is_sparse(key):
                whole = True
                continue
            for index, _ in source.sparse_chunks(key, max_blocks=max_blocks):
                yield index
        if whole:
            yield torch.arange(numel, dtype=torch.int64)

    def aggregate_sumsq(self, key: str, numel: int,
                        max_blocks: int = SPARSE_CHUNK_BLOCKS) -> float:
        """Squared norm of the weighted mean update of `key`, before any factor.

        Entries several sites sent are combined first, as the round combines them.
        Only the central node needs this, to decide a clip; the factor it derives
        is what travels, so nothing here has to be reproducible elsewhere.
        """
        sparse = [(w, s) for _, w, s in self._sites if s.is_sparse(key)]
        dense = [(w, s) for _, w, s in self._sites if not s.is_sparse(key)]
        if dense or not sparse:
            total = torch.zeros(numel, dtype=torch.float32)
            for weight, source in dense:
                total.add_(source.get(key, torch.float32).reshape(-1), alpha=weight)
            for weight, source in sparse:
                source.add_sparse_into(key, total, alpha=weight)
            return float(total.double().square_().sum())
        block = sparse[0][1].sparse_spec(key).block
        if any(source.sparse_spec(key).block != block for _, source in sparse):
            total = torch.zeros(numel, dtype=torch.float32)
            for weight, source in sparse:
                source.add_sparse_into(key, total, alpha=weight)
            return float(total.double().square_().sum())
        streams = [(weight, source.sparse_spec(key), source._sparse_rows(key, max_blocks))
                   for weight, source in sparse]
        blocks = sparse[0][1].sparse_spec(key).blocks
        result = 0.0
        scratch = torch.zeros((min(blocks, max_blocks), block), dtype=torch.float32)
        for first in range(0, blocks, max_blocks):
            count = min(max_blocks, blocks - first)
            part = scratch[:count]
            part.zero_()
            for weight, spec, rows_iter in streams:
                _, rows = next(rows_iter)
                table = _code_table(spec.lo, spec.hi) * float(weight)
                values = TensorFile._sparse_values(rows, spec, table)
                index = rows[:, :spec.k].to(torch.int64)
                if (first + count) * block > numel:
                    valid = numel - (first + count - 1) * block
                    values = values.clone()
                    values[-1][index[-1] >= valid] = 0.0
                part.scatter_add_(1, index, values)
            result += float(part.double().square_().sum())
        return result

    def close(self) -> None:
        for _, _, handle in self._sites:
            handle.close()
        self._sites = []

    def __enter__(self) -> "RoundUpdate":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def apply_rounds(updates: list[RoundUpdate], key: str, flat: torch.Tensor, *,
                 digest: bool = False, max_blocks: int = APPLY_BLOCKS) -> list[int]:
    """Apply several consecutive rounds to tensor `key`; returns the change of its
    digest after each (zeros unless `digest`).

    The same values as applying them one after the other, and in that order for
    every entry; done a stretch of the tensor at a time, so that folding a long
    log passes over the tensor once instead of once per round.
    """
    if flat.dtype != torch.float32 or flat.dim() != 1 or not flat.is_contiguous():
        raise ValueError(f"{key!r}: needs a flat contiguous float32 tensor")
    if any(update.outer is not None for update in updates):
        raise ValueError(f"{key!r}: a round with an outer step moves two tensors; "
                         f"use advance_state")
    numel = flat.numel()
    plans = [update._stretches(key, numel, max_blocks) for update in updates]
    changes = [0] * len(updates)
    if len({stretch for _, stretch in plans}) > 1:
        for position, update in enumerate(updates):
            changes[position] = update.apply(key, flat, digest=digest, max_blocks=max_blocks)
        return changes
    stretch = plans[0][1] if plans else max(1, numel)
    for origin in range(0, numel, stretch):
        window = flat[origin:origin + stretch]
        for position, (update, (prepared, _)) in enumerate(zip(updates, plans)):
            changes[position] += update._apply_stretch(
                key, prepared, window, origin, digest, max_blocks)
    return [change & _MASK for change in changes]


def advance_state(updates: list[RoundUpdate], key: str, w: torch.Tensor,
                  v: torch.Tensor | None, *, ndim: int, digest: int | None = None,
                  max_blocks: int = APPLY_BLOCKS
                  ) -> tuple[torch.Tensor, torch.Tensor | None,
                             list[tuple[int, int | None]]]:
    """Apply consecutive rounds to tensor `key` of the pair (model, look-ahead
    iterate). Returns the pair after the last round and, when `digest` (the
    digest of `w` as passed in) is given, the digests (model, iterate or None)
    after each round.

    `w` is flat contiguous float32 and is consumed, as is `v`; `v` is None where
    the iterate is the model itself, which is the case after every round
    without momentum. `ndim` is the tensor's own number of dimensions (outer
    decay leaves 1-d tensors alone). Runs of plain rounds go through
    `apply_rounds`; a round with an outer step is `RoundUpdate.apply` followed
    by `outer_dense_`, the same two calls a site makes on each of its shards.
    """
    if w.dtype != torch.float32 or w.dim() != 1 or not w.is_contiguous():
        raise ValueError(f"{key!r}: needs a flat contiguous float32 tensor")
    trail: list[tuple[int, int | None]] = []
    current = digest
    position = 0
    while position < len(updates):
        update = updates[position]
        if update.outer is None:
            run = position
            while run < len(updates) and updates[run].outer is None:
                run += 1
            # A plain round has no momentum: whatever the iterate was, it is the
            # model again afterwards.
            v = None
            for change in apply_rounds(updates[position:run], key, w,
                                       digest=current is not None, max_blocks=max_blocks):
                if current is not None:
                    current = (current + change) & _MASK
                    trail.append((current, None))
            position = run
            continue
        step = update.outer
        previous = None
        if step.beta != 0.0:
            previous = v if v is not None else w.clone()
        update.apply(key, w, max_blocks=max_blocks)
        w, v = outer_dense_(w, previous, step, ndim)
        if current is not None:
            current = tensor_digest(w)
            trail.append((current, tensor_digest(v) if v is not None else None))
        position += 1
    return w, v, trail


def model_shapes(source: TensorFile) -> dict[str, tuple[int, ...]]:
    return {key: tuple(source.spec(key)["shape"]) for key in source.keys}


# --- the site's copy ----------------------------------------------------------

REFERENCE_FORMAT = "pww-sparse-reference-v1"
# Rounds whose digest a site remembers, to compare with one the central node
# announces some rounds later.
HISTORY_ROUNDS = 32


def _write_json(path: Path, payload: dict) -> None:
    staging = path.with_name(path.name + ".tmp")
    with open(staging, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staging, path)


def default_workers() -> int:
    """Tensors a round is applied to at once: PWW_SPARSE_WORKERS, or up to 4.

    Measured on the central node's VM, entries applied per second with their
    digest: on 9B-shaped tensors 21 M with one thread, 57 M with three, 70 M
    with four, 77 M with six. On 0.6B-shaped ones, whose tensors are a single
    step each, 20 M, 40 M, 35 M and 15 M: there the calls are short enough that
    the threads spend their time passing the interpreter lock around.
    """
    try:
        chosen = int(os.environ.get("PWW_SPARSE_WORKERS", "0"))
    except ValueError:
        chosen = 0
    return chosen if chosen > 0 else max(1, min(4, torch.get_num_threads()))


def _sync_data() -> bool:
    """Whether a site waits for a round's changes to reach the disk before the
    round goes on. Yes, unless PWW_SPARSE_FSYNC=0.

    Every 4 KiB page of the file holds entries a round changes, so this writes
    the whole file, 4 bytes a parameter, and is most of what a round costs a
    site. It is on because the other ranks of a job read the file next and may
    sit on other nodes: on a shared filesystem what one node has written is only
    certain to be what another reads once it has been flushed. A site whose
    ranks are all on one node can turn it off; the pages are then written behind
    the training phase, they survive the process, and should the node itself go
    down first the copy no longer has the digest its record claims, which the
    next round's result shows to the central node (`SiteReference`).
    """
    return os.environ.get("PWW_SPARSE_FSYNC", "").strip().lower() not in (
        "0", "false", "no", "off")


class SiteReference:
    """A site's float32 copy of the global model, kept current in place.

    Two files: `<stem>.pww`, an ordinary tensor file every rank reads, and
    `<stem>.json`, which says which round the first one holds, the digest of every
    tensor in it, and the digests of the last rounds.

    A round is applied to the file where it lies (`apply`): the file is read and
    written back a stretch at a time, and only the entries the round names are
    computed (`RoundUpdate.apply_file`). That is not atomic,
    so the record is first marked with the round being applied and cleared when
    every tensor is done; a copy found marked was interrupted and holds a
    mixture of two rounds, and `load` reports it as absent. The caller then
    downloads the model again -- the only safe answer, and a rare one.

    The record is cleared once the data has been flushed (`_sync_data`). With
    PWW_SPARSE_FSYNC=0 it is cleared without waiting: a site process that is
    killed loses nothing by that, but a node that goes down may leave the file
    behind its record. The digests in the record then no longer describe the
    file, the next round applied to it gives another digest than the central
    node's, and the central node has the site download the model again.
    """

    def __init__(self, directory: str | os.PathLike[str], stem: str):
        self.path = Path(directory) / f"{stem}.pww"
        self.record_path = Path(directory) / f"{stem}.json"
        # A file holds the model alone; see `apply`.
        self.holds_outer_state = False
        self.round: int | None = None
        self.instance = ""
        self.digests: dict[str, int] = {}
        self.history: dict[int, str] = {}
        self.last_manifest = ""

    # -- record -------------------------------------------------------------

    def load(self) -> bool:
        """Read the record. False (and nothing usable) when there is no complete
        copy: never written, interrupted mid-round, or damaged."""
        self.round = None
        try:
            raw = json.loads(self.record_path.read_text())
            if raw.get("format") != REFERENCE_FORMAT or raw.get("applying") is not None:
                return False
            if not self.path.is_file():
                return False
            self.instance = str(raw["instance"])
            self.digests = {str(k): int(v) for k, v in raw["digests"].items()}
            self.history = {int(k): str(v) for k, v in raw.get("history", {}).items()}
            self.last_manifest = str(raw.get("last_manifest", ""))
            self.round = int(raw["round"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            self.round = None
            return False
        return True

    def _save(self, applying: int | None = None) -> None:
        _write_json(self.record_path, {
            "format": REFERENCE_FORMAT,
            "instance": self.instance,
            "round": self.round,
            "applying": applying,
            "digests": self.digests,
            "history": {str(k): v for k, v in sorted(self.history.items())[-HISTORY_ROUNDS:]},
            "last_manifest": self.last_manifest,
        })

    def digest(self) -> str:
        return model_digest(self.digests)

    def discard(self) -> None:
        self.round = None
        self.record_path.unlink(missing_ok=True)
        self.path.unlink(missing_ok=True)

    # -- building it from a model file ---------------------------------------

    def adopt(self, source: str | os.PathLike[str], round_index: int, instance: str,
              *, consume: bool = False, workers: int | None = None) -> None:
        """Make `source` (the model at `round_index`, any float dtype) the copy.

        A float32 file is taken as it is -- renamed when `consume`, else linked or
        copied by the write below; anything else is written out in float32. The
        digests are computed from the values in the same pass.
        """
        source = Path(source)
        workers = workers or default_workers()
        self.record_path.unlink(missing_ok=True)
        with TensorFile(source) as model:
            plain = all(model.spec(key)["dtype"] == "float32" and not model.spec(key).get("quant")
                        for key in model.keys) and model._data_start == 8
        if plain and consume:
            if source != self.path:
                os.replace(source, self.path)
            digests = file_digests(self.path, workers=workers)
        else:
            digests = {}
            with TensorFile(source) as model, TensorWriter(
                    self.path, meta={"kind": "global", "round": int(round_index)}) as out:
                for key in model.keys:
                    tensor = model.get(key, torch.float32)
                    digests[key] = tensor_digest(tensor)
                    out.add(key, tensor)
            if consume and source != self.path:
                source.unlink(missing_ok=True)
        self.round = int(round_index)
        self.instance = str(instance)
        self.digests = digests
        self.history = {self.round: self.digest()}
        self.last_manifest = ""
        self._save()

    # -- one round ------------------------------------------------------------

    def apply(self, manifest: dict[str, Any], files: dict[str, str | os.PathLike[str]],
              *, raw: bytes | None = None, workers: int | None = None,
              verify: bool = True) -> None:
        """Advance the copy by one round, in place.

        Raises SparseRoundError, with the copy untouched, when the round is not
        the next one for this copy or its uploads cannot be applied to this model.
        Any failure after the first write leaves the copy marked as interrupted.
        """
        if self.round is None:
            raise SparseRoundError("no reference copy to apply a round to")
        check_manifest(manifest)
        if manifest.get("outer") is not None:
            # Such a round changes every entry of the model and needs the
            # look-ahead iterate beside it: two model-sized files rewritten a
            # round, which is what the device-resident copy exists to avoid
            # (`pww.sparsedevice`). The caller downloads the full model instead.
            raise OuterStepNotKept(
                f"round {manifest['round']} carries an outer step, which a "
                f"reference kept as a file does not follow")
        if manifest["round"] != self.round + 1:
            raise SparseRoundError(
                f"round {manifest['round']} does not follow the copy's round {self.round}")
        if manifest["instance"] != self.instance:
            raise SparseRoundError("the round belongs to another run")
        if self.last_manifest and manifest["prev"] and manifest["prev"] != self.last_manifest:
            raise SparseRoundError(
                f"round {manifest['round']} does not follow the round this copy "
                f"applied last (its predecessor is {manifest['prev']})")
        workers = workers or default_workers()
        with TensorFile(self.path) as index:
            shapes = model_shapes(index)
            offsets = {key: index._data_start + index.spec(key)["offsets"][0]
                       for key in index.keys}
            if any(index.spec(key)["dtype"] != "float32" for key in index.keys):
                raise SparseRoundError("the reference copy is not float32")
        update = RoundUpdate(manifest, files, shapes=shapes, verify=verify)
        try:
            for key in shapes:
                if any(source.is_sparse(key) for _, _, source in update._sites):
                    for _, _, source in update._sites:
                        if source.is_sparse(key):
                            check_site_payload(source, key)
            self._save(applying=int(manifest["round"]))
            changes: dict[str, int] = {}
            with open(self.path, "r+b", buffering=0) as handle:
                fd = handle.fileno()

                def one(key: str) -> None:
                    torch.set_num_threads(1)
                    numel = 1
                    for dim in shapes[key]:
                        numel *= dim
                    changes[key] = update.apply_file(
                        key, fd, offsets[key], numel, digest=True) if numel else 0

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(one, list(shapes)))
                if _sync_data():
                    os.fsync(fd)
        finally:
            update.close()
        for key, change in changes.items():
            self.digests[key] = (self.digests[key] + change) & _MASK
        self.round = int(manifest["round"])
        self.history[self.round] = self.digest()
        self.last_manifest = manifest_id(raw if raw is not None else encode_manifest(manifest))
        self._save()

    def verify(self, *, workers: int | None = None) -> bool:
        """Whether the file's values still have the digests the record claims: a
        full read, for tests and for an operator who doubts a disk."""
        return file_digests(self.path, workers=workers or default_workers()) == self.digests


def sync_reference(
    reference: SiteReference,
    *,
    target_round: int,
    base_round: int,
    log_from: int,
    instance: str,
    fetch: Callable[[str, Path], Any],
    base_blob: str,
    manifest_blob: Callable[[int], str],
    upload_blob: Callable[[int, str], str],
    workdir: str | os.PathLike[str],
    cluster: str = "",
    own_upload: Callable[[int], Path | None] | None = None,
    local_model: tuple[Path, int] | None = None,
    announced: tuple[int, str] | None = None,
    force: bool = False,
    workers: int | None = None,
    momentum_blob: str = "",
) -> dict[str, Any]:
    """Bring a site's copy to `target_round`. Returns what it did.

    From where the copy is when the rounds in between are still published
    (`log_from` is the oldest), otherwise from the base: the site's own dense file
    when that is the base (`local_model`, after a dense round), else a download of
    `base_blob`. `fetch(name, path)` downloads a blob. The site's own uploads come
    from `own_upload(base round)` when it still has them and they match the
    manifest, so a site downloads only what the other sites sent.

    `announced` is (round, digest) from the central node. A copy that has a
    different digest for that round, or that a round cannot be applied to, is
    thrown away and built again from the base (`resynced`); if the one built from
    a fresh download disagrees as well, SparseRoundError. `force` skips straight
    to the download.

    `momentum_blob`: the look-ahead iterate of the base, when the central node
    holds one that is not the base itself (the base round had outer momentum).
    A reference that keeps that state (`holds_outer_state`) downloads it with
    the base; any other ignores it, and can then follow plain rounds only.
    """
    workdir = Path(workdir)
    info: dict[str, Any] = {"rounds": 0, "bytes": 0, "resynced": False, "adopted": "",
                            "merged_base_round": None, "own_reused": 0}

    def disagrees() -> bool:
        return (announced is not None and reference.round is not None
                and announced[0] in reference.history
                and reference.history[announced[0]] != announced[1])

    def fetched(name: str) -> Path:
        path = workdir / f"{name}.part-sync"
        fetch(name, path)
        info["bytes"] += path.stat().st_size
        return path

    def advance() -> None:
        while reference.round < target_round:
            number = reference.round + 1
            manifest_path = fetched(manifest_blob(number))
            temporary: list[Path] = [manifest_path]
            try:
                raw = manifest_path.read_bytes()
                manifest = parse_manifest(raw)
                if manifest["round"] != number:
                    raise SparseRoundError(
                        f"asked for round {number}, got round {manifest['round']}")
                files: dict[str, Path] = {}
                for site in manifest["sites"]:
                    name = site["cluster"]
                    own = own_upload(number - 1) if (
                        own_upload is not None and name == cluster) else None
                    if own is not None and own.is_file() \
                            and own.stat().st_size == site["size"] \
                            and upload_digest(own, site["digest"]) == site["digest"]:
                        files[name] = own
                        info["own_reused"] += 1
                    else:
                        files[name] = fetched(upload_blob(number, name))
                        temporary.append(files[name])
                    if name == cluster:
                        info["merged_base_round"] = number - 1
                reference.apply(manifest, files, raw=raw, workers=workers)
                info["rounds"] += 1
            finally:
                for path in temporary:
                    path.unlink(missing_ok=True)

    def problem() -> str:
        if disagrees():
            return f"its digest of round {announced[0]} differs from the central node's"
        return ""

    # In order of cost: the copy as it is, the site's own dense file when that is
    # the base, a download of the base. The first that reaches the target with
    # the announced digest is kept; one that does not is thrown away.
    had_copy = reference.load()
    attempts: list[str] = []
    if (had_copy and not force and reference.instance == instance
            and log_from - 1 <= reference.round <= target_round):
        attempts.append("copy")
    reachable = base_round <= target_round and log_from <= base_round + 1
    if reachable:
        if not force and local_model is not None and local_model[1] == base_round \
                and Path(local_model[0]).is_file():
            attempts.append("local")
        attempts.append("download")
    if not attempts:
        raise SparseRoundError(
            f"round {target_round} cannot be reached from base {base_round} with "
            f"rounds published from {log_from}")
    failures: list[str] = []
    with_momentum = bool(momentum_blob) and getattr(reference, "holds_outer_state", False)
    for attempt in attempts:
        try:
            if attempt in ("local", "download"):
                reference.discard()
                extra = {"momentum": fetched(momentum_blob)} if with_momentum else {}
                if attempt == "local":
                    reference.adopt(local_model[0], base_round, instance,
                                    workers=workers, **extra)
                else:
                    reference.adopt(fetched(base_blob), base_round, instance,
                                    consume=True, workers=workers, **extra)
            why = problem()
            if not why:
                advance()
                why = problem()
        except OuterStepNotKept:
            # No other way of building the copy gets it past this round, and the
            # copy itself is sound: it is kept for when the log starts later.
            raise
        except Exception as exc:                                   # noqa: BLE001
            if attempt == "download":
                reference.discard()
                raise
            why = f"{type(exc).__name__}: {exc}"
        if not why:
            info["adopted"] = "" if attempt == "copy" else attempt
            break
        failures.append(f"{attempt}: {why}")
    else:
        reference.discard()
        raise SparseRoundError(
            "no copy of the model agrees with the central node's digest ("
            + "; ".join(failures) + ")")
    # A copy that existed and could not be brought forward is worth a warning;
    # a first copy, or one replaced by a dense round, is not.
    info["resynced"] = bool(failures) or (force and had_copy)
    if failures:
        info["problem"] = "; ".join(failures)
    elif info["resynced"]:
        info["problem"] = "the central node asked for it"
    return info


# --- live parameters ----------------------------------------------------------


def shard_span(param: Any) -> tuple[Any, int] | None:
    """(local tensor, flat offset of its first element in the full tensor) for a
    parameter, or None when that cannot be told.

    A plain tensor is its own shard at offset 0. A distributed tensor is handled
    when it is replicated or split along its first dimension only, in the equal
    chunks `torch.chunk` makes -- what FSDP2 does; anything else returns None and
    the caller loads the parameter whole instead.
    """
    if not hasattr(param, "to_local"):
        return param.detach(), 0
    try:
        local = param.to_local().detach()
        placements = tuple(param.placements)
        mesh = param.device_mesh
        shape = tuple(param.shape)
    except Exception:                                              # noqa: BLE001
        return None
    offset_rows = 0
    for mesh_dim, placement in enumerate(placements):
        split = getattr(placement, "dim", None)
        if split is None:
            continue                               # replicated along this mesh dim
        if split != 0 or not shape:
            return None
        try:
            parts = int(mesh.size(mesh_dim))
            mine = int(mesh.get_local_rank(mesh_dim))
        except Exception:                                          # noqa: BLE001
            return None
        chunk = -(-shape[0] // parts)
        start = min(shape[0], chunk * mine)
        if tuple(local.shape) != (min(chunk, shape[0] - start),) + shape[1:]:
            return None
        if offset_rows:
            return None                            # split twice: not a case we know
        offset_rows = start
    row = 1
    for dim in shape[1:]:
        row *= dim
    if not placements or all(getattr(p, "dim", None) is None for p in placements):
        if tuple(local.shape) != shape:
            return None
    return local, offset_rows * row


def copy_touched(update: RoundUpdate, key: str, source: torch.Tensor,
                 target: torch.Tensor, *, offset: int = 0) -> int:
    """Bring `target` up to date with `source` at the entries `update` wrote.

    `source` is the flat float32 tensor `key` AFTER the round (the site's
    reference copy); `target` is a contiguous tensor on any device and of any
    float dtype holding the elements `offset ... offset + target.numel()` of the
    same tensor as they were BEFORE the round. Values are copied, not recomputed,
    so the result is the reference to the bit (in `target`'s dtype) and applying
    it twice changes nothing. Returns how many entries were written.
    """
    flat = target.reshape(-1)
    if flat.numel() and flat.data_ptr() != target.data_ptr():
        raise ValueError(f"{key!r}: the target must be contiguous")
    end = offset + flat.numel()
    written = 0
    for index in update.touched(key, source.numel()):
        if offset or end < source.numel():
            index = index[(index >= offset) & (index < end)]
        if not index.numel():
            continue
        values = source.index_select(0, index).to(device=flat.device, dtype=flat.dtype)
        local = index - offset if offset else index
        flat.index_copy_(0, local.to(flat.device), values)
        written += int(index.numel())
    return written


def apply_rounds_to_params(
    named_params: Iterable[tuple[str, Any]],
    updates: list[RoundUpdate],
    reference: TensorFile,
) -> tuple[int, list[str]]:
    """Update live parameters in place at the entries `updates` changed.

    Every parameter must hold the reference model from before the first of
    `updates` (in its own dtype); `reference` is the copy after the last. Each rank
    calls this on its own shards: no collective is entered, and nothing is read or
    written beyond the touched entries. Returns (entries written, parameters that
    could not be handled and must be loaded whole by the caller).
    """
    written = 0
    whole: list[str] = []
    for key, param in named_params:
        span = shard_span(param)
        if span is None or key not in reference:
            whole.append(key)
            continue
        local, offset = span
        if not local.is_contiguous():
            whole.append(key)
            continue
        source = reference.get(key, torch.float32).reshape(-1)
        for update in updates:
            written += copy_touched(update, key, source, local, offset=offset)
    return written, whole
