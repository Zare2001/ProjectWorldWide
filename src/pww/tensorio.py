"""A tensor file you can read and write one tensor at a time.

Used by both sides of the out-of-band weight exchange: clusters write parameter
deltas with `TensorWriter`, the central node merges them with `TensorFile` without
ever holding a whole model in memory.

Why not safetensors
-------------------
The format below is deliberately the same *shape* as safetensors -- length-prefixed
JSON header, then packed tensor data -- because that layout is exactly right for
this job. What safetensors' Python API lacks is an **incremental writer**:
`save_file` takes a complete dict, so producing a 140 GB file means holding 140 GB
in RAM. Reading is lazy, writing is not.

Since the writing side is the constraint (a cluster gathers weights it already has,
but the central node has to *build* a new global model), a format with a streaming
writer is the requirement, and it costs ~150 lines.

Why not torch.save / DCP
------------------------
`torch.save` is all-or-nothing in both directions. DCP does support per-tensor
access, but it writes a directory of files and expects a distributed context; this
has to be a single blob that one HTTP PUT can carry and one `os.replace` can make
atomic.

Layout
------
    [8 bytes  little-endian uint64  header length N]
    [N bytes  UTF-8 JSON header]
    [packed tensor data, in header order, each aligned to 64 bytes]

Every tensor is stored as raw bytes with its dtype recorded, so bfloat16
round-trips exactly. That matters because numpy has no bfloat16: anything that goes
through a numpy dtype has to detour via float32 or float16, and this path
deliberately does not.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
from pathlib import Path
from typing import Any, Iterator, NamedTuple

import torch

MAGIC = "pww-tensors-v1"
MAGIC_V2 = "pww-tensors-v2"
_V2_SENTINEL = b"PWWTSV2\0"
ALIGN = 64
_HEADER_STRUCT = struct.Struct("<Q")

# Dtypes are recorded by name rather than by torch object so a file written by one
# torch version is readable by another.
DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
DTYPE_NAMES = {value: key for key, value in DTYPES.items()}


def dtype_name(dtype: torch.dtype) -> str:
    try:
        return DTYPE_NAMES[dtype]
    except KeyError:
        raise ValueError(
            f"dtype {dtype} is not supported by {MAGIC_V2}; supported: {sorted(DTYPES)}"
        ) from None


def _align(offset: int) -> int:
    remainder = offset % ALIGN
    return offset if remainder == 0 else offset + (ALIGN - remainder)


class TensorWriter:
    """Append tensors one at a time in a zero-copy footer-indexed format (v2).

    Layout (pww-tensors-v2):
        [8 bytes   magic header b"PWWTSV2\\0"]
        [packed tensor data, each aligned to 64 bytes]
        [N bytes   UTF-8 JSON footer {"format": "pww-tensors-v2", "meta": ..., "tensors": ...}]
        [8 bytes   little-endian uint64 footer length N]
        [8 bytes   magic trailer b"PWWTSV2\\0"]

    Writing the index as a footer eliminates the v1 staging-to-final full-file copy,
    halving disk write amplification and peak temporary disk usage on both clusters
    and the central VM. `TensorFile` reads both v1 and v2 transparently.

    Use as a context manager so a failed write leaves nothing behind.
    """

    def __init__(self, path: str | os.PathLike[str], meta: dict[str, Any] | None = None):
        self.path = Path(path)
        self.meta = dict(meta or {})
        self._staging_path = self.path.with_suffix(self.path.suffix + ".tmp")
        self._handle = self._staging_path.open("wb")
        self._handle.write(_V2_SENTINEL)
        self._entries: dict[str, dict[str, Any]] = {}
        self._offset = 0
        self._closed = False

    def add(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("writer is closed")
        if key in self._entries:
            raise ValueError(f"duplicate key {key!r}")

        padded = _align(self._offset)
        if padded > self._offset:
            self._handle.write(b"\0" * (padded - self._offset))
            self._offset = padded

        # .contiguous() first: a non-contiguous view's raw bytes are not the
        # logical tensor, so viewing as uint8 without it silently writes garbage.
        flat = tensor.detach().to("cpu").contiguous()
        # reshape before the byte view: a 0-d tensor cannot be viewed as bytes directly.
        raw = flat.reshape(-1).view(torch.uint8).numpy().data
        nbytes = flat.numel() * flat.element_size()
        self._handle.write(raw)
        entry: dict[str, Any] = {
            "dtype": dtype_name(flat.dtype),
            "shape": list(flat.shape),
            "offsets": [self._offset, self._offset + nbytes],
        }
        if extra:
            entry.update(extra)
        self._entries[key] = entry
        self._offset += nbytes

    def add_quantized_int8(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        min_numel: int = 1024,
        fallback_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        """Store a tensor using per-tensor symmetric int8 quantization. Returns the
        tensor as a reader will get it back (float32).

        Small 1D tensors (e.g. RMSNorm weights/biases below `min_numel`) are stored
        unquantized in `fallback_dtype` so scale-sensitive layers lose zero precision
        at negligible byte cost. `TensorFile.get()` dequantizes transparently.
        """
        if tensor.numel() < min_numel:
            stored = tensor.to(fallback_dtype)
            if not bool(torch.isfinite(stored).all()):
                raise ValueError(f"tensor {key!r} has non-finite values; not encoded")
            self.add(key, stored)
            return stored.to(torch.float32)
        t_f32 = tensor.detach().to(torch.float32)
        absmax = float(t_f32.abs().max())
        # max() propagates NaN and is +inf for an infinity, so one comparison covers
        # both. A NaN used to fail `absmax > 0.0` and fall into the all-zero branch
        # below: a diverged tensor was written as "no change" and merged, and an
        # infinity produced scale = inf, which decodes to NaN on the other side.
        if not math.isfinite(absmax):
            raise ValueError(f"tensor {key!r} has non-finite values; not encoded")
        if absmax > 0.0:
            scale = absmax / 127.0
            quantized = torch.clamp(torch.round(t_f32 / scale), -127, 127).to(torch.int8)
        else:
            scale = 1.0
            quantized = torch.zeros_like(t_f32, dtype=torch.int8)
        self.add(key, quantized, extra={"quant": "int8_sym", "scale": scale})
        # What `TensorFile.get` will hand a reader, computed the same way, so a
        # writer can know exactly what the other side reconstructs.
        return quantized.to(torch.float32).mul_(scale)

    def add_sparseloco_2bit(
        self,
        key: str,
        tensor: torch.Tensor,
        *,
        block: int = 256,
        k: int = 8,
        min_numel: int = 1024,
        fallback_dtype: torch.dtype = torch.bfloat16,
        inplace: bool = False,
        chunk_numel: int = 1 << 22,
        dense_1d: bool = True,
    ) -> torch.Tensor:
        """SparseLoCo block-wise Top-k + 2-bit symmetric quantization.

        Partitions the flattened tensor into blocks of `block` (default 256) elements,
        selects the top-`k` (default 8 -> 3.125% density / 96.875% sparsity) elements
        per block by magnitude, encodes intra-block indices as `uint8` (1 byte each)
        and values with 2-bit symmetric Lloyd-style levels `{±lo, ±hi}` (0.25 bytes
        each -> 1.25 bytes/non-zero, ~51x smaller than bf16 at k=8/256).

        Returns the float32 residual `tensor - reconstructed` on the input device for
        per-replica error feedback (`e_{t+1} = u_t - Q(u_t)`), where `reconstructed`
        is exactly what `TensorFile.get` hands a reader.

        Stored dense in `fallback_dtype` instead: tensors below `min_numel`, with
        zero residual, and (`dense_1d`) every 1-d tensor whatever its size. A norm
        gain or bias is scale-sensitive and costs nothing to send whole; at d_model
        >= `min_numel` the size test alone no longer keeps it out of the sparse path.
        For those the residual returned is the `fallback_dtype` rounding error, so
        `decoded + residual` is the input for every tensor at or above `min_numel`,
        as it was when they were sparse.

        Memory: the tensor is walked in chunks of about `chunk_numel` elements, so the
        temporaries (|x|, top-k outputs, codes) are bounded by the chunk and do not
        grow with the tensor. What does grow with it is the selected values and
        indices kept between the two passes (5 bytes per selected element, numel *
        k / block * 5 -- 4% of the float32 tensor at 8/256) and the residual itself.
        With `inplace=True` and a contiguous float32 input the residual is written
        into the input's own storage and returned, so no full-size copy is made at
        all; the caller must not use `tensor` for anything else afterwards.

        A non-finite input raises ValueError before a byte is written or the input is
        touched: NaN sorts above every number in top-k, so it would be selected,
        turn `lo`/`hi` into NaN and leave NaN in the residual -- and a residual is
        carried into every later round.
        """
        if self._closed:
            raise RuntimeError("writer is closed")
        if key in self._entries:
            raise ValueError(f"duplicate key {key!r}")
        if block <= 0 or block > 256:
            raise ValueError(f"block must be in 1..256 for uint8 indices, got {block}")
        if k <= 0 or k > block:
            raise ValueError(f"k must be in 1..{block}, got {k}")

        source = tensor.detach()
        orig_shape = list(source.shape)
        orig_numel = source.numel()
        if orig_numel == 0 or orig_numel < min_numel or (dense_1d and source.ndim <= 1):
            stored = source.to(fallback_dtype)
            residual = source.to(torch.float32) - stored.to(torch.float32)
            # Catches a non-finite input (nan - nan, inf - inf) and a finite one that
            # rounds to inf in `fallback_dtype` alike.
            if not bool(torch.isfinite(residual).all()):
                raise ValueError(f"tensor {key!r} has non-finite values; not encoded")
            self.add(key, stored)
            return residual if orig_numel >= min_numel else torch.zeros_like(residual)

        if inplace and source.dtype == torch.float32 and source.is_contiguous():
            work = source
        else:
            # The one full-size copy: it becomes the residual. Built with copy_ so it
            # is contiguous whatever the input's strides or dtype were.
            work = torch.empty(orig_shape, dtype=torch.float32, device=source.device)
            work.copy_(source)
        flat = work.view(-1)
        device = flat.device

        full_blocks = orig_numel // block
        tail = orig_numel - full_blocks * block
        num_blocks = full_blocks + (1 if tail else 0)
        rows_per_chunk = max(1, int(chunk_numel) // block)
        code_bytes = (k + 3) // 4

        tail_rows: torch.Tensor | None = None
        if tail:
            # Only the last, short block is ever padded -- not the whole tensor.
            tail_rows = torch.zeros((1, block), dtype=torch.float32, device=device)
            tail_rows[0, :tail] = flat[full_blocks * block:]

        def chunk_rows(start: int, stop: int) -> torch.Tensor:
            if start >= full_blocks:
                assert tail_rows is not None
                return tail_rows
            return flat[start * block: stop * block].view(stop - start, block)

        # The tail block is its own chunk so every chunk is a plain view or the pad.
        bounds = [
            (start, min(start + rows_per_chunk, full_blocks))
            for start in range(0, full_blocks, rows_per_chunk)
        ]
        if tail:
            bounds.append((full_blocks, num_blocks))

        # Pass 1: select. `lo`/`hi` are per tensor, so every block's selection has to
        # be known before a single code can be written; the selected values are kept
        # (numel * k / block of them) rather than running top-k twice.
        top_vals = torch.empty((num_blocks, k), dtype=torch.float32, device=device)
        top_idx = torch.empty((num_blocks, k), dtype=torch.uint8, device=device)
        for start, stop in bounds:
            rows = chunk_rows(start, stop)
            mags = rows.abs()
            # A sum is one cheap reduction and propagates nan and inf; the exact test
            # only runs when it trips, which also covers a finite sum overflowing.
            if not bool(torch.isfinite(mags.sum())) and not bool(torch.isfinite(mags).all()):
                raise ValueError(f"tensor {key!r} has non-finite values; not encoded")
            idx = torch.topk(mags, k=k, dim=1, largest=True, sorted=False).indices
            del mags
            top_vals[start:stop] = torch.gather(rows, 1, idx)
            top_idx[start:stop] = idx.to(torch.uint8)

        top_mags = top_vals.abs()
        max_mag = float(top_mags.max())

        def mean_where(mask: torch.Tensor) -> float | None:
            # A masked sum, not top_mags[mask].mean(): boolean indexing compacts the
            # selection into a new tensor first, which costs more than the reduction.
            count = int(mask.sum())
            if count == 0:
                return None
            return float(torch.where(mask, top_mags, 0.0).sum()) / count

        def squared_error(mask: torch.Tensor, above: float, below: float) -> float:
            return float((top_mags - torch.where(mask, above, below)).square_().sum())

        if max_mag == 0.0:
            lo_val, hi_val, mid = 0.0, 0.0, 0.0
        else:
            mid = float(top_mags.mean())
            hi_mask = top_mags >= mid
            hi_val = mean_where(hi_mask)
            lo_val = mean_where(~hi_mask)
            if hi_val is None:
                hi_val = mid
            if lo_val is None:
                lo_val = hi_val
            two_level_err = squared_error(hi_mask, hi_val, lo_val)
            del hi_mask

            # The alternative the format already allows: lo == 0. A selected entry
            # then decodes to either ±hi or nothing at all. Every block must name k
            # entries, and with one `lo` for the whole tensor a block whose own top-k
            # are far below it (a frozen or rarely-updated row beside busy ones) is
            # sent ±lo regardless -- an update many times larger than the real one,
            # every round. With lo == 0 those entries are simply not sent and stay in
            # the residual. Taken only when it reconstructs this tensor's selected
            # values with less squared error than the two-level code does, so an
            # evenly scaled tensor is encoded exactly as before.
            level = hi_val
            for _ in range(4):
                refined = mean_where(top_mags >= level / 2)
                if refined is None:
                    break
                level = refined
            one_level_err = squared_error(top_mags >= level / 2, level, 0.0)
            if level > 0.0 and one_level_err < two_level_err:
                lo_val, hi_val, mid = 0.0, level, level / 2
        del top_mags

        # Pass 2: code, write, and turn the selected entries into their residual.
        # Store packed bytes, keeping entry["shape"] == orig_shape so numel() and
        # GlobalState._check_shapes() see the true parameter shape transparently.
        padded_off = _align(self._offset)
        if padded_off > self._offset:
            self._handle.write(b"\0" * (padded_off - self._offset))
            self._offset = padded_off
        nbytes = 0
        for start, stop in bounds:
            count = stop - start
            if max_mag == 0.0:
                # An all-zero tensor decodes to zeros from lo == hi == 0 alone; the
                # residual is the (zero) input as it stands.
                packed = torch.zeros((count, k + code_bytes), dtype=torch.uint8)
            else:
                vals = top_vals[start:stop]
                idx8 = top_idx[start:stop]
                hi_sel = vals.abs() >= mid
                sign_pos = vals >= 0
                codes = (sign_pos.to(torch.uint8) << 1) | hi_sel.to(torch.uint8)
                # Pack 4 x 2-bit codes per uint8 byte
                if k % 4 != 0:
                    codes = torch.cat(
                        [codes, torch.zeros((count, 4 - (k % 4)), dtype=torch.uint8, device=device)],
                        dim=1,
                    )
                codes_4 = codes.view(count, code_bytes, 4)
                packed_codes = (
                    codes_4[:, :, 0]
                    | (codes_4[:, :, 1] << 2)
                    | (codes_4[:, :, 2] << 4)
                    | (codes_4[:, :, 3] << 6)
                )
                packed = torch.cat([idx8, packed_codes], dim=1)

                # Unselected entries are their own residual already; only the k
                # selected per block change, to (value - what the reader decodes).
                q_mags = torch.where(hi_sel, hi_val, lo_val)
                q_vals = torch.where(sign_pos, q_mags, -q_mags)
                rows = chunk_rows(start, stop)
                rows.scatter_(1, idx8.to(torch.int64), vals - q_vals)
            packed_cpu = packed.to("cpu").contiguous()
            self._handle.write(packed_cpu.view(-1).numpy().data)
            nbytes += packed_cpu.numel()
        if tail_rows is not None:
            flat[full_blocks * block:] = tail_rows[0, :tail]

        self._entries[key] = {
            "dtype": "uint8",
            "shape": orig_shape,
            "packed_shape": [num_blocks, k + code_bytes],
            "offsets": [self._offset, self._offset + nbytes],
            "quant": "sparseloco_2bit",
            "block": int(block),
            "k": int(k),
            "lo": lo_val,
            "hi": hi_val,
        }
        self._offset += nbytes
        return work

    def close(self) -> Path:
        if self._closed:
            return self.path
        footer = json.dumps(
            {"format": MAGIC_V2, "meta": self.meta, "tensors": self._entries},
            separators=(",", ":"),
        ).encode()
        self._handle.write(footer)
        self._handle.write(_HEADER_STRUCT.pack(len(footer)))
        self._handle.write(_V2_SENTINEL)
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        os.replace(self._staging_path, self.path)
        self._closed = True
        return self.path

    def abort(self) -> None:
        if self._closed:
            return
        try:
            self._handle.close()
        finally:
            self._staging_path.unlink(missing_ok=True)
            self.path.with_suffix(self.path.suffix + ".data").unlink(missing_ok=True)
            self._closed = True

    def __enter__(self) -> "TensorWriter":
        return self

    def __exit__(self, exc_type, *_: Any) -> None:
        if exc_type is None:
            try:
                self.close()
            except BaseException:
                self.abort()
                raise
        else:
            self.abort()


class SparseSpec(NamedTuple):
    """The validated description of one `sparseloco_2bit` tensor."""

    numel: int          # elements of the dense tensor
    block: int          # elements per block (1..256)
    k: int              # entries kept per block (1..block)
    blocks: int         # ceil(numel / block): rows of the packed array
    row_bytes: int      # k index bytes + ceil(k / 4) code bytes
    lo: float           # magnitude of a low code, >= 0
    hi: float           # magnitude of a high code, >= 0

    @property
    def nnz(self) -> int:
        """Entries stored, counting any that fall in the padding of the last block."""
        return self.blocks * self.k


# Blocks decoded per step by the sparse accessors: 2^16 blocks of 256 are 16.8M
# elements, and the working set (indices as int64, values as float32) is ~8 MiB at
# k=8 whatever the size of the tensor.
SPARSE_CHUNK_BLOCKS = 1 << 16
_FLOAT32_MAX = float(torch.finfo(torch.float32).max)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_entry(key: Any, entry: Any, data_bytes: int) -> SparseSpec | None:
    """Raise ValueError unless `entry` describes bytes this file really holds.

    The index is the part of a file a reader trusts before it reads anything: the
    offsets size the buffers, the shape sizes the result. A file from another
    machine can claim anything there, so every field is checked against the others
    and against the size of the file before a single allocation is made from it.
    Returns the sparse description for a `sparseloco_2bit` entry, None otherwise.
    """
    if not isinstance(key, str):
        raise ValueError(f"tensor name {key!r} is not a string")
    if not isinstance(entry, dict):
        raise ValueError(f"entry of {key!r} is not an object")
    dtype = entry.get("dtype")
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError(f"{key!r}: unknown dtype {dtype!r}")
    shape = entry.get("shape")
    if not isinstance(shape, list) or not all(_is_int(d) and d >= 0 for d in shape):
        raise ValueError(f"{key!r}: shape {shape!r} is not a list of sizes")
    numel = 1
    for dim in shape:
        numel *= dim
    offsets = entry.get("offsets")
    if (not isinstance(offsets, list) or len(offsets) != 2
            or not all(_is_int(o) for o in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= data_bytes):
        raise ValueError(
            f"{key!r}: offsets {offsets!r} are not inside the {data_bytes} bytes of "
            f"tensor data in the file")
    nbytes = offsets[1] - offsets[0]
    quant = entry.get("quant")

    if quant == "sparseloco_2bit":
        block, k = entry.get("block"), entry.get("k")
        if not _is_int(block) or not 1 <= block <= 256:
            raise ValueError(f"{key!r}: sparseloco block {block!r} is not in 1..256")
        if not _is_int(k) or not 1 <= k <= block:
            raise ValueError(f"{key!r}: sparseloco k {k!r} is not in 1..{block}")
        if dtype != "uint8":
            raise ValueError(f"{key!r}: sparseloco data must be uint8, not {dtype}")
        blocks = -(-numel // block)
        row_bytes = k + (k + 3) // 4
        if entry.get("packed_shape") != [blocks, row_bytes]:
            raise ValueError(
                f"{key!r}: packed_shape {entry.get('packed_shape')!r} does not match "
                f"shape {shape} at block={block}, k={k} (expected "
                f"{[blocks, row_bytes]})")
        if nbytes != blocks * row_bytes:
            raise ValueError(
                f"{key!r}: {nbytes} bytes stored, {blocks * row_bytes} needed for "
                f"{blocks} blocks of {row_bytes} bytes")
        lo, hi = entry.get("lo"), entry.get("hi")
        for name, level in (("lo", lo), ("hi", hi)):
            # Finite as a float32, which is what it is decoded to.
            if not _is_real(level) or not 0 <= level <= _FLOAT32_MAX:
                raise ValueError(
                    f"{key!r}: sparseloco {name} {level!r} is not a finite magnitude")
        return SparseSpec(numel, block, k, blocks, row_bytes, float(lo), float(hi))

    if nbytes != numel * DTYPES[dtype].itemsize:
        raise ValueError(
            f"{key!r}: {nbytes} bytes stored for shape {shape} of {dtype}, which "
            f"takes {numel * DTYPES[dtype].itemsize}")
    if quant == "int8_sym":
        scale = entry.get("scale")
        if not _is_real(scale) or not math.isfinite(scale) or scale < 0:
            raise ValueError(f"{key!r}: int8 scale {scale!r} is not a finite step")
    return None


def _code_table(lo: float, hi: float) -> torch.Tensor:
    """The four values of each possible code byte: 256 x 4 float32.

    A 2-bit code is (sign << 1) | magnitude, four to a byte, lowest bits first.
    """
    levels = torch.tensor([-lo, -hi, lo, hi], dtype=torch.float32)
    byte = torch.arange(256, dtype=torch.int64)
    return torch.stack([levels[(byte >> shift) & 3] for shift in (0, 2, 4, 6)], dim=1)


class TensorFile:
    """Random access to one tensor at a time, by key (reads both v1 and v2).

    Holds an open handle; nothing is read until `get` is called, so opening a
    140 GB file is a couple of syscalls.

    The index is validated when the file is opened (`_check_entry`): a file whose
    offsets, shapes or encoding parameters do not agree with each other or with
    the size of the file raises ValueError here, before anything is allocated from
    them. Tensor data is read with positioned reads, so one open file can be read
    from several threads at once.

    `direct=True` reads large tensors past the page cache (O_DIRECT), for files
    that are not in it and too big to be worth putting there: a cold buffered
    read is paced by the cache, a direct one by the disk. Where the volume has no
    O_DIRECT the flag is ignored.
    """

    # Below this a direct read is not worth its aligned buffer.
    _DIRECT_MIN_BYTES = 1 << 20
    _DIRECT_BLOCK = 4096

    def __init__(self, path: str | os.PathLike[str], *, direct: bool = False):
        self.path = Path(path)
        self._handle = self.path.open("rb")
        self._sparse: dict[str, SparseSpec] = {}
        self._direct_fd: int | None = None
        if direct:
            try:
                self._direct_fd = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
            except (OSError, AttributeError):
                self._direct_fd = None
        try:
            file_size = os.fstat(self._handle.fileno()).st_size
            prefix = self._handle.read(_HEADER_STRUCT.size)
            if len(prefix) < _HEADER_STRUCT.size:
                raise ValueError(f"{path} is too short to be a {MAGIC}/{MAGIC_V2} file")

            if prefix == _V2_SENTINEL:
                trailer_size = _HEADER_STRUCT.size + len(_V2_SENTINEL)
                if file_size < len(_V2_SENTINEL) + trailer_size:
                    raise ValueError(f"{path} is too short to be a {MAGIC_V2} file")
                self._handle.seek(file_size - trailer_size)
                raw_len = self._handle.read(_HEADER_STRUCT.size)
                sentinel = self._handle.read(len(_V2_SENTINEL))
                if sentinel != _V2_SENTINEL:
                    raise ValueError(f"{path}: corrupt or truncated {MAGIC_V2} trailer")
                (length,) = _HEADER_STRUCT.unpack(raw_len)
                if length <= 0 or length > (64 << 20) or length > file_size - len(_V2_SENTINEL) - trailer_size:
                    raise ValueError(f"{path}: implausible footer length {length}")
                self._handle.seek(file_size - trailer_size - length)
                header = self._parse_index(self._handle.read(length), MAGIC_V2)
                self._data_start = len(_V2_SENTINEL)
                data_bytes = file_size - self._data_start - trailer_size - length
            else:
                (length,) = _HEADER_STRUCT.unpack(prefix)
                if length <= 0 or length > (64 << 20):
                    raise ValueError(f"{path}: implausible header length {length}")
                header = self._parse_index(self._handle.read(length), MAGIC)
                self._data_start = _HEADER_STRUCT.size + length
                data_bytes = file_size - self._data_start
            self.meta: dict[str, Any] = header.get("meta", {})
            self._entries: dict[str, dict[str, Any]] = header["tensors"]
            try:
                for key, entry in self._entries.items():
                    sparse = _check_entry(key, entry, data_bytes)
                    if sparse is not None:
                        self._sparse[key] = sparse
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from None
        except BaseException:
            self.close()
            raise

    def _parse_index(self, raw: bytes, magic: str) -> dict[str, Any]:
        try:
            header = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            # UnicodeDecodeError and JSONDecodeError are both ValueError.
            raise ValueError(
                f"{self.path}: unreadable index ({type(exc).__name__})") from None
        if not isinstance(header, dict) or header.get("format") != magic:
            found = header.get("format") if isinstance(header, dict) else type(header).__name__
            raise ValueError(f"{self.path}: format {found!r}, expected {magic!r}")
        if not isinstance(header.get("tensors"), dict) \
                or not isinstance(header.get("meta", {}), dict):
            raise ValueError(f"{self.path}: index has no table of tensors")
        return header

    def _read_into(self, buf: bytearray | memoryview, offset: int, what: str) -> None:
        """Fill `buf` from `offset` bytes into the tensor data, or raise ValueError.

        Positioned reads: no shared file position, so concurrent readers of one
        handle do not disturb each other, and a single read call is allowed to
        return less than was asked for (Linux caps one at 2 GiB).
        """
        view = memoryview(buf)
        fd = self._handle.fileno()
        position = self._data_start + offset
        done = 0
        while done < len(view):
            got = os.preadv(fd, [view[done:]], position + done)
            if got <= 0:
                raise ValueError(
                    f"{self.path}: truncated at {what!r} -- wanted {len(view)} bytes, "
                    f"got {done}"
                )
            done += got

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def spec(self, key: str) -> dict[str, Any]:
        return self._entries[key]

    def numel(self) -> int:
        total = 0
        for entry in self._entries.values():
            count = 1
            for dim in entry["shape"]:
                count *= dim
            total += count
        return total

    def largest_bytes(self) -> int:
        """Biggest single tensor. Sets the memory floor for a streaming merge."""
        return max(
            (entry["offsets"][1] - entry["offsets"][0] for entry in self._entries.values()),
            default=0,
        )

    def get(self, key: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"{self.path}: no tensor {key!r}")
        quant = entry.get("quant")
        if quant == "sparseloco_2bit":
            out_dtype = dtype if dtype is not None else torch.float32
            out = torch.zeros(entry["shape"], dtype=torch.float32)
            self.add_sparse_into(key, out)
            return out if out_dtype == torch.float32 else out.to(out_dtype)

        tensor = self.read_raw(key)
        if quant == "int8_sym":
            scale = float(entry["scale"])
            out_dtype = dtype if dtype is not None else torch.float32
            return tensor.to(torch.float32).mul_(scale).to(out_dtype)
        return tensor if dtype is None or dtype == tensor.dtype else tensor.to(dtype)

    def read_raw(self, key: str) -> torch.Tensor:
        """The stored bytes of `key` as a tensor of the stored dtype, undecoded.

        For a plain entry that is the tensor; for `int8_sym` the int8 codes (multiply
        by `spec(key)["scale"]`); for `sparseloco_2bit` the packed rows, uint8 of
        shape `[blocks, k + ceil(k / 4)]`. A fresh writable tensor each call.
        """
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"{self.path}: no tensor {key!r}")
        start, end = entry["offsets"]
        shape = entry.get("packed_shape") if key in self._sparse else entry["shape"]
        dtype = DTYPES[entry["dtype"]]
        if end == start:
            return torch.empty(shape, dtype=dtype)
        if self._direct_fd is not None and end - start >= self._DIRECT_MIN_BYTES:
            return self._read_direct(start, end - start, dtype, key).reshape(shape)
        # A writable bytearray, so torch.frombuffer yields a tensor that in-place
        # ops can use without a copy.
        buf = bytearray(end - start)
        self._read_into(buf, start, key)
        return torch.frombuffer(buf, dtype=dtype).reshape(shape)

    def _read_direct(self, offset: int, nbytes: int, dtype: torch.dtype,
                     what: str) -> torch.Tensor:
        """`nbytes` of tensor data read with O_DIRECT, as a flat tensor.

        The read covers whole device blocks around the data, into page-aligned
        memory that then IS the tensor's storage: no copy is made.
        """
        block = self._DIRECT_BLOCK
        begin = self._data_start + offset
        first = begin - begin % block
        skew = begin - first
        wanted = skew + nbytes
        buffer = mmap.mmap(-1, -(-wanted // block) * block)
        view = memoryview(buffer)
        done = 0
        try:
            while done < wanted:
                got = os.preadv(self._direct_fd, [view[done:]], first + done)
                if got <= 0:
                    raise ValueError(
                        f"{self.path}: truncated at {what!r} -- wanted {nbytes} "
                        f"bytes, got {max(0, done - skew)}")
                done += got
        finally:
            view.release()
        return torch.frombuffer(buffer, dtype=dtype, offset=skew,
                                count=nbytes // dtype.itemsize)

    # --- sparse access ----------------------------------------------------

    def is_sparse(self, key: str) -> bool:
        """Whether `key` is stored as `sparseloco_2bit` (block top-k, 2-bit values)."""
        return key in self._sparse

    def sparse_spec(self, key: str) -> SparseSpec:
        """Block size, k, levels and counts of a sparse tensor; KeyError if dense."""
        try:
            return self._sparse[key]
        except KeyError:
            raise KeyError(f"{self.path}: {key!r} is not a sparse tensor") from None

    def _sparse_rows(self, key: str, max_blocks: int) -> Iterator[tuple[int, torch.Tensor]]:
        """(first block, packed rows) in runs of at most `max_blocks` blocks."""
        spec = self.sparse_spec(key)
        start = self._entries[key]["offsets"][0]
        step = max(1, int(max_blocks))
        for first in range(0, spec.blocks, step):
            count = min(step, spec.blocks - first)
            buf = bytearray(count * spec.row_bytes)
            self._read_into(buf, start + first * spec.row_bytes, key)
            rows = torch.frombuffer(buf, dtype=torch.uint8).view(count, spec.row_bytes)
            if spec.block < 256 and int(rows[:, :spec.k].max()) >= spec.block:
                raise ValueError(
                    f"{self.path}: {key!r} has an index outside its block of "
                    f"{spec.block}")
            yield first, rows

    @staticmethod
    def _sparse_values(rows: torch.Tensor, spec: SparseSpec, table: torch.Tensor) -> torch.Tensor:
        """The decoded values of packed rows: float32 `[rows, k]`."""
        codes = rows[:, spec.k:].to(torch.int64)
        return table[codes].view(rows.shape[0], -1)[:, :spec.k]

    def sparse_chunks(
        self, key: str, *, max_blocks: int = SPARSE_CHUNK_BLOCKS,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """The non-zeros of a sparse tensor as `(indices, values)` pairs.

        `indices` is int64, positions in the flattened tensor, ascending by block
        (unordered within one); `values` is float32, the same length. Each pair
        covers at most `max_blocks` blocks, so no more than `max_blocks * k`
        entries are held at once whatever the size of the tensor. Summing
        `values` at `indices` into zeros reproduces `get(key)`.

        Entries a writer placed in the zero padding of a last, short block (it
        happens when that block has fewer than k non-zeros) are left out, and an
        all-zero tensor (`lo == hi == 0`) yields nothing. An index outside its
        block, which no writer produces, raises ValueError.
        """
        spec = self.sparse_spec(key)
        if spec.lo == 0.0 and spec.hi == 0.0:
            return
        table = _code_table(spec.lo, spec.hi)
        for first, rows in self._sparse_rows(key, max_blocks):
            count = rows.shape[0]
            index = rows[:, :spec.k].to(torch.int64)
            index += torch.arange(first, first + count, dtype=torch.int64).mul_(
                spec.block).unsqueeze(1)
            index = index.reshape(-1)
            values = self._sparse_values(rows, spec, table).reshape(-1)
            if (first + count) * spec.block > spec.numel:
                keep = index < spec.numel
                index, values = index[keep], values[keep]
            yield index, values

    def add_sparse_into(
        self, key: str, out: torch.Tensor, *, alpha: float = 1.0,
        max_blocks: int = SPARSE_CHUNK_BLOCKS,
    ) -> float:
        """`out += alpha * get(key)` without building the dense tensor.

        `out` must be a contiguous float32 tensor with as many elements as the
        stored shape. Only the k entries of each block are touched, and the working
        memory is that of `max_blocks` blocks. Returns the largest magnitude among
        the decoded values (0.0, `lo` or `hi`), which is what `get(key).abs().max()`
        would be.

        Should a block repeat an index -- no writer does that -- the repeats add up
        here, where `get` used to keep one of them.
        """
        spec = self.sparse_spec(key)
        if out.dtype != torch.float32 or not out.is_contiguous() \
                or out.numel() != spec.numel:
            raise ValueError(
                f"{key!r}: needs a contiguous float32 tensor of {spec.numel} elements")
        if spec.lo == 0.0 and spec.hi == 0.0:
            return 0.0
        flat = out.view(-1)
        table = _code_table(spec.lo, spec.hi)
        scaled = table if alpha == 1.0 else table * alpha
        full = spec.numel // spec.block
        seen_hi = False
        for first, rows in self._sparse_rows(key, max_blocks):
            count = rows.shape[0]
            if not seen_hi and spec.hi > spec.lo:
                # A code's low bit selects `hi`: bits 0, 2, 4, 6 of a code byte.
                code_bytes = rows[:, spec.k:]
                if spec.k % 4:
                    used = torch.zeros(code_bytes.shape[1], dtype=torch.uint8)
                    for slot in range(spec.k):
                        used[slot // 4] |= 1 << (2 * (slot % 4))
                    seen_hi = bool((code_bytes & used).any())
                else:
                    seen_hi = bool((code_bytes & 0x55).any())
            values = self._sparse_values(rows, spec, scaled)
            index = rows[:, :spec.k].to(torch.int64)
            whole = min(count, full - first)
            if whole > 0:
                target = flat[first * spec.block:(first + whole) * spec.block]
                target.view(whole, spec.block).scatter_add_(1, index[:whole], values[:whole])
            if whole < count:
                # The last, short block: entries in its padding are not part of
                # the tensor.
                tail = flat[full * spec.block:]
                keep = index[-1] < tail.numel()
                tail.index_add_(0, index[-1][keep], values[-1][keep])
        if spec.hi > spec.lo:
            return spec.hi if seen_hi else spec.lo
        return max(spec.lo, spec.hi)

    def items(self, dtype: torch.dtype | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        for key in self._entries:
            yield key, self.get(key, dtype)

    def state_dict(self, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Everything at once. Only for models small enough to fit -- the point of
        this module is that the merge path never needs to call it."""
        return dict(self.items(dtype))

    def close(self) -> None:
        self._handle.close()
        fd, self._direct_fd = getattr(self, "_direct_fd", None), None
        if fd is not None:
            os.close(fd)

    def __enter__(self) -> "TensorFile":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def write_state_dict(
    path: str | os.PathLike[str],
    state: dict[str, torch.Tensor],
    *,
    meta: dict[str, Any] | None = None,
    dtype: torch.dtype | None = None,
) -> Path:
    """Convenience for the side that already holds a full state dict in memory."""
    with TensorWriter(path, meta=meta) as writer:
        for key in sorted(state):
            tensor = state[key]
            writer.add(key, tensor if dtype is None else tensor.to(dtype))
    return Path(path)


def apply_delta_file(
    base_path: str | os.PathLike[str],
    delta_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    dtype: torch.dtype = torch.bfloat16,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Reconstruct `base + delta` tensor-by-tensor into `out_path` without holding
    the full model in RAM. Dequantizes int8 deltas transparently via `TensorFile.get`."""
    with TensorFile(base_path) as base, TensorFile(delta_path) as delta, TensorWriter(
        out_path, meta=meta or {"kind": "global"}
    ) as writer:
        for key in base.keys:
            w = base.get(key, torch.float32)
            w.add_(delta.get(key, torch.float32))
            writer.add(key, w.to(dtype))
    return Path(out_path)
