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
import os
import struct
from pathlib import Path
from typing import Any, Iterator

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
        raw = flat.view(torch.uint8).reshape(-1).numpy().data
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
            self.add(key, stored)
            return stored.to(torch.float32)
        t_f32 = tensor.detach().to(torch.float32)
        absmax = float(t_f32.abs().max())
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
    ) -> torch.Tensor:
        """SparseLoCo block-wise Top-k + 2-bit symmetric quantization.

        Partitions the flattened tensor into blocks of `block` (default 256) elements,
        selects the top-`k` (default 8 -> 3.125% density / 96.875% sparsity) elements
        per block by magnitude, encodes intra-block indices as `uint8` (1 byte each)
        and values with 2-bit symmetric Lloyd-style levels `{±lo, ±hi}` (0.25 bytes
        each -> 1.25 bytes/non-zero, ~51x smaller than bf16 at k=8/256).

        Returns the residual error tensor `tensor - reconstructed` on the input device
        for per-replica error feedback (`e_{t+1} = u_t - Q(u_t)`). Tiny 1D tensors
        (`< min_numel`) are stored dense in `fallback_dtype` with zero residual.
        """
        if block <= 0 or block > 256:
            raise ValueError(f"block must be in 1..256 for uint8 indices, got {block}")
        if k <= 0 or k > block:
            raise ValueError(f"k must be in 1..{block}, got {k}")
        if tensor.numel() < min_numel:
            self.add(key, tensor.to(fallback_dtype))
            return torch.zeros_like(tensor, dtype=torch.float32)

        t_f32 = tensor.detach().to(torch.float32)
        orig_shape = list(t_f32.shape)
        orig_numel = t_f32.numel()
        flat = t_f32.reshape(-1)
        pad = (-orig_numel) % block
        if pad:
            flat_padded = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)])
        else:
            flat_padded = flat

        num_blocks = flat_padded.numel() // block
        blocks = flat_padded.view(num_blocks, block)
        abs_blocks = blocks.abs()
        top_mags, top_idx = torch.topk(abs_blocks, k=k, dim=1, largest=True, sorted=False)
        top_vals = torch.gather(blocks, 1, top_idx)

        max_mag = float(top_mags.max())
        code_bytes = (k + 3) // 4
        if max_mag == 0.0:
            lo_val, hi_val = 0.0, 0.0
            packed = torch.zeros((num_blocks, k + code_bytes), dtype=torch.uint8)
            reconstructed = torch.zeros_like(t_f32)
        else:
            mid = top_mags.mean()
            hi_mask = top_mags >= mid
            lo_mask = ~hi_mask
            hi_val = float(top_mags[hi_mask].mean()) if bool(hi_mask.any()) else float(mid)
            lo_val = float(top_mags[lo_mask].mean()) if bool(lo_mask.any()) else hi_val

            sign_pos = top_vals >= 0
            codes = (sign_pos.to(torch.uint8) << 1) | hi_mask.to(torch.uint8)
            # Pack 4 x 2-bit codes per uint8 byte
            if k % 4 != 0:
                codes_pad = torch.cat(
                    [codes, torch.zeros((num_blocks, 4 - (k % 4)), dtype=torch.uint8, device=codes.device)],
                    dim=1,
                )
            else:
                codes_pad = codes
            codes_4 = codes_pad.view(num_blocks, code_bytes, 4)
            packed_codes = (
                codes_4[:, :, 0]
                | (codes_4[:, :, 1] << 2)
                | (codes_4[:, :, 2] << 4)
                | (codes_4[:, :, 3] << 6)
            )
            packed = torch.cat([top_idx.to(torch.uint8), packed_codes], dim=1)

            # Reconstruct dense tensor on-device to compute exact residual for error feedback
            q_mags = torch.where(hi_mask, hi_val, lo_val)
            q_vals = torch.where(sign_pos, q_mags, -q_mags)
            recon_blocks = torch.zeros_like(blocks)
            recon_blocks.scatter_(1, top_idx, q_vals)
            reconstructed = recon_blocks.reshape(-1)[:orig_numel].view(orig_shape)

        # Store packed bytes, keeping entry["shape"] == orig_shape so numel() and
        # GlobalState._check_shapes() see the true parameter shape transparently.
        packed_cpu = packed.detach().to("cpu").contiguous()
        padded_off = _align(self._offset)
        if padded_off > self._offset:
            self._handle.write(b"\0" * (padded_off - self._offset))
            self._offset = padded_off
        raw = packed_cpu.view(torch.uint8).reshape(-1).numpy().data
        nbytes = packed_cpu.numel()
        self._handle.write(raw)
        self._entries[key] = {
            "dtype": "uint8",
            "shape": orig_shape,
            "packed_shape": list(packed_cpu.shape),
            "offsets": [self._offset, self._offset + nbytes],
            "quant": "sparseloco_2bit",
            "block": int(block),
            "k": int(k),
            "lo": lo_val,
            "hi": hi_val,
        }
        self._offset += nbytes
        return t_f32 - reconstructed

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


class TensorFile:
    """Random access to one tensor at a time, by key (reads both v1 and v2).

    Holds an open handle and seeks; nothing is read until `get` is called, so
    opening a 140 GB file is a couple of syscalls.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._handle = self.path.open("rb")
        try:
            prefix = self._handle.read(_HEADER_STRUCT.size)
            if len(prefix) < _HEADER_STRUCT.size:
                raise ValueError(f"{path} is too short to be a {MAGIC}/{MAGIC_V2} file")

            if prefix == _V2_SENTINEL:
                file_size = os.fstat(self._handle.fileno()).st_size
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
                header = json.loads(self._handle.read(length))
                if header.get("format") != MAGIC_V2:
                    raise ValueError(
                        f"{path}: format {header.get('format')!r}, expected {MAGIC_V2!r}"
                    )
                self.meta: dict[str, Any] = header.get("meta", {})
                self._entries: dict[str, dict[str, Any]] = header["tensors"]
                self._data_start = len(_V2_SENTINEL)
            else:
                (length,) = _HEADER_STRUCT.unpack(prefix)
                if length <= 0 or length > (64 << 20):
                    raise ValueError(f"{path}: implausible header length {length}")
                header = json.loads(self._handle.read(length))
                if header.get("format") != MAGIC:
                    raise ValueError(
                        f"{path}: format {header.get('format')!r}, expected {MAGIC!r}"
                    )
                self.meta = header.get("meta", {})
                self._entries = header["tensors"]
                self._data_start = _HEADER_STRUCT.size + length
        except BaseException:
            self._handle.close()
            raise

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
        start, end = entry["offsets"]
        nbytes = end - start
        self._handle.seek(self._data_start + start)
        # Read straight into a writable bytearray (single copy instead of bytes -> bytearray)
        # so torch.frombuffer yields a writable tensor without warning on in-place ops.
        buf = bytearray(nbytes)
        got = self._handle.readinto(buf)
        if got != nbytes:
            raise ValueError(
                f"{self.path}: truncated at {key!r} -- wanted {nbytes} bytes, "
                f"got {got}"
            )
        source = DTYPES[entry["dtype"]]
        quant = entry.get("quant")
        if quant == "sparseloco_2bit":
            packed = torch.frombuffer(buf, dtype=torch.uint8).reshape(entry["packed_shape"])
            block = int(entry["block"])
            k = int(entry["k"])
            lo_val = float(entry["lo"])
            hi_val = float(entry["hi"])
            orig_shape = entry["shape"]
            orig_numel = 1
            for d in orig_shape:
                orig_numel *= d
            out_dtype = dtype if dtype is not None else torch.float32
            if lo_val == 0.0 and hi_val == 0.0:
                return torch.zeros(orig_shape, dtype=out_dtype)
            num_blocks = packed.shape[0]
            idx = packed[:, :k].to(torch.int64)
            p_codes = packed[:, k:]
            c0 = p_codes & 0x03
            c1 = (p_codes >> 2) & 0x03
            c2 = (p_codes >> 4) & 0x03
            c3 = (p_codes >> 6) & 0x03
            codes = torch.stack([c0, c1, c2, c3], dim=2).reshape(num_blocks, -1)[:, :k]
            sign_pos = (codes & 0x02) != 0
            hi_mask = (codes & 0x01) != 0
            q_mags = torch.where(hi_mask, hi_val, lo_val)
            q_vals = torch.where(sign_pos, q_mags, -q_mags)
            dense = torch.zeros((num_blocks, block), dtype=torch.float32)
            dense.scatter_(1, idx, q_vals)
            out = dense.reshape(-1)[:orig_numel].reshape(orig_shape)
            return out if out_dtype == torch.float32 else out.to(out_dtype)

        tensor = torch.frombuffer(buf, dtype=source).reshape(entry["shape"])
        if quant == "int8_sym":
            scale = float(entry["scale"])
            out_dtype = dtype if dtype is not None else torch.float32
            return tensor.to(torch.float32).mul_(scale).to(out_dtype)
        return tensor if dtype is None or dtype == source else tensor.to(dtype)

    def items(self, dtype: torch.dtype | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        for key in self._entries:
            yield key, self.get(key, dtype)

    def state_dict(self, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        """Everything at once. Only for models small enough to fit -- the point of
        this module is that the merge path never needs to call it."""
        return dict(self.items(dtype))

    def close(self) -> None:
        self._handle.close()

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
