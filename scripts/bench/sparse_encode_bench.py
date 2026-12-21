#!/usr/bin/env python3
"""Time and memory of the sparse delta encoder on one device.

Encodes synthetic tensors shaped like the largest parameters of a model with
`TensorWriter.add_sparseloco_2bit` and prints one line per tensor: seconds, seconds per
billion parameters, peak extra device memory, and bytes per parameter on disk. It also
decodes the result on the CPU and checks that `decoded + residual == input` so a device
that encodes wrongly is caught here and not in a training run.

    python3 scripts/bench/sparse_encode_bench.py --device cuda --out $SCRATCH/bench.pww
    python3 scripts/bench/sparse_encode_bench.py --device cpu --threads 4 --shapes 131328x1024

Shapes default to an embedding and an MLP weight at three model sizes (0.6B, 9B, 32B).
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from pww.tensorio import TensorFile, TensorWriter  # noqa: E402

DEFAULT_SHAPES = "131328x1024,1024x3072,152064x4096,4096x16384,152064x5120,5120x20480"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--shapes", default=DEFAULT_SHAPES, help="comma-separated ROWSxCOLS")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=3, help="timed repetitions; the best is reported")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 leaves torch's default)")
    ap.add_argument("--out", default="sparse_encode_bench.pww", help="scratch file, removed afterwards")
    ap.add_argument("--no-check", action="store_true", help="skip the decode-and-compare check")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    on_gpu = device.type == "cuda"
    print(f"torch {torch.__version__} device={device}"
          + (f" ({torch.cuda.get_device_name(device)})" if on_gpu else f" threads={torch.get_num_threads()}"))

    total_s = 0.0
    total_n = 0
    for spec in args.shapes.split(","):
        rows, cols = (int(x) for x in spec.lower().split("x"))
        n = rows * cols
        gen = torch.Generator().manual_seed(0)
        t = torch.empty(rows, cols, dtype=torch.float32).normal_(generator=gen).mul_(1e-3)
        t = t.to(getattr(torch, args.dtype)).to(device)

        best = float("inf")
        peak_extra = 0.0
        size = 0
        residual = None
        for _ in range(max(1, args.repeat)):
            residual = None
            if on_gpu:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                before = torch.cuda.memory_allocated(device)
            else:
                before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            writer = TensorWriter(args.out)
            t0 = time.perf_counter()
            residual = writer.add_sparseloco_2bit("w", t, block=args.block, k=args.k)
            if on_gpu:
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            writer.close()
            if on_gpu:
                extra = torch.cuda.max_memory_allocated(device) - before
            else:
                extra = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 - before
            size = os.path.getsize(args.out)
            best = min(best, dt)
            peak_extra = max(peak_extra, extra)

        status = "unchecked"
        if not args.no_check:
            with TensorFile(args.out) as f:
                decoded = f.get("w", torch.float32)
            err = (decoded + residual.to("cpu", torch.float32) - t.to("cpu", torch.float32)).abs().max()
            scale = t.to("cpu", torch.float32).abs().max()
            status = "ok" if float(err) <= 1e-5 * float(scale) + 1e-12 else f"MISMATCH max_err={float(err):.3e}"
        os.unlink(args.out)
        total_s += best
        total_n += n
        print(f"shape={rows}x{cols} numel={n / 1e6:.0f}M time={best:.3f}s "
              f"s_per_Bparam={best / (n / 1e9):.2f} peak_extra={peak_extra / 2**30:.2f}GiB "
              f"input={t.numel() * t.element_size() / 2**30:.2f}GiB bytes_per_param={size / n:.4f} check={status}")
        del t, residual

    print(f"TOTAL numel={total_n / 1e6:.0f}M time={total_s:.2f}s s_per_Bparam={total_s / (total_n / 1e9):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
