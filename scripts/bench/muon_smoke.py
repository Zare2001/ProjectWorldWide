#!/usr/bin/env python3
"""What one Muon optimizer step costs for Qwen3 0.6B, against one AdamW step.

    PYTHONPATH=src python3 scripts/bench/muon_smoke.py            # on a GPU node
    PYTHONPATH=src python3 scripts/bench/muon_smoke.py --device cpu --layers 2

Pure torch plus src/pww/titan/muon.py -- no torchtitan, no model forward, no data. It
builds tensors with the names and shapes of torchtitan's Qwen3 0.6B parameters
(models/qwen3: dim 1024, 28 layers, 16 heads of 128, 8 KV heads, hidden 3072, tied
embedding), fills in random gradients, and times `optimizer.step()`.

    per layer   attention.wq 2048x1024   wk, wv 1024x1024   wo 1024x2048
                feed_forward.w1, w3 3072x1024   w2 1024x3072
                q_norm, k_norm 128   attention_norm, ffn_norm 1024
    once        tok_embeddings vocab x 1024 (tied to the output head)   norm 1024

(nn.Linear stores (out_features, in_features), so wq is 2048 rows by 1024 columns.)

Run it before a training run, on one GPU of the target node. The number it prints is
the per-rank cost of the optimizer under FSDP as implemented: every rank runs
Newton-Schulz on every full matrix, so the arithmetic per rank is the single-GPU
arithmetic measured here. What it does not include is the all-gather of the update
direction (about 0.9 GB per step in bfloat16 for 0.6B, on the same intra-node links
FSDP already gathers the weights over each forward).

Reports, for bfloat16 and float32: seconds per step (median), the Newton-Schulz share
of it, peak device memory during the step, and bytes of optimizer state.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def load_muon():
    """src/pww/titan/muon.py, without running the package's torchtitan imports when
    torchtitan is not installed (this script must work in a bare torch environment)."""
    try:
        import pww.titan.muon as module
    except ModuleNotFoundError:
        import types

        for name in [m for m in sys.modules if m.startswith("pww.titan")]:
            del sys.modules[name]
        package = types.ModuleType("pww.titan")
        package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
        sys.modules["pww.titan"] = package
        import pww.titan.muon as module
    return module


def qwen3_shapes(layers: int, dim: int, vocab: int) -> dict[str, tuple[int, ...]]:
    """Parameter names and shapes of torchtitan's Qwen3 at 0.6B proportions:
    n_heads * head_dim = 2 * dim, n_kv_heads * head_dim = dim, hidden = 3 * dim,
    head_dim = dim / 8."""
    head_dim = max(1, dim // 8)
    shapes: dict[str, tuple[int, ...]] = {"tok_embeddings.weight": (vocab, dim), "norm.weight": (dim,)}
    for layer in range(layers):
        prefix = f"layers.{layer}"
        shapes[f"{prefix}.attention.wq.weight"] = (2 * dim, dim)
        shapes[f"{prefix}.attention.wk.weight"] = (dim, dim)
        shapes[f"{prefix}.attention.wv.weight"] = (dim, dim)
        shapes[f"{prefix}.attention.wo.weight"] = (dim, 2 * dim)
        shapes[f"{prefix}.attention.q_norm.weight"] = (head_dim,)
        shapes[f"{prefix}.attention.k_norm.weight"] = (head_dim,)
        shapes[f"{prefix}.feed_forward.w1.weight"] = (3 * dim, dim)
        shapes[f"{prefix}.feed_forward.w2.weight"] = (dim, 3 * dim)
        shapes[f"{prefix}.feed_forward.w3.weight"] = (3 * dim, dim)
        shapes[f"{prefix}.attention_norm.weight"] = (dim,)
        shapes[f"{prefix}.ffn_norm.weight"] = (dim,)
    return shapes


def make_parameters(shapes, dtype, device, seed: int) -> dict[str, nn.Parameter]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for name, shape in shapes.items():
        value = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02
        out[name] = nn.Parameter(value.to(device=device, dtype=dtype))
    return out


def fill_gradients(params: dict[str, nn.Parameter], seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for param in params.values():
        grad = torch.randn(param.shape, generator=gen, dtype=torch.float32) * 1e-3
        param.grad = grad.to(device=param.device, dtype=param.dtype)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_steps(optimizer, params, device, steps: int, warmup: int) -> tuple[float, float]:
    """(median seconds per step, peak bytes allocated on the device during the steps)."""
    for index in range(warmup):
        fill_gradients(params, seed=1000 + index)
        optimizer.step()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for index in range(steps):
        fill_gradients(params, seed=index)
        sync(device)
        started = time.perf_counter()
        optimizer.step()
        sync(device)
        samples.append(time.perf_counter() - started)
    peak = float(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else float("nan")
    return statistics.median(samples), peak


def time_newton_schulz(muon, params, dtype, device, schedule) -> float:
    """Seconds for Newton-Schulz alone over every hidden matrix, once."""
    matrices = [p.detach() for name, p in params.items()
                if muon.classify_parameter(name, p.ndim) == muon.GROUP_MUON]
    for matrix in matrices[:7]:
        muon.newton_schulz(matrix, schedule, dtype)
    sync(device)
    started = time.perf_counter()
    for matrix in matrices:
        muon.newton_schulz(matrix, schedule, dtype)
    sync(device)
    return time.perf_counter() - started


def state_bytes(optimizer) -> int:
    return sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor) and value.ndim > 0
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:N or cpu")
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--vocab", type=int, default=131328,
                        help="embedding rows; 131328 is the 128k tokenizer padded to 256")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dtypes", default="bfloat16,float32",
                        help="comma-separated; parameters, gradients, optimizer state and "
                             "Newton-Schulz all in this dtype")
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--ns-coefficients", default="paper", choices=("paper", "release"))
    args = parser.parse_args()

    muon = load_muon()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    shapes = qwen3_shapes(args.layers, args.dim, args.vocab)
    total = sum(torch.Size(s).numel() for s in shapes.values())
    hidden = sum(torch.Size(s).numel() for n, s in shapes.items()
                 if muon.classify_parameter(n, len(s)) == muon.GROUP_MUON)
    n_hidden = sum(1 for n, s in shapes.items()
                   if muon.classify_parameter(n, len(s)) == muon.GROUP_MUON)

    print(f"torch {torch.__version__}  device {device}"
          + (f"  ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))
    print(f"qwen3 shapes: {args.layers} layers, dim {args.dim}, vocab {args.vocab}: "
          f"{total:,} parameters, {hidden:,} of them in {n_hidden} hidden matrices (Muon), "
          f"{total - hidden:,} in the embedding and 1-D tensors (AdamW)")
    print(f"timing {args.steps} steps after {args.warmup} warm-up; newton-schulz "
          f"coefficients: {args.ns_coefficients}")
    print()
    header = (f"{'dtype':<9} {'optimizer':<10} {'s/step':>9} {'newton-schulz s':>16} "
              f"{'peak GiB':>9} {'state GiB':>10} {'state bytes/param':>18}")
    print(header)
    print("-" * len(header))

    schedule = muon.ns_schedule(args.ns_coefficients, 5)
    failures = 0
    for label in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(label)
        if dtype is None:
            print(f"{label:<9} unknown dtype (use bfloat16 or float32)")
            failures += 1
            continue
        results: dict[str, float] = {}
        for which in ("muon", "adamw"):
            try:
                params = make_parameters(shapes, dtype, device, seed=7)
                if which == "muon":
                    settings = muon.MuonSettings(
                        lr=args.lr, ns_dtype=label, ns_coefficients=args.ns_coefficients)
                    optimizer = muon.build_muon(list(params.items()), settings)
                    ns_seconds = time_newton_schulz(muon, params, dtype, device, schedule)
                else:
                    optimizer = torch.optim.AdamW(
                        list(params.values()), lr=4.5e-4, betas=(0.9, 0.99),
                        weight_decay=0.0, fused=device.type == "cuda")
                    ns_seconds = float("nan")
                seconds, peak = time_steps(optimizer, params, device, args.steps, args.warmup)
                held = state_bytes(optimizer)
                finite = all(bool(torch.isfinite(p).all()) for p in params.values())
                results[which] = seconds
                ns_text = f"{ns_seconds:16.4f}" if which == "muon" else f"{'-':>16}"
                print(f"{label:<9} {which:<10} {seconds:9.4f} {ns_text} "
                      f"{peak / 2**30:9.2f} {held / 2**30:10.3f} {held / total:18.2f}"
                      + ("" if finite else "   NON-FINITE WEIGHTS"))
                if not finite:
                    failures += 1
                if which == "muon" and optimizer.stats["skipped_nonfinite"]:
                    print(f"          muon skipped {int(optimizer.stats['skipped_nonfinite'])} "
                          f"non-finite update(s)")
                    failures += 1
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"{label:<9} {which:<10} FAILED: {type(exc).__name__}: {exc}")
            finally:
                params = optimizer = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        if "muon" in results and "adamw" in results:
            print(f"{label:<9} muon step is {results['muon'] / results['adamw']:.1f}x the adamw "
                  f"step, +{results['muon'] - results['adamw']:.4f} s/step per rank")
        print()

    print("peak GiB includes the parameters and gradients this script holds, not only the")
    print("optimizer; compare the muon and adamw rows rather than reading either alone.")
    print("Under FSDP each rank pays the muon s/step above (Newton-Schulz is repeated on")
    print("every rank) plus one all-gather of each hidden matrix's update direction.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
