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

Run on one GPU it prints the per-rank arithmetic of the every-rank scheme (`all`):
each rank runs Newton-Schulz on every full matrix. What that does not include is the
communication; launch it with several ranks for that (see below).

Reports, for bfloat16 and float32: seconds per step (median), the Newton-Schulz share
of it (one matrix at a time, and batched by shape for each --ns-batch), peak device
memory during the step, and bytes of optimizer state.

Distributed mode
----------------
Launched with more than one rank it instead times the optimizer step the way the
trainer runs it: every parameter a dim-0 sharded DTensor over all ranks (what FSDP2
makes of them), for both distributed schemes -- `all` (every rank orthogonalises
every matrix) and `owner` (each matrix on one rank) -- and prints where the time
goes: prepare / gather / newton-schulz / exchange / apply. One 8-GPU LUMI node,
from inside the allocation (sbatch or salloc with --nodes=1 --gpus-per-node=8), in
the repo root:

    source env.sh
    export PYTHONPATH="$PWD/src" SINGULARITYENV_PYTHONPATH="$PWD/src"
    pww_run python3 -m torch.distributed.run --nproc-per-node=8 \
        scripts/bench/muon_smoke.py --dtypes bfloat16 --ns-batch 1,8

`--exchange all_gather` times the owner scheme's fallback transport as well.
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


def time_batched_newton_schulz(muon, params, dtype, device, schedule, batch: int) -> float:
    """As `time_newton_schulz`, with up to `batch` same-shape matrices per stacked chain."""
    by_shape: dict[tuple[int, ...], list[torch.Tensor]] = {}
    for name, p in params.items():
        if muon.classify_parameter(name, p.ndim) == muon.GROUP_MUON:
            by_shape.setdefault(tuple(p.shape), []).append(p.detach())
    chunks = [group[i:i + batch] for group in by_shape.values()
              for i in range(0, len(group), batch)]
    muon.orthogonalize(chunks[0], schedule, dtype)
    sync(device)
    started = time.perf_counter()
    for chunk in chunks:
        muon.orthogonalize(chunk, schedule, dtype)
    sync(device)
    return time.perf_counter() - started


PHASES = ("prepare", "gather", "newton_schulz", "exchange", "apply", "adamw")


def run_distributed(args, muon, world: int) -> int:
    """Time the step on DTensors sharded over every rank, for each scheme."""
    import os

    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(1)
    dist.init_process_group("nccl" if use_cuda else "gloo")
    rank = dist.get_rank()
    mesh = init_device_mesh("cuda" if use_cuda else "cpu", (world,))
    say = print if rank == 0 else (lambda *a, **k: None)

    shapes = qwen3_shapes(args.layers, args.dim, args.vocab)
    hidden = [n for n, s in shapes.items() if muon.classify_parameter(n, len(s)) == muon.GROUP_MUON]
    hidden_elements = sum(torch.Size(shapes[n]).numel() for n in hidden)
    say(f"torch {torch.__version__}  {world} ranks on {device.type}"
        + (f" ({torch.cuda.get_device_name(device)})" if use_cuda else "")
        + f", backend {'nccl' if use_cuda else 'gloo'}")
    say(f"qwen3 shapes: {args.layers} layers, dim {args.dim}, vocab {args.vocab}: "
        f"{len(hidden)} hidden matrices, {hidden_elements:,} elements, each a dim-0 "
        f"sharded DTensor over {world} ranks")
    say(f"timing {args.steps} steps after {args.warmup} warm-up; device drained at every "
        f"phase boundary, so the split is each phase's own work")
    say()

    def sharded(shape, dtype, seed, scale):
        # Seeded per tensor and identical on every rank, so each rank's rows are rows
        # of one and the same matrix.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        full = (torch.randn(shape, generator=gen) * scale).to(device=device, dtype=dtype)
        try:
            return distribute_tensor(full, mesh, [Shard(0)], src_data_rank=None)
        except TypeError:
            return distribute_tensor(full, mesh, [Shard(0)])

    def reduce_max(value: float) -> float:
        box = torch.tensor([value], dtype=torch.float64, device=device)
        dist.all_reduce(box, op=dist.ReduceOp.MAX)
        return float(box.item())

    failures = 0
    batches = [int(b) for b in str(args.ns_batch).split(",") if b.strip()]
    for label in [d.strip() for d in args.dtypes.split(",") if d.strip()]:
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[label]
        runs = [("adamw", "", 1)] + [("all", "", b) for b in batches]
        runs += [("owner", "", b) for b in batches]
        if args.exchange:
            runs += [("owner", args.exchange, batches[0])]
        header = (f"{label:<9} {'scheme':<36} {'s/step':>8} {'max rank':>9}  "
                  + " ".join(f"{phase:>13}" for phase in PHASES))
        say(header)
        say("-" * len(header))
        baseline = None
        for scheme, exchange, batch in runs:
            params = {name: nn.Parameter(sharded(shape, dtype, 7 + index, 0.02))
                      for index, (name, shape) in enumerate(shapes.items())}
            grads = {name: sharded(shape, dtype, 10_007 + index, 1e-3)
                     for index, (name, shape) in enumerate(shapes.items())}
            if scheme == "adamw":
                optimizer = torch.optim.AdamW(list(params.values()), lr=4.5e-4,
                                              betas=(0.9, 0.99), weight_decay=0.0,
                                              fused=use_cuda)
                title = "torch AdamW"
            else:
                settings = muon.MuonSettings(lr=args.lr, ns_dtype=label, distributed=scheme,
                                             ns_coefficients=args.ns_coefficients)
                os.environ.pop(muon.EXCHANGE_ENV, None)
                if exchange:
                    os.environ[muon.EXCHANGE_ENV] = exchange
                optimizer = muon.build_muon(list(params.items()), settings)
                optimizer.ns_batch = batch
                optimizer.profile = True
                title = f"muon {scheme}" + (f" batch {batch}" if batch > 1 else "")
            samples, splits = [], []
            for index in range(args.warmup + args.steps):
                for name, param in params.items():
                    param.grad = grads[name]
                dist.barrier()
                sync(device)
                started = time.perf_counter()
                optimizer.step()
                sync(device)
                if index >= args.warmup:
                    samples.append(time.perf_counter() - started)
                    if scheme != "adamw":
                        splits.append(dict(optimizer.stats["timing"]))
            os.environ.pop(muon.EXCHANGE_ENV, None)
            seconds = statistics.median(samples)
            slowest = reduce_max(seconds)
            if scheme == "adamw":
                split_text = ""
            else:
                actual = optimizer.stats["scheme"] + (
                    f"/{optimizer.stats['exchange']}" if optimizer.stats["exchange"] else "")
                title = f"{title} [{actual}]"
                if optimizer.stats["scheme"] != scheme:
                    title += " FELL BACK"
                    failures += 1
                split_text = " ".join(
                    f"{statistics.median(s[phase] for s in splits):13.4f}" for phase in PHASES)
                skipped = reduce_max(float(optimizer.stats["skipped_nonfinite"]))
                if skipped:
                    title += f" {int(skipped)} SKIPPED"
                    failures += 1
            say(f"{label:<9} {title:<36} {seconds:8.4f} {slowest:9.4f}  {split_text}")
            if scheme == "all" and baseline is None:
                baseline = seconds
            params = grads = optimizer = None
            if use_cuda:
                torch.cuda.empty_cache()
        say()
    say("s/step is rank 0's median, 'max rank' the slowest rank's median. 'gather' is the")
    say("per-matrix full_tensor() under scheme all and the inbound exchange under owner;")
    say("'exchange' is the owner scheme's outbound one. The first owner step also runs the")
    say("every-rank scheme for the self-check; it falls in the warm-up and is not timed.")
    dist.destroy_process_group()
    return 1 if failures else 0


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
    parser.add_argument("--ns-batch", default="1,8",
                        help="comma-separated batch sizes for batched Newton-Schulz "
                             "(same-shape matrices per stacked chain); 1 is unbatched")
    parser.add_argument("--exchange", default="", choices=("", "all_to_all", "all_gather"),
                        help="distributed mode: also time the owner scheme pinned to this transport")
    args = parser.parse_args()

    muon = load_muon()
    import os

    world = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if world > 1 and "RANK" in os.environ:
        return run_distributed(args, muon, world)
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
        batched: dict[int, float] = {}
        ns_alone = float("nan")
        for which in ("muon", "adamw"):
            try:
                params = make_parameters(shapes, dtype, device, seed=7)
                if which == "muon":
                    settings = muon.MuonSettings(
                        lr=args.lr, ns_dtype=label, ns_coefficients=args.ns_coefficients)
                    optimizer = muon.build_muon(list(params.items()), settings)
                    ns_seconds = time_newton_schulz(muon, params, dtype, device, schedule)
                    for batch in [int(b) for b in str(args.ns_batch).split(",") if b.strip()]:
                        if batch > 1:
                            batched[batch] = time_batched_newton_schulz(
                                muon, params, dtype, device, schedule, batch)
                else:
                    optimizer = torch.optim.AdamW(
                        list(params.values()), lr=4.5e-4, betas=(0.9, 0.99),
                        weight_decay=0.0, fused=device.type == "cuda")
                    ns_seconds = float("nan")
                seconds, peak = time_steps(optimizer, params, device, args.steps, args.warmup)
                held = state_bytes(optimizer)
                finite = all(bool(torch.isfinite(p).all()) for p in params.values())
                results[which] = seconds
                if which == "muon":
                    ns_alone = ns_seconds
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
        for batch, seconds in batched.items():
            print(f"{label:<9} newton-schulz batched {batch} per chain: {seconds:.4f} s "
                  f"against {ns_alone:.4f} s one at a time ({ns_alone / seconds:.2f}x)")
        if "muon" in results and "adamw" in results:
            print(f"{label:<9} muon step is {results['muon'] / results['adamw']:.1f}x the adamw "
                  f"step, +{results['muon'] - results['adamw']:.4f} s/step per rank")
        print()

    print("peak GiB includes the parameters and gradients this script holds, not only the")
    print("optimizer; compare the muon and adamw rows rather than reading either alone.")
    print("Under FSDP with the every-rank scheme each rank pays the muon s/step above plus")
    print("one all-gather per hidden matrix; with the owner scheme, 1/ranks of the")
    print("Newton-Schulz time plus two exchanges. Launch with several ranks to measure both.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
