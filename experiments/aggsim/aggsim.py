"""Small-scale simulation of the outer (cross-site) step, on CPU.

A byte-level transformer LM trained by K simulated sites that each run H local AdamW
steps per round, merged by one of:

  central   one model, batch K*B, no rounds -- the reference per token
  fedmom    the production outer step: the Nesterov form in
            central/globalstate.py:merge, with max_outer_rel clipping, momentum
            warmup, decoupled outer weight decay and the solo-round rule from
            central/strategy.py. `outer_step` below is checked against the real
            GlobalState.merge by check_faithful.py.
  pdmm      Primal-Dual Method of Multipliers on the star graph sites <-> server
            (Sherson, Heusdens, Kleijn, arXiv:1706.02654, Alg. 3), consensus
            constraint x_i = x_s, with the primal update done inexactly by H AdamW
            steps on f_i(x) + rho/2 ||x - c_i||^2.
              sync      Alg. 3 literally: every node, server included, updates from
                        the previous iteration's z (Jacobi).
              seq       sites update, then the server, then the duals (Gauss-Seidel;
                        this is Peaceman-Rachford, the form FedSplit uses).
              theta     averaging on the auxiliary update. 1.0 is PDMM; 0.5 is
                        Douglas-Rachford, i.e. ADMM.

`schedule` says which sites are active in which rounds, e.g. "3x60,1x60" is three
sites for 60 rounds and then site 0 alone for 60 -- the transition run v2-28b-b went
through.

Everything is in model space: c_i = z_{i|s}/rho and u_i = z_{s|i}/rho, so the paper's
updates read  x_s = -mean(u_i),  u_i <- c_i - 2 x_i,  c_i <- u_i_old + 2 x_s.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


# --- data ------------------------------------------------------------------------

DOMAINS = {
    "python": ("/usr/lib/python3.10", (".py",)),
    "c": ("/usr/include", (".h",)),
    "english": ("/usr/share/doc", ("copyright", ".txt", "README", "README.Debian")),
}


def _gather(root: str, suffixes: tuple[str, ...], limit: int) -> bytes:
    out, size = [], 0
    for directory, _dirs, files in sorted(os.walk(root)):
        for name in sorted(files):
            if not name.endswith(suffixes):
                continue
            try:
                data = Path(directory, name).read_bytes()
            except OSError:
                continue
            out.append(data)
            size += len(data)
            if size >= limit:
                return b"\n".join(out)[:limit]
    return b"\n".join(out)


def load_corpus(limit: int = 6_000_000) -> dict[str, np.ndarray]:
    cache = HERE / "corpus.npz"
    if cache.exists():
        return dict(np.load(cache))
    corpus = {name: np.frombuffer(_gather(root, suffixes, limit), dtype=np.uint8).copy()
              for name, (root, suffixes) in DOMAINS.items()}
    np.savez(cache, **corpus)
    return corpus


class Stream:
    """Random windows from one byte array."""

    def __init__(self, data: np.ndarray, seq: int, seed: int):
        self.data = torch.from_numpy(data.astype(np.int64))
        self.seq = seq
        self.gen = torch.Generator().manual_seed(seed)

    def batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(0, len(self.data) - self.seq - 1, (size,), generator=self.gen)
        idx = starts[:, None] + torch.arange(self.seq + 1)[None, :]
        chunk = self.data[idx]
        return chunk[:, :-1], chunk[:, 1:]


def make_streams(corpus: dict[str, np.ndarray], sites: int, seq: int, seed: int,
                 iid: bool) -> tuple[list[Stream], Stream, Stream]:
    """Per-site training streams, the pooled training stream, a validation stream.

    The last 5% of every domain is held out. iid: every site draws from the pooled
    95%, which is what DARL's global block shuffle gives a real site. non-iid: site k
    draws only from domain k.
    """
    names = sorted(corpus)
    train = {n: corpus[n][: int(0.95 * len(corpus[n]))] for n in names}
    valid = np.concatenate([corpus[n][int(0.95 * len(corpus[n])):] for n in names])
    pooled = np.concatenate([train[n] for n in names])
    if iid:
        site_streams = [Stream(pooled, seq, seed * 1000 + k) for k in range(sites)]
    else:
        site_streams = [Stream(train[names[k % len(names)]], seq, seed * 1000 + k)
                        for k in range(sites)]
    return site_streams, Stream(pooled, seq, seed * 1000 + 99), Stream(valid, seq, 12345)


# --- model -----------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 4 * dim, bias=False)
        self.fc2 = nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads) \
            .permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class TinyLM(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 4, heads: int = 4, seq: int = 128):
        super().__init__()
        self.tok = nn.Embedding(256, dim)
        self.pos = nn.Embedding(seq, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 256, bias=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = self.tok(x) + self.pos(torch.arange(x.shape[1]))
        for block in self.blocks:
            h = block(h)
        return F.cross_entropy(self.head(self.norm(h)).flatten(0, 1), y.flatten())


def get_flat(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def set_flat(model: nn.Module, values: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for p, v in zip(model.parameters(), values):
            p.copy_(v)


def make_optimizer(model: nn.Module, lr: float, wd: float) -> torch.optim.Optimizer:
    # Same split as production: decay on >=2D weights only.
    decay = [p for p in model.parameters() if p.ndim >= 2]
    plain = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": plain, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model: nn.Module, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    model.eval()
    loss = sum(float(model(x, y)) for x, y in batches) / len(batches)
    model.train()
    return loss


# --- the production outer step, in memory ---------------------------------------


def outer_step(w: list[torch.Tensor], v_prev: list[torch.Tensor] | None,
               deltas: list[list[torch.Tensor]], shares: list[float], *,
               eta: float, beta: float, max_outer_rel: float,
               wd_factor: float) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    """globalstate.GlobalState.merge, tensor for tensor. Returns (w_next, v_next, clipped)."""
    w_out, v_out, clipped = [], [], 0
    for index, w_t in enumerate(w):
        acc = torch.zeros_like(w_t)
        for share, delta in zip(shares, deltas):
            acc.add_(delta[index], alpha=share)
        if max_outer_rel > 0.0:
            w_norm, d_norm = float(w_t.norm()), float(acc.norm())
            if w_norm > 0.0 and d_norm > max_outer_rel * w_norm:
                acc.mul_((max_outer_rel * w_norm) / d_norm)
                clipped += 1
        v_next = acc.mul_(eta).add_(w_t)
        if beta == 0.0:
            w_next = v_next.clone()
        else:
            prev = v_prev[index] if v_prev is not None else w_t
            w_next = prev.mul(-beta).add_(v_next, alpha=1.0 + beta)
        if wd_factor > 0.0 and w_t.ndim >= 2:
            scale = 1.0 - min(0.25, wd_factor)
            w_next.mul_(scale)
            v_next.mul_(scale)
        w_out.append(w_next)
        v_out.append(v_next)
    return w_out, v_out, clipped


# --- runs ------------------------------------------------------------------------


def parse_schedule(text: str, sites: int) -> list[list[int]]:
    """"3x60,1x60" -> active site ids per round. "s1x20" means site 1 alone."""
    rounds: list[list[int]] = []
    for part in text.split(","):
        who, count = part.split("x")
        active = [int(who[1:])] if who.startswith("s") else list(range(int(who)))
        assert max(active) < sites, f"schedule names site {max(active)} of {sites}"
        rounds.extend([active] * int(count))
    return rounds


def lr_at(step: int, args: argparse.Namespace) -> float:
    return args.lr * min(1.0, (step + 1) / args.warmup)


def local_phase(model: nn.Module, opt: torch.optim.Optimizer, stream: Stream, steps: int,
                step0: int, args: argparse.Namespace, *, prox_rho: float = 0.0,
                prox_center: list[torch.Tensor] | None = None, lr_mult: float = 1.0,
                batch_mult: int = 1) -> float:
    losses = []
    params = list(model.parameters())
    for i in range(steps):
        lr = lr_at(step0 + i, args) * lr_mult
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = stream.batch(args.batch * batch_mult)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if prox_rho > 0.0:
            # d/dx rho/2 ||x - c||^2, added to the gradient so the logged loss stays f_i.
            with torch.no_grad():
                for p, c in zip(params, prox_center):
                    p.grad.add_(p - c, alpha=prox_rho)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    corpus = load_corpus()
    streams, pooled, valid = make_streams(corpus, args.sites, args.seq, args.seed, args.iid)
    val_batches = [valid.batch(64) for _ in range(args.val_batches)]
    model = TinyLM(args.dim, args.layers, args.heads, args.seq)
    schedule = parse_schedule(args.schedule, args.sites)
    history: list[dict] = []
    started = time.monotonic()

    def record(round_index: int, **extra) -> None:
        row = {"round": round_index, "val": evaluate(model, val_batches), **extra}
        history.append(row)

    if args.method == "central":
        opt = make_optimizer(model, args.lr, args.wd)
        big = argparse.Namespace(**{**vars(args), "batch": args.batch * args.sites})
        for r, active in enumerate(schedule):
            # Batch tracks how many sites would have been active, so the tokens per
            # round match the federated run with the same schedule.
            big.batch = args.batch * len(active)
            train = local_phase(model, opt, pooled, args.inner, r * args.inner, big)
            record(r + 1, train=train, active=len(active))

    elif args.method == "fedmom":
        w = get_flat(model)
        v_prev: list[torch.Tensor] | None = None
        optims = {}
        site_models = {}
        merge_round, prev_active = 0, None
        for r, active in enumerate(schedule):
            deltas, trains = [], []
            alone = len(active) == 1
            for k in active:
                if k not in site_models:
                    site_models[k] = TinyLM(args.dim, args.layers, args.heads, args.seq)
                    optims[k] = make_optimizer(site_models[k], args.lr, args.wd)
                set_flat(site_models[k], w)
                trains.append(local_phase(
                    site_models[k], optims[k], streams[k], args.inner, r * args.inner, args,
                    lr_mult=args.solo_lr_mult if alone else 1.0,
                    batch_mult=args.solo_batch_mult if alone else 1))
                deltas.append([a - b for a, b in zip(get_flat(site_models[k]), w)])
            solo = len(active) == 1 and args.solo_rule != "none"
            eta, beta = args.eta, args.beta
            use_wd = True
            if solo:
                eta = 1.0
                if args.solo_rule in ("current", "prefix", "retract"):
                    beta = 0.0
                if args.solo_rule in ("current", "retract", "keepmom"):
                    use_wd = False
            if merge_round < args.momentum_warmup:
                beta = 0.0
            base = w
            if (solo and args.solo_rule == "retract" and v_prev is not None
                    and prev_active is not None and len(prev_active) > 1):
                # First solo round after a multi-site phase: apply the site's delta to
                # the un-extrapolated point v instead of the lookahead w.
                base = v_prev
            wd_factor = (min(0.25, args.outer_wd * args.inner * lr_at(r * args.inner, args))
                         if use_wd and args.outer_wd > 0 else 0.0)
            w, v_new, clipped = outer_step(
                base, v_prev, deltas, [1.0 / len(active)] * len(active),
                eta=eta, beta=beta, max_outer_rel=args.max_outer_rel, wd_factor=wd_factor)
            set_flat(model, v_new)
            val_v = evaluate(model, val_batches)
            v_prev = v_new
            merge_round += 1
            prev_active = active
            set_flat(model, w)
            norm = math.sqrt(sum(float(t.pow(2).sum()) for t in w))
            record(r + 1, train=sum(trains) / len(trains), active=len(active),
                   val_v=val_v, wnorm=norm, clipped=clipped, solo=solo)

    elif args.method == "pdmm":
        rho, theta = args.rho, args.theta
        x0 = get_flat(model)
        x_s = [t.clone() for t in x0]
        c = {k: [t.clone() for t in x0] for k in range(args.sites)}      # z_{i|s} / rho
        u = {k: [-t for t in x0] for k in range(args.sites)}             # z_{s|i} / rho
        x = {k: [t.clone() for t in x0] for k in range(args.sites)}
        optims, site_models = {}, {}
        for r, active in enumerate(schedule):
            trains = []
            for k in active:
                if k not in site_models:
                    site_models[k] = TinyLM(args.dim, args.layers, args.heads, args.seq)
                    optims[k] = make_optimizer(site_models[k], args.lr, args.wd)
                # Warm start: the server's point (what a site downloads), or the site's
                # own previous primal iterate.
                set_flat(site_models[k], x_s if args.pdmm_start == "server" else x[k])
                trains.append(local_phase(site_models[k], optims[k], streams[k], args.inner,
                                          r * args.inner, args, prox_rho=rho,
                                          prox_center=c[k]))
                x[k] = get_flat(site_models[k])
            if args.pdmm_order == "sync":
                # Alg. 3: the server's primal update uses the z it already holds.
                x_s = [-sum(u[k][i] for k in active) / len(active) for i in range(len(x0))]
                for k in active:
                    half_site = [ci - 2.0 * xi for ci, xi in zip(c[k], x[k])]
                    half_server = [ui + 2.0 * xs for ui, xs in zip(u[k], x_s)]
                    u[k] = [(1 - theta) * a + theta * b for a, b in zip(u[k], half_site)]
                    c[k] = [(1 - theta) * a + theta * b for a, b in zip(c[k], half_server)]
            else:
                for k in active:
                    half_site = [ci - 2.0 * xi for ci, xi in zip(c[k], x[k])]
                    u[k] = [(1 - theta) * a + theta * b for a, b in zip(u[k], half_site)]
                x_s = [-sum(u[k][i] for k in active) / len(active) for i in range(len(x0))]
                for k in active:
                    half_server = [ui + 2.0 * xs for ui, xs in zip(u[k], x_s)]
                    c[k] = [(1 - theta) * a + theta * b for a, b in zip(c[k], half_server)]
            set_flat(model, x_s)
            # Consensus error and dual size, relative to the model norm.
            norm = math.sqrt(sum(float(t.pow(2).sum()) for t in x_s))
            gap = math.sqrt(sum(float((xi - xs).pow(2).sum())
                                for k in active for xi, xs in zip(x[k], x_s)) / len(active))
            dual = math.sqrt(sum(float((ci - xs).pow(2).sum())
                                 for k in active for ci, xs in zip(c[k], x_s)) / len(active))
            record(r + 1, train=sum(trains) / len(trains), active=len(active),
                   wnorm=norm, gap=gap / norm, dual=dual / norm)
    elif args.method == "consensus":
        # The form on the admm-pdmm branch (titan/consensus.py): the site keeps a scaled
        # dual w, trains on f + rho/2 ||x - (z - w)||^2 from z, uploads the modified
        # delta m = gain*d + w, and the server averages. gain 1 is ADMM, 2 is PDMM.
        gain = 2.0 if args.consensus == "pdmm" else 1.0
        z = get_flat(model)
        w = {k: [torch.zeros_like(t) for t in z] for k in range(args.sites)}
        optims, site_models = {}, {}
        for r, active in enumerate(schedule):
            trains, xs, ms = [], {}, []
            for k in active:
                if k not in site_models:
                    site_models[k] = TinyLM(args.dim, args.layers, args.heads, args.seq)
                    optims[k] = make_optimizer(site_models[k], args.lr, args.wd)
                set_flat(site_models[k], z)
                center = [zi - wi for zi, wi in zip(z, w[k])]
                trains.append(local_phase(site_models[k], optims[k], streams[k], args.inner,
                                          r * args.inner, args, prox_rho=args.rho,
                                          prox_center=center))
                xs[k] = get_flat(site_models[k])
                ms.append([gain * (xi - zi) + wi for xi, zi, wi in zip(xs[k], z, w[k])])
            z_new = [zi + sum(m[i] for m in ms) / len(ms) for i, zi in enumerate(z)]
            for k in active:
                w[k] = [wi + (gain - 1.0) * (xi - zi) + (xi - zn)
                        for wi, xi, zi, zn in zip(w[k], xs[k], z, z_new)]
            z = z_new
            set_flat(model, z)
            norm = math.sqrt(sum(float(t.pow(2).sum()) for t in z))
            dual = math.sqrt(sum(float(wi.pow(2).sum()) for k in active for wi in w[k])
                             / len(active))
            record(r + 1, train=sum(trains) / len(trains), active=len(active),
                   wnorm=norm, dual=dual / norm)
    else:
        raise SystemExit(f"unknown method {args.method}")

    return {"args": vars(args), "history": history,
            "seconds": round(time.monotonic() - started, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--method", choices=("central", "fedmom", "pdmm", "consensus"), required=True)
    p.add_argument("--consensus", choices=("admm", "pdmm"), default="admm")
    p.add_argument("--schedule", default="3x120")
    p.add_argument("--sites", type=int, default=3)
    p.add_argument("--iid", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inner", type=int, default=25)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq", type=int, default=128)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--val-batches", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    # fedmom -- defaults are configs/central_aggregator_v2_28b.yaml
    p.add_argument("--eta", type=float, default=0.7)
    p.add_argument("--beta", type=float, default=0.9)
    p.add_argument("--momentum-warmup", type=int, default=3)
    p.add_argument("--max-outer-rel", type=float, default=0.5)
    p.add_argument("--outer-wd", type=float, default=0.1)
    p.add_argument("--solo-rule", default="current",
                   choices=("none", "prefix", "current", "keepmom", "retract"),
                   help="none: a solo round is an ordinary round. prefix: eta=1 beta=0 "
                        "with outer wd (before b083e2f). current: eta=1 beta=0 no outer "
                        "wd. keepmom: eta=1, momentum kept, no outer wd. retract: "
                        "current, and the first solo round starts from v not w.")
    p.add_argument("--solo-lr-mult", type=float, default=1.0,
                   help="inner LR multiplier while a site trains alone")
    p.add_argument("--solo-batch-mult", type=int, default=1,
                   help="inner batch multiplier while a site trains alone (grad accum)")
    # pdmm
    p.add_argument("--rho", type=float, default=1.0)
    p.add_argument("--theta", type=float, default=1.0)
    p.add_argument("--pdmm-order", choices=("sync", "seq"), default="seq")
    p.add_argument("--pdmm-start", choices=("server", "own"), default="server")
    p.add_argument("--out", default=str(HERE / "results"))
    args = p.parse_args()
    result = run(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result))
    last = result["history"][-1]
    print(f"{args.name}: final val {last['val']:.4f} in {result['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
