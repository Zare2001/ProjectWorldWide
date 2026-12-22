"""CPU tests for the Muon inner optimizer (src/pww/titan/muon.py).

    PYTHONPATH=src python3 tests/test_muon.py

Runs without torchtitan and without a GPU; inside the training container, where both
exist, the same file also drives torchtitan's real config parser and optimizer
container.

  newton-schulz   the iteration itself: singular values of the result, for the
                  shapes that go wrong differently (tall, wide, square, tiny,
                  rank-deficient)
  one step        against the paper's equations written out inline, and the AdamW
                  groups against torch.optim.AdamW
  routing         which tensor goes to which group, on a model with torchtitan's
                  Qwen3 parameter names
  sharding        the property the FSDP path stands on: a matrix updated shard by
                  shard is bit-identical to the same matrix updated whole. Once with
                  a stand-in whose gather is a real rendezvous between "ranks" (2, 3
                  and 8 of them, uneven rows), once with real DTensors over gloo.
  trainer hooks   momentum decay, the token-WSD LR override, the rejoin ramp and
                  the 1-D weight-decay split, through the real FederatedTrainer
  checkpoint      state_dict round trips, plain and through DCP's flattened form

What this file cannot cover: FSDP2's own wrapping, NCCL/RCCL collectives, bfloat16
matmul on the accelerator, and the speed of any of it. scripts/bench/muon_smoke.py
and the first log lines of a real run are for those.
"""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "torchtitan"))

# The login node allows four threads; the rendezvous checks below also run one
# thread per simulated rank and must not oversubscribe.
torch.set_num_threads(min(4, torch.get_num_threads()))

try:
    import pww.titan.muon as muon_module
    HAVE_TORCHTITAN = True
except ModuleNotFoundError:
    # No torchtitan here: `pww.titan/__init__` cannot run, so stand a bare package
    # in for it. muon.py, trainer.py and train.py themselves need only torch.
    HAVE_TORCHTITAN = False
    for name in [m for m in sys.modules if m.startswith("pww.titan")]:
        del sys.modules[name]
    package = types.ModuleType("pww.titan")
    package.__path__ = [str(ROOT / "src" / "pww" / "titan")]
    sys.modules["pww.titan"] = package
    import pww.titan.muon as muon_module

from pww.titan.muon import (  # noqa: E402
    GROUP_1D,
    GROUP_EMBED,
    GROUP_MUON,
    NS_COEFFICIENTS,
    Muon,
    MuonSettings,
    build_muon,
    build_param_groups,
    classify_parameter,
    lr_adjust_factor,
    newton_schulz,
    ns_schedule,
    optimizer_state_bytes,
    resolve_ns_dtype,
    settings_from_optimizer_config,
)

PASSED, FAILED, SKIPPED = [], [], []

# This file is also the per-rank program of the gloo checks further down; a rank
# needs the helpers defined here, not another run of every check.
DTENSOR_WORKER = "--dtensor-worker"
IS_WORKER = len(sys.argv) > 1 and sys.argv[1] == DTENSOR_WORKER


class Skip(Exception):
    """Raised by a check that cannot run in this environment."""


def check(name: str):
    def decorator(fn):
        if IS_WORKER:
            return fn
        try:
            fn()
            PASSED.append(name)
            print(f"  PASS  {name}")
        except Skip as why:
            SKIPPED.append((name, why))
            print(f"  SKIP  {name}: {why}")
        except Exception as exc:  # noqa: BLE001
            FAILED.append((name, exc))
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        return fn

    return decorator


PAPER = ns_schedule("paper", 5)
RELEASE = ns_schedule("release", 5)


# --- a model with torchtitan's Qwen3 parameter names --------------------------


class Attention(nn.Module):
    """Qwen3's attention: wq is n_heads * head_dim wide, wk / wv n_kv_heads * head_dim,
    with RMSNorm on the per-head queries and keys (QK-norm)."""

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, head_dim: int):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.q_norm = nn.RMSNorm(head_dim)
        self.k_norm = nn.RMSNorm(head_dim)
        self.wq = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)

    def forward(self, x):
        batch, seq, _ = x.shape
        rep = self.n_heads // self.n_kv_heads
        q = self.q_norm(self.wq(x).view(batch, seq, self.n_heads, self.head_dim))
        k = self.k_norm(self.wk(x).view(batch, seq, self.n_kv_heads, self.head_dim))
        v = self.wv(x).view(batch, seq, self.n_kv_heads, self.head_dim)
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.wo(out.transpose(1, 2).reshape(batch, seq, -1))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, head_dim, hidden):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads, head_dim)
        self.feed_forward = FeedForward(dim, hidden)
        self.attention_norm = nn.RMSNorm(dim)
        self.ffn_norm = nn.RMSNorm(dim)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class TinyQwen3(nn.Module):
    """The module tree, and so the parameter names, of torchtitan's Qwen3Model."""

    def __init__(self, vocab=64, dim=32, layers=2, n_heads=4, n_kv_heads=2, head_dim=16,
                 hidden=96, tied=True, seq=16):
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.zeros(seq, dim), requires_grad=False)
        self.layers = nn.ModuleDict(
            {str(i): Block(dim, n_heads, n_kv_heads, head_dim, hidden) for i in range(layers)}
        )
        self.norm = nn.RMSNorm(dim)
        self.output = nn.Linear(dim, vocab, bias=False)
        with torch.no_grad():
            self.pos.copy_(torch.randn(seq, dim) * 0.1)
        if tied:
            # As parallelize_qwen3 does when enable_weight_tying is set.
            self.output.weight = self.tok_embeddings.weight

    def forward(self, tokens):
        h = self.tok_embeddings(tokens) + self.pos[: tokens.size(1)]
        for layer in self.layers.values():
            h = layer(h)
        return self.output(self.norm(h))


def tiny(seed=0, **kwargs) -> TinyQwen3:
    torch.manual_seed(seed)
    return TinyQwen3(**kwargs)


def settings(**overrides) -> MuonSettings:
    base = dict(lr=0.02, ns_dtype="float32")
    base.update(overrides)
    return MuonSettings(**base)


def singular_values(matrix: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(matrix.to(torch.float64))


# --- Newton-Schulz ------------------------------------------------------------


@check("newton-schulz: a well-conditioned wide or tall matrix comes out near-orthogonal")
def _():
    torch.manual_seed(0)
    for shape in ((32, 96), (96, 32), (64, 128), (128, 64), (16, 256)):
        g = torch.randn(shape)
        for name, schedule in (("paper", PAPER), ("release", RELEASE)):
            out = newton_schulz(g, schedule, torch.float32)
            assert out.shape == g.shape and out.dtype == torch.float32
            sv = singular_values(out)
            # The paper's quintic does not converge to 1: it oscillates in a band.
            assert 0.6 < float(sv.min()) and float(sv.max()) < 1.25, (shape, name, sv.min(), sv.max())
            # And it is the polar factor of g, not just any near-isometry.
            u, _, vh = torch.linalg.svd(g.to(torch.float64), full_matrices=False)
            polar = u @ vh
            gap = float(torch.linalg.matrix_norm(out.to(torch.float64) - polar, ord=2))
            assert gap < 0.4, (shape, name, gap)


@check("newton-schulz: tall input is orthogonalised through its transpose (small Gram side)")
def _():
    torch.manual_seed(1)
    g = torch.randn(96, 32)
    out = newton_schulz(g, PAPER, torch.float32)
    wide = newton_schulz(g.mT.contiguous(), PAPER, torch.float32).mT
    assert torch.allclose(out, wide, atol=1e-6), float((out - wide).abs().max())
    # Columns orthonormal-ish (the 32-side), not rows.
    gram = (out.mT @ out).to(torch.float64)
    assert float((gram - torch.eye(32, dtype=torch.float64)).abs().max()) < 0.5


@check("newton-schulz: square matrices -- every singular value bounded, the bulk in the band")
def _():
    torch.manual_seed(2)
    for n in (8, 64, 128):
        g = torch.randn(n, n)
        sv = singular_values(newton_schulz(g, PAPER, torch.float32))
        assert float(sv.max()) < 1.25, (n, float(sv.max()))
        # A square Gaussian matrix has singular values arbitrarily close to zero, and
        # five steps lift a direction by at most 3.4445^5; those few stay below.
        in_band = float(((sv > 0.6) & (sv < 1.25)).double().mean())
        assert in_band > 0.9, (n, in_band)


@check("newton-schulz: rank-deficient input gives a partial isometry, null directions stay null")
def _():
    torch.manual_seed(3)
    rank = 5
    g = torch.randn(48, rank) @ torch.randn(rank, 80)
    out = newton_schulz(g, PAPER, torch.float32)
    assert torch.isfinite(out).all()
    sv = singular_values(out)
    assert int((sv > 0.5).sum()) == rank, sv[:8]
    assert float(sv[rank:].max()) < 1e-3, sv[rank:rank + 3]
    assert 0.6 < float(sv[:rank].min()) and float(sv[:rank].max()) < 1.25


@check("newton-schulz: tiny matrices (1x1, 1xn, nx1, 2x3) and extreme input scales")
def _():
    torch.manual_seed(4)
    for shape in ((1, 1), (1, 7), (7, 1), (2, 3), (3, 2)):
        g = torch.randn(shape)
        out = newton_schulz(g, PAPER, torch.float32)
        assert out.shape == g.shape and torch.isfinite(out).all(), shape
        sv = singular_values(out)
        assert 0.6 < float(sv.min()) and float(sv.max()) < 1.25, (shape, sv)
    # Scale invariance: the input is normalised first, so the result does not move.
    g = torch.randn(24, 40)
    base = newton_schulz(g, PAPER, torch.float32)
    for scale in (1e-12, 1e-4, 1e6):
        scaled = newton_schulz(g * scale, PAPER, torch.float32)
        assert torch.allclose(base, scaled, atol=2e-4), (scale, float((base - scaled).abs().max()))
    # All-zero input is the caller's to skip, but must not produce NaN here either.
    assert float(newton_schulz(torch.zeros(4, 6), PAPER, torch.float32).abs().max()) == 0.0


@check("newton-schulz: bfloat16 stays in the band when the build supports it; dtype override")
def _():
    assert resolve_ns_dtype("auto", torch.device("cpu")) == torch.float32
    assert resolve_ns_dtype("auto", torch.device("cuda", 0)) == torch.bfloat16
    assert resolve_ns_dtype("float32", torch.device("cuda", 0)) == torch.float32
    assert resolve_ns_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16
    previous = os.environ.get(muon_module.NS_DTYPE_ENV)
    os.environ[muon_module.NS_DTYPE_ENV] = "float32"
    try:
        assert resolve_ns_dtype("bfloat16", torch.device("cuda", 0)) == torch.float32
    finally:
        if previous is None:
            del os.environ[muon_module.NS_DTYPE_ENV]
        else:
            os.environ[muon_module.NS_DTYPE_ENV] = previous

    torch.manual_seed(5)
    g = torch.randn(32, 96)
    try:
        out = newton_schulz(g, PAPER, torch.bfloat16)
    except RuntimeError as exc:
        raise Skip(f"no bfloat16 matmul on this CPU build ({exc})") from exc
    assert out.dtype == torch.bfloat16
    sv = singular_values(out.float())
    assert 0.55 < float(sv.min()) and float(sv.max()) < 1.3, (sv.min(), sv.max())


@check("newton-schulz: coefficient schedules -- paper repeats one quintic, release is five fixed ones")
def _():
    assert PAPER == ((3.4445, -4.7750, 2.0315),) * 5
    assert len(ns_schedule("paper", 3)) == 3
    assert RELEASE == NS_COEFFICIENTS["release"] and len(RELEASE) == 5
    assert RELEASE[0] == (4.0848, -6.8946, 2.9270)
    for bad in (lambda: ns_schedule("release", 4), lambda: ns_schedule("paper", 0),
                lambda: ns_schedule("keller", 5)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("an invalid schedule was accepted")


# --- the update rule ----------------------------------------------------------


def reference_newton_schulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """The paper's iteration, written from its equations: X <- p(X X^T) X with
    p(x) = a + b x + c x^2 applied as a X + b (X X^T) X + c (X X^T)^2 X."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.double()
    flipped = x.shape[0] > x.shape[1]
    if flipped:
        x = x.T
    x = x / torch.linalg.matrix_norm(x)
    for _ in range(steps):
        xxt = x @ x.T
        x = a * x + b * xxt @ x + c * xxt @ xxt @ x
    return x.T if flipped else x


@check("one Muon step equals the paper's update written out inline (momentum, NS, lr scale, decay)")
def _():
    torch.manual_seed(10)
    for nesterov in (False, True):
        for shape in ((24, 48), (48, 24), (16, 16)):
            weight = nn.Parameter(torch.randn(shape) * 0.1)
            lr, mu, wd = 0.03, 0.9, 0.05
            opt = Muon(
                [{"params": [weight], "kind": "muon", "name": GROUP_MUON}],
                lr=lr, weight_decay=wd, momentum=mu, nesterov=nesterov, ns_dtype="float32",
            )
            w = weight.detach().double().clone()
            m = torch.zeros_like(w)
            for _ in range(4):
                grad = torch.randn(shape)
                weight.grad = grad.clone()
                opt.step()
                # m_t = mu * m_{t-1} + g_t ;  O = NS(m_t) ;  W <- W - eta' O - eta lambda W
                g = grad.double()
                m = mu * m + g
                direction = mu * m + g if nesterov else m
                o = reference_newton_schulz(direction)
                eta_scaled = lr * math.sqrt(shape[0] / shape[1])
                w = w * (1 - lr * wd) - eta_scaled * o
                gap = float((weight.detach().double() - w).abs().max())
                assert gap < 2e-5, (nesterov, shape, gap)
            assert torch.allclose(opt.state[weight]["momentum_buffer"].double(), m, atol=1e-5)


@check("the AdamW groups take exactly torch.optim.AdamW's step")
def _():
    torch.manual_seed(11)
    for wd in (0.0, 0.1):
        ours = [nn.Parameter(torch.randn(50, 12)), nn.Parameter(torch.randn(12))]
        theirs = [nn.Parameter(p.detach().clone()) for p in ours]
        opt = Muon(
            [{"params": [nn.Parameter(torch.randn(4, 4))], "kind": "muon", "name": GROUP_MUON},
             {"params": [ours[0]], "kind": "adamw", "name": GROUP_EMBED, "lr": 3e-3},
             {"params": [ours[1]], "kind": "adamw", "name": GROUP_1D, "lr": 3e-3}],
            lr=0.02, weight_decay=wd, betas=(0.9, 0.99), eps=1e-8, ns_dtype="float32",
        )
        ref = torch.optim.AdamW(theirs, lr=3e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
        for _ in range(5):
            for a, b in zip(ours, theirs):
                grad = torch.randn_like(a)
                a.grad, b.grad = grad.clone(), grad.clone()
            opt.step()
            ref.step()
        for a, b in zip(ours, theirs):
            assert torch.allclose(a, b, atol=1e-6, rtol=1e-5), float((a - b).abs().max())
            assert torch.allclose(opt.state[a]["exp_avg"], ref.state[b]["exp_avg"], atol=1e-7)
            assert torch.allclose(opt.state[a]["exp_avg_sq"], ref.state[b]["exp_avg_sq"], atol=1e-7)
            assert opt.state[a]["step"] == 5 and isinstance(opt.state[a]["step"], int)


@check("lr adjust: spectral_norm is sqrt(fan_out / fan_in) with no floor, as in the release")
def _():
    # nn.Linear(in, out).weight is (out, in); these are Qwen3 0.6B's hidden shapes.
    qwen = {
        "wq": (2048, 1024), "wk": (1024, 1024), "wv": (1024, 1024), "wo": (1024, 2048),
        "w1": (3072, 1024), "w2": (1024, 3072), "w3": (3072, 1024),
    }
    want = {"wq": 2 ** 0.5, "wk": 1.0, "wv": 1.0, "wo": 0.5 ** 0.5,
            "w1": 3 ** 0.5, "w2": (1 / 3) ** 0.5, "w3": 3 ** 0.5}
    for name, shape in qwen.items():
        got = lr_adjust_factor("spectral_norm", shape)
        assert abs(got - want[name]) < 1e-12, (name, got)
        assert abs(got - math.sqrt(shape[0] / shape[1])) < 1e-12
        assert lr_adjust_factor("none", shape) == 1.0
        assert abs(lr_adjust_factor("rms_norm", shape) - 0.2 * math.sqrt(max(shape))) < 1e-12
    # Below 1 for a matrix with fewer outputs than inputs: the release has no max(1, .).
    assert lr_adjust_factor("spectral_norm", (1024, 3072)) < 1.0
    # And the factor is what reaches the weights: zero momentum, one step, so the
    # update is lr * factor * NS(g) exactly.
    torch.manual_seed(12)
    for shape in ((12, 36), (36, 12)):
        for mode in ("spectral_norm", "none"):
            weight = nn.Parameter(torch.zeros(shape))
            opt = Muon([{"params": [weight], "kind": "muon"}], lr=0.5, momentum=0.0,
                       adjust_lr=mode, ns_dtype="float32")
            grad = torch.randn(shape)
            weight.grad = grad.clone()
            opt.step()
            expected = -0.5 * lr_adjust_factor(mode, shape) * newton_schulz(grad, PAPER)
            assert torch.allclose(weight.detach(), expected, atol=1e-6)


@check("gradient scale does not change a Muon update (so global-norm clipping does not either)")
def _():
    torch.manual_seed(13)
    results = []
    for scale in (1.0, 1e-3, 37.0):
        weight = nn.Parameter(torch.ones(20, 30))
        opt = Muon([{"params": [weight], "kind": "muon"}], lr=0.02, ns_dtype="float32")
        gen = torch.Generator().manual_seed(99)
        for _ in range(3):
            weight.grad = torch.randn(20, 30, generator=gen) * scale
            opt.step()
        results.append(weight.detach().clone())
    assert torch.allclose(results[0], results[1], atol=1e-5)
    assert torch.allclose(results[0], results[2], atol=1e-5)


# --- routing ------------------------------------------------------------------


@check("routing: Qwen3 names -- attention and MLP matrices to Muon, embedding / head / norms to AdamW")
def _():
    hidden = ["attention.wq", "attention.wk", "attention.wv", "attention.wo",
              "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
    for layer in (0, 27):
        for name in hidden:
            assert classify_parameter(f"layers.{layer}.{name}.weight", 2) == GROUP_MUON, name
        for name in ("attention.q_norm", "attention.k_norm", "attention_norm", "ffn_norm"):
            assert classify_parameter(f"layers.{layer}.{name}.weight", 1) == GROUP_1D, name
    assert classify_parameter("norm.weight", 1) == GROUP_1D
    assert classify_parameter("tok_embeddings.weight", 2) == GROUP_EMBED
    assert classify_parameter("output.weight", 2) == GROUP_EMBED
    assert classify_parameter("lm_head.weight", 2) == GROUP_EMBED
    # A 1-D tensor is never a matrix, whatever it is called.
    assert classify_parameter("layers.0.attention.wq.bias", 1) == GROUP_1D
    try:
        classify_parameter("layers.0.moe.experts.w1", 3)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a 3-D tensor was routed instead of refused")


@check("routing: group order, counts and LRs on a tied model; the tied head is taken once")
def _():
    model = tiny(layers=2, tied=True)
    # named_parameters() already drops the alias; hand both names over anyway, as a
    # caller that walked the state dict would.
    named = list(model.named_parameters()) + [("output.weight", model.output.weight)]
    named = [(n, p) for n, p in named if p.requires_grad]
    groups = build_param_groups(
        named, settings(lr=0.02, adamw_lr=0.003, embedding_lr_factor=0.5, scalar_lr_factor=2.0)
    )
    assert [g["name"] for g in groups] == [GROUP_MUON, GROUP_EMBED, GROUP_1D]
    assert [g["kind"] for g in groups] == ["muon", "adamw", "adamw"]
    assert len(groups[0]["params"]) == 2 * 7
    assert len(groups[1]["params"]) == 1 and groups[1]["params"][0] is model.tok_embeddings.weight
    assert len(groups[2]["params"]) == 2 * 4 + 1
    assert all(p.ndim == 2 for p in groups[0]["params"])
    assert all(p.ndim == 1 for p in groups[2]["params"])
    assert abs(groups[0]["lr"] - 0.02) < 1e-15
    assert abs(groups[1]["lr"] - 0.0015) < 1e-15 and abs(groups[2]["lr"] - 0.006) < 1e-15
    routed = sum(p.numel() for g in groups for p in g["params"])
    assert routed == sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Untied: the head is its own tensor and joins the embedding group.
    untied = tiny(layers=1, tied=False)
    groups = build_param_groups(
        [(n, p) for n, p in untied.named_parameters() if p.requires_grad], settings()
    )
    assert len(groups[1]["params"]) == 2
    # Release default: the AdamW groups get optimizer.lr itself.
    assert groups[1]["lr"] == groups[0]["lr"] == groups[2]["lr"] == 0.02


@check("routing: same order whatever order the parameters arrive in; one log line per group")
def _():
    import logging

    model = tiny(layers=2)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    forward = build_param_groups(named, settings())
    backward = build_param_groups(list(reversed(named)), settings())
    for a, b in zip(forward, backward):
        assert len(a["params"]) == len(b["params"])
        assert all(x is y for x, y in zip(a["params"], b["params"]))

    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = logging.getLogger("pww.titan.muon")
    handler, level = Capture(), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        build_param_groups(named, settings())
        stray = named + [("projector.weight", nn.Parameter(torch.zeros(4, 4)))]
        build_param_groups(stray, settings())
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    lines = [r for r in records if r.startswith("optimizer group")]
    assert len(lines) == 6, records
    assert "14 tensors" in lines[0] and "lr 2.000e-02" in lines[0], lines[0]
    assert "64x32 x1.414 [2]" in lines[0] and "32x96 x0.577 [2]" in lines[0], lines[0]
    assert "tok_embeddings.weight" in lines[1], lines[1]
    # A 2-D tensor that is not a Qwen3 hidden matrix is still trained, but named.
    assert any("projector.weight" in r and "not Qwen3" in r for r in records), records


@check("routing: a model with no hidden matrix is a configuration error, not an empty Muon group")
def _():
    try:
        build_param_groups([("tok_embeddings.weight", nn.Parameter(torch.zeros(4, 4))),
                            ("norm.weight", nn.Parameter(torch.zeros(4)))], settings())
    except ValueError as exc:
        assert "no parameter was routed to Muon" in str(exc)
    else:
        raise AssertionError("built an optimizer with nothing for Muon to do")


# --- sharding: a rendezvous stand-in for DTensor ------------------------------


class World:
    """`n` ranks whose collectives are a real rendezvous.

    Every rank deposits its contribution and blocks until all have; then each gets
    everyone's. That is a collective as far as the optimizer can tell -- including
    the property that matters most: a rank that skips one the others entered, or
    enters them in a different order, hangs everyone (here: breaks the barrier after
    a timeout, which fails the check). Ranks must also agree on *which* collective
    they are in, or the rendezvous raises.
    """

    def __init__(self, n: int, all_to_all: bool = True, gather_exchange: bool = True,
                 tamper=None):
        self.n = n
        self.all_to_all, self.gather_exchange, self.tamper = all_to_all, gather_exchange, tamper
        self.deposits: list = [None] * n
        self.kinds: list = [None] * n
        self.snapshot: list = []
        self.counts: dict[str, int] = {}
        self.barrier = threading.Barrier(n, action=self._assemble, timeout=60)

    def _assemble(self) -> None:
        if len(set(self.kinds)) != 1:
            raise RuntimeError(f"ranks entered different collectives: {self.kinds}")
        self.snapshot = list(self.deposits)
        self.counts[self.kinds[0]] = self.counts.get(self.kinds[0], 0) + 1

    def exchange(self, rank: int, deposit, kind: str) -> list:
        self.deposits[rank], self.kinds[rank] = deposit, kind
        self.barrier.wait()
        return self.snapshot

    def gather(self, rank: int, piece: torch.Tensor) -> torch.Tensor:
        return torch.cat(self.exchange(rank, piece, "full_tensor"), dim=0)

    @property
    def gathers(self) -> int:
        return self.counts.get("full_tensor", 0)


class ThreadComm:
    """What `muon._GroupComm` is to a process group, for a World."""

    def __init__(self, world: World, rank: int):
        self.world, self.rank, self.size = world, rank, world.n

    def all_gather(self, tensor):
        return self.world.exchange(self.rank, tensor.clone(), "all_gather")

    def all_to_all(self, send, transport):
        if transport == "all_to_all":
            if not self.world.all_to_all:
                raise RuntimeError("all_to_all is not implemented by this backend")
            rows = self.world.exchange(self.rank, send.clone(), "all_to_all")
        else:
            if not self.world.gather_exchange:
                raise RuntimeError("all_gather failed")
            rows = self.world.exchange(self.rank, send.clone(), "all_gather_exchange")
        received = [row[self.rank] for row in rows]
        if self.world.tamper is not None:
            received = self.world.tamper(self.world, received)
        return received

    def agree(self, ok, device):
        return min(self.world.exchange(self.rank, bool(ok), "agree"))


def shard_bounds(rows: int, n: int) -> list[tuple[int, int]]:
    """Row ranges of a dim-0 shard over `n` ranks, the way torch chunks one:
    ceil(rows / n) rows per rank until they run out, the remaining ranks empty."""
    size = -(-rows // n)
    return [(min(r * size, rows), min((r + 1) * size, rows)) for r in range(n)]


class ShardedMuon(Muon):
    """Muon over one rank's shards, with the three sharding seams pointed at a World."""

    def bind(self, world: World, rank: int, layout: dict[int, tuple[int, int, tuple[int, ...]]]):
        self.world, self.rank, self.layout = world, rank, layout

    def _is_sharded(self, param):
        return True

    def _full_shape(self, param):
        return self.layout[id(param)][2]

    def _gather_full(self, local, param):
        return self.world.gather(self.rank, local)

    def _local_rows(self, full, param):
        start, stop, _ = self.layout[id(param)]
        return full[start:stop]

    def _make_comm(self, params):
        return ThreadComm(self.world, self.rank), ""


def run_sharded(model: nn.Module, n: int, grads: list[dict[str, torch.Tensor]],
                cfg: MuonSettings, world: World | None = None, ns_batch: int = 1):
    """Train `model`'s parameters as `n` dim-0 shards; return the reassembled tensors
    and the per-rank optimizers."""
    full = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    world = world or World(n)
    ranks = []
    for rank in range(n):
        shards, layout = {}, {}
        for name, value in full.items():
            start, stop = shard_bounds(value.shape[0], n)[rank]
            shard = nn.Parameter(value[start:stop].clone())
            shards[name] = shard
            layout[id(shard)] = (start, stop, tuple(value.shape))
        groups = build_param_groups(list(shards.items()), cfg)
        opt = ShardedMuon(
            groups, lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=cfg.momentum,
            nesterov=cfg.nesterov, betas=(cfg.beta1, cfg.beta2), eps=cfg.eps,
            ns_steps=cfg.ns_steps, ns_coefficients=cfg.ns_coefficients,
            ns_dtype=cfg.ns_dtype, adjust_lr=cfg.adjust_lr, distributed=cfg.distributed,
            ns_batch=ns_batch,
        )
        opt.bind(world, rank, layout)
        ranks.append((shards, layout, opt))

    errors: list[BaseException] = []

    def work(rank: int) -> None:
        shards, layout, opt = ranks[rank]
        # Per thread: the intra-op thread count is a property of the calling thread,
        # and a matmul split differently across threads rounds differently.
        torch.set_num_threads(1)
        try:
            for step_grads in grads:
                for name, shard in shards.items():
                    start, stop, _ = layout[id(shard)]
                    shard.grad = step_grads[name][start:stop].clone()
                opt.step()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
            world.barrier.abort()

    threads = [threading.Thread(target=work, args=(rank,)) for rank in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
        raise (real or errors)[0]
    merged = {
        name: torch.cat([ranks[rank][0][name].detach() for rank in range(n)], dim=0)
        for name in full
    }
    return merged, [opt for _, _, opt in ranks], world


def run_whole(model: nn.Module, grads: list[dict[str, torch.Tensor]], cfg: MuonSettings):
    params = {name: nn.Parameter(p.detach().clone())
              for name, p in model.named_parameters() if p.requires_grad}
    opt = build_muon(list(params.items()), cfg)
    for step_grads in grads:
        for name, param in params.items():
            param.grad = step_grads[name].clone()
        opt.step()
    return {name: p.detach() for name, p in params.items()}, opt


def random_grads(model: nn.Module, steps: int, seed: int) -> list[dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    return [
        {name: torch.randn(p.shape, generator=gen) for name, p in model.named_parameters()
         if p.requires_grad}
        for _ in range(steps)
    ]


@check("scheme all: sharded == whole, bit for bit: 2, 3 and 8 ranks, uneven and empty shards")
def _():
    torch.set_num_threads(1)
    try:
        # dim 24 over 8 ranks is even; vocab 13 and hidden 50 are not, and head rows
        # (n_heads * head_dim = 20) leave some ranks of 8 with fewer or no rows.
        model = tiny(seed=20, vocab=13, dim=24, layers=2, n_heads=4, n_kv_heads=2,
                     head_dim=5, hidden=50)
        grads = random_grads(model, steps=3, seed=21)
        for cfg in (settings(weight_decay=0.01, distributed="all"),
                    settings(nesterov=True, ns_coefficients="release", adamw_lr=0.004,
                             distributed="all")):
            whole, _ = run_whole(model, grads, cfg)
            for n in (2, 3, 8):
                merged, opts, world = run_sharded(model, n, grads, cfg)
                for name in whole:
                    assert merged[name].shape == whole[name].shape, name
                    assert torch.equal(merged[name], whole[name]), (
                        n, name, float((merged[name] - whole[name]).abs().max()))
                # One round trip per matrix to verify the layout, then one gather
                # per matrix per step, entered by every rank.
                assert world.gathers == 14 * (1 + len(grads)), world.gathers
                assert set(world.counts) == {"full_tensor"}, world.counts
                assert all(o.stats["muon_updates"] == 14 * len(grads) for o in opts)
                assert all(o.stats["scheme"] == "all" for o in opts)
    finally:
        torch.set_num_threads(min(4, os.cpu_count() or 1))


@check("sharded: the lr factor comes from the full matrix shape, not from a rank's rows")
def _():
    torch.set_num_threads(1)
    try:
        model = tiny(seed=22, vocab=16, dim=16, layers=1, n_heads=2, n_kv_heads=2,
                     head_dim=8, hidden=48)
        grads = random_grads(model, steps=1, seed=23)
        cfg = settings(momentum=0.0, distributed="all")
        whole, _ = run_whole(model, grads, cfg)
        merged, _, _ = run_sharded(model, 4, grads, cfg)
        name = "layers.0.feed_forward.w1.weight"          # 48 x 16; a rank holds 12 x 16
        start = model.state_dict()[name]
        step = start - merged[name]
        expected = 0.02 * math.sqrt(48 / 16) * newton_schulz(grads[0][name], PAPER)
        assert torch.allclose(step, expected, atol=1e-6)
        assert torch.equal(merged[name], whole[name])
    finally:
        torch.set_num_threads(min(4, os.cpu_count() or 1))


@check("sharded: a wrong shard layout is caught by the start-up round trip, before any update")
def _():
    model = tiny(seed=24, vocab=16, dim=16, layers=1, head_dim=4, hidden=32)
    params = {n: nn.Parameter(p.detach().clone()) for n, p in model.named_parameters()
              if p.requires_grad}
    opt_groups = build_param_groups(list(params.items()), settings())

    class Misplaced(Muon):
        def _is_sharded(self, param):
            return True

        def _gather_full(self, local, param):
            return local

        def _local_rows(self, full, param):
            return full.flip(0)                 # some other rank's rows

    opt = Misplaced(opt_groups, lr=0.02, ns_dtype="float32")
    before = {n: p.detach().clone() for n, p in params.items()}
    for p in params.values():
        p.grad = torch.randn_like(p)
    try:
        opt.step()
    except RuntimeError as exc:
        assert "shard round trip failed" in str(exc), exc
    else:
        raise AssertionError("a mis-sharded update was applied")
    assert all(torch.equal(params[n].detach(), before[n]) for n in params)


# --- the owner scheme ----------------------------------------------------------


def uneven_model(seed: int = 20) -> TinyQwen3:
    # 14 hidden matrices in 5 shapes; rows 24 / 20 / 50 over 8 ranks leave short and
    # empty shards, and 14 matrices over 3 or 8 ranks leave a remainder.
    return tiny(seed=seed, vocab=13, dim=24, layers=2, n_heads=4, n_kv_heads=2,
                head_dim=5, hidden=50)


def close(a: torch.Tensor, b: torch.Tensor, atol: float = 2e-6) -> bool:
    return a.shape == b.shape and bool(torch.allclose(a, b, atol=atol, rtol=1e-5))


def single_threaded(fn):
    def wrapped():
        torch.set_num_threads(1)
        try:
            fn()
        finally:
            torch.set_num_threads(min(4, os.cpu_count() or 1))
    return wrapped


@check("scheme owner == scheme all: 2, 3 and 8 ranks, uneven and empty shards, remainder batch")
@single_threaded
def _():
    model = uneven_model()
    grads = random_grads(model, steps=3, seed=21)
    for cfg in (settings(weight_decay=0.01, distributed="owner"),
                settings(nesterov=True, ns_coefficients="release", adamw_lr=0.004,
                         distributed="auto")):
        whole, _ = run_whole(model, grads, cfg)
        for n in (2, 3, 8):
            merged, opts, world = run_sharded(model, n, grads, cfg)
            assert all(o.stats["scheme"] == "owner" and o.stats["exchange"] == "all_to_all"
                       for o in opts), [o.stats["scheme"] for o in opts]
            for name in whole:
                assert close(merged[name], whole[name]), (
                    n, name, float((merged[name] - whole[name]).abs().max()))
            # Two exchanges a step, plus the probe. `full_tensor` only at start-up:
            # once per matrix for the shard round trip, once more for the self-check.
            assert world.counts["all_to_all"] == 1 + 2 * len(grads), world.counts
            assert world.counts["full_tensor"] == 14 * 2, world.counts
            assert all(o.stats["muon_updates"] == 14 * len(grads) for o in opts)
            assert all(o._self_checked for o in opts)
            # Rank j mod n owns matrix j: with 14 matrices on 8 ranks the last two
            # ranks own one each and the plan still gives every message one length.
            plan = next(iter(opts[0]._plans.values()))
            assert [len(owned) for owned in plan["owned"]] == [
                len(range(o, 14, n)) for o in range(n)]


@check("scheme owner: fewer matrices than ranks, and a rank that owns none")
@single_threaded
def _():
    model = tiny(seed=25, vocab=11, dim=12, layers=1, n_heads=2, n_kv_heads=1, head_dim=6,
                 hidden=18)                                  # 7 hidden matrices
    grads = random_grads(model, steps=2, seed=26)
    cfg = settings(distributed="owner", weight_decay=0.02)
    whole, _ = run_whole(model, grads, cfg)
    merged, opts, _ = run_sharded(model, 8, grads, cfg)
    plan = next(iter(opts[0]._plans.values()))
    assert plan["owned"][7] == [] and len(plan["owned"][0]) == 1
    for name in whole:
        assert close(merged[name], whole[name]), name


@check("scheme owner: skip decisions are the every-rank scheme's -- NaN in one shard, zero gradients")
@single_threaded
def _():
    model = uneven_model(seed=27)
    grads = random_grads(model, steps=4, seed=28)
    name = "layers.1.feed_forward.w3.weight"                 # 50 x 24
    grads[1][name][49, 3] = float("nan")                     # the last non-empty shard only
    # All-zero on the first step, while the momentum is still zero: nothing to
    # orthogonalise anywhere, and the owner self-check has to stay armed through it.
    grads[0] = {key: torch.zeros_like(value) for key, value in grads[0].items()}
    whole, whole_opt = run_whole(model, grads, settings(weight_decay=0.01))
    for n in (3, 8):
        results = {}
        for scheme in ("all", "owner"):
            merged, opts, _ = run_sharded(
                model, n, grads, settings(weight_decay=0.01, distributed=scheme))
            assert all(torch.isfinite(t).all() for t in merged.values())
            results[scheme] = (merged, opts)
            for opt in opts:
                for key in ("skipped_nonfinite", "skipped_zero", "muon_updates"):
                    assert opt.stats[key] == whole_opt.stats[key], (scheme, n, key, opt.stats)
        assert whole_opt.stats["skipped_nonfinite"] == 1, whole_opt.stats
        assert whole_opt.stats["skipped_zero"] == 14, whole_opt.stats
        for key in whole:
            assert torch.equal(results["all"][0][key], whole[key]), key
            assert close(results["owner"][0][key], whole[key]), key


@check("scheme owner: no all_to_all -> all_gather exchange; no exchange at all -> scheme all, one warning")
@single_threaded
def _():
    import logging

    model = uneven_model(seed=29)
    grads = random_grads(model, steps=2, seed=30)
    cfg = settings(distributed="auto")
    whole, _ = run_whole(model, grads, cfg)

    merged, opts, world = run_sharded(model, 3, grads, cfg, world=World(3, all_to_all=False))
    assert all(o.stats["scheme"] == "owner" and o.stats["exchange"] == "all_gather" for o in opts)
    assert "all_to_all" not in world.counts and world.counts["all_gather_exchange"] == 1 + 4
    for name in whole:
        assert close(merged[name], whole[name]), name

    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    log = logging.getLogger("pww.titan.muon")
    handler = Capture()
    log.addHandler(handler)
    try:
        merged, opts, world = run_sharded(
            model, 3, grads, cfg, world=World(3, all_to_all=False, gather_exchange=False))
    finally:
        log.removeHandler(handler)
    assert all(o.stats["scheme"] == "all" and o.stats["exchange"] == "" for o in opts)
    for name in whole:
        assert torch.equal(merged[name], whole[name]), name
    warnings = [r.getMessage() for r in records
                if r.levelno == logging.WARNING and "scheme 'all'" in r.getMessage()]
    assert len(warnings) == 3, warnings                      # one per rank
    assert "all_to_all" in warnings[0] and "owner scheme was not available" in warnings[0]

    # The environment wins over the config, and pins the transport.
    previous = {k: os.environ.get(k) for k in (muon_module.DISTRIBUTED_ENV, muon_module.EXCHANGE_ENV)}
    try:
        os.environ[muon_module.DISTRIBUTED_ENV] = "all"
        _, opts, world = run_sharded(model, 2, grads, settings(distributed="owner"))
        assert all(o.stats["scheme"] == "all" for o in opts) and "all_to_all" not in world.counts
        os.environ[muon_module.DISTRIBUTED_ENV] = "owner"
        os.environ[muon_module.EXCHANGE_ENV] = "all_gather"
        _, opts, world = run_sharded(model, 2, grads, settings(distributed="all"))
        assert all(o.stats["exchange"] == "all_gather" for o in opts)
        assert "all_to_all" not in world.counts
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@check("scheme owner: an exchange that delivers the wrong rows fails the self-check, nothing applied")
@single_threaded
def _():
    model = uneven_model(seed=31)
    grads = random_grads(model, steps=1, seed=32)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    def misdeliver(world, received):
        # Leave the probe and the inbound exchange alone; rotate the results.
        if world.counts.get("all_to_all", 0) < 3:
            return received
        return [message.roll(7) for message in received]

    for tamper, expected in ((misdeliver, "self-check"),):
        try:
            run_sharded(model, 3, grads, settings(distributed="owner"),
                        world=World(3, tamper=tamper))
        except RuntimeError as exc:
            assert expected in str(exc) and "PWW_MUON_DISTRIBUTED=all" in str(exc), exc
        else:
            raise AssertionError("a corrupted exchange was applied")
    assert all(torch.equal(p.detach(), before[n]) for n, p in model.named_parameters()
               if p.requires_grad)

    # A probe that comes back wrong never gets that far: the scheme is not chosen.
    def garble_probe(world, received):
        return [message + 1 for message in received]

    whole, _ = run_whole(model, grads, settings())
    merged, opts, _ = run_sharded(model, 3, grads, settings(distributed="owner"),
                                  world=World(3, tamper=garble_probe))
    assert all(o.stats["scheme"] == "all" for o in opts)
    assert all(torch.equal(merged[n], whole[n]) for n in whole)


@check("batched newton-schulz: a stack equals matrix-by-matrix; bad matrices do not leak into good ones")
def _():
    from pww.titan.muon import STATUS_NONFINITE, STATUS_OK, STATUS_ZERO, orthogonalize

    torch.manual_seed(33)
    for shape in ((12, 30), (30, 12), (16, 16)):
        stack = [torch.randn(shape) for _ in range(5)]
        together, status = orthogonalize(stack, PAPER, torch.float32)
        assert status.tolist() == [STATUS_OK] * 5
        for matrix, got in zip(stack, together):
            alone = newton_schulz(matrix, PAPER, torch.float32)
            assert torch.allclose(got, alone, atol=2e-6), float((got - alone).abs().max())
        assert torch.allclose(newton_schulz(torch.stack(stack), PAPER), torch.stack(together))

    stack = [torch.randn(8, 20) for _ in range(4)]
    stack[1] = torch.zeros(8, 20)
    stack[2][3, 3] = float("nan")
    results, status = orthogonalize(stack, PAPER, torch.float32)
    assert status.tolist() == [STATUS_OK, STATUS_ZERO, STATUS_NONFINITE, STATUS_OK]
    for index in (0, 3):
        assert torch.allclose(results[index], newton_schulz(stack[index], PAPER), atol=2e-6)
    assert float(results[1].abs().max()) == 0.0
    single, status = orthogonalize([stack[2]], PAPER, torch.float32)
    assert status.tolist() == [STATUS_NONFINITE]


@check("ns_batch > 1: the optimizer takes the same steps, in both schemes")
@single_threaded
def _():
    model = uneven_model(seed=34)
    grads = random_grads(model, steps=2, seed=35)
    cfg = settings(weight_decay=0.01)
    whole, _ = run_whole(model, grads, cfg)
    params = {name: nn.Parameter(p.detach().clone())
              for name, p in model.named_parameters() if p.requires_grad}
    batched = build_muon(list(params.items()), cfg)
    batched.ns_batch = 4
    for step_grads in grads:
        for name, param in params.items():
            param.grad = step_grads[name].clone()
        batched.step()
    assert all(close(params[name].detach(), whole[name]) for name in whole)
    for scheme in ("all", "owner"):
        merged, _, _ = run_sharded(
            model, 3, grads, settings(weight_decay=0.01, distributed=scheme), ns_batch=4)
        assert all(close(merged[name], whole[name]) for name in whole), scheme


@check("step timing is split into prepare / gather / newton-schulz / exchange / apply / adamw")
@single_threaded
def _():
    import logging

    model = uneven_model(seed=36)
    grads = random_grads(model, steps=4, seed=37)
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = logging.getLogger("pww.titan.muon")
    handler, level = Capture(), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        _, opts, _ = run_sharded(model, 2, grads, settings(distributed="owner"))
        _, whole_opt = run_whole(model, grads, settings())
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    keys = {"prepare", "gather", "newton_schulz", "exchange", "apply", "adamw"}
    for opt in opts + [whole_opt]:
        timing = opt.stats["timing"]
        assert set(timing) == keys and all(v >= 0.0 for v in timing.values()), timing
        assert sum(timing.values()) <= opt.stats["last_step_seconds"] + 1e-3
    assert opts[0].stats["timing"]["exchange"] > 0.0 and whole_opt.stats["timing"]["exchange"] == 0.0
    timed = [r for r in records if "optimizer step" in r and "scheme owner" in r]
    assert len(timed) == 3 * 2, timed                         # first three steps, two ranks
    assert "newton-schulz" in timed[0] and "exchange" in timed[0] and "gather" in timed[0]
    assert sum("distributed scheme 'owner' over 2 ranks (exchange: all_to_all)" in r
               for r in records) == 2
    assert sum("owner scheme self-check passed on 14 matrices" in r for r in records) == 2
    assert any("distributed scheme 'all'" in r and "not sharded" in r for r in records)


# --- sharding: real DTensors over gloo ----------------------------------------


def dtensor_worker(rank: int, world: int, port: int, scratch: str) -> int:
    """One rank of a gloo job: the tiny model with every parameter a dim-0 sharded
    DTensor, three Muon steps, then compare against the unsharded reference."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    mesh = init_device_mesh("cpu", (world,))

    def build(seed: int):
        model = tiny(seed=seed, vocab=13, dim=24, layers=1, n_heads=4, n_kv_heads=2,
                     head_dim=5, hidden=50)
        reference = copy.deepcopy(model)
        for module in model.modules():
            for key, param in list(module._parameters.items()):
                if param is None or not param.requires_grad:
                    continue
                module._parameters[key] = nn.Parameter(
                    distribute_tensor(param.detach().clone(), mesh, [Shard(0)])
                )
        model.output.weight = model.tok_embeddings.weight
        return model, reference

    cfg = settings(weight_decay=0.01, nesterov=True)
    model, reference = build(30)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert all(isinstance(p, DTensor) for _, p in named)
    opt = build_muon(named, cfg)
    grads = random_grads(reference, steps=3, seed=31)
    whole, whole_opt = run_whole(reference, grads, cfg)

    def take_step(optimizer, parameters, step_grads):
        for name, param in parameters:
            param.grad = distribute_tensor(step_grads[name].clone(), mesh, [Shard(0)])
        optimizer.step()

    for step_grads in grads[:2]:
        take_step(opt, named, step_grads)

    # Checkpoint after two steps, exactly as torchtitan's OptimizersContainer does:
    # the flattened DCP state dict, saved and loaded by every rank.
    options = StateDictOptions(flatten_optimizer_state_dict=True)
    saved = get_optimizer_state_dict(model, opt, options=options)
    buffer_key = "state.layers.0.feed_forward.w1.weight.momentum_buffer"
    assert isinstance(saved[buffer_key], DTensor), type(saved[buffer_key])
    assert tuple(saved[buffer_key].shape) == (50, 24)
    assert isinstance(saved["state.tok_embeddings.weight.exp_avg_sq"], DTensor)
    assert saved["state.norm.weight.step"] == 2
    folder = os.path.join(scratch, f"ckpt-w{world}")
    dcp.save({"optimizer": saved, "model": model.state_dict()}, checkpoint_id=folder)

    take_step(opt, named, grads[2])
    for name, param in named:
        got = param.full_tensor()
        assert torch.equal(got, whole[name]), (name, float((got - whole[name]).abs().max()))
    assert opt.stats["muon_updates"] == 7 * 3 and opt.stats["skipped_nonfinite"] == 0
    # `auto` on more than one rank is the owner scheme. Whether gloo has an all-to-all
    # depends on the torch build; without one the all-gather exchange carries it.
    assert opt.stats["scheme"] == "owner", opt.stats
    assert opt.stats["exchange"] in ("all_to_all", "all_gather"), opt.stats

    # A fresh model and optimizer resumed from that checkpoint must take the same
    # third step. Loading goes through the zero-gradient step DCP uses to create
    # the state it then fills.
    resumed_model, _ = build(77)
    resumed_named = [(n, p) for n, p in resumed_model.named_parameters() if p.requires_grad]
    resumed = build_muon(resumed_named, cfg)
    target = {
        "optimizer": get_optimizer_state_dict(resumed_model, resumed, options=options),
        "model": resumed_model.state_dict(),
    }
    dcp.load(target, checkpoint_id=folder)
    resumed_model.load_state_dict(target["model"])
    set_optimizer_state_dict(
        resumed_model, resumed, optim_state_dict=target["optimizer"], options=options
    )
    take_step(resumed, resumed_named, grads[2])
    for name, param in resumed_named:
        got = param.full_tensor()
        assert torch.equal(got, whole[name]), ("resumed", name)

    dist.destroy_process_group()
    return 0


def scheme_worker(rank: int, world: int, port: int, scratch: str) -> int:
    """One rank of a gloo job comparing the distributed schemes on real DTensors:
    `all`, `owner` over all-to-all, `owner` over all-gather, and the fallbacks."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    mesh = init_device_mesh("cpu", (world,))
    reference = uneven_model(seed=90)
    grads = random_grads(reference, steps=4, seed=91)
    grads[0] = {key: torch.zeros_like(value) for key, value in grads[0].items()}
    grads[2]["layers.1.feed_forward.w3.weight"][49, 3] = float("nan")
    cfg = settings(weight_decay=0.01, nesterov=True)
    whole, whole_opt = run_whole(reference, grads, cfg)
    assert whole_opt.stats["skipped_nonfinite"] == 1 and whole_opt.stats["skipped_zero"] == 14

    def run(distributed: str, exchange: str = "", ns_batch: int = 1):
        model = copy.deepcopy(reference)
        for module in model.modules():
            for key, param in list(module._parameters.items()):
                if param is None or not param.requires_grad:
                    continue
                module._parameters[key] = nn.Parameter(
                    distribute_tensor(param.detach().clone(), mesh, [Shard(0)])
                )
        model.output.weight = model.tok_embeddings.weight
        named_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        opt = build_muon(named_params, settings(
            weight_decay=0.01, nesterov=True, distributed=distributed))
        opt.ns_batch = ns_batch
        os.environ.pop(muon_module.EXCHANGE_ENV, None)
        if exchange:
            os.environ[muon_module.EXCHANGE_ENV] = exchange
        for step_grads in grads:
            for name, param in named_params:
                param.grad = distribute_tensor(step_grads[name].clone(), mesh, [Shard(0)])
            opt.step()
        os.environ.pop(muon_module.EXCHANGE_ENV, None)
        return {name: param.full_tensor() for name, param in named_params}, opt

    def same_skips(opt) -> None:
        for key in ("skipped_nonfinite", "skipped_zero", "muon_updates"):
            assert opt.stats[key] == whole_opt.stats[key], (key, opt.stats, whole_opt.stats)

    every, opt = run("all")
    assert opt.stats["scheme"] == "all"
    same_skips(opt)
    for name in whole:
        assert torch.equal(every[name], whole[name]), ("all", name)

    for exchange, batch in (("", 1), ("all_gather", 1), ("all_to_all", 3)):
        owner, opt = run("owner", exchange, batch)
        assert opt.stats["scheme"] == "owner", opt.stats
        # A build whose gloo has no all-to-all falls back to the all-gather exchange.
        assert opt.stats["exchange"] in ((exchange or "all_to_all"), "all_gather"), opt.stats
        assert opt._self_checked
        same_skips(opt)
        for name in whole:
            assert close(owner[name], whole[name]), (
                exchange, name, float((owner[name] - whole[name]).abs().max()))
            assert bool(torch.isfinite(owner[name]).all())

    # A backend without all-to-all: the probe raises on every rank, the ranks agree,
    # and the all-gather exchange carries the owner scheme instead.
    genuine = dist.all_to_all

    def unsupported(*args, **kwargs):
        raise RuntimeError("ProcessGroup does not support alltoall")

    dist.all_to_all = unsupported
    try:
        owner, opt = run("auto")
        assert (opt.stats["scheme"], opt.stats["exchange"]) == ("owner", "all_gather"), opt.stats
        for name in whole:
            assert close(owner[name], whole[name]), ("no all_to_all", name)

        # Neither exchange usable: the every-rank scheme, bit for bit.
        genuine_exchange = muon_module._GroupComm.all_to_all

        def broken(self, send, transport):
            raise RuntimeError(f"{transport} failed")

        muon_module._GroupComm.all_to_all = broken
        try:
            fallback, opt = run("owner")
        finally:
            muon_module._GroupComm.all_to_all = genuine_exchange
        assert (opt.stats["scheme"], opt.stats["exchange"]) == ("all", ""), opt.stats
        for name in whole:
            assert torch.equal(fallback[name], whole[name]), ("fallback", name)
    finally:
        dist.all_to_all = genuine

    # An exchange that returns the wrong rank's rows must stop the first update.
    genuine_exchange = muon_module._GroupComm.all_to_all
    calls = {"n": 0}

    def misdeliver(self, send, transport):
        received = genuine_exchange(self, send, transport)
        calls["n"] += 1
        return received if calls["n"] < 5 else [message.roll(5) for message in received]

    muon_module._GroupComm.all_to_all = misdeliver
    try:
        run("owner")
    except RuntimeError as exc:
        assert "self-check" in str(exc), exc
    else:
        raise AssertionError("a corrupted exchange was applied")
    finally:
        muon_module._GroupComm.all_to_all = genuine_exchange

    dist.destroy_process_group()
    return 0


WORKERS = {"checkpoint": dtensor_worker, "schemes": scheme_worker}


def free_port() -> int:
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_gloo(world: int, worker: str = "checkpoint") -> None:
    try:
        import torch.distributed.tensor  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"torch.distributed.tensor is not available ({exc})") from exc
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="pww-muon-") as scratch:
        port = free_port()
        procs = [
            subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), DTENSOR_WORKER,
                 str(rank), str(world), str(port), scratch, worker],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            for rank in range(world)
        ]
        outputs = []
        try:
            for proc in procs:
                out, _ = proc.communicate(timeout=240)
                outputs.append(out)
        except subprocess.TimeoutExpired:
            for proc in procs:
                proc.kill()
            raise AssertionError(f"{world}-rank gloo job hung: a collective was not matched")
        for rank, (proc, out) in enumerate(zip(procs, outputs)):
            assert proc.returncode == 0, f"rank {rank}/{world} failed:\n{out[-3000:]}"


@check("real DTensors, 2 gloo ranks: sharded == whole bit for bit; DCP checkpoint resumes exactly")
def _():
    run_gloo(2)


@check("real DTensors, 3 gloo ranks (uneven rows): sharded == whole; DCP checkpoint resumes exactly")
def _():
    run_gloo(3)


@check("real DTensors, 2 gloo ranks: owner (all_to_all, all_gather, batched) == all; fallbacks; self-check")
def _():
    run_gloo(2, "schemes")


@check("real DTensors, 3 gloo ranks (uneven rows, remainder): owner == all; fallbacks; self-check")
def _():
    run_gloo(3, "schemes")


@check("real DTensors, 8 gloo ranks (empty shards, a rank owning one matrix): owner == all; fallbacks")
def _():
    run_gloo(8, "schemes")


# --- state --------------------------------------------------------------------


def train_steps(model: nn.Module, opt, steps: int, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        tokens = torch.randint(0, model.tok_embeddings.num_embeddings, (4, 12), generator=gen)
        loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def named(model: nn.Module):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


@check("state_dict round trip: a resumed optimizer continues bit-identically")
def _():
    cfg = settings(weight_decay=0.01, adamw_lr=0.003)
    model = tiny(seed=40)
    opt = build_muon(named(model), cfg)
    train_steps(model, opt, 3, seed=41)

    state = copy.deepcopy(opt.state_dict())
    assert [g["name"] for g in state["param_groups"]] == [GROUP_MUON, GROUP_EMBED, GROUP_1D]
    kinds = {frozenset(s) for s in state["state"].values()}
    assert kinds == {frozenset({"momentum_buffer"}),
                     frozenset({"step", "exp_avg", "exp_avg_sq"})}, kinds

    twin = tiny(seed=999)
    twin.load_state_dict(model.state_dict())
    resumed = build_muon(named(twin), cfg)
    resumed.load_state_dict(state)
    train_steps(model, opt, 2, seed=42)
    train_steps(twin, resumed, 2, seed=42)
    for (name, a), (_, b) in zip(named(model), named(twin)):
        assert torch.equal(a, b), name


@check("DCP flattened state dict (torchtitan's checkpoint form) round trips, from a cold optimizer too")
def _():
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )

    options = StateDictOptions(flatten_optimizer_state_dict=True)
    cfg = settings(weight_decay=0.01)
    model = tiny(seed=43)
    opt = build_muon(named(model), cfg)

    # Before any step DCP materialises the state with a zero-gradient, zero-LR step.
    # It must create every entry and move nothing.
    before = {n: p.detach().clone() for n, p in named(model)}
    cold = get_optimizer_state_dict(model, opt, options=options)
    assert all(torch.equal(p, before[n]) for n, p in named(model))
    assert "state.layers.0.attention.wq.weight.momentum_buffer" in cold
    assert "state.tok_embeddings.weight.exp_avg_sq" in cold
    assert float(cold["state.layers.0.attention.wq.weight.momentum_buffer"].abs().max()) == 0.0
    assert opt.stats["skipped_nonfinite"] == 0 and opt.stats["muon_updates"] == 0
    for value in cold.values():
        assert isinstance(value, (torch.Tensor, int, float, str, bool)), type(value)

    train_steps(model, opt, 3, seed=44)
    flat = copy.deepcopy(get_optimizer_state_dict(model, opt, options=options))
    assert flat["param_groups.layers.0.attention.wq.weight.kind"] == "muon"
    assert flat["param_groups.tok_embeddings.weight.kind"] == "adamw"
    assert flat["state.norm.weight.step"] == 4      # the materialising step counts, as in torch's AdamW

    twin = tiny(seed=998)
    twin.load_state_dict(model.state_dict())
    resumed = build_muon(named(twin), cfg)
    set_optimizer_state_dict(twin, resumed, optim_state_dict=flat, options=options)
    train_steps(model, opt, 2, seed=45)
    train_steps(twin, resumed, 2, seed=45)
    for (name, a), (_, b) in zip(named(model), named(twin)):
        assert torch.equal(a, b), name


@check("memory: one buffer per hidden-matrix element, against AdamW's two")
def _():
    model = tiny(seed=46)
    muon = build_muon(named(model), settings())
    adamw = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_steps(model, muon, 1, seed=47)
    train_steps(model, adamw, 1, seed=47)
    hidden = sum(p.numel() for n, p in named(model) if classify_parameter(n, p.ndim) == GROUP_MUON)
    other = sum(p.numel() for n, p in named(model)) - hidden
    assert optimizer_state_bytes(muon) == 4 * (hidden + 2 * other)
    adamw_bytes = sum(v.numel() * v.element_size() for s in adamw.state.values()
                      for k, v in s.items() if k in ("exp_avg", "exp_avg_sq"))
    assert adamw_bytes == 4 * 2 * (hidden + other)
    assert optimizer_state_bytes(muon) < adamw_bytes


# --- zero and non-finite gradients --------------------------------------------


@check("non-finite gradient: that tensor is skipped and counted; weights and momentum stay finite")
def _():
    model = tiny(seed=50)
    opt = build_muon(named(model), settings())
    train_steps(model, opt, 2, seed=51)
    params = dict(named(model))
    bad = params["layers.0.attention.wq.weight"]
    bad_1d = params["norm.weight"]
    before = {n: p.detach().clone() for n, p in params.items()}
    buffer_before = opt.state[bad]["momentum_buffer"].clone()
    exp_avg_before = opt.state[bad_1d]["exp_avg"].clone()
    steps_before = opt.state[bad_1d]["step"]

    for value in (float("nan"), float("inf")):
        for p in params.values():
            p.grad = torch.randn_like(p)
        bad.grad[3, 5] = value
        bad_1d.grad[1] = value
        skipped = opt.stats["skipped_nonfinite"]
        opt.step()
        assert opt.stats["skipped_nonfinite"] == skipped + 2
        assert torch.equal(bad.detach(), before["layers.0.attention.wq.weight"])
        assert torch.equal(opt.state[bad]["momentum_buffer"], buffer_before)
        assert torch.equal(bad_1d.detach(), before["norm.weight"])
        assert torch.equal(opt.state[bad_1d]["exp_avg"], exp_avg_before)
        assert opt.state[bad_1d]["step"] == steps_before
        # Every other tensor trained.
        other = params["layers.0.attention.wk.weight"]
        assert not torch.equal(other.detach(), before["layers.0.attention.wk.weight"])
        assert all(torch.isfinite(p).all() for p in params.values())
        assert all(torch.isfinite(v).all() for s in opt.state.values()
                   for v in s.values() if isinstance(v, torch.Tensor))
        before = {n: p.detach().clone() for n, p in params.items()}

    # What global-norm clipping does to one NaN: every gradient becomes NaN. The
    # whole step is then a no-op rather than a model full of NaN.
    for p in params.values():
        p.grad = torch.full_like(p, float("nan"))
    opt.step()
    assert all(torch.equal(p.detach(), before[n]) for n, p in params.items())


@check("zero gradient: no NaN, no movement without weight decay, decay still applied with it")
def _():
    for wd in (0.0, 0.1):
        model = tiny(seed=52)
        opt = build_muon(named(model), settings(weight_decay=wd))
        params = dict(named(model))
        before = {n: p.detach().clone() for n, p in params.items()}
        for p in params.values():
            p.grad = torch.zeros_like(p)
        opt.step()
        assert opt.stats["skipped_zero"] == 14 and opt.stats["skipped_nonfinite"] == 0
        assert all(torch.isfinite(p).all() for p in params.values())
        hidden = params["layers.0.feed_forward.w2.weight"]
        if wd == 0.0:
            assert all(torch.equal(p.detach(), before[n]) for n, p in params.items())
        else:
            want = before["layers.0.feed_forward.w2.weight"] * (1 - 0.02 * wd)
            assert torch.allclose(hidden.detach(), want, atol=1e-7)
        assert float(opt.state[hidden]["momentum_buffer"].abs().max()) == 0.0
        # And the optimizer is not stuck: a real gradient afterwards moves the weights.
        for p in params.values():
            p.grad = torch.randn_like(p)
        opt.step()
        assert not torch.equal(hidden.detach(), before["layers.0.feed_forward.w2.weight"])


@check("sharded: NaN in one rank's rows makes every rank skip that matrix -- no hang, no NaN")
def _():
    torch.set_num_threads(1)
    try:
        model = tiny(seed=53, vocab=16, dim=16, layers=1, head_dim=4, hidden=32)
        grads = random_grads(model, steps=2, seed=54)
        name = "layers.0.feed_forward.w3.weight"            # 32 x 16
        grads[1][name][30, 2] = float("nan")                # the last rank's rows only
        merged, opts, _ = run_sharded(model, 4, grads, settings(distributed="all"))
        whole, whole_opt = run_whole(model, grads, settings())
        assert all(torch.isfinite(t).all() for t in merged.values())
        assert all(o.stats["skipped_nonfinite"] == 1 for o in opts), [o.stats for o in opts]
        assert whole_opt.stats["skipped_nonfinite"] == 1
        for key in whole:
            assert torch.equal(merged[key], whole[key]), key
    finally:
        torch.set_num_threads(min(4, os.cpu_count() or 1))


# --- the trainer's hooks ------------------------------------------------------


def federated(opt, sched=None, **flower):
    from pww.titan.trainer import FederatedTrainer

    fake = types.SimpleNamespace(
        job_config=types.SimpleNamespace(
            flower=types.SimpleNamespace(
                inner_momentum_decay=flower.get("inner_momentum_decay", 1.0),
                rejoin_warmup_steps=flower.get("rejoin_warmup_steps", 0),
            ),
            lr_scheduler=types.SimpleNamespace(warmup_steps=0),
        ),
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched] if sched is not None else []),
        forward_backward_step=lambda *a, **kw: torch.tensor(0.0),
        metrics_processor=types.SimpleNamespace(
            log_validation=lambda *a, **kw: None, ntokens_since_last_log=0),
        step=0,
    )
    return FederatedTrainer(fake, inner_steps=5)


@check("inner_momentum_decay scales the Muon buffer and AdamW exp_avg alike; exp_avg_sq untouched")
def _():
    model = tiny(seed=60)
    opt = build_muon(named(model), settings())
    ft = federated(opt, inner_momentum_decay=0.5)
    # No state yet: the rejoin ramp's cold-optimizer test must say so.
    assert ft._has_optimizer_state() is False
    assert ft.decay_inner_momentum() == 0
    train_steps(model, opt, 3, seed=61)
    assert ft._has_optimizer_state() is True

    snapshot = {id(p): {k: (v.clone() if isinstance(v, torch.Tensor) else v)
                        for k, v in opt.state[p].items()} for _, p in named(model)}
    count = ft.decay_inner_momentum()
    assert count == len(named(model)) == 14 + 1 + 9, count
    for _, p in named(model):
        was, now = snapshot[id(p)], opt.state[p]
        if "momentum_buffer" in now:
            assert torch.allclose(now["momentum_buffer"], was["momentum_buffer"] * 0.5)
            assert float(now["momentum_buffer"].abs().max()) > 0
        else:
            assert torch.allclose(now["exp_avg"], was["exp_avg"] * 0.5)
            assert torch.equal(now["exp_avg_sq"], was["exp_avg_sq"])
            assert now["step"] == was["step"]

    assert ft.decay_inner_momentum(1.0) == 0
    ft.decay_inner_momentum(0.0)
    for _, p in named(model):
        key = "momentum_buffer" if "momentum_buffer" in opt.state[p] else "exp_avg"
        assert float(opt.state[p][key].abs().max()) == 0.0
    # A zeroed buffer is a clean restart, not a dead optimizer.
    before = {n: p.detach().clone() for n, p in named(model)}
    train_steps(model, opt, 1, seed=62)
    assert all(torch.isfinite(p).all() for _, p in named(model))
    assert not torch.equal(dict(named(model))["layers.0.attention.wq.weight"],
                           before["layers.0.attention.wq.weight"])


@check("decaying the buffer changes the next update's direction mix, exactly as the formula says")
def _():
    torch.manual_seed(63)
    weight = nn.Parameter(torch.zeros(10, 14))
    opt = Muon([{"params": [weight], "kind": "muon"}], lr=1.0, momentum=0.9,
               adjust_lr="none", ns_dtype="float32")
    g1, g2 = torch.randn(10, 14), torch.randn(10, 14)
    weight.grad = g1.clone()
    opt.step()
    federated(opt).decay_inner_momentum(0.25)
    after_first = weight.detach().clone()
    weight.grad = g2.clone()
    opt.step()
    expected = newton_schulz(0.9 * 0.25 * g1 + g2, PAPER)
    assert torch.allclose(after_first - weight.detach(), expected, atol=1e-6)


@check("token-WSD override and LR schedule keep each group's own base LR; the shape factor is not in lr")
def _():
    model = tiny(seed=64)
    opt = build_muon(named(model), settings(lr=0.02, adamw_lr=0.003, scalar_lr_factor=2.0))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0 if s < 2 else 0.1)
    base = [0.02, 0.003, 0.006]
    assert [g["lr"] for g in opt.param_groups] == base
    assert list(sched.base_lrs) == base

    ft = federated(opt, sched)
    ft.set_token_lr_mult(0.5)
    ft._apply_token_lr_mult(step=10)
    assert all(abs(g["lr"] - b * 0.5) < 1e-15 for g, b in zip(opt.param_groups, base))
    # Reported to the central node: group 0, the Muon rate.
    assert abs(ft._current_lr() - 0.01) < 1e-15
    assert not getattr(ft, "_warned_lr_groups", False)

    # The scheduler rewrites all three from their own base LRs too.
    train_steps(model, opt, 1, seed=65)
    sched.step(); sched.step()
    assert all(abs(g["lr"] - b * 0.1) < 1e-15 for g, b in zip(opt.param_groups, base))

    # The rejoin ramp scales whatever is there and hands back what to restore.
    saved = ft._scale_optimizer_lrs(0.25)
    assert all(abs(g["lr"] - b * 0.025) < 1e-15 for g, b in zip(opt.param_groups, base))
    for group, lr in saved:
        group["lr"] = lr
    assert all(abs(g["lr"] - b * 0.1) < 1e-15 for g, b in zip(opt.param_groups, base))


@check("exclude_1d_weight_decay on Muon: zeroes the 1-D group's decay, adds no group, moves no LR")
def _():
    from pww.titan.train import _apply_exclude_1d_weight_decay

    model = tiny(seed=66)
    opt = build_muon(named(model), settings(lr=0.02, adamw_lr=0.003, weight_decay=0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 1.0)
    trainer = types.SimpleNamespace(
        optimizers=types.SimpleNamespace(optimizers=[opt]),
        lr_schedulers=types.SimpleNamespace(schedulers=[sched]),
    )
    excluded = _apply_exclude_1d_weight_decay(trainer)
    assert excluded == 9, excluded
    assert [g["name"] for g in opt.param_groups] == [GROUP_MUON, GROUP_EMBED, GROUP_1D]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.1, 0.0]
    assert list(sched.base_lrs) == [0.02, 0.003, 0.003]
    assert [g["lr"] for g in opt.param_groups] == [0.02, 0.003, 0.003]
    # And the split holds in a step: zero gradients decay matrices, not norm scales.
    params = dict(named(model))
    before = {n: p.detach().clone() for n, p in params.items()}
    for p in params.values():
        p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.equal(params["norm.weight"].detach(), before["norm.weight"])
    w = "layers.0.attention.wo.weight"
    assert torch.allclose(params[w].detach(), before[w] * (1 - 0.02 * 0.1), atol=1e-7)
    e = "tok_embeddings.weight"
    assert torch.allclose(params[e].detach(), before[e] * (1 - 0.003 * 0.1), atol=1e-7)


# --- configuration ------------------------------------------------------------


@check("settings: read from [optimizer]; release defaults when the muon_* fields are absent")
def _():
    stock = types.SimpleNamespace(name="Muon", lr=0.02, weight_decay=0.0, beta1=0.9,
                                  beta2=0.99, eps=1e-8)
    got = settings_from_optimizer_config(stock)
    assert (got.momentum, got.nesterov, got.ns_steps) == (0.9, False, 5)
    assert got.adjust_lr == "spectral_norm" and got.ns_coefficients == "paper"
    assert got.adamw_base_lr == 0.02 and (got.beta1, got.beta2, got.eps) == (0.9, 0.99, 1e-8)

    from pww.titan.config import JobConfig, Optimizer

    extended = Optimizer()
    for key, value in vars(stock).items():
        setattr(extended, key, value)
    extended.muon_adamw_lr = 0.004
    extended.muon_nesterov = True
    extended.muon_ns_coefficients = "release"
    got = settings_from_optimizer_config(extended)
    assert got.adamw_base_lr == 0.004 and got.nesterov and got.ns_coefficients == "release"
    assert isinstance(JobConfig().optimizer, Optimizer)

    for field, value in (("muon_adjust_lr", "frobenius"), ("muon_momentum", 1.0),
                         ("muon_ns_steps", 4), ("muon_ns_dtype", "float16"), ("lr", 0.0)):
        broken = copy.copy(extended)
        setattr(broken, field, value)
        try:
            settings_from_optimizer_config(broken)
        except ValueError:
            continue
        raise AssertionError(f"{field}={value!r} was accepted")


def load_toml(path: Path) -> dict:
    import tomllib

    with open(path, "rb") as handle:
        return tomllib.load(handle)


@check("qwen3_0.6b_c4_muloco.toml is the v2-28b recipe with only the optimizer changed")
def _():
    from dataclasses import fields

    from pww.titan.config import Optimizer

    base = load_toml(ROOT / "configs" / "titan" / "qwen3_0.6b_c4_diloco_v2_28b.toml")
    ours = load_toml(ROOT / "configs" / "titan" / "qwen3_0.6b_c4_muloco.toml")
    assert set(ours) == set(base), set(ours) ^ set(base)
    for section in base:
        if section in ("optimizer", "job"):
            continue
        assert ours[section] == base[section], section
    assert ours["job"]["custom_config_module"] == "pww.titan.config"
    assert ours["job"]["dump_folder"] != base["job"]["dump_folder"]

    optimizer = ours["optimizer"]
    assert optimizer["name"] == "Muon" and optimizer["lr"] == 0.02
    assert optimizer["weight_decay"] == 0.0 and optimizer["beta2"] == 0.99
    assert optimizer["muon_momentum"] == 0.9 and optimizer["muon_nesterov"] is False
    stock = {"name", "lr", "beta1", "beta2", "eps", "weight_decay", "implementation",
             "early_step_in_backward"}
    added = {f.name for f in fields(Optimizer)}
    assert set(optimizer) <= stock | added, set(optimizer) - stock - added
    settings_from_optimizer_config(types.SimpleNamespace(**optimizer)).validate()


@check("torchtitan: the config parses, --optimizer.* overrides reach Muon, the container checkpoints")
def _():
    try:
        from torchtitan.config.manager import ConfigManager
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"torchtitan is not importable here ({type(exc).__name__}: {exc})") from exc

    path = ROOT / "configs" / "titan" / "qwen3_0.6b_c4_muloco.toml"
    config = ConfigManager().parse_args([
        "--job.config-file", str(path),
        "--optimizer.lr", "0.044", "--optimizer.weight_decay", "0.00125",
        "--optimizer.beta2", "0.95", "--optimizer.muon_momentum", "0.95",
        "--optimizer.muon_adamw_lr", "0.003", "--optimizer.muon_nesterov",
    ])
    assert config.optimizer.name == "Muon"
    got = settings_from_optimizer_config(config.optimizer)
    assert (got.lr, got.weight_decay, got.beta2) == (0.044, 0.00125, 0.95)
    assert (got.momentum, got.adamw_lr, got.nesterov) == (0.95, 0.003, True)

    # The AdamW baseline's beta2 is a stock torchtitan field.
    baseline = ConfigManager().parse_args([
        "--job.config-file", str(ROOT / "configs" / "titan" / "qwen3_0.6b_c4_diloco_v2_28b.toml"),
        "--optimizer.beta2", "0.99",
    ])
    assert baseline.optimizer.name == "AdamW" and baseline.optimizer.beta2 == 0.99

    try:
        from pww.titan.optimizers import MuonOptimizersContainer, build_optimizers
        from torchtitan.components.lr_scheduler import build_lr_schedulers
    except Exception as exc:  # noqa: BLE001
        raise Skip(f"config parsed; the optimizer container needs more of torchtitan "
                   f"than is importable here ({type(exc).__name__}: {exc})") from exc

    dims = types.SimpleNamespace(pp_enabled=False, tp_enabled=False, ep_enabled=False)
    model = tiny(seed=70)
    optimizers = build_optimizers([model], config.optimizer, dims, None)
    assert isinstance(optimizers, MuonOptimizersContainer) and len(optimizers) == 1
    schedulers = build_lr_schedulers(optimizers, config.lr_scheduler, 1000)
    assert list(schedulers.schedulers[0].base_lrs) == [0.044, 0.003, 0.003]
    train_steps(model, optimizers, 2, seed=71)
    flat = optimizers.state_dict()
    assert "state.layers.0.attention.wq.weight.momentum_buffer" in flat
    optimizers.load_state_dict(flat)

    stock = build_optimizers([tiny(seed=72)], baseline.optimizer, dims, None)
    assert type(stock.optimizers[0]) is torch.optim.AdamW
    assert stock.optimizers[0].param_groups[0]["betas"] == (0.9, 0.99)


# --- does it train ------------------------------------------------------------


@check("a tiny transformer trained with Muon learns, in the same range as AdamW")
def _():
    def run(make_optimizer) -> tuple[float, float]:
        model = tiny(seed=80, vocab=48, dim=32, layers=2, seq=24)
        opt = make_optimizer(model)
        gen = torch.Generator().manual_seed(81)
        losses = []
        for _ in range(300):
            # Next token is a fixed function of the previous two: learnable, and it
            # needs attention as well as the MLP.
            tokens = torch.randint(0, 48, (16, 2), generator=gen)
            seq = [tokens[:, 0], tokens[:, 1]]
            for _ in range(22):
                seq.append((seq[-1] * 5 + seq[-2] * 3 + 1) % 48)
            tokens = torch.stack(seq, dim=1)
            loss = F.cross_entropy(model(tokens[:, :-1]).flatten(0, 1), tokens[:, 1:].flatten())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        assert all(math.isfinite(x) for x in losses)
        return sum(losses[:10]) / 10, sum(losses[-20:]) / 20

    muon_start, muon_end = run(
        lambda m: build_muon(named(m), settings(lr=0.02, adamw_lr=0.003)))
    adamw_start, adamw_end = run(
        lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, betas=(0.9, 0.99), weight_decay=0.0))
    print(f"        loss  muon {muon_start:.3f} -> {muon_end:.3f}   "
          f"adamw {adamw_start:.3f} -> {adamw_end:.3f}")
    assert muon_end < 0.6 * muon_start, (muon_start, muon_end)
    assert adamw_end < 0.6 * adamw_start, (adamw_start, adamw_end)
    assert muon_end < 2.0 * adamw_end + 0.25, (muon_end, adamw_end)


@check("scripts/bench/muon_smoke.py runs end to end on CPU at a reduced size")
def _():
    script = ROOT / "scripts" / "bench" / "muon_smoke.py"
    env = dict(os.environ, OMP_NUM_THREADS="2",
               PYTHONPATH=f"{ROOT / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    result = subprocess.run(
        [sys.executable, str(script), "--device", "cpu", "--layers", "1", "--dim", "64",
         "--vocab", "256", "--steps", "2", "--dtypes", "float32"],
        env=env, capture_output=True, text=True, timeout=240,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "muon" in result.stdout and "adamw" in result.stdout, result.stdout
    assert "s/step" in result.stdout, result.stdout


if __name__ == "__main__":
    if IS_WORKER:
        sys.exit(WORKERS[sys.argv[6]](
            int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]))
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed, {len(SKIPPED)} skipped")
    sys.exit(1 if FAILED else 0)
