"""Muon for the hidden matrices and AdamW for everything else, in one optimizer.

The inner optimizer of MuLoCo (arXiv 2505.23725): Muon replaces AdamW inside each
DiLoCo phase; the outer step, and what crosses the WAN, are unchanged. Pure torch --
nothing here imports torchtitan, so the optimizer runs in the unit tests and in
scripts/bench/muon_smoke.py; `optimizers.py` is the torchtitan glue.

The update, for a hidden matrix W of shape (fan_out, fan_in):

    m   <- mu * m + g                         momentum, no dampening
    u   <- m                 (or mu * m + g with nesterov)
    O   <- NewtonSchulz5(u / ||u||_F)         approximately U V^T of u = U S V^T
    W   <- W * (1 - lr * wd) - lr * sqrt(fan_out / fan_in) * O

Everything that is not a hidden matrix -- the (tied) embedding / output head and all
1-D tensors (RMSNorm and QK-norm scales) -- takes a plain AdamW step. This follows
the MuLoCo code release (facebookresearch/MuLoCo, torchtitan/torchtitan/experiments/
dion_optimizer/muon.py, itself microsoft/dion's muon.py) line for line where the two
agree with the paper; see `NS_COEFFICIENTS` for the one place they do not.

One optimizer object, three param groups
----------------------------------------
The rest of the stack walks `optimizer.param_groups` and `optimizer.state`: the LR
scheduler, the token-WSD override and the rejoin ramp rewrite every group's `lr`;
`decay_inner_momentum` scales first moments in `state`. So this is one
`torch.optim.Optimizer` with a fixed, small set of groups, in this order:

    0  muon          hidden matrices                    lr = optimizer.lr
    1  adamw_embed   embedding / output head (2-D)      lr = AdamW-group LR
    2  adamw_1d      norm scales and other 1-D tensors  lr = AdamW-group LR

Group 0 is Muon on purpose: `param_groups[0]["lr"]` is the learning rate the trainer
logs and reports to the central node.

The per-matrix factor sqrt(fan_out / fan_in) is applied inside `step`, from the
parameter's own shape, and never written into `lr`. A group per matrix shape would
also work, but the group LR is rewritten from outside every step (scheduler, token-WSD,
rejoin ramp) from per-group base LRs, and one of those writers
(`_apply_exclude_1d_weight_decay`) copies the base LR of group 0 onto any group it
creates -- keeping the shape factor out of `lr` means none of them can lose it.

Sharded parameters (FSDP2)
--------------------------
Under FSDP2 every weight is a DTensor and a rank holds only its dim-0 rows, while
Newton-Schulz needs the whole matrix. The scheme here is the simplest correct one:

    1. momentum is kept as a DTensor shaped like the parameter and updated on the
       local rows (elementwise, so exact);
    2. the full update direction is all-gathered on every rank (`full_tensor()`, a
       collective every rank enters, in the same order: groups and parameters are
       ordered by name);
    3. every rank runs the same Newton-Schulz on the same full matrix;
    4. every rank applies only its own rows, which it gets by re-sharding the result
       with torch's own `distribute_tensor` -- the same call `delta._write_shard_into`
       uses -- so no chunk arithmetic is duplicated here.

Every decision that could change which collectives run (skip a non-finite update,
skip an all-zero one) is taken on the gathered matrix, which is identical on all
ranks, never on a local shard -- a rank that skipped a gather the others entered
would deadlock the job.

That is the `all` scheme: the reference, and the fallback. Its cost is that the
orthogonalisation is repeated on every rank -- measured on LUMI at 0.6B: 0.43 s of a
2.0 s step, eight GPUs each doing the same 196 chains of matmuls.

The `owner` scheme (`muon_distributed = auto | owner`) does each one once. Matrices
are ordered by shape and matrix j belongs to rank j mod ranks. One exchange carries
every rank's rows of every matrix to that matrix's owner, each rank orthogonalises
the matrices it owns, and a second exchange carries every rank's rows of every
result back, each with a status element saying whether the owner found the matrix
usable. Two collectives a step instead of one per matrix; an eighth of the
arithmetic per rank on eight ranks; and with an all-to-all transport each rank
receives one copy of its share of the data rather than every matrix whole. This is
the release's scheme (Dion's distributed Muon, Ahn et al. 2025) with two
differences: the whole step is two exchanges rather than two per batch of
world_size matrices, and nothing assumes rows divisible by the rank count -- the
row layout is asked of the ranks at start-up, not derived.

What keeps it honest: the transport is probed at start-up with a known pattern and
the ranks agree on the outcome before any of them uses it (falling back to an
all-gather transport, then to `all`); and on the first update every matrix is also
computed by the `all` scheme and compared, on every rank, before anything is applied.

Gradient clipping
-----------------
torchtitan clips the global gradient norm (training.max_norm) before the step. For
the Muon group that only changes the weight of the new gradient relative to the
momentum already accumulated: the orthogonalised update is invariant to the scale of
its input, so the clip threshold is not a step-size control for hidden matrices the
way it is under AdamW's warm-up.
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch.optim import Optimizer

from ..logging_utils import get_logger

logger = get_logger("pww.titan.muon")

NS_COEFFICIENTS: dict[str, tuple[tuple[float, float, float], ...]] = {
    # The paper (and Keller Jordan's original muon.py): the same quintic every step.
    "paper": ((3.4445, -4.7750, 2.0315),),
    # What the MuLoCo release actually runs (dion_optimizer/muon.py,
    # zeropower_via_newtonschulz5): five different quintics, tuned per iteration.
    "release": (
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ),
}

ADJUST_LR_MODES = ("spectral_norm", "rms_norm", "none")

NS_DTYPE_ENV = "PWW_MUON_NS_DTYPE"
"""Overrides `muon_ns_dtype` without touching the config: bfloat16 or float32."""

_TINY = float(torch.finfo(torch.float32).tiny)

DISTRIBUTED_MODES = ("auto", "owner", "all")
SCHEME_OWNER, SCHEME_ALL = "owner", "all"
DISTRIBUTED_ENV = "PWW_MUON_DISTRIBUTED"
"""Overrides `muon_distributed`: auto, owner or all."""

EXCHANGE_ALL_TO_ALL, EXCHANGE_ALL_GATHER = "all_to_all", "all_gather"
EXCHANGES = (EXCHANGE_ALL_TO_ALL, EXCHANGE_ALL_GATHER)
EXCHANGE_ENV = "PWW_MUON_EXCHANGE"
"""Pins the owner scheme's transport instead of probing: all_to_all or all_gather."""

NS_BATCH_ENV = "PWW_MUON_NS_BATCH"
"""Same-shape matrices per batched Newton-Schulz. 1 (default) is one 2-D chain each."""

STATUS_OK, STATUS_ZERO, STATUS_NONFINITE = 0, 1, 2

SELF_CHECK_TOLERANCE = 0.5
"""Largest relative difference, on one rank's rows of one update, accepted between
the owner scheme and the every-rank scheme at start-up. Two bfloat16 Newton-Schulz
runs of the same matrix differ by percents, not by this; rows of the wrong matrix
differ by about 1.4."""

MUON, ADAMW = "muon", "adamw"
GROUP_MUON, GROUP_EMBED, GROUP_1D = "muon", "adamw_embed", "adamw_1d"

# The hidden matrices of torchtitan's Qwen3 (models/qwen3/model/model.py). Routing
# does not depend on this -- any other 2-D tensor is still sent to Muon -- but a
# name outside it is reported at start-up, because that is what a wrong routing
# looks like.
_QWEN3_HIDDEN = re.compile(
    r"^layers\.\d+\.(attention\.(wq|wk|wv|wo)|feed_forward\.(w1|w2|w3))\.weight$"
)
_HEAD_MODULES = ("output", "lm_head", "head")


# --- settings ----------------------------------------------------------------


@dataclass
class MuonSettings:
    """Everything `build_muon` needs. Built from the `[optimizer]` section."""

    lr: float = 0.02
    weight_decay: float = 0.0
    momentum: float = 0.9
    nesterov: bool = False
    ns_steps: int = 5
    ns_coefficients: str = "paper"
    ns_dtype: str = "auto"
    adjust_lr: str = "spectral_norm"
    distributed: str = "auto"
    adamw_lr: float = 0.0
    embedding_lr_factor: float = 1.0
    scalar_lr_factor: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.99
    eps: float = 1e-8

    def validate(self) -> None:
        if not self.lr > 0.0:
            raise ValueError(f"optimizer.lr must be > 0 for Muon, got {self.lr!r}")
        if self.weight_decay < 0.0:
            raise ValueError(f"optimizer.weight_decay must be >= 0, got {self.weight_decay!r}")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"muon_momentum must be in [0, 1), got {self.momentum!r}")
        if self.adjust_lr not in ADJUST_LR_MODES:
            raise ValueError(
                f"muon_adjust_lr must be one of {ADJUST_LR_MODES}, got {self.adjust_lr!r}"
            )
        if self.adamw_lr < 0.0:
            raise ValueError(f"muon_adamw_lr must be >= 0 (0 = optimizer.lr), got {self.adamw_lr!r}")
        if self.embedding_lr_factor <= 0.0 or self.scalar_lr_factor <= 0.0:
            raise ValueError("muon_embedding_lr_factor and muon_scalar_lr_factor must be > 0")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise ValueError(f"AdamW betas must be in [0, 1), got {(self.beta1, self.beta2)!r}")
        if self.eps <= 0.0:
            raise ValueError(f"optimizer.eps must be > 0, got {self.eps!r}")
        ns_schedule(self.ns_coefficients, self.ns_steps)
        if self.distributed not in DISTRIBUTED_MODES:
            raise ValueError(
                f"muon_distributed must be one of {DISTRIBUTED_MODES}, got {self.distributed!r}"
            )
        if self.ns_dtype not in ("auto", "bfloat16", "float32"):
            raise ValueError(
                f"muon_ns_dtype must be auto, bfloat16 or float32, got {self.ns_dtype!r}"
            )

    @property
    def adamw_base_lr(self) -> float:
        """LR of the AdamW groups before their factor. The release has no separate
        value -- every group gets optimizer.lr times a factor that defaults to 1.0 --
        so 0 means exactly that."""
        return self.adamw_lr if self.adamw_lr > 0.0 else self.lr


def settings_from_optimizer_config(config: Any) -> MuonSettings:
    """Read `[optimizer]` (torchtitan's fields plus the `muon_*` ones config.py adds).

    `getattr` with defaults for the `muon_*` fields only: a config parsed without
    `job.custom_config_module = "pww.titan.config"` has none of them, and the release
    defaults are then the right answer. The torchtitan fields are required.
    """
    settings = MuonSettings(
        lr=float(config.lr),
        weight_decay=float(config.weight_decay),
        beta1=float(config.beta1),
        beta2=float(config.beta2),
        eps=float(config.eps),
        momentum=float(getattr(config, "muon_momentum", 0.9)),
        nesterov=bool(getattr(config, "muon_nesterov", False)),
        ns_steps=int(getattr(config, "muon_ns_steps", 5)),
        ns_coefficients=str(getattr(config, "muon_ns_coefficients", "paper")),
        ns_dtype=str(getattr(config, "muon_ns_dtype", "auto")),
        adjust_lr=str(getattr(config, "muon_adjust_lr", "spectral_norm")),
        distributed=str(getattr(config, "muon_distributed", "auto")),
        adamw_lr=float(getattr(config, "muon_adamw_lr", 0.0)),
        embedding_lr_factor=float(getattr(config, "muon_embedding_lr_factor", 1.0)),
        scalar_lr_factor=float(getattr(config, "muon_scalar_lr_factor", 1.0)),
    )
    settings.validate()
    return settings


# --- Newton-Schulz -----------------------------------------------------------


def ns_schedule(coefficients: str, steps: int) -> tuple[tuple[float, float, float], ...]:
    """The (a, b, c) of every iteration, in order."""
    if coefficients not in NS_COEFFICIENTS:
        raise ValueError(
            f"muon_ns_coefficients must be one of {sorted(NS_COEFFICIENTS)}, got {coefficients!r}"
        )
    steps = int(steps)
    if steps < 1:
        raise ValueError(f"muon_ns_steps must be >= 1, got {steps}")
    table = NS_COEFFICIENTS[coefficients]
    if len(table) == 1:
        return table * steps
    if steps != len(table):
        raise ValueError(
            f"muon_ns_coefficients={coefficients!r} is a fixed schedule of {len(table)} "
            f"iterations; muon_ns_steps={steps} cannot apply to it"
        )
    return table


def resolve_ns_dtype(setting: str, device: torch.device) -> torch.dtype:
    """bfloat16 on an accelerator, as in every reference implementation; float32 on CPU,
    where bfloat16 matmul is slow and, on some builds, missing. $PWW_MUON_NS_DTYPE wins
    over the config so a site can change it without a new TOML."""
    choice = os.environ.get(NS_DTYPE_ENV, "").strip().lower() or str(setting).lower()
    if choice == "auto":
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    if choice in ("bfloat16", "bf16"):
        return torch.bfloat16
    if choice in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Newton-Schulz dtype must be auto, bfloat16 or float32, got {choice!r}")


def _frobenius(matrices: torch.Tensor) -> torch.Tensor:
    """Frobenius norm of each matrix of a (..., rows, cols) stack, accumulated in
    float32 whatever the input dtype: a bfloat16 reduction over millions of elements
    is the one step of Newton-Schulz that is not robust to precision."""
    if matrices.dtype == torch.float32:
        return torch.linalg.vector_norm(matrices, dim=(-2, -1))
    try:
        return torch.linalg.vector_norm(matrices, dim=(-2, -1), dtype=torch.float32)
    except (RuntimeError, TypeError):
        return torch.linalg.vector_norm(matrices.to(torch.float32), dim=(-2, -1))


def newton_schulz(
    matrix: torch.Tensor,
    schedule: tuple[tuple[float, float, float], ...],
    dtype: torch.dtype = torch.float32,
    norm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Approximate the orthogonal polar factor U V^T of `matrix` = U S V^T.

    X <- a X + b (X X^T) X + c (X X^T)^2 X, after scaling X to Frobenius norm 1 so
    its spectral norm is at most 1. A tall matrix is transposed first so the Gram
    matrix X X^T is the small side. `matrix` may be a stack (batch, rows, cols) of
    matrices of one shape, orthogonalised independently by batched matmul; `norm`
    is their Frobenius norms if the caller already has them.

    The singular values of the result are not exactly 1: with the paper's quintic
    they land in roughly [0.68, 1.13] (the slope at zero is maximised at the cost
    of convergence at one). Directions whose singular value is below about 1e-3 of
    the Frobenius norm are not lifted all the way in five steps, and null
    directions stay null, so a rank-deficient input gives a partial isometry.

    No additive epsilon on the norm (the references add 1e-7): it would make the
    result depend on the scale of a small input. A zero or non-finite matrix is the
    caller's to reject (see `orthogonalize`); here it returns zeros or NaN.
    """
    if matrix.ndim not in (2, 3):
        raise ValueError(
            f"newton_schulz takes a matrix or a stack of them, got shape {tuple(matrix.shape)}"
        )
    x = matrix if matrix.dtype == dtype else matrix.to(dtype)
    if norm is None:
        norm = _frobenius(x)
    scale = norm.clamp_min(_TINY).to(dtype)
    x = x / (scale.reshape(-1, 1, 1) if x.ndim == 3 else scale)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    for a, b, c in schedule:
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    return x.mT if tall else x


def lr_adjust_factor(mode: str, shape: Iterable[int]) -> float:
    """Per-matrix multiplier on the Muon learning rate.

    `spectral_norm` is the release's `adjust_lr_spectral_norm`:
    sqrt(fan_out / fan_in) with (fan_out, fan_in) = weight.shape[:2], i.e. sqrt(rows /
    columns) of an nn.Linear weight -- and no max(1, .), unlike Keller Jordan's
    muon.py, so a matrix with fewer outputs than inputs gets *less* than the base LR.
    For Qwen3 0.6B: wq, w1, w3 above 1 (1.414, 1.732, 1.732), wk and wv exactly 1,
    wo and w2 below 1 (0.707, 0.577).
    """
    dims = tuple(int(d) for d in shape)
    if len(dims) < 2:
        raise ValueError(f"lr_adjust_factor needs a matrix shape, got {dims}")
    fan_out, fan_in = dims[0], dims[1]
    if mode == "none":
        return 1.0
    if mode == "spectral_norm":
        return math.sqrt(fan_out / fan_in)
    if mode == "rms_norm":
        return 0.2 * math.sqrt(max(fan_out, fan_in))
    raise ValueError(f"muon_adjust_lr must be one of {ADJUST_LR_MODES}, got {mode!r}")


# --- routing -----------------------------------------------------------------


def classify_parameter(name: str, ndim: int) -> str:
    """Which group a parameter belongs to, from its (canonical) name and rank.

    1-D first, as in the release: a norm scale is never a matrix whatever it is
    called. Then the embedding and the output head by name; the release matches the
    substrings "embed" and "output"/"head" anywhere in the name, this matches the
    head on the top-level module only so a hidden `out_proj`-style matrix in some
    other model is not silently moved to AdamW. Every remaining 2-D tensor is a
    hidden matrix.
    """
    if ndim < 2:
        return GROUP_1D
    lowered = name.lower()
    if "embed" in lowered:
        return GROUP_EMBED
    if lowered.split(".")[0] in _HEAD_MODULES or ".lm_head." in f".{lowered}":
        return GROUP_EMBED
    if ndim == 2:
        return GROUP_MUON
    raise NotImplementedError(
        f"parameter {name!r} has {ndim} dimensions: Muon here orthogonalises matrices "
        f"only. The release flattens such tensors (flatten=True, for MoE experts and "
        f"convolutions); nothing in Qwen3 without MoE needs that, so it is not implemented."
    )


def build_param_groups(
    named_parameters: Iterable[tuple[str, torch.Tensor]], settings: MuonSettings
) -> list[dict[str, Any]]:
    """Route every trainable tensor into one of the three groups, sorted by name.

    Sorted because the Muon group's walk is a sequence of collectives when the model
    is sharded, and the order must be a property of the names, not of how each rank
    happened to construct its modules. A tensor reachable under two names -- the tied
    embedding / output head -- is taken once.
    """
    settings.validate()
    seen: dict[int, tuple[str, str]] = {}
    routed: dict[str, list[tuple[str, torch.Tensor]]] = {
        GROUP_MUON: [], GROUP_EMBED: [], GROUP_1D: [],
    }
    for name, param in sorted(named_parameters, key=lambda item: item[0]):
        if not param.requires_grad:
            continue
        group = classify_parameter(name, param.ndim)
        previous = seen.get(id(param))
        if previous is not None:
            if previous[1] != group:
                raise ValueError(
                    f"{name!r} and {previous[0]!r} are the same tensor but route to "
                    f"different groups ({group} / {previous[1]})"
                )
            continue
        seen[id(param)] = (name, group)
        routed[group].append((name, param))

    if not routed[GROUP_MUON]:
        raise ValueError(
            "optimizer.name = 'Muon' but no parameter was routed to Muon: the model has "
            "no 2-D tensor outside the embedding / output head"
        )

    adamw_lr = settings.adamw_base_lr
    specs = (
        (GROUP_MUON, MUON, settings.lr, settings.weight_decay),
        (GROUP_EMBED, ADAMW, adamw_lr * settings.embedding_lr_factor, settings.weight_decay),
        (GROUP_1D, ADAMW, adamw_lr * settings.scalar_lr_factor, settings.weight_decay),
    )
    groups: list[dict[str, Any]] = []
    for name, kind, lr, weight_decay in specs:
        members = routed[name]
        if not members:
            continue
        groups.append({
            "params": [param for _, param in members],
            "name": name,
            "kind": kind,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
        })
    _log_routing(routed, groups, settings)
    return groups


def _log_routing(
    routed: dict[str, list[tuple[str, torch.Tensor]]],
    groups: list[dict[str, Any]],
    settings: MuonSettings,
) -> None:
    """One line per group, so a wrong routing is visible in the first log lines."""
    for index, group in enumerate(groups):
        members = routed[group["name"]]
        count = sum(int(param.numel()) for _, param in members)
        if group["kind"] == MUON:
            shapes: dict[tuple[int, ...], int] = {}
            for _, param in members:
                shape = tuple(int(d) for d in param.shape)
                shapes[shape] = shapes.get(shape, 0) + 1
            per_shape = ", ".join(
                f"{'x'.join(map(str, shape))} x{lr_adjust_factor(settings.adjust_lr, shape):.3f} [{n}]"
                for shape, n in sorted(shapes.items())
            )
            detail = (
                f"momentum {settings.momentum:g} nesterov {settings.nesterov} "
                f"newton-schulz {settings.ns_steps} steps ({settings.ns_coefficients} "
                f"coefficients, {settings.ns_dtype}) lr adjust {settings.adjust_lr}: {per_shape}"
            )
        else:
            names = [name for name, _ in members]
            shown = ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
            detail = (
                f"betas ({settings.beta1:g}, {settings.beta2:g}) eps {settings.eps:g}: {shown}"
            )
        logger.info(
            "optimizer group %d %-11s %s: %d tensors, %s parameters, lr %.3e, "
            "weight decay %g; %s",
            index, group["name"], group["kind"], len(members), f"{count:,}",
            group["lr"], group["weight_decay"], detail,
        )
    unexpected = [name for name, _ in routed[GROUP_MUON] if not _QWEN3_HIDDEN.match(name)]
    if unexpected:
        logger.warning(
            "%d tensor(s) routed to Muon are not Qwen3 attention/MLP matrices -- check "
            "they are hidden layers and not an embedding or head: %s",
            len(unexpected), ", ".join(unexpected[:8]) + (", ..." if len(unexpected) > 8 else ""),
        )


# --- the optimizer -----------------------------------------------------------


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's piece of a sharded tensor; the tensor itself otherwise."""
    to_local = getattr(tensor, "to_local", None)
    return tensor if to_local is None else to_local()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def orthogonalize(
    matrices: list[torch.Tensor],
    schedule: tuple[tuple[float, float, float], ...],
    dtype: torch.dtype,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Newton-Schulz for matrices of one shape, and whether each result is usable.

    Returns the results and a status per matrix (`STATUS_OK`, `STATUS_ZERO`,
    `STATUS_NONFINITE`) as a tensor on the matrices' device -- not synchronised
    here, so the caller decides when to pay for reading it. More than one matrix is
    stacked and run as a single batched chain; one matrix takes exactly the 2-D path.
    A matrix that is zero or not finite never contaminates the others in its batch:
    batched matmul is independent per matrix.
    """
    stacked = matrices[0].unsqueeze(0) if len(matrices) == 1 else torch.stack(matrices)
    if stacked.dtype != dtype:
        stacked = stacked.to(dtype)
    norms = _frobenius(stacked)
    if len(matrices) == 1:
        results = newton_schulz(stacked[0], schedule, dtype, norm=norms[0]).unsqueeze(0)
    else:
        results = newton_schulz(stacked, schedule, dtype, norm=norms)
    usable = torch.isfinite(norms) & torch.isfinite(results).flatten(1).all(dim=1)
    status = torch.where(
        usable,
        torch.where(norms == 0, STATUS_ZERO, STATUS_OK),
        STATUS_NONFINITE,
    )
    return list(results.unbind(0)), status


class _GroupComm:
    """The collectives the owner scheme needs, on one torch.distributed group.

    Every message is a row of a (ranks, length) tensor: equal lengths, because that
    is the one form of all-to-all every backend accepts (gloo refuses uneven lists)
    and the form an all-gather can stand in for.
    """

    def __init__(self, group: Any) -> None:
        import torch.distributed as dist

        self._dist = dist
        self.group = group
        self.rank = int(dist.get_rank(group))
        self.size = int(dist.get_world_size(group))

    def all_gather(self, tensor: torch.Tensor) -> list[torch.Tensor]:
        """`tensor` from every rank, in rank order."""
        out = [torch.empty_like(tensor) for _ in range(self.size)]
        self._dist.all_gather(out, tensor.contiguous(), group=self.group)
        return out

    def all_to_all(self, send: torch.Tensor, transport: str) -> list[torch.Tensor]:
        """Row `d` of `send` goes to rank `d`; returns what each rank sent to this one."""
        if transport == EXCHANGE_ALL_TO_ALL:
            send = send.contiguous()
            out = [torch.empty_like(send[0]) for _ in range(self.size)]
            self._dist.all_to_all(out, list(send.unbind(0)), group=self.group)
            return out
        # Every rank receives every rank's whole send buffer and keeps its row:
        # `size` times the bytes, the same result.
        return [rows[self.rank] for rows in self.all_gather(send)]

    def agree(self, ok: bool, device: torch.device) -> bool:
        """True only if every rank passed True. Keeps the ranks on one code path."""
        flag = torch.tensor([1 if ok else 0], dtype=torch.int64, device=device)
        self._dist.all_reduce(flag, op=self._dist.ReduceOp.MIN, group=self.group)
        return bool(int(flag.item()))


class _Work:
    """One hidden matrix inside one step."""

    __slots__ = ("param", "group", "weight", "buffer", "candidate", "piece", "shape")

    def __init__(self, param, group, weight, buffer, candidate, piece, shape):
        self.param, self.group = param, group
        self.weight, self.buffer = weight, buffer
        self.candidate, self.piece, self.shape = candidate, piece, shape


class Muon(Optimizer):
    """Muon on the `kind == "muon"` groups, AdamW on the `kind == "adamw"` ones.

    Build it with `build_muon`, which does the routing. State, per parameter:

        muon    momentum_buffer
        adamw   step (int), exp_avg, exp_avg_sq      -- torch.optim.AdamW's names

    The buffers are created with `zeros_like(param)`, so for a DTensor parameter
    they are DTensors with the parameter's placements. That is what makes the
    checkpoint correct: torchtitan saves optimizer state through DCP
    (`get_optimizer_state_dict`), which stores a DTensor shard by shard and can
    reshard it on load, but treats a plain tensor as replicated and keeps one
    rank's copy -- a local-rows buffer saved that way would come back as rank 0's
    rows on every rank. `step` is an int because DCP only flattens tensor, int and
    float state, and an int cannot saturate the way a low-precision 0-dim tensor
    counter does.

    Memory: one buffer per hidden-matrix element against AdamW's two. Within a step
    the owner scheme also holds a second copy of this rank's momentum rows and this
    rank's share of the updates until they are applied.
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        lr: float,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
        nesterov: bool = False,
        betas: tuple[float, float] = (0.9, 0.99),
        eps: float = 1e-8,
        ns_steps: int = 5,
        ns_coefficients: str = "paper",
        ns_dtype: str = "auto",
        adjust_lr: str = "spectral_norm",
        distributed: str = "auto",
        ns_batch: int = 1,
    ) -> None:
        if adjust_lr not in ADJUST_LR_MODES:
            raise ValueError(f"adjust_lr must be one of {ADJUST_LR_MODES}, got {adjust_lr!r}")
        if distributed not in DISTRIBUTED_MODES:
            raise ValueError(
                f"muon_distributed must be one of {DISTRIBUTED_MODES}, got {distributed!r}"
            )
        defaults = dict(
            lr=float(lr),
            weight_decay=float(weight_decay),
            kind=MUON,
            name=GROUP_MUON,
            momentum=float(momentum),
            nesterov=bool(nesterov),
            beta1=float(betas[0]),
            beta2=float(betas[1]),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        for group in self.param_groups:
            if group["kind"] not in (MUON, ADAMW):
                raise ValueError(f"unknown param group kind {group['kind']!r}")
            if group["kind"] == MUON:
                for param in group["params"]:
                    if param.ndim != 2:
                        raise ValueError(
                            f"Muon group holds a tensor of shape {tuple(param.shape)}; "
                            f"only matrices can be orthogonalised"
                        )
        self.ns_schedule = ns_schedule(ns_coefficients, ns_steps)
        self.ns_dtype = str(ns_dtype)
        self.adjust_lr = adjust_lr
        self.distributed = distributed
        self.ns_batch = max(1, int(ns_batch))
        self.profile = False
        """Synchronise the device at phase boundaries so `stats["timing"]` is real.
        Always on for the first three updates; the benchmark turns it on for good."""
        self.stats: dict[str, Any] = {
            "steps": 0,
            "muon_updates": 0,
            "skipped_nonfinite": 0,
            "skipped_zero": 0,
            "last_step_seconds": 0.0,
            "scheme": "",
            "exchange": "",
            "timing": {},
        }
        self._ready = False
        self._scheme = SCHEME_ALL
        self._exchange = ""
        self._comm: Any = None
        self._rows: list[list[int]] = []
        self._order: list[tuple[dict[str, Any], torch.Tensor]] = []
        self._index: dict[int, int] = {}
        self._plans: dict[tuple[int, ...], dict[str, Any]] = {}
        self._self_checked = False
        self._timed_steps = 0
        self._warned_skips = 0

    # --- sharding seams. The places a DTensor differs from a tensor. ------------

    def _is_sharded(self, param: torch.Tensor) -> bool:
        return hasattr(param, "full_tensor") and hasattr(param, "device_mesh")

    def _full_shape(self, param: torch.Tensor) -> tuple[int, ...]:
        """Shape of the whole matrix. A DTensor's `.shape` is already the global one."""
        return tuple(int(d) for d in param.shape)

    def _gather_full(self, local: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        """The whole matrix, from this rank's rows of it. A collective when sharded.

        `local` is laid out like this rank's piece of `param` but need not be the
        parameter (it is the update direction, in the Newton-Schulz dtype), so it is
        wrapped with the parameter's mesh and placements and the *global* shape --
        with uneven shards the global shape cannot be inferred from one rank's piece.
        """
        if not self._is_sharded(param):
            return local
        from torch.distributed.tensor import DTensor

        shape = torch.Size(self._full_shape(param))
        # Row-major strides of the global shape; `local` is a fresh contiguous
        # tensor, so this is its layout whatever the parameter's own strides are.
        stride = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
        wrapped = DTensor.from_local(
            local.contiguous(),
            param.device_mesh,
            param.placements,
            run_check=False,
            shape=shape,
            stride=stride,
        )
        return wrapped.full_tensor()

    def _local_rows(self, full: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
        """This rank's piece of a full matrix laid out like `param`. Not a collective.

        Re-sharding with `distribute_tensor` rather than slicing by computed offsets:
        it is torch's own split, so it agrees with `full_tensor()` by construction,
        for uneven row counts and for any placement. `src_data_rank=None` skips the
        broadcast torch would otherwise do for a replicated mesh dimension (HSDP) --
        every rank already holds the same `full`.
        """
        if not self._is_sharded(param):
            return full
        from torch.distributed.tensor import distribute_tensor

        try:
            sharded = distribute_tensor(
                full, param.device_mesh, param.placements, src_data_rank=None
            )
        except TypeError:  # torch without the src_data_rank keyword
            sharded = distribute_tensor(full, param.device_mesh, param.placements)
        return sharded.to_local()

    def _make_comm(self, params: list[torch.Tensor]) -> tuple[Any, str]:
        """(collectives over the ranks that share these matrices, "") or (None, why not).

        The owner scheme addresses ranks and rows directly, so it takes only the
        layout it was written for: every matrix sharded on dim 0 over the same single
        mesh dimension. Anything else stays on the placement-agnostic path. The
        answer depends only on placements, which are the same on every rank.
        """
        first = params[0]
        mesh, placements = first.device_mesh, tuple(first.placements)
        for param in params:
            if param.device_mesh != mesh or tuple(param.placements) != placements:
                return None, "hidden matrices do not all share one mesh and placement"
        sharded = [i for i, p in enumerate(placements) if p.is_shard() and mesh.size(i) > 1]
        if not sharded:
            return None, "no mesh dimension shards the matrices over more than one rank"
        if len(sharded) != 1 or placements[sharded[0]].dim != 0:
            return None, f"placements {placements} are not a single dim-0 shard"
        return _GroupComm(mesh.get_group(sharded[0])), ""

    # --- start-up ---------------------------------------------------------------

    def _setup(self) -> None:
        """Once, on the first `step`: fix the walk order, verify the shard layout,
        choose the distributed scheme. Collective; every rank runs it identically."""
        self._ready = True
        order = [
            (group, param)
            for group in self.param_groups if group["kind"] == MUON
            for param in group["params"]
        ]
        # By shape, largest first, original (name) order within a shape. Matrix j of
        # this list is orthogonalised by rank j mod ranks under the owner scheme, so
        # every rank gets the same number of each shape, to within one.
        keyed = sorted(
            enumerate(order),
            key=lambda item: (-math.prod(self._full_shape(item[1][1])),
                              self._full_shape(item[1][1]), item[0]),
        )
        self._order = [entry for _, entry in keyed]
        self._index = {id(param): j for j, (_, param) in enumerate(self._order)}
        self._verify_shards()
        self._choose_scheme()
        self.stats["scheme"] = self._scheme
        self.stats["exchange"] = self._exchange

    def _verify_shards(self) -> None:
        """Gather every sharded hidden matrix and take this rank's rows back out;
        they must be the rows it holds.

        `_gather_full` and `_local_rows` are each torch's own code, but the update is
        only right if they agree with each other about which rows are whose, on the
        torch build and mesh actually in use. If they did not, every step would write
        another rank's rows of the update into this rank's weights and nothing would
        raise -- the loss would just be bad. One round trip per matrix, exact
        comparison, at start-up, turns that into an error.
        """
        checked = 0
        for _, param in self._order:
            if not self._is_sharded(param):
                continue
            mine = _local(param).detach()
            full = self._gather_full(mine, param)
            if tuple(full.shape) != self._full_shape(param):
                raise RuntimeError(
                    f"gathered a {tuple(full.shape)} matrix for a parameter of "
                    f"shape {self._full_shape(param)}"
                )
            back = self._local_rows(full, param)
            if back.shape != mine.shape or not torch.equal(back, mine):
                raise RuntimeError(
                    f"shard round trip failed for a {self._full_shape(param)} "
                    f"matrix: this rank holds rows of shape {tuple(mine.shape)} but "
                    f"re-sharding the gathered matrix gave {tuple(back.shape)} with "
                    f"different contents. Muon would apply another rank's rows; "
                    f"refusing to train."
                )
            checked += 1
        if checked:
            logger.info(
                "muon: shard round trip verified for %d sharded matrices "
                "(gather -> re-shard returns this rank's rows exactly)", checked,
            )

    def _choose_scheme(self) -> None:
        """Owner scheme if asked for and the backend can do it; every-rank otherwise.

        Whatever goes wrong here -- a collective the backend lacks, a probe that
        comes back wrong -- ends in the every-rank scheme with one warning, on all
        ranks at once: each tentative answer is put through `agree` before anyone
        acts on it.
        """
        wanted = os.environ.get(DISTRIBUTED_ENV, "").strip().lower() or self.distributed
        if wanted not in DISTRIBUTED_MODES:
            raise ValueError(
                f"${DISTRIBUTED_ENV} / muon_distributed must be one of {DISTRIBUTED_MODES}, "
                f"got {wanted!r}"
            )
        sharded = [param for _, param in self._order if self._is_sharded(param)]
        if not sharded:
            self._describe_scheme("the matrices are not sharded")
            return
        if len(sharded) != len(self._order):
            self._describe_scheme("only some hidden matrices are sharded")
            return
        comm, reason = self._make_comm(sharded)
        if comm is None:
            self._describe_scheme(reason, warn=wanted == SCHEME_OWNER)
            return
        if comm.size <= 1:
            self._describe_scheme("one rank holds every matrix whole")
            return
        if wanted == SCHEME_ALL:
            self._describe_scheme("muon_distributed = all")
            return

        device = _local(sharded[0]).device
        dtype = resolve_ns_dtype(self.ns_dtype, device)
        # Rows of each matrix on each rank, asked of the ranks themselves rather than
        # derived from a chunking rule: rows[r][j].
        try:
            mine = torch.tensor(
                [int(_local(param).shape[0]) for param in sharded],
                dtype=torch.int64, device=device,
            )
            rows = [counts.tolist() for counts in comm.all_gather(mine)]
            problem = ""
            for j, param in enumerate(sharded):
                if sum(rows[r][j] for r in range(comm.size)) != self._full_shape(param)[0]:
                    problem = "the ranks' row counts do not add up to the matrix"
        except Exception as exc:  # noqa: BLE001
            rows, problem = [], f"all_gather raised {type(exc).__name__}: {exc}"
        if not comm.agree(not problem, device):
            self._describe_scheme(problem or "another rank could not gather row counts", warn=True)
            return

        forced = os.environ.get(EXCHANGE_ENV, "").strip().lower()
        if forced and forced not in EXCHANGES:
            raise ValueError(f"${EXCHANGE_ENV} must be one of {EXCHANGES}, got {forced!r}")
        failures = []
        for transport in ([forced] if forced else list(EXCHANGES)):
            error = self._probe_exchange(comm, transport, dtype, device)
            if comm.agree(not error, device):
                self._comm, self._rows = comm, rows
                self._scheme, self._exchange = SCHEME_OWNER, transport
                self._describe_scheme("")
                return
            failures.append(f"{transport}: {error or 'failed on another rank'}")
        self._describe_scheme("no usable exchange -- " + "; ".join(failures), warn=True)

    def _probe_exchange(self, comm: Any, transport: str, dtype: torch.dtype,
                        device: torch.device) -> str:
        """A tiny exchange with known contents, in the dtype and on the device the
        real ones use. Returns "" if every message arrived where it should."""
        try:
            send = torch.empty((comm.size, 3), dtype=dtype, device=device)
            for dst in range(comm.size):
                send[dst] = float(comm.rank * comm.size + dst)
            received = comm.all_to_all(send, transport)
            for src in range(comm.size):
                expected = float(src * comm.size + comm.rank)
                got = received[src].to(torch.float32)
                if tuple(got.shape) != (3,) or not bool((got == expected).all()):
                    return f"message from rank {src} arrived as {got.tolist()}, expected {expected}"
            return ""
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    def _describe_scheme(self, reason: str, warn: bool = False) -> None:
        if self._scheme == SCHEME_OWNER:
            logger.info(
                "muon: distributed scheme 'owner' over %d ranks (exchange: %s): each of "
                "the %d hidden matrices is orthogonalised on one rank, matrix j on rank "
                "j mod %d, and every rank receives its own rows of every result",
                self._comm.size, self._exchange, len(self._order), self._comm.size,
            )
            return
        text = ("muon: distributed scheme 'all': every rank orthogonalises every "
                "hidden matrix (%s)")
        if warn:
            logger.warning(text + " -- the owner scheme was not available", reason)
        else:
            logger.info(text, reason)

    # --- step -------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        started = time.perf_counter()
        if not self._ready:
            self._setup()

        self._timing = dict.fromkeys(
            ("prepare", "gather", "newton_schulz", "exchange", "apply", "adamw"), 0.0)
        self._profiling = self.profile or self._timed_steps < 3
        first = self.param_groups[0]["params"][0] if self.param_groups[0]["params"] else None
        self._mark: tuple[float, torch.device | None] = (
            time.perf_counter(), _local(first).device if first is not None else None)

        for group in self.param_groups:
            if group["kind"] == ADAMW:
                self._step_adamw(group)
        self._lap("adamw")

        active = [
            (group, param) for group, param in self._order if param.grad is not None
        ]
        applied = 0
        if active:
            if self._scheme == SCHEME_OWNER:
                applied = self._step_muon_owner(active)
            else:
                applied = self._step_muon_all(active)

        elapsed = time.perf_counter() - started
        self.stats["steps"] += 1
        self.stats["muon_updates"] += applied
        self.stats["last_step_seconds"] = elapsed
        self.stats["timing"] = dict(self._timing)
        # The first few real steps only: enough to see the optimizer's share of a
        # step in the log without a line per step. `applied` is zero for the
        # zero-gradient step DCP takes to materialise state before a checkpoint load.
        if applied and self._timed_steps < 3:
            self._timed_steps += 1
            t = self._timing
            logger.info(
                "muon: optimizer step %d took %.3fs for %d hidden matrices, scheme %s "
                "[prepare %.3f, gather %.3f, newton-schulz %.3f, exchange %.3f, "
                "apply %.3f, adamw groups %.3f]",
                self._timed_steps, elapsed, applied, self._scheme, t["prepare"],
                t["gather"], t["newton_schulz"], t["exchange"], t["apply"], t["adamw"],
            )
        return loss

    def _lap(self, phase: str, device: torch.device | None = None) -> None:
        """Charge the time since the previous lap to `phase`. With profiling on, the
        device is drained first, so the figure is the phase's own work and not
        whatever was still queued."""
        if device is not None:
            self._mark = (self._mark[0], device)
        if self._profiling and self._mark[1] is not None:
            _sync(self._mark[1])
        now = time.perf_counter()
        self._timing[phase] += now - self._mark[0]
        self._mark = (now, self._mark[1])

    def _prepare(self, group: dict[str, Any], param: torch.Tensor) -> _Work:
        """Momentum and update direction for one matrix, on this rank's rows.

        Out of place: the buffer is only overwritten once the whole matrix is known
        to be usable, and that is known on every rank at once (`_apply`).
        """
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(param)
        weight = _local(param)
        buffer = _local(state["momentum_buffer"])
        grad = _local(param.grad)
        if grad.dtype != buffer.dtype:
            grad = grad.to(buffer.dtype)
        momentum = float(group["momentum"])
        candidate = buffer.mul(momentum).add_(grad)
        direction = candidate.mul(momentum).add_(grad) if group["nesterov"] else candidate
        ns_dtype = resolve_ns_dtype(self.ns_dtype, weight.device)
        piece = direction if direction.dtype == ns_dtype else direction.to(ns_dtype)
        return _Work(param, group, weight, buffer, candidate, piece, self._full_shape(param))

    def _apply(self, work: _Work, status: int, rows: torch.Tensor | None) -> int:
        """Commit one matrix: momentum, decoupled decay, this rank's rows of the update.

        `status` is the same number on every rank -- it was computed from the whole
        matrix -- so either all ranks apply this update or none does.
        """
        lr = float(work.group["lr"])
        weight_decay = float(work.group["weight_decay"])
        if status == STATUS_NONFINITE:
            # A non-finite gradient somewhere in this matrix, on some rank. Drop the
            # gradient everywhere -- momentum and weights keep their values -- rather
            # than write NaN into the weights. The trainer still reports the
            # non-finite loss that caused it.
            self._count_skip("skipped_nonfinite", work.shape,
                             "non-finite gradient, momentum or Newton-Schulz output")
            return 0
        work.buffer.copy_(work.candidate)
        # Decay with the group LR, step with the shape-adjusted one, as the release
        # does (muon_update_post_orthogonalize).
        if weight_decay != 0.0:
            work.weight.mul_(1.0 - lr * weight_decay)
        if status == STATUS_ZERO:
            # Nothing to orthogonalise. Not an error: it is what the zero-gradient
            # step DCP takes before loading a checkpoint looks like. Decoupled weight
            # decay does not depend on the gradient.
            self.stats["skipped_zero"] += 1
            return 0
        if rows.shape != work.weight.shape:
            raise RuntimeError(
                f"this rank holds {tuple(work.weight.shape)} of a {work.shape} matrix "
                f"but its share of the update is {tuple(rows.shape)}"
            )
        if rows.dtype != work.weight.dtype:
            rows = rows.to(work.weight.dtype)
        # Scale, then subtract, as two elementwise operations rather than one fused
        # `add_(alpha=)`: each is correctly rounded on its own, so a row gets the
        # same bits whether it is updated as part of the whole matrix or as part of
        # one rank's shard.
        work.weight.sub_(rows * (lr * lr_adjust_factor(self.adjust_lr, work.shape)))
        return 1

    def _batches(self, count: int, shape_of) -> list[list[int]]:
        """Indices 0..count-1 cut into runs of one shape, at most `ns_batch` long."""
        runs: list[list[int]] = []
        for index in range(count):
            if runs and len(runs[-1]) < self.ns_batch and shape_of(runs[-1][0]) == shape_of(index):
                runs[-1].append(index)
            else:
                runs.append([index])
        return runs

    def _step_muon_all(self, active: list[tuple[dict[str, Any], torch.Tensor]]) -> int:
        """Every rank gathers every matrix and orthogonalises it; each keeps its rows.

        The reference scheme: only `full_tensor()` and `distribute_tensor`, valid for
        any placement. Walked in runs of one shape so `ns_batch` matrices can share a
        batched Newton-Schulz; at the default of 1 it is one matrix at a time.
        """
        applied = 0
        for run in self._batches(len(active), lambda i: self._full_shape(active[i][1])):
            works = [self._prepare(*active[i]) for i in run]
            device = works[0].weight.device
            self._lap("prepare", device)
            fulls = []
            for work in works:
                full = self._gather_full(work.piece, work.param)
                if tuple(full.shape) != work.shape:
                    raise RuntimeError(
                        f"gathered a {tuple(full.shape)} update for a parameter of "
                        f"shape {work.shape}"
                    )
                fulls.append(full)
            self._lap("gather")
            updates, status = orthogonalize(fulls, self.ns_schedule, fulls[0].dtype)
            statuses = [int(s) for s in status.tolist()]
            self._lap("newton_schulz")
            for work, update, state in zip(works, updates, statuses):
                rows = self._local_rows(update, work.param) if state == STATUS_OK else None
                applied += self._apply(work, state, rows)
            self._lap("apply")
        return applied

    # --- the owner scheme ---------------------------------------------------------

    def _plan(self, active: list[tuple[dict[str, Any], torch.Tensor]]) -> dict[str, Any]:
        """Who orthogonalises what, and where every row sits in every message.

        Matrix k of `active` belongs to rank k mod ranks. Two exchanges per step:

            in    rank s -> owner o   s's rows of every matrix o owns, concatenated
            out   owner o -> rank d   d's rows of every result o computed, each
                                      followed by one element: that matrix's status

        All messages of an exchange are padded to one length (see `_GroupComm`). The
        plan is pure arithmetic on the row table gathered at start-up, identical on
        every rank, and cached per set of active matrices.
        """
        key = tuple(self._index[id(param)] for _, param in active)
        plan = self._plans.get(key)
        if plan is not None:
            return plan
        ranks = self._comm.size
        rows = [[self._rows[r][j] for j in key] for r in range(ranks)]
        cols = [self._full_shape(param)[1] for _, param in active]
        owned = [[k for k in range(len(active)) if k % ranks == o] for o in range(ranks)]
        in_length = max(
            [sum(rows[s][k] * cols[k] for k in owned[o])
             for s in range(ranks) for o in range(ranks)] + [1]
        )
        out_length = max(
            [sum(rows[d][k] * cols[k] + 1 for k in owned[o])
             for d in range(ranks) for o in range(ranks)] + [1]
        )
        starts = [[sum(rows[q][k] for q in range(r)) for k in range(len(active))]
                  for r in range(ranks)]
        plan = dict(rows=rows, cols=cols, owned=owned, starts=starts,
                    in_length=in_length, out_length=out_length)
        self._plans[key] = plan
        return plan

    def _step_muon_owner(self, active: list[tuple[dict[str, Any], torch.Tensor]]) -> int:
        """Each matrix is orthogonalised on one rank; rows travel there and back."""
        comm, me = self._comm, self._comm.rank
        plan = self._plan(active)
        rows, cols, owned = plan["rows"], plan["cols"], plan["owned"]

        works = [self._prepare(group, param) for group, param in active]
        device, dtype = works[0].weight.device, works[0].piece.dtype
        for k, work in enumerate(works):
            if work.piece.shape != (rows[me][k], cols[k]):
                raise RuntimeError(
                    f"this rank's rows of a {work.shape} matrix changed shape since "
                    f"start-up: {tuple(work.piece.shape)}, expected {(rows[me][k], cols[k])}"
                )
        self._lap("prepare", device)

        reference = None
        if not self._self_checked:
            reference = self._reference_rows(works)

        # in: this rank's rows of every matrix, to that matrix's owner.
        send = torch.zeros((comm.size, plan["in_length"]), dtype=dtype, device=device)
        for owner in range(comm.size):
            at = 0
            for k in owned[owner]:
                n = rows[me][k] * cols[k]
                send[owner, at:at + n] = works[k].piece.reshape(-1)
                at += n
        received = comm.all_to_all(send, self._exchange)
        fulls = []
        offsets = [0] * comm.size
        for k in owned[me]:
            parts = []
            for src in range(comm.size):
                n = rows[src][k] * cols[k]
                parts.append(received[src][offsets[src]:offsets[src] + n].view(rows[src][k], cols[k]))
                offsets[src] += n
            fulls.append(torch.cat(parts, dim=0))
        del send, received
        self._lap("gather")

        # Newton-Schulz on the matrices this rank owns. Statuses stay on the device:
        # they are read once, after the second exchange, by every rank alike.
        updates: list[torch.Tensor | None] = [None] * len(fulls)
        status: list[torch.Tensor | None] = [None] * len(fulls)
        for run in self._batches(len(fulls), lambda i: tuple(fulls[i].shape)):
            outs, flags = orthogonalize([fulls[i] for i in run], self.ns_schedule, dtype)
            for position, i in enumerate(run):
                updates[i], status[i] = outs[position], flags[position]
        del fulls
        self._lap("newton_schulz")

        # out: every rank's rows of every result, each followed by its status.
        send = torch.zeros((comm.size, plan["out_length"]), dtype=dtype, device=device)
        for dst in range(comm.size):
            at = 0
            for position, k in enumerate(owned[me]):
                start = plan["starts"][dst][k]
                n = rows[dst][k] * cols[k]
                send[dst, at:at + n] = updates[position][start:start + rows[dst][k]].reshape(-1)
                send[dst, at + n] = status[position].to(dtype)
                at += n + 1
        received = comm.all_to_all(send, self._exchange)
        mine: list[torch.Tensor | None] = [None] * len(works)
        flags = []
        for owner in range(comm.size):
            at = 0
            for k in owned[owner]:
                n = rows[me][k] * cols[k]
                mine[k] = received[owner][at:at + n].view(rows[me][k], cols[k])
                flags.append((k, received[owner][at + n]))
                at += n + 1
        statuses = [STATUS_NONFINITE] * len(works)
        if flags:
            values = torch.stack([flag for _, flag in flags]).to(torch.float32).tolist()
            for (k, _), value in zip(flags, values):
                # Anything that is not exactly one of the codes is treated as unusable.
                statuses[k] = int(value) if value in (0.0, 1.0, 2.0) else STATUS_NONFINITE
        del send, updates
        self._lap("exchange")

        if reference is not None:
            self._self_check(works, statuses, mine, reference)

        applied = 0
        for k, work in enumerate(works):
            applied += self._apply(work, statuses[k], mine[k] if statuses[k] == STATUS_OK else None)
        self._lap("apply")
        return applied

    def _reference_rows(self, works: list[_Work]) -> list[tuple[int, torch.Tensor | None]]:
        """What the every-rank scheme would apply for these matrices: (status, rows)."""
        out = []
        for work in works:
            full = self._gather_full(work.piece, work.param)
            updates, status = orthogonalize([full], self.ns_schedule, full.dtype)
            state = int(status.tolist()[0])
            rows = self._local_rows(updates[0], work.param) if state == STATUS_OK else None
            out.append((state, rows))
        return out

    def _self_check(self, works, statuses, mine, reference) -> None:
        """First update only: the owner scheme against the every-rank scheme, on every
        matrix, before anything is applied.

        The two must agree on which matrices are usable, exactly, and on the rows
        this rank applies, to within what low-precision Newton-Schulz on another
        device can differ by. A wrong owner, a wrong offset or rows from the wrong
        rank give unrelated near-orthogonal matrices -- a relative difference near
        sqrt(2) -- so the threshold does not need to be tight to be decisive.
        """
        worst, compared = 0.0, 0
        for k, work in enumerate(works):
            want_status, want = reference[k]
            if statuses[k] != want_status:
                raise RuntimeError(
                    f"muon self-check: the owner scheme reports status {statuses[k]} for "
                    f"a {work.shape} matrix where the every-rank scheme reports "
                    f"{want_status} (0 usable, 1 zero, 2 non-finite). Set "
                    f"${DISTRIBUTED_ENV}=all to run without the owner scheme."
                )
            if want is None or want.numel() == 0:
                continue
            got = mine[k].to(torch.float32)
            want = want.to(torch.float32)
            scale = float(want.norm())
            gap = float((got - want).norm()) / scale if scale > 0 else float(got.norm())
            worst, compared = max(worst, gap), compared + 1
            if not gap <= SELF_CHECK_TOLERANCE:
                raise RuntimeError(
                    f"muon self-check: this rank's rows of a {work.shape} update differ "
                    f"between the owner scheme and the every-rank scheme by {gap:.3f} "
                    f"(relative; tolerance {SELF_CHECK_TOLERANCE}). The exchange is "
                    f"delivering the wrong rows; refusing to train. Set "
                    f"${DISTRIBUTED_ENV}=all to run without the owner scheme."
                )
        # Decided on the statuses, which every rank has alike -- not on whether this
        # rank happened to hold rows to compare -- so all ranks stop checking on the
        # same step. An all-zero step (DCP materialising state) proves nothing and
        # leaves the check armed.
        if any(state == STATUS_OK for state in statuses):
            self._self_checked = True
            logger.info(
                "muon: owner scheme self-check passed on %d matrices: this rank's rows "
                "match the every-rank scheme, largest relative difference %.2e",
                compared, worst,
            )

    def _step_adamw(self, group: dict[str, Any]) -> None:
        """torch.optim.AdamW's update, on this rank's piece of each tensor.

        Elementwise, so it needs no gather: applying it shard by shard is exactly
        applying it to the whole tensor.
        """
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        beta1, beta2, eps = float(group["beta1"]), float(group["beta2"]), float(group["eps"])
        todo = []
        for param in group["params"]:
            if param.grad is None:
                continue
            state = self.state[param]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            exp_avg = _local(state["exp_avg"])
            grad = _local(param.grad)
            if grad.dtype != exp_avg.dtype:
                grad = grad.to(exp_avg.dtype)
            todo.append((param, state, exp_avg, grad))
        if not todo:
            return
        # One read of the device for the whole group, not one per tensor.
        finite = torch.stack([torch.isfinite(grad).all() for _, _, _, grad in todo]).tolist()
        for (param, state, exp_avg, grad), usable in zip(todo, finite):
            if not usable:
                self._count_skip(
                    "skipped_nonfinite", tuple(param.shape), "non-finite gradient (AdamW group)"
                )
                continue
            weight = _local(param)
            exp_avg_sq = _local(state["exp_avg_sq"])
            state["step"] = int(state["step"]) + 1
            step = state["step"]
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            bias1 = 1.0 - beta1**step
            bias2 = 1.0 - beta2**step
            denom = exp_avg_sq.sqrt().div_(math.sqrt(bias2)).add_(eps)
            if weight_decay != 0.0:
                weight.mul_(1.0 - lr * weight_decay)
            weight.addcdiv_(exp_avg, denom, value=-lr / bias1)

    def _count_skip(self, key: str, shape: tuple[int, ...], reason: str) -> None:
        self.stats[key] += 1
        # First few, then powers of two: a diverged run skips every tensor on every
        # step, and that must not become the log.
        self._warned_skips += 1
        n = self._warned_skips
        if n <= 3 or (n & (n - 1)) == 0:
            logger.warning(
                "muon: skipped the update of a %s tensor (%s); weights and momentum "
                "left unchanged. %d update(s) skipped so far.",
                "x".join(map(str, shape)), reason, n,
            )


def build_muon(
    named_parameters: Iterable[tuple[str, torch.Tensor]], settings: MuonSettings
) -> Muon:
    """Route `named_parameters` and build the optimizer for them."""
    groups = build_param_groups(named_parameters, settings)
    return Muon(
        groups,
        lr=settings.lr,
        weight_decay=settings.weight_decay,
        momentum=settings.momentum,
        nesterov=settings.nesterov,
        betas=(settings.beta1, settings.beta2),
        eps=settings.eps,
        ns_steps=settings.ns_steps,
        ns_coefficients=settings.ns_coefficients,
        ns_dtype=settings.ns_dtype,
        adjust_lr=settings.adjust_lr,
        distributed=settings.distributed,
        ns_batch=int(os.environ.get(NS_BATCH_ENV, "1") or 1),
    )


def optimizer_state_bytes(optimizer: Optimizer) -> int:
    """Bytes of tensor state the optimizer holds on this rank."""
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                local = _local(value)
                total += local.numel() * local.element_size()
    return total
