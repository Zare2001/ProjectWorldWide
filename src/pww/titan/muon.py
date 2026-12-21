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

The cost is that the orthogonalisation is repeated on every rank. The release avoids
that with an all-to-all: matrices are processed in batches of world_size, rank r
receives all shards of matrix r, orthogonalises that one, and a second all-to-all
sends the rows back (Dion's distributed Muon, Ahn et al. 2025). That is world_size
times less arithmetic for the same bytes moved, but it needs `dist.all_to_all`
(NCCL/MPI only), assumes rows divisible by world_size, and cannot be exercised
without GPUs, so it is not what runs here. scripts/bench/muon_smoke.py measures what
the simple scheme costs per step.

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


def newton_schulz(
    matrix: torch.Tensor,
    schedule: tuple[tuple[float, float, float], ...],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Approximate the orthogonal polar factor U V^T of `matrix` = U S V^T.

    X <- a X + b (X X^T) X + c (X X^T)^2 X, after scaling X to Frobenius norm 1 so
    its spectral norm is at most 1. A tall matrix is transposed first so the Gram
    matrix X X^T is the small side.

    The singular values of the result are not exactly 1: with the paper's quintic
    they land in roughly [0.68, 1.13] (the slope at zero is maximised at the cost
    of convergence at one). Directions whose singular value is below about 1e-3 of
    the Frobenius norm are not lifted all the way in five steps, and null
    directions stay null, so a rank-deficient input gives a partial isometry.

    The norm is taken in float32 whatever `dtype` is: a bfloat16 reduction over
    millions of elements is the one step of this that is not robust to precision.
    A zero or non-finite input is the caller's to reject (see `Muon._step_muon`);
    here it returns zeros or NaN respectively.
    """
    if matrix.ndim != 2:
        raise ValueError(f"newton_schulz takes a matrix, got shape {tuple(matrix.shape)}")
    wide = matrix.to(torch.float32)
    tall = wide.size(0) > wide.size(1)
    if tall:
        wide = wide.mT
    # No additive epsilon (the references add 1e-7): the caller never passes zero,
    # and an epsilon makes the result depend on the scale of a small input.
    x = (wide / wide.norm().clamp_min(_TINY)).to(dtype)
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

    Memory: one buffer per hidden-matrix element against AdamW's two.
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
    ) -> None:
        if adjust_lr not in ADJUST_LR_MODES:
            raise ValueError(f"adjust_lr must be one of {ADJUST_LR_MODES}, got {adjust_lr!r}")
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
        self.stats: dict[str, float] = {
            "steps": 0,
            "muon_updates": 0,
            "skipped_nonfinite": 0,
            "skipped_zero": 0,
            "last_step_seconds": 0.0,
        }
        self._shards_verified = False
        self._timed_steps = 0
        self._warned_skips = 0

    # --- sharding seams. The three places a DTensor differs from a tensor. ------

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

    def _verify_shards(self) -> None:
        """Once, before the first update: gather every sharded hidden matrix and take
        this rank's rows back out; they must be the rows it holds.

        `_gather_full` and `_local_rows` are each torch's own code, but the update is
        only right if they agree with each other about which rows are whose, on the
        torch build and mesh actually in use. If they did not, every step would write
        another rank's rows of the update into this rank's weights and nothing would
        raise -- the loss would just be bad. One round trip per matrix, exact
        comparison, at start-up, turns that into an error.
        """
        self._shards_verified = True
        checked = 0
        for group in self.param_groups:
            if group["kind"] != MUON:
                continue
            for param in group["params"]:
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

    # --- step -------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        started = time.perf_counter()
        if not self._shards_verified:
            self._verify_shards()

        applied = 0
        for group in self.param_groups:
            if group["kind"] == MUON:
                applied += self._step_muon(group)
            else:
                self._step_adamw(group)

        elapsed = time.perf_counter() - started
        self.stats["steps"] += 1
        self.stats["muon_updates"] += applied
        self.stats["last_step_seconds"] = elapsed
        # The first few real steps only: enough to see the optimizer's share of a
        # step in the log without a line per step. `applied` is zero for the
        # zero-gradient step DCP takes to materialise state before a checkpoint load.
        if applied and self._timed_steps < 3:
            self._timed_steps += 1
            logger.info(
                "muon: optimizer step %d took %.3fs for %d hidden matrices "
                "(host wall time; includes waiting on the device)",
                self._timed_steps, elapsed, applied,
            )
        return loss

    def _step_muon(self, group: dict[str, Any]) -> int:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        applied = 0
        for param in group["params"]:
            if param.grad is None:
                continue
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            weight = _local(param)
            buffer = _local(state["momentum_buffer"])
            grad = _local(param.grad).to(buffer.dtype)

            # Out of place: the buffer is only overwritten once the gathered matrix
            # is known to be usable, and that is known on every rank at once.
            candidate = buffer.mul(momentum).add_(grad)
            direction = candidate.mul(momentum).add_(grad) if nesterov else candidate

            ns_dtype = resolve_ns_dtype(self.ns_dtype, weight.device)
            full = self._gather_full(direction.to(ns_dtype), param)
            shape = self._full_shape(param)
            if tuple(full.shape) != shape:
                raise RuntimeError(
                    f"gathered a {tuple(full.shape)} update for a parameter of shape {shape}"
                )

            norm = float(full.to(torch.float32).norm())
            if not math.isfinite(norm):
                # A non-finite gradient somewhere in this matrix, on some rank. Drop
                # the gradient everywhere -- momentum and weights keep their values --
                # rather than write NaN into the weights. The trainer still reports
                # the non-finite loss that caused it.
                self._count_skip("skipped_nonfinite", shape, "non-finite gradient or momentum")
                continue
            if norm == 0.0:
                # Nothing to orthogonalise. Not an error: it is what the
                # zero-gradient step DCP takes before loading a checkpoint looks
                # like. Decoupled weight decay does not depend on the gradient.
                buffer.copy_(candidate)
                if weight_decay != 0.0:
                    weight.mul_(1.0 - lr * weight_decay)
                self.stats["skipped_zero"] += 1
                continue

            update = newton_schulz(full, self.ns_schedule, ns_dtype)
            rows = self._local_rows(update, param)
            if rows.shape != weight.shape:
                raise RuntimeError(
                    f"this rank holds {tuple(weight.shape)} of a {shape} matrix but its "
                    f"share of the update is {tuple(rows.shape)}"
                )
            if not bool(torch.isfinite(rows).all()):
                self._count_skip("skipped_nonfinite", shape, "non-finite Newton-Schulz output")
                continue

            buffer.copy_(candidate)
            # Decay with the group LR, step with the shape-adjusted one, as the
            # release does (muon_update_post_orthogonalize).
            if weight_decay != 0.0:
                weight.mul_(1.0 - lr * weight_decay)
            # Scale, then subtract, as two elementwise operations rather than one
            # fused `add_(alpha=)`: each is correctly rounded on its own, so a row
            # gets the same bits whether it is updated as part of the whole matrix
            # or as part of one rank's shard.
            weight.sub_(rows.to(weight.dtype) * (lr * lr_adjust_factor(self.adjust_lr, shape)))
            applied += 1
        return applied

    def _step_adamw(self, group: dict[str, Any]) -> None:
        """torch.optim.AdamW's update, on this rank's piece of each tensor.

        Elementwise, so it needs no gather: applying it shard by shard is exactly
        applying it to the whole tensor.
        """
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        beta1, beta2, eps = float(group["beta1"]), float(group["beta2"]), float(group["eps"])
        for param in group["params"]:
            if param.grad is None:
                continue
            state = self.state[param]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            weight = _local(param)
            exp_avg = _local(state["exp_avg"])
            exp_avg_sq = _local(state["exp_avg_sq"])
            grad = _local(param.grad).to(exp_avg.dtype)
            if not bool(torch.isfinite(grad).all()):
                self._count_skip(
                    "skipped_nonfinite", tuple(param.shape), "non-finite gradient (AdamW group)"
                )
                continue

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
