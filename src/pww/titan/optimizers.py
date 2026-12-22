"""torchtitan's optimizer builder, plus Muon.

`build_optimizers` is what both train specs hand to torchtitan as
`build_optimizers_fn`. For every optimizer torchtitan knows it is torchtitan's own
builder, untouched; `[optimizer] name = "Muon"` -- which torchtitan would reject
with "Optimizer Muon not added" -- builds `muon.Muon` instead, inside a container
torchtitan's trainer, LR scheduler and checkpointer treat exactly like the stock one.

Only the construction differs from `OptimizersContainer`: the stock container calls
`optimizer_cls(model.parameters(), **kwargs)`, and Muon needs the parameter *names*
to tell a hidden matrix from the embedding. `step`, `zero_grad`, `state_dict` and
`load_state_dict` are inherited, so optimizer state is checkpointed through the same
DCP path (`get_optimizer_state_dict` with a flattened state dict) as AdamW's.
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from torchtitan.components.optimizer import OptimizersContainer
from torchtitan.components.optimizer import build_optimizers as build_stock_optimizers

from ..delta import canonical_param_key
from ..logging_utils import get_logger
from .muon import Muon, MuonSettings, build_muon, settings_from_optimizer_config

logger = get_logger("pww.titan.optimizers")

MUON_NAME = "muon"


class MuonOptimizersContainer(OptimizersContainer):
    """One `Muon` per model part, behind torchtitan's container interface."""

    optimizers: list[Muon]

    def __init__(self, model_parts: list[nn.Module], settings: MuonSettings) -> None:
        all_params = []
        self.optimizers = []
        self.model_parts = model_parts
        self.settings = settings
        for model in self.model_parts:
            # Canonical names: activation checkpointing and torch.compile insert
            # wrapper segments into the module path, and the routing is by name.
            named = [
                (canonical_param_key(name), param)
                for name, param in model.named_parameters()
                if param.requires_grad
            ]
            optimizer = build_muon(named, settings)
            self.optimizers.append(optimizer)
            for group in optimizer.param_groups:
                all_params.extend(group["params"])
        self._validate_length(len(self.model_parts))
        self._post_init(all_params, {"lr": settings.lr})


def build_optimizers(
    model_parts: list[nn.Module],
    optimizer_config: Any,
    parallel_dims: Any,
    ft_manager: Any = None,
) -> OptimizersContainer:
    """torchtitan's `build_optimizers`, with `name = "Muon"` added."""
    name = str(optimizer_config.name)
    if name.lower() != MUON_NAME:
        return build_stock_optimizers(
            model_parts=model_parts,
            optimizer_config=optimizer_config,
            parallel_dims=parallel_dims,
            ft_manager=ft_manager,
        )

    if optimizer_config.early_step_in_backward:
        raise NotImplementedError(
            "optimizer.early_step_in_backward is not supported with Muon: the update "
            "of a sharded matrix is a collective and cannot run from a backward hook"
        )
    if ft_manager is not None and getattr(ft_manager, "enabled", False):
        raise NotImplementedError("torchft is not supported with Muon")
    if getattr(parallel_dims, "pp_enabled", False) or len(model_parts) != 1:
        raise NotImplementedError(
            "Muon is not supported with pipeline parallelism: each rank would hold "
            "different layers, and the per-matrix gather assumes every rank walks "
            "the same parameters in the same order"
        )
    if getattr(parallel_dims, "tp_enabled", False):
        logger.warning(
            "Muon with tensor parallelism is untested: the gather and re-shard are "
            "placement-agnostic, but only dim-0 (FSDP) sharding has been exercised"
        )

    settings = settings_from_optimizer_config(optimizer_config)
    logger.info(
        "inner optimizer: Muon for hidden matrices (lr %.3e), AdamW for embedding / "
        "head / 1-D tensors (lr %.3e x group factor, betas (%g, %g)); weight decay %g; "
        "muon_distributed = %s",
        settings.lr, settings.adamw_base_lr, settings.beta1, settings.beta2,
        settings.weight_decay, settings.distributed,
    )
    return MuonOptimizersContainer(model_parts, settings)
