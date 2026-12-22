from __future__ import annotations
from dataclasses import replace

import torch.nn as nn
import torch.optim as optim

from .param_groups import build_param_groups, ParamGroupConfig
from ..core.component_ref import ComponentRef
from ..core.factory import Factory
from ..core.registry import FamilyRegistry


__all__ = ["Optimizer"]


class Optimizer(Factory["Optimizer"]):
    """Factory only -- doesn't wrap or replace torch.optim.Optimizer at runtime,
    it just constructs one correctly, including param groups.

    Registered optimizer configs are expected to have `lr` and
    `weight_decay` fields: both are threaded into every param group
    (`build_param_groups`), so per-group LR multipliers and the no-decay
    bucket (norm/bias/pos_embed/...) are applied on top of them.

        Optimizer.create("adamw", model, lr=1e-3, lr_multipliers={"backbone": 0.1})

    `lr_multipliers` is short for the field of that name in `param_groups`,
    and wins over it."""

    _registry = FamilyRegistry("optimizer")
    _extra_options = ("lr_multipliers",)

    @classmethod
    def create(
        cls,
        name: str | dict | ComponentRef,
        model: nn.Module,
        *,
        param_groups: ParamGroupConfig | None = None,
        lr_multipliers: dict[str, float] | None = None,
        **overrides,
    ) -> optim.Optimizer:
        ref = cls._to_ref(name, overrides)
        lr_multipliers = lr_multipliers if lr_multipliers is not None else ref.overrides.pop("lr_multipliers", None)
        ref, cfg = cls._configure(ref, {})

        param_groups = param_groups or ParamGroupConfig()
        if lr_multipliers is not None:
            param_groups = replace(param_groups, lr_multipliers=lr_multipliers)
        groups = build_param_groups(
            model, param_groups, base_lr=cfg.lr, base_weight_decay=getattr(cfg, "weight_decay", 0.0),
        )
        return cls._registry.get_entrypoint(ref.name)(groups, cfg)
