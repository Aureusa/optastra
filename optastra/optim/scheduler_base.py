# optim/scheduler_base.py
from __future__ import annotations
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from ..core.component_ref import ComponentRef
from ..core.factory import Factory
from ..core.registry import FamilyRegistry


__all__ = ["Scheduler"]


class Scheduler(Factory["Scheduler"]):
    """Factory only, same shape as Optimizer.create -- constructs a real
    torch.optim.lr_scheduler.LRScheduler, doesn't wrap or replace it."""

    _registry = FamilyRegistry("scheduler")

    @classmethod
    def create(cls, name: str | dict | ComponentRef, optimizer: optim.Optimizer, **overrides) -> lr_scheduler.LRScheduler:
        ref, cfg = cls._configure(name, overrides)
        return cls._registry.get_entrypoint(ref.name)(optimizer, cfg)
    