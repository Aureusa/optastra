from dataclasses import dataclass
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from .scheduler_base import Scheduler
from .schedules import linear_warmup


__all__ = ["WarmupConstantConfig", "warmup_constant"]


@dataclass
class WarmupConstantConfig:
    warmup_steps: int = 500
    warmup_start_factor: float = 0.01   # warmup begins at this fraction of base_lr


@Scheduler.register(config=WarmupConstantConfig())
def warmup_constant(optimizer: optim.Optimizer, cfg: WarmupConstantConfig) -> lr_scheduler.LambdaLR:
    """Linear warmup, then a constant LR: for runs whose length early stopping decides."""
    return lr_scheduler.LambdaLR(optimizer, lambda step: linear_warmup(cfg.warmup_start_factor, 1.0, step, cfg.warmup_steps))
