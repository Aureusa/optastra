from __future__ import annotations
import torch.optim.lr_scheduler as lr_scheduler

from .base import Hook
from ..state import TrainerState


class SchedulerHook(Hook):
    """Steps an LR scheduler after every training iteration. Trainer/Task
    never know a scheduler exists -- same boundary as EMAHook."""

    def __init__(self, scheduler: lr_scheduler.LRScheduler, log_lr: bool = True):
        self.scheduler = scheduler
        self.log_lr = log_lr

    def after_step(self, state: TrainerState) -> None:
        if self.log_lr:
            # The rate this step used, so read before the scheduler moves on. The first group's
            # is representative even with multipliers: every group follows the same relative curve.
            state.storage.put_scalar("lr", self.scheduler.get_last_lr()[0])
        self.scheduler.step()

    def state_dict(self) -> dict:
        return {"scheduler": self.scheduler.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.scheduler.load_state_dict(state["scheduler"])
