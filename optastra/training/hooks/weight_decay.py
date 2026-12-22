from __future__ import annotations

from .base import Hook
from ..state import TrainerState
from ...optim.schedules import cosine_schedule


class WeightDecayScheduleHook(Hook):
    """
    Moves the optimizer's weight decay from `start` to `end` along a cosine,
    e.g. 0.04 -> 0.4 as in DINO's ViT recipe.

    Only parameter groups that are decayed at all are touched: the no-decay
    group (biases, norms, positional embeddings) keeps its 0. So create the
    optimizer with a non-zero `weight_decay`; its value is replaced by `start`.

    The value depends only on the iteration, so a resumed run continues
    exactly where it stopped.

    :param total_steps: length of the schedule in optimizer steps. None = the
        Trainer's max_iter.
    """

    def __init__(self, start: float, end: float, total_steps: int | None = None, log: bool = True):
        if start <= 0 or end <= 0:
            # 0 is how a group says "never decay me"
            raise ValueError(f"start and end must be > 0, got {start} and {end}.")
        self.start, self.end, self.total_steps, self.log = start, end, total_steps, log

    def _apply(self, state: TrainerState, step: int) -> float:
        value = cosine_schedule(self.start, self.end, step, self.total_steps or state.max_iter)
        for group in state.optimizer.param_groups:
            if group["weight_decay"] != 0:
                group["weight_decay"] = value
        return value

    def before_train(self, state: TrainerState) -> None:
        if all(group.get("weight_decay", 0) == 0 for group in state.optimizer.param_groups):
            raise ValueError(
                "WeightDecayScheduleHook found no parameter group with weight decay. "
                "Create the optimizer with weight_decay > 0."
            )
        self._apply(state, state.start_iter)   # after ResumeHook (priority 0) has set start_iter

    def after_step(self, state: TrainerState) -> None:
        value = self._apply(state, state.iter + 1)   # used by the next step
        if self.log:
            state.storage.put_scalar("weight_decay", value)
