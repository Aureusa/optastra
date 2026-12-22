"""Scalar schedules: plain functions of the step, for anything that is not a learning
rate (EMA momentum, temperature, weight decay). LR schedules are `Scheduler`s."""
from __future__ import annotations

import math


__all__ = ["cosine_schedule", "linear_warmup"]


def cosine_schedule(start: float, end: float, step: int, total_steps: int | None) -> float:
    """Half-cosine from `start` (step 0) to `end` (step `total_steps`), flat after that.
    Constant `start` when the total number of steps is unknown."""
    if not total_steps:
        return start
    progress = min(step / total_steps, 1.0)
    return end - (end - start) * (math.cos(math.pi * progress) + 1) / 2


def linear_warmup(start: float, end: float, step: int, warmup_steps: int) -> float:
    """Linear from `start` (step 0) to `end` (step `warmup_steps`), flat after that."""
    if step >= warmup_steps:
        return end
    return start + (end - start) * step / warmup_steps
