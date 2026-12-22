from __future__ import annotations

import random

import numpy as np
import torch

__all__ = ["seed_everything"]


def seed_everything(seed: int) -> None:
    """Seed Python, numpy, torch (CPU and GPU) and optastra's transforms.

    Call it before building the model and the data loaders, with the same seed
    on every process: the model then starts equal everywhere, and
    `build_dataloader` still gives each process its own augmentations."""
    from ..transforms.rng import seed_transforms   # transforms import core
    from .distributed import get_rank

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    seed_transforms((seed + get_rank()) % 2**63)
