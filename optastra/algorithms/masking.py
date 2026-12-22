"""
Which patches a masked-image objective hides.

A `PatchMasker` only draws masks: it knows nothing about the model or the loss,
so the masking strategy is swapped by name in the algorithm's config:

    Algorithm.create("ibot", masker=("random_patch_mask", {"ratio": (0.3, 0.6)}))

To add one, subclass `PatchMasker`, implement `sample_mask` and register it.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

import numpy as np
import torch

from ..core.factory import Factory
from ..core.registry import FamilyRegistry


__all__ = ["PatchMasker", "PatchMaskConfig", "BlockPatchMaskConfig", "RandomPatchMask", "BlockPatchMask"]


@dataclass
class PatchMaskConfig:
    # Fraction of the patches hidden in a masked image, drawn uniformly per image.
    ratio: tuple[float, float] = (0.1, 0.5)
    # Chance that an image is masked at all.
    probability: float = 0.5

    def __post_init__(self):
        low, high = self.ratio
        if not 0 <= low <= high <= 1:
            raise ValueError(f"ratio must satisfy 0 <= low <= high <= 1, got {self.ratio}.")
        if not 0 <= self.probability <= 1:
            raise ValueError(f"probability must be in [0, 1], got {self.probability}.")


class PatchMasker(ABC, Factory["PatchMasker"]):
    """Called as `masker(batch_size, (grid_h, grid_w))`; returns a (batch_size, grid_h * grid_w)
    bool tensor on the CPU, True = masked, row-major like a ViT's patch tokens.

    This class decides which images are masked and how many patches each one loses;
    subclasses decide which patches. Randomness derives from torch's global generator,
    which checkpoints save and restore."""

    _registry = FamilyRegistry("patch_masker")

    def __init__(self, cfg: PatchMaskConfig):
        self.cfg = cfg

    @abstractmethod
    def sample_mask(self, grid_size: tuple[int, int], count: int, rng: np.random.Generator) -> np.ndarray:
        """A (grid_h, grid_w) bool array with exactly `count` True entries."""
        raise NotImplementedError

    def __call__(self, batch_size: int, grid_size: tuple[int, int]) -> torch.Tensor:
        # numpy: many tiny array operations per image, which are far slower as torch calls
        rng = np.random.default_rng(int(torch.randint(2**62, ())))
        num_patches = grid_size[0] * grid_size[1]
        masks = np.zeros((batch_size, num_patches), dtype=bool)
        for i in range(batch_size):
            if rng.random() >= self.cfg.probability:
                continue
            count = int(rng.uniform(*self.cfg.ratio) * num_patches)
            if count > 0:
                masks[i] = self.sample_mask(grid_size, count, rng).reshape(-1)
        return torch.from_numpy(masks)


def _add_random_patches(mask: np.ndarray, count: int, rng: np.random.Generator) -> None:
    """Mask `count` more patches, uniformly among the free ones (in place)."""
    free = np.flatnonzero(~mask)
    mask.reshape(-1)[rng.choice(free, size=count, replace=False)] = True


class RandomPatchMask(PatchMasker):
    """Every patch is equally likely to be masked, independently of its neighbours."""

    def sample_mask(self, grid_size, count, rng):
        mask = np.zeros(grid_size, dtype=bool)
        _add_random_patches(mask, count, rng)
        return mask


@dataclass
class BlockPatchMaskConfig(PatchMaskConfig):
    min_block_patches: int = 4
    # Height / width of a block, drawn log-uniformly.
    aspect_ratio: tuple[float, float] = (0.3, 1 / 0.3)


class BlockPatchMask(PatchMasker):
    """Blockwise masking (BEiT, Bao et al., 2021; used by iBOT and DINOv2): rectangles are
    placed until the target count is reached. Hiding whole regions is harder to solve by
    copying from adjacent patches. The last few patches that no block fits are drawn at random."""

    def sample_mask(self, grid_size, count, rng):
        height, width = grid_size
        log_aspect = [math.log(a) for a in self.cfg.aspect_ratio]
        mask = np.zeros(grid_size, dtype=bool)
        remaining = count
        while remaining >= self.cfg.min_block_patches:
            for _ in range(10):
                area = rng.uniform(self.cfg.min_block_patches, remaining)
                aspect = math.exp(rng.uniform(*log_aspect))
                h, w = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
                if not (0 < h <= height and 0 < w <= width):
                    continue
                top, left = rng.integers(height - h + 1), rng.integers(width - w + 1)
                block = mask[top:top + h, left:left + w]
                added = block.size - int(block.sum())
                if 0 < added <= remaining:
                    block[...] = True
                    remaining -= added
                    break
            else:
                break   # no block fits any more
        if remaining:
            _add_random_patches(mask, remaining, rng)
        return mask


@PatchMasker.register(config=PatchMaskConfig())
def random_patch_mask(cfg: PatchMaskConfig) -> RandomPatchMask:
    return RandomPatchMask(cfg)


@PatchMasker.register(config=BlockPatchMaskConfig())
def block_patch_mask(cfg: BlockPatchMaskConfig) -> BlockPatchMask:
    return BlockPatchMask(cfg)
