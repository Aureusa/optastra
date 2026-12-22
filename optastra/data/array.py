from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch.utils.data import Dataset

from .sample import Sample


__all__ = ["ArrayDataset"]


class ArrayDataset(Dataset):
    """
    Images and targets that are already in memory, as arrays or tensors:

        ArrayDataset(images, {"labels": labels}, transform=["random_hflip", {"name": "normalize", ...}])

    :param images: (N, C, H, W). Floating point images are returned as float32.
    :param targets: name -> N values, with the names the task expects ("labels", "values", ...).
    :param transform: a callable on a Sample, or a list as `Compose` takes it.
    """

    def __init__(self, images, targets: Mapping[str, Any] | None = None, transform: Callable | list | None = None):
        from ..transforms import Compose    # transforms import data
        self.images = images
        self.targets = dict(targets or {})
        self.transform = Compose(transform) if isinstance(transform, (list, tuple)) else transform
        for name, values in self.targets.items():
            if len(values) != len(images):
                raise ValueError(f"{len(images)} images but {len(values)} values for {name!r}.")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Sample:
        image = torch.as_tensor(self.images[index])
        image = image.float() if image.is_floating_point() else image
        # clone: a transform that works in place must not change the data for the next epoch
        sample = Sample(image=image.clone(), target={k: torch.as_tensor(v[index]).clone() for k, v in self.targets.items()})
        return self.transform(sample) if self.transform is not None else sample
