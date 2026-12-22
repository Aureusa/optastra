from ..core.component_ref import ComponentRef
from .base import Transform


__all__ = ["Compose"]


class Compose(Transform):
    """Runs transforms one after the other. Each is a callable, or names a
    registered transform: `Compose(["to_float", {"name": "random_hflip", "p": 0.5}])`.

    Not registered -- built directly, since its 'config' is a list of
    other Transforms, not a flat dataclass."""
    def __init__(self, transforms: list[Transform | str | dict | ComponentRef]):
        self.transforms = [t if callable(t) else Transform.create(t) for t in transforms]

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample
    