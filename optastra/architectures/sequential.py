from __future__ import annotations
from dataclasses import dataclass, field

from torch import nn

from ..backbones import Backbone
from ..core.component_ref import ComponentRef, ComponentRefConfigMixin, coerce_to_ref, component_field
from ..heads import Head
from ..necks import Neck
from .base import Architecture


__all__ = ["SequentialConfig", "SequentialModel"]


@dataclass
class SequentialConfig(ComponentRefConfigMixin):
    backbone: ComponentRef = component_field(Backbone)      # required
    necks: list[ComponentRef] = field(default_factory=list)
    head: ComponentRef = component_field(Head)              # required

    def __post_init__(self):
        super().__post_init__()
        necks = self.necks or []
        if isinstance(necks, (str, dict, ComponentRef)) or (len(necks) == 2 and isinstance(necks[1], dict) and "name" not in necks[1]):
            necks = [necks]     # one neck, not in a list
        self.necks = [coerce_to_ref(neck) for neck in necks]


class SequentialModel(nn.Sequential):
    """Backbone -> neck(s) -> head. Parameters keep the plain nn.Sequential names
    ("0.", "1.", ...); `model.backbone` and `model.head` are the readable way in,
    and `lr_multipliers={"backbone": 0.1}` understands them."""

    @property
    def backbone(self) -> nn.Module:
        return self[0]

    @property
    def head(self) -> nn.Module:
        return self[-1]


@Architecture.register(config=SequentialConfig())
def sequential(cfg: SequentialConfig) -> SequentialModel:
    parts = [cfg.backbone.resolve(Backbone)]
    for neck in cfg.necks:
        parts.append(neck.resolve(Neck, in_spec=parts[-1].out_spec))
    return SequentialModel(*parts, cfg.head.resolve(Head, in_spec=parts[-1].out_spec))
