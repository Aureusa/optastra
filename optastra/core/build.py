from __future__ import annotations
from torch import nn

from ..architectures.base import Architecture
from ..backbones import Backbone
from ..necks import Neck
from ..heads import Head
from ..tasks import Task
from ..optim import Optimizer, Scheduler
from .experiment import ExperimentConfig
from .component_ref import ComponentRef, coerce_to_ref


def build_experiment_from_config(cfg: ExperimentConfig) -> dict:
    model = Architecture.create(cfg.architecture.name, **cfg.architecture.overrides)
    task = Task.create(cfg.task.name, **cfg.task.overrides)
    optimizer = Optimizer.create(cfg.optimizer.name, model, **cfg.optimizer.overrides)
    scheduler = Scheduler.create(cfg.scheduler.name, optimizer, **cfg.scheduler.overrides) if cfg.scheduler else None
    return {"model": model, "task": task, "optimizer": optimizer, "scheduler": scheduler}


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


def build_sequential_model(
        backbone: ComponentRef,
        necks: list[ComponentRef],
        head: ComponentRef,
        describe: bool = False,
    ) -> SequentialModel:
    """
    Build a sequential model architecture from the given backbone, necks, and head.
    The model is structured as follows:
    Backbone-> Neck(s) -> Head

    Each argument accepts a ComponentRef, or the friendly shorthand forms
    coerce_to_ref() understands (a name string, a (name, overrides)
    tuple, or a {"name":..., "overrides":...} dict).

    :param backbone: ComponentRef for the backbone.
    :param necks: List of ComponentRefs for the necks.
    :param head: ComponentRef for the head.
    :param describe: Whether to print the model description.
    """
    backbone = coerce_to_ref(backbone)
    necks = [coerce_to_ref(neck) for neck in (necks or [])]
    head = coerce_to_ref(head)

    bb = Backbone.create(backbone.name, **backbone.overrides)
    out_spec = bb.out_spec
    neck_modules = []
    for neck in necks:
        neck_module = Neck.create(neck.name, **neck.overrides, in_spec=out_spec)
        neck_modules.append(neck_module)
        out_spec = neck_module.out_spec
    head_module = Head.create(head.name, **head.overrides, in_spec=out_spec)
    model = SequentialModel(
        *([bb] + neck_modules + [head_module])
    )
    if describe:
        print("Backbone:")
        bb.describe_instance()
        for i, neck_module in enumerate(neck_modules):
            print(f"Neck {i}:")
            neck_module.describe_instance()
        print("Head:")
        head_module.describe_instance()
    return model
