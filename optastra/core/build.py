from __future__ import annotations
from ..architectures.base import Architecture
from ..architectures.sequential import SequentialModel
from ..tasks import Task
from ..optim import Optimizer, Scheduler
from .experiment import ExperimentConfig
from .component_ref import ComponentRef


def build_experiment_from_config(cfg: ExperimentConfig) -> dict:
    model = Architecture.create(cfg.architecture.name, **cfg.architecture.overrides)
    task = Task.create(cfg.task.name, **cfg.task.overrides)
    optimizer = Optimizer.create(cfg.optimizer.name, model, **cfg.optimizer.overrides)
    scheduler = Scheduler.create(cfg.scheduler.name, optimizer, **cfg.scheduler.overrides) if cfg.scheduler else None
    return {"model": model, "task": task, "optimizer": optimizer, "scheduler": scheduler}


def build_sequential_model(
        backbone: str | dict | ComponentRef,
        necks: list | str | dict | ComponentRef | None,
        head: str | dict | ComponentRef,
        describe: bool = False,
    ) -> SequentialModel:
    """
    Backbone -> neck(s) -> head, each wired to the output of the one before it.
    Short for `Architecture.create("sequential", backbone=..., necks=..., head=...)`.

    Each part is a name, or a name with options in any form `coerce_to_ref()` takes:

        build_sequential_model({"name": "resnet50", "in_channels": 5}, ["global_avg_pool"],
                               {"name": "vanilla_classification_head", "num_classes": 3})

    :param necks: a list, or a single neck, or None.
    :param describe: print every part's configuration.
    """
    model = Architecture.create("sequential", backbone=backbone, necks=necks, head=head)
    if describe:
        titles = ["Backbone:", *(f"Neck {i}:" for i in range(len(model) - 2)), "Head:"]
        for title, part in zip(titles, model):
            print(title)
            part.describe_instance()
    return model
