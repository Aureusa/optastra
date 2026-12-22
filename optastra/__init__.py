"""Optastra: a modular computer vision framework built on PyTorch.

Importing this package registers every built-in component family
(backbones, necks, heads, tasks, algorithms, architectures, optimizers,
schedulers, proposal generators, region extractors, transforms) so that
``Backbone.create("resnet50")`` and friends work immediately -- no manual
``bootstrap()`` call required.

See ``docs/getting-started.md`` for a walkthrough and ``docs/concepts.md``
for how the Registry -> Factory -> ComponentRef pieces fit together.
"""
from __future__ import annotations

from .core.bootstrap import bootstrap

bootstrap()

from .core.factory import (
    Factory,
    SpecFactory,
    list_all_registered_components,
    list_all_registered_families,
    get_component_parameters,
)
from .core.component_ref import ComponentRef, component_field, config_from_plain, config_to_plain
from .core.build import build_sequential_model, SequentialModel
from .core.seed import seed_everything
from .core.describe import count_parameters

from .backbones import Backbone
from .necks import Neck
from .heads import Head
from .tasks import StagedTask, Step, Task, read_output
from .decoders import Decoder
from .algorithms.base import Algorithm
from .algorithms.masking import PatchMasker
from .architectures import Architecture
from .proposal_generators import ProposalGenerator
from .region_extractors import RegionExtractor
from .optim import Optimizer, Scheduler
from .transforms import Transform, BatchTransform
from .training import Trainer, Run, fit, load_run, steps_per_epoch
from .data import ArrayDataset, Sample, build_dataloader
from .data.collate import CollateFn
from .core import distributed
from .core.distributed import init_distributed, is_main_process

__all__ = [
    "bootstrap",
    "Factory",
    "SpecFactory",
    "list_all_registered_components",
    "list_all_registered_families",
    "get_component_parameters",
    "ComponentRef",
    "component_field",
    "config_to_plain",
    "config_from_plain",
    "build_sequential_model",
    "SequentialModel",
    "seed_everything",
    "count_parameters",
    "Backbone",
    "Neck",
    "Head",
    "Decoder",
    "Task",
    "Step",
    "StagedTask",
    "read_output",
    "Algorithm",
    "PatchMasker",
    "Architecture",
    "ProposalGenerator",
    "RegionExtractor",
    "Optimizer",
    "Scheduler",
    "Transform",
    "BatchTransform",
    "Trainer",
    "fit",
    "Run",
    "load_run",
    "steps_per_epoch",
    "ArrayDataset",
    "Sample",
    "build_dataloader",
    "CollateFn",
    "distributed",
    "init_distributed",
    "is_main_process",
]
