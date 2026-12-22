# API Reference

Every module, from its docstrings.

## Core

::: optastra.core.bootstrap
::: optastra.core.build
::: optastra.core.component_ref
::: optastra.core.describe
::: optastra.core.distributed
::: optastra.core.seed
::: optastra.core.factory
::: optastra.core.registry

## Features & blocks

::: optastra.nn.features
::: optastra.nn.layers
::: optastra.nn.blocks.convolution
::: optastra.nn.blocks.transformer
::: optastra.nn.blocks.readout

## Backbones

::: optastra.backbones.alexnet
::: optastra.backbones.base
::: optastra.backbones.weights
::: optastra.backbones.convnext
::: optastra.backbones.efficientnet
::: optastra.backbones.resnet
::: optastra.backbones.vgg
::: optastra.backbones.vit

## Necks

::: optastra.necks.base
::: optastra.necks.detr_encoder
::: optastra.necks.fpn
::: optastra.necks.pool

## Decoders

::: optastra.decoders.base
::: optastra.decoders.keys
::: optastra.decoders.query_decoder

## Heads

::: optastra.heads.base
::: optastra.heads.classification
::: optastra.heads.detr
::: optastra.heads.mask
::: optastra.heads.regression
::: optastra.heads.roi_head

## Tasks

::: optastra.tasks.base
::: optastra.tasks.staged
::: optastra.tasks.classification
::: optastra.tasks.criterion_based
::: optastra.tasks.detection
::: optastra.tasks.point_detection
::: optastra.tasks.regression

## Losses

::: optastra.losses.functional
::: optastra.losses.self_distillation

## Algorithms

::: optastra.algorithms.base
::: optastra.algorithms.byol
::: optastra.algorithms.byol.model
::: optastra.algorithms.byol.routine
::: optastra.algorithms.dino
::: optastra.algorithms.dino.head
::: optastra.algorithms.dino.model
::: optastra.algorithms.dino.routine
::: optastra.algorithms.dino.targets
::: optastra.algorithms.masking
::: optastra.algorithms.simclr
::: optastra.algorithms.simclr.model
::: optastra.algorithms.simclr.routine

## Architectures

::: optastra.architectures.base
::: optastra.architectures.detr
::: optastra.architectures.fast_rcnn
::: optastra.architectures.faster_rcnn
::: optastra.architectures.masked_rcnn
::: optastra.architectures.sequential

## Detection components

::: optastra.proposal_generators.base
::: optastra.proposal_generators.rpn
::: optastra.region_extractors.base
::: optastra.region_extractors.roi_align
::: optastra.detection.keys
::: optastra.detection.base_criterion
::: optastra.detection.criteria.rcnn
::: optastra.detection.criteria.set_prediction
::: optastra.detection.base_matcher
::: optastra.detection.matching.iou_matcher
::: optastra.detection.matching.hungarian
::: optastra.detection.base_sampler
::: optastra.detection.sampling.balanced_sampler
::: optastra.detection.base_postprocessor
::: optastra.detection.postprocessing.rcnn_postprocessor
::: optastra.detection.postprocessing.set_prediction
::: optastra.nn.blocks.geometry.boxes

## Optimization

::: optastra.optim.base
::: optastra.optim.adam
::: optastra.optim.adamw
::: optastra.optim.lars
::: optastra.optim.sgd
::: optastra.optim.param_groups
::: optastra.optim.scheduler_base
::: optastra.optim.schedules
::: optastra.optim.warmup_constant
::: optastra.optim.warmup_cosine

## Data

::: optastra.data.sample
::: optastra.data.array
::: optastra.data.collate
::: optastra.data.loader
::: optastra.data.sampler
::: optastra.data.coco

## Training

::: optastra.training.fit
::: optastra.training.hooks
::: optastra.training.hooks.base
::: optastra.training.hooks.batch_transform
::: optastra.training.hooks.checkpoint
::: optastra.training.hooks.common_metrics_printer
::: optastra.training.hooks.early_stopping
::: optastra.training.hooks.ema
::: optastra.training.hooks.eval
::: optastra.training.hooks.freeze_backbone
::: optastra.training.hooks.logging
::: optastra.training.hooks.resume
::: optastra.training.hooks.scheduler
::: optastra.training.hooks.vis
::: optastra.training.hooks.weight_decay
::: optastra.training.hooks.writer
::: optastra.training.logging_config
::: optastra.training.state
::: optastra.training.storage
::: optastra.training.trainer
::: optastra.training.checkpointer
::: optastra.training.hooks.best_metric

## Transforms

::: optastra.transforms.augmix
::: optastra.transforms.autoaugment
::: optastra.transforms.base
::: optastra.transforms.compose
::: optastra.transforms.convert
::: optastra.transforms.cutmix
::: optastra.transforms.functional
::: optastra.transforms.geometric
::: optastra.transforms.mixup
::: optastra.transforms.multiview
::: optastra.transforms.ops
::: optastra.transforms.photometric
::: optastra.transforms.pixmix
::: optastra.transforms.randaugment
::: optastra.transforms.rng
::: optastra.transforms.trivialaugment

## Visualization

::: optastra.visualization.visualizer
