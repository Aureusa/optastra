## Optastra

> **A modular computer vision framework built on PyTorch, focused on composable architectures, clean implementations, and research reproducibility.**

## Getting Started

```bash
pip install -e .
python examples/01_quickstart_classification.py
```

- **[Getting Started](docs/getting-started.md)** -- install, first `Backbone.create(...)`, first training step.
- **[Tutorials](docs/tutorials.md)** -- scenario walkthroughs: classification, multi-band astronomy data, self-supervised pretraining, detection, backbone comparisons, and extending the framework.
- **[Concepts](docs/concepts.md)** -- the core abstractions and how Registry -> Factory -> ComponentRef fit together.
- **[Extending](docs/extending.md)** -- copy-pasteable recipes for adding a new backbone, transform, task, or hook.
- **[API Reference](docs/api.md)** -- generated from docstrings (`pip install -e ".[docs]" && mkdocs serve`).
- **[examples/](examples/)** -- runnable, CPU-only usage scripts.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** -- the registration convention every family follows.

### Status

Most of this README describes the design and its goals. Implemented today:

- **Backbones:** ResNet, VGG, AlexNet, ConvNeXt, EfficientNet, ViT (any input
  size; also exposes a stride-16 feature map, so it works with FPN and
  pooling necks). Pretrained weights load with
  `Backbone.create(name, weights=path)` from a plain state_dict or any
  optastra checkpoint.
- **Necks / heads:** FPN, global / GeM / token pooling, the DETR transformer
  encoder; classification, regression (continuous values), R-CNN box and mask
  heads, and DETR set-prediction heads (`detr_box_head`, `keypoint_head`).
- **Decoders:** DETR's query decoder with vanilla, Conditional-DETR and
  DAB-DETR queries (`query_type`), and external queries placed at known
  reference points.
- **Tasks:** classification, regression (MAE / RMSE / R² evaluation), detection
  (R-CNN, or DETR's Hungarian set loss with `detr_criterion`), and point detection.
- **Architectures:** Fast / Faster / Mask R-CNN; DETR, Conditional DETR, DAB-DETR
  and a point-detection DETR (`point_detr_r18_fpn`).
- **Self-supervised pretraining:** SimCLR, BYOL (EMA teacher with a
  cosine momentum schedule) and DINO (multi-crop self-distillation), built
  from config with any registered backbone; for ViTs, iBOT's masked-patch
  loss; optional KoLeo regulariser; `export_backbone` hands the pretrained weights to a
  downstream task (see `examples/06_ssl_pretrain_then_finetune.py`).
- **Transforms:** geometric ops move boxes and masks with the image;
  photometric ops handle any channel count and float / high-dynamic-range
  data (e.g. multi-band survey images); randomness is seedable.
- **Training:** `fit(model, task, train_loader, val_loader, ...)` for a complete
  run -- schedule, evaluation, checkpoints, early stopping, resuming, and a
  `run.yaml` from which `load_run` rebuilds the model; underneath, a hook-driven `Trainer` with fp32 / bf16 / fp16 precision,
  gradient accumulation and clipping, sample-weighted evaluation, and
  resumable checkpoints; multi-GPU data-parallel training (DDP) by launching
  the same script with `torchrun --nproc_per_node=N`.

Items marked *(planned)* below are not implemented yet -- e.g. Swin,
segmentation tasks, MAE / DINOv2 / CLIP, and a standalone
Loss family (`optastra/losses/` is an empty placeholder). Also not
implemented yet: multi-node training beyond what `torchrun` provides out of the box (untested).

## Motivation

The idea for this project grew out of my work in computer vision for astronomy. While there are many excellent computer vision frameworks available, they generally fall into one of three categories:

- research code accompanying a single paper,
- deployment-oriented libraries,
- or large ecosystems that prioritize stability over rapid experimentation.

For astronomy, one of the most widely used frameworks is [ZooBot](https://github.com/mwalmsley/zoobot). ZooBot addresses an important problem: most astronomers are not computer vision experts. Its design therefore emphasizes ease of use. Users can select a pretrained backbone, replace the task-specific prediction head, fine-tune on their own data, and obtain a competitive model with relatively little effort. This significantly lowers the barrier to applying deep learning to astronomical datasets and has in turn advanced the field significantly.

However, this design also comes with trade-offs. ZooBot is primarily intended for downstream fine-tuning rather than developing new computer vision methods. It builds upon the excellent [`timm`](https://github.com/huggingface/pytorch-image-models) (PyTorch Image Models) library, making it straightforward to reuse existing architectures but comparatively cumbersome to introduce entirely new architectures, training paradigms, or pretraining strategies.

This distinction is particularly important in astronomy because datasets from different surveys often exhibit substantial domain shifts. Images often differ in wavelength, spatial resolution, point spread function, noise characteristics, and preprocessing pipelines. Consequently, representations learned on one survey do not necessarily transfer well to another. For example, a model pretrained on **Galaxy Zoo Hubble** or **CANDELS** may not transfer optimally to **Euclid** imagery without further adaptation.

While fine-tuning pretrained models is often sufficient, there are many situations where pretraining directly on survey-specific data—or experimenting with entirely new self-supervised learning methods—is desirable. However, existing frameworks are not designed to facilitate this kind of experimentation.

Existing libraries such as `timm` and `torchvision` provide outstanding implementations of modern vision architectures, but they are intentionally general-purpose libraries rather than research frameworks for rapidly prototyping new models and pretraining algorithms. Likewise, astronomy-focused frameworks such as ZooBot prioritize accessibility for downstream users over flexibility for computer vision research.

## Goal

This project aims to fill that gap.

Its goal is to provide a modular, research-oriented computer vision framework in which implementing new architectures, experimenting with novel pretraining methods, and assembling models from reusable components is straightforward.

Rather than treating architectures and training pipelines as fixed entities, the framework encourages composing models from interchangeable building blocks. The focus is on making research fast: new ideas should require implementing only the novel components, not rewriting an entire training stack.

Although motivated by astronomical applications, the framework is **general-purpose** and is intended to be useful for computer vision research on any specialized imaging dataset.

---

# Philosophy

## Models are compositions, not monoliths

Modern vision models are built from recurring ideas.

Instead of treating models like independent implementations:

```text
ResNet
ViT
ConvNeXt
DINOv2
SAM
```

the framework treats them as compositions of reusable building blocks.

For example:

```text
PatchEmbedding
↓
TransformerBlock × N
↓
LayerNorm
↓
Classification Head
```

or

```text
Residual Block
↓
Residual Stage × 4
↓
FPN
↓
Detection Head
```

New papers should primarily be assembled from existing components rather than implemented from scratch every time.

---

## Organize around ideas, not papers

The repository should emphasize reusable concepts such as:

* residual connections
* attention
* patch embeddings
* normalization layers
* stochastic depth
* deformable convolutions
* positional embeddings
* feature pyramids

rather than duplicating code for every architecture.

---

## Separate architecture from algorithms

This distinction is important.

Examples:

**Architectures**

* ResNet
* ConvNeXt
* ViT
* Swin *(planned)*

**Algorithms**

* DINO, iBOT
* DINOv2 *(planned)*
* MAE *(planned)*
* SimCLR
* CLIP *(planned)*
* BYOL

A ViT is an architecture.

DINOv2 is a pretraining algorithm that produces pretrained ViTs.

Keeping these concepts separate makes the framework significantly more extensible.

---

## Separate architecture from tasks

A backbone should not know whether it is being used for

* classification
* regression
* segmentation
* detection
* representation learning

Tasks attach their own heads and losses.

---

## Composition over inheritance

Avoid deep inheritance trees.

Instead of

```text
VisionModel
    ↑
Detector
    ↑
YOLO
```

prefer

```text
Backbone

Neck

Head

Loss

Postprocessor
```

assembled into complete models.

---

## Progressive abstraction

The repository should also serve as an educational resource.

Someone should be able to learn by navigating through layers of abstraction:

```text
Tensor

↓

Layer

↓

Block

↓

Backbone

↓

Model

↓

Task

↓

Training
```

Every implementation should remain readable.

---

# Repository Structure

The layout below reflects the current codebase (see
[`docs/concepts.md`](docs/concepts.md) for how these pieces interact and
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the convention every family
follows):

```text
optastra/

    core/                   registry, factory, ComponentRef
    nn/
        features.py         FeatureSpec / FeatureMaps / HeadOutput
        layers/             shared primitives (LayerNorm2d, StochasticDepth)
        blocks/             reusable blocks (residual, attention, pooling, ...)

    backbones/              resnet.py, vit.py, convnext.py, efficientnet.py, ...
    necks/                  fpn.py, pool.py
    heads/                  classification.py, regression.py, mask.py, roi_head.py
    tasks/                  classification.py, detection.py
    algorithms/             simclr/, byol/, dino/, masking.py  (self-supervised pretraining)
    architectures/          fast_rcnn.py, faster_rcnn.py, masked_rcnn.py

    proposal_generators/    rpn.py
    region_extractors/      roi_align.py
    detection/              criteria/, matching/, postprocessing/, sampling/

    optim/                  adam.py, adamw.py, sgd.py, warmup_cosine.py
    transforms/             augmix.py, randaugment.py, mixup.py, cutmix.py, ...
    data/                   Sample, collate, dataloader, COCO loading

    training/               Trainer, TrainerState, EventStorage
        hooks/              checkpoint, eval, scheduler, early stopping, ...

    visualization/

docs/                       MkDocs site (getting started, concepts, extending, API reference)
examples/                   runnable, CPU-only usage scripts
tests/                      mirrors the package layout above, one dir per family
```

This is a living structure -- new families get their own top-level
directory following the same `base.py` + one-file-per-component + one
`Factory.register` decorator pattern described in `CONTRIBUTING.md`.

---

# Core Abstractions

## Backbone

Responsible only for producing feature representations.

```python
Backbone
    images
        ↓
FeatureMaps
```

Backbones should not know anything about downstream tasks.

---

## FeatureMaps (backbone output)

Backbones should not return raw tensors.

Instead they return a structured object that can represent outputs from many architectures.

Possible contents include:

* feature maps
* global embeddings
* patch tokens
* CLS token
* metadata

This allows CNNs and transformers to share a common interface without forcing identical tensor shapes.

---

## Head

Converts features into task-specific outputs.

Examples:

* ClassificationHead
* RegressionHead (`RegressionHead`; box deltas: `BBoxRegressionHead`)
* DetectionHead (R-CNN: `ROIBoxHead`, `MaskRCNNHead`)
* SegmentationHead *(planned)*
* EmbeddingHead *(planned)*

---

## Task

A task owns:

* losses
* metrics
* target formatting
* prediction decoding

Examples:

* Classification
* Regression
* Detection
* Segmentation *(planned)*

---

## Trainer

The trainer should know almost nothing about individual models.

Conceptually:

```text
Batch
    ↓
Model
    ↓
Task
    ↓
Loss
```

No model-specific logic should appear inside the training loop.

---

# Research Direction

The framework should make it easy to compare:

Different backbones

* ResNet
* ConvNeXt
* ViT
* Swin *(planned)*

Different pretraining

* ImageNet
* MAE
* DINOv2
* Astronomy self-supervised
* Euclid self-supervised

Different tasks

* classification
* regression
* detection
* segmentation

Ideally these become configuration changes rather than code changes.

---

# Initial Models

## Backbones

Essential

* ResNet
* ConvNeXt
* Vision Transformer
* Swin Transformer *(planned)*

Later

* EfficientNet
* DINOv2
* EVA
* SigLIP

---

## Detection

* Faster R-CNN
* YOLO
* DETR
* RT-DETR

---

## Segmentation

* UNet
* DeepLabV3+
* Mask R-CNN
* SAM

---

## Representation Learning

* MAE
* DINOv2
* SimCLR
* CLIP

---

# Long-Term Goal

The framework should eventually make experimentation look like this:

```python
backbone = Backbone.create(name="resnet50")

task = Regression()

trainer.fit(
    backbone,
    task,
    dataset,
)
```

or

```python
model = DetectionModel(
    backbone=ConvNeXt(),
    neck=FPN(),
    head=RTDETRHead(),
)
```

rather than requiring every architecture to have its own training pipeline.

---

# Astronomy Vision

Astronomy is the original motivation, not the limitation.

The long-term vision is to support astronomy as a first-class domain through plugins:

```text
astro/

    euclid/

    galaxy_zoo/

    simulations/

    visualization/
```

while keeping the core framework completely domain-independent.

---

# Design Principles

* Clean implementations over clever abstractions.
* Readability over premature optimization.
* Composition over inheritance.
* Ideas over papers.
* Algorithms separated from architectures.
* Tasks separated from models.
* Backbones as reusable feature extractors.
* Research reproducibility by default.
* Educational codebase suitable for learning state-of-the-art computer vision.

---

# Vision Statement

The ambition is **not** to build another model zoo.

The ambition is to build a framework where implementing, understanding, pretraining, and composing modern computer vision models feels natural.

It should be equally useful to:

* researchers implementing new papers,
* machine learning engineers building production models,
* students learning computer vision,
* and domain scientists (e.g., astronomers) applying state-of-the-art vision methods to scientific problems.
