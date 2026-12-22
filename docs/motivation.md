# Motivation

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


## Principles

- **Models are compositions, not monoliths.** A new paper should mostly be put together from parts that exist.
- **Ideas over papers.** The code is organised by concepts, such as attention, patch embeddings and feature pyramids, and
  not duplicated per architecture.
- **Architectures and algorithms are separate.** A ViT is an architecture; DINO is an algorithm that pretrains one.
- **Backbones know nothing about tasks.** Tasks bring their own heads and losses.
- **The trainer knows nothing about models.** No model-specific logic belongs in the training loop.
- **Composition over inheritance.**
- **Clean and readable over clever or prematurely fast.** The code should also be something to learn from.
- **Reproducible by default.**

## Direction

The ambition is **not** to build another model zoo. It is to build a framework where implementing, understanding,
pretraining, and composing modern computer vision models feels natural, for researchers implementing new papers, machine
learning engineers, students, and domain scientists such as astronomers.

Comparing backbones (ResNet, ConvNeXt, ViT, Swin), pretraining (ImageNet, MAE, DINOv2, self-supervised on survey data) and
tasks (classification, regression, detection, segmentation) should ideally be a change of configuration, not of code.
Some of these are not implemented yet; the README lists what is.

Astronomy is the original motivation, not the limitation. Support for it, such as Euclid or Galaxy Zoo data, belongs in
separate packages on top, while the core stays independent of any domain.
