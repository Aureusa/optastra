<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg">
    <img src="docs/assets/wordmark.svg" alt="Optastra" height="90">
  </picture>
</h1>

A modular computer vision framework in PyTorch, for research. You put a model together from named parts, train it with
one call, and write only the part that is new.

It grew out of computer vision for astronomy (images with many bands, a high dynamic range, or varying sizes), but
nothing in it is specific to astronomy. [Why it exists](docs/motivation.md).

## Install

```bash
git clone https://github.com/Aureusa/optastra.git
cd optastra
pip install -e .
```

Python 3.10 or newer, PyTorch 2.1 or newer.

## A complete training script

It runs as it is, on a CPU or a GPU, in less than a minute.

```python
import torch
from optastra import ArrayDataset, Task, build_dataloader, build_sequential_model, fit, load_run, seed_everything

seed_everything(0)

# Your data: images (N, C, H, W) and one label each. Here, noise whose brightness is the class.
labels = torch.arange(240) % 3
images = torch.rand(240, 3, 32, 32) + labels[:, None, None, None]

task = Task.create("classification_task")
train_set = ArrayDataset(images[:160], {"labels": labels[:160]}, transform=["random_hflip"])
train = build_dataloader(train_set, task, batch_size=16, shuffle=True)
val = build_dataloader(ArrayDataset(images[160:200], {"labels": labels[160:200]}), task, batch_size=16)
test = build_dataloader(ArrayDataset(images[200:], {"labels": labels[200:]}), task, batch_size=16)

model = build_sequential_model(
    "resnet18",                                                  # backbone
    "global_avg_pool",                                           # neck
    {"name": "vanilla_classification_head", "num_classes": 3},   # head, with an option
)
run = fit(
    model, task, train, val, output_dir="runs/first", epochs=5,
    optimizer={"name": "adamw", "lr": 1e-3},
    scheduler={"name": "warmup_cosine", "warmup_steps": 10},     # one epoch
    patience=3,                                                  # stop after 3 evaluations without improvement
    device="cuda" if torch.cuda.is_available() else "cpu",
)
print(run.evaluate(test))                  # accuracy and loss, with the best weights
classes = torch.cat(run.predict(test))

model, task = load_run("runs/first")       # later, in another script
```

`fit` evaluates every epoch, keeps the best and the latest checkpoints, writes logs, and records in `run.yaml` what was
trained. Run the script again after an interruption and it continues where it stopped. With changed settings it stops
and tells you what changed.

## Your own loss

A new task is one method. Everything else stays the same.

```python
import torch.nn.functional as F
from optastra import Step, Task, read_output

class FocalTask(Task):
    def step(self, model, batch):
        logits, labels = read_output(model(batch["inputs"]), "logits").float(), batch["targets"]["labels"]
        ce = F.cross_entropy(logits, labels, reduction="none")
        return Step(((1 - (-ce).exp()) ** 2 * ce).mean())
```

## What is included

| | |
| --- | --- |
| **Backbones** | ResNet, ConvNeXt, EfficientNet, VGG, AlexNet, ViT |
| **Necks and heads** | FPN; average, max, GeM and token pooling; classification, regression, box, mask and keypoint heads |
| **Tasks** | classification, regression, object detection, point detection, or your own |
| **Self-supervised** | SimCLR, BYOL, DINO, iBOT, with any suitable backbone |
| **Detectors** | Fast, Faster and Mask R-CNN; DETR, Conditional DETR, DAB-DETR |
| **Augmentation** | geometric (moves boxes and masks too), photometric, RandAugment, AugMix, MixUp, CutMix, ..., for any number of channels |
| **Training** | mixed precision, gradient accumulation, several GPUs, early stopping, exact evaluation, resuming |

`Backbone.list_all()` lists the names in a family, `Backbone.describe("resnet50")` the options of a component.

Not included: ImageNet weights ([what to do instead](docs/guide.md#start-from-pretrained-weights)), semantic
segmentation, Swin, MAE, CLIP, a DINOv2 preset, and mAP. Training on several machines is untested.

## Documentation

Read it at **[aureusa.github.io/optastra](https://aureusa.github.io/optastra/)**, or here:

- **[Guide](docs/guide.md)**: classify, predict, regress, pretrain, detect, use several GPUs.
- **[Extending](docs/extending.md)**: how the parts fit together, and how to add your own.
- **[Examples](examples/)**: eight scripts that run on a CPU without any data.
- **[API reference](https://aureusa.github.io/optastra/api/)**: every module, from its docstrings.
- **[Contributing](CONTRIBUTING.md)**
