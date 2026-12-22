# Getting Started

## Install

```bash
git clone https://github.com/Aureusa/optastra.git
cd optastra
pip install -e .
```

For running the test suite or building docs locally:

```bash
pip install -e ".[dev]"     # pytest
pip install -e ".[docs]"    # mkdocs + mkdocstrings
```

## First import

```python
import optastra
```

That's it -- importing `optastra` registers every built-in backbone,
neck, head, task, algorithm, architecture, optimizer, scheduler,
transform, proposal generator, and region extractor. There is no
separate "plugin registration" step to remember.

## Discover what's available

```python
optastra.Backbone.list_all()               # ["alexnet", "resnet18", "resnet50", "vit_base", ...]
optastra.Transform.list_all(filter="crop") # ["crop", "random_crop", "random_resized_crop"]
optastra.Backbone.describe("resnet50")     # prints the default config field-by-field
```

## Build your first model

A model is a composition of a `Backbone` -> zero or more `Neck`s -> a
`Head`. `build_sequential_model` wires the `FeatureSpec` between stages
for you:

```python
import torch
from optastra import build_sequential_model, Optimizer

model = build_sequential_model(
    backbone="resnet18",
    necks=["global_avg_pool"],
    head={"name": "vanilla_classification_head", "num_classes": 10},
)
optimizer = Optimizer.create("adamw", model, lr=1e-3)

images = torch.randn(4, 3, 64, 64)
labels = torch.randint(0, 10, (4,))

output = model(images)  # HeadOutput(logits=...)
loss = torch.nn.functional.cross_entropy(output.logits, labels)
loss.backward()
optimizer.step()
```

Every argument that names a component (`backbone="resnet18"`, an entry
in `necks=[...]`, `head=...`) is a name, or
`{"name": ..., option: value}` to change its options -- see [Concepts](concepts.md#componentref) for
why.

Run it yourself:

```bash
python examples/01_quickstart_classification.py
```

## Train for real: Task + fit

A `Task` owns the losses, the metrics, and how a batch is split into inputs
and targets. `fit` does the rest: optimizer, schedule, evaluation,
checkpoints, early stopping, logs, and resuming when the script is run again.

```python
from optastra import ArrayDataset, Task, build_dataloader, fit

task = Task.create("classification_task")
train = ArrayDataset(images, {"labels": labels}, transform=["to_float", "random_hflip"])
val = ArrayDataset(val_images, {"labels": val_labels}, transform=["to_float"])

run = fit(
    model, task,
    build_dataloader(train, task=task, batch_size=64, shuffle=True),
    build_dataloader(val, task=task, batch_size=64),
    output_dir="runs/first", epochs=20, patience=5,
    optimizer={"name": "adamw", "lr": 1e-3}, scheduler="warmup_cosine",
    device="cuda", precision="bf16",
)
```

`ArrayDataset` is for arrays in memory; any `Dataset` that returns a `Sample`
works. [`examples/05_full_training_pipeline.py`](../examples/05_full_training_pipeline.py)
is a complete script. `fit` puts a `Trainer` and hooks together; see
[Concepts](concepts.md#trainer-and-hooks) for what those do and how to add your own.

## Next steps

- [Tutorials](tutorials.md): scenario walkthroughs (astronomy data, SSL
  pretraining, detection, comparing backbones, custom tasks and hooks),
  each backed by a runnable example.
- [Concepts](concepts.md): how Registry -> Factory -> ComponentRef fit
  together, and the abstractions (`Backbone`, `Neck`, `Head`, `Task`,
  `Algorithm`, `Architecture`, `Trainer`).
- [Extending](extending.md): add your own backbone, transform, task, or
  hook.
- [`examples/`](../examples/): more runnable scripts.
