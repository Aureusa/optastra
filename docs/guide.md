# Guide

Each section is a task you may want to do, with code you can copy. The snippets run from top to bottom on toy data;
replace the data with yours. Full scripts are in [`examples/`](https://github.com/Aureusa/optastra/tree/main/examples).

```python
import torch
from optastra import ArrayDataset, Task, build_dataloader, build_sequential_model, fit, seed_everything

seed_everything(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
images = torch.rand(48, 3, 32, 32)          # N, channels, height, width
labels = torch.arange(48) % 3
```

## Train a classifier

```python
task = Task.create("classification_task")
train = build_dataloader(ArrayDataset(images, {"labels": labels}, ["random_hflip"]), task, batch_size=16, shuffle=True)
val = build_dataloader(ArrayDataset(images, {"labels": labels}), task, batch_size=16)

model = build_sequential_model("resnet18", "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": 3})
run = fit(model, task, train, val, output_dir="runs/classifier", epochs=2, device=device,
          optimizer={"name": "adamw", "lr": 1e-3}, scheduler={"name": "warmup_cosine", "warmup_steps": 2})
print(run.best)                             # the lowest validation loss
```

**Naming parts.** Every part is a name, or a name with options: `"resnet18"` or `{"name": "resnet18", "in_channels": 5}`.
It is the same in Python and in YAML. A misspelled name or option is an error that suggests the right one.
`Backbone.list_all()` and `Backbone.describe("resnet18")` show what there is; `Neck`, `Head`, `Task`, `Transform`,
`Optimizer`, `Scheduler` and `Architecture` have the same two methods.

**Your own data.** `ArrayDataset` is for arrays in memory. For files, write an ordinary PyTorch `Dataset` that returns a
`Sample`. Let `build_dataloader` make the loader: it stacks or pads the samples as the task needs.

```python
from optastra import Sample
from optastra.transforms import Compose

class Cutouts(torch.utils.data.Dataset):
    def __init__(self, files, labels, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = torch.load(self.files[i])                       # channels, height, width
        return self.transform(Sample(image=image, target={"labels": torch.tensor(self.labels[i])}))

transform = Compose(["to_float", "random_hflip", {"name": "random_rotation", "degrees": (0, 360)}])
```

| Task | `target` of a sample |
| --- | --- |
| `classification_task` | `labels`: a whole number |
| `regression_task` | `values`: a number, or several |
| `detection_task` | `boxes` (N, 4) as x1, y1, x2, y2 in pixels; `labels` (N,) from 0; `masks` (N, H, W) for Mask R-CNN |
| `point_detection_task` | `points` (N, 2) as x, y in pixels |

`to_float` scales uint8 and uint16 images to 0..1. Floating point images and signed integers keep their values.

**Options of `fit` you will want**

| Option | Meaning |
| --- | --- |
| `epochs` or `max_iter` | length of the run. One step is one update of the weights; all other periods are in steps |
| `patience` | stop after this many evaluations without improvement |
| `monitor="val_accuracy", mode="max"` | what "best" means. The default is the lowest `val_total_loss` |
| `eval_every`, `save_every`, `keep_last` | default: once per epoch, once per epoch, 2 |
| `optimizer={..., "lr_multipliers": {"backbone": 0.1}}` | a lower learning rate for one part of the model |
| `scheduler={"name": "warmup_cosine", "warmup_steps": 200}` | the warmup defaults to 500 steps, which must fit in the run |
| `precision="bf16"` | mixed precision: faster on recent GPUs |
| `grad_accum_steps`, `clip_grad_norm` | larger effective batches; gradient clipping |
| `hooks=[...]` | [your own code](extending.md#hook) at fixed points of the training loop |
| `config={"seed": 0}` | anything else to write to `run.yaml` |

`device` is `"cuda"` unless you say otherwise.

## Predict, and load a trained model

```python
from optastra import load_run

results = run.evaluate(val)                 # {"accuracy": ..., "total_loss": ...}, with the best weights
classes = torch.cat(run.predict(val))       # one entry per batch, on the CPU

model, task = load_run("runs/classifier")   # in another script; also "latest", or a file name, as second argument
model.eval()
with torch.no_grad():
    logits = model(images).logits           # the raw output is a HeadOutput, not a tensor
```

`load_run` rebuilds the model from `run.yaml`. Import the modules that register your own parts first. It cannot rebuild
a model that optastra did not build. For that, make the model yourself and load the weights:
`Checkpointer.load_weights(model, "runs/a/ckpt_100.pt")`, from `optastra.training`.

## Interrupted runs and changed settings

Run the same script again and it continues from the last checkpoint. If the model, task, optimizer or scheduler changed,
`fit` raises an error that lists the changes, so a new experiment never silently continues an old one. Use another
`output_dir`, or `resume="force"` to continue anyway. The data and batch size are not compared.

The output directory holds `run.yaml`, `ckpt_<step>.pt`, `ckpt_best_<monitor>.pt`, `train.log` and
`logs/metrics.jsonl`, with one JSON record per line.

A resumed run repeats an uninterrupted one exactly if its checkpoint was written at the end of an epoch (the default).
Exceptions: random augmentation, `persistent_workers=True` and `precision="fp16"`.

## Predict continuous values

```python
values = torch.rand(48, 2)                  # two values per image
task = Task.create("regression_task", loss="huber")     # or "mse" (default), "l1"
loader = build_dataloader(ArrayDataset(images, {"values": values}), task, batch_size=16)
model = build_sequential_model("resnet18", "global_avg_pool", {"name": "vanilla_regression_head", "num_outputs": 2})

run = fit(model, task, loader, loader, output_dir="runs/regression", epochs=1, device=device)
print(run.evaluate(loader))                 # mae, rmse, r2 and total_loss over the whole set
```

## Use your own loss

A task is one method, `step`, that returns the loss for a batch:

```python
from dataclasses import dataclass
import torch.nn.functional as F
from optastra import Step, read_output

@dataclass
class FocalConfig:
    gamma: float = 2.0

class FocalTask(Task):
    def __init__(self, cfg):
        self.cfg = cfg

    def step(self, model, batch):
        logits = read_output(model(batch["inputs"]), "logits").float()
        labels = batch["targets"]["labels"]
        ce = F.cross_entropy(logits, labels, reduction="none")
        loss = ((1 - (-ce).exp()) ** self.cfg.gamma * ce).mean()
        return Step(loss, pred=logits, target=labels)

    def metrics(self, logits, labels):                      # optional
        return {"accuracy": ((logits.argmax(1) == labels).sum(), len(labels))}

Task.register(FocalTask, config=FocalConfig(), name="focal")

model = build_sequential_model("resnet18", "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": 3})
run = fit(model, Task.create("focal", gamma=1.5), train, val, output_dir="runs/focal", epochs=1, device=device)
```

- `metrics` returns a **sum and a count** per metric, not a mean. They are added up over all batches and GPUs, so the
  result is exact. The loss is added for you, as `total_loss`.
- Registering is optional. It gives the task a name, so that `run.yaml` records its options and `load_run` can rebuild it.
- `.float()` keeps the loss in 32-bit under mixed precision.

Two more methods are optional. `summarize(means)` changes the final numbers, for example to take a square root.
`predict(model, batch)` decides what `run.predict` returns. See
[Extending](extending.md#task) for the rest.

## Use your own model

Any `nn.Module` works. Return a tensor, or a `HeadOutput`:

```python
import torch.nn as nn

net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 3))
run = fit(net, Task.create("classification_task"), train, val, output_dir="runs/own_model", epochs=1, device=device)
```

To use only your own backbone, with optastra's necks, heads and detectors, see [Extending](extending.md#backbone).

## Start from pretrained weights

Optastra comes without ImageNet weights, and its backbones cannot read torchvision or timm files, because the parameters
have other names. You can train a torchvision model itself, though:

```python
import torchvision

net = torchvision.models.resnet18(weights=None)             # weights="DEFAULT" downloads ImageNet weights
net.fc = nn.Linear(net.fc.in_features, 3)
run = fit(net, Task.create("classification_task"), train, val, output_dir="runs/torchvision", epochs=1, device=device)
```

Weights that optastra trained go into a new model with `weights`, as in the next section. It takes any optastra
checkpoint and finds the backbone in it. To train only the head, add `hooks=[FreezeBackboneHook()]`, from
`optastra.training.hooks`; it also keeps BatchNorm fixed.

## Pretrain without labels

An `Algorithm` is a task that builds its own model. Its data are several augmented views of each image.

```python
from optastra import Algorithm, Transform
from optastra.backbones import export_backbone

small = {"hidden_dim": 64, "out_dim": 32}                   # leave out for the paper's sizes
algo = Algorithm.create("byol", backbone="resnet18", projector=small, predictor=small)      # or "simclr"
views = Transform.create("multi_view", views=[
    {"transforms": [{"name": "random_resized_crop", "size": 32, "scale": (0.5, 1.0)}, "random_hflip"], "count": 2}])
unlabelled = build_dataloader(ArrayDataset(images, transform=views), algo, batch_size=16, shuffle=True)

run = fit(algo.build_model(), algo, unlabelled, output_dir="runs/byol", epochs=1, device=device,
          optimizer={"name": "adamw", "lr": 1e-3})
export_backbone(run.checkpointer.latest(), "byol_resnet18.pt")

model = build_sequential_model({"name": "resnet18", "weights": "byol_resnet18.pt"}, "global_avg_pool",
                               {"name": "vanilla_classification_head", "num_classes": 3})
```

**DINO** trains CNNs and ViTs alike, which makes it the one to use when you compare architectures. **iBOT** adds a loss
on masked patches, for ViTs only. A teacher sees two large views; the student also sees smaller ones:

```python
steps_per_epoch = len(unlabelled)
crops = [
    {"transforms": [{"name": "random_resized_crop", "size": 32, "scale": (0.4, 1.0)}], "count": 2},     # large, first
    {"transforms": [{"name": "random_resized_crop", "size": 16, "scale": (0.05, 0.4)}], "count": 4},    # small
]
algo = Algorithm.create(
    "dino", backbone={"name": "vit_tiny", "img_size": 32, "patch_size": 8, "depth": 2},
    head={"hidden_dim": 64, "bottleneck_dim": 32, "num_prototypes": 128},   # leave out for the paper's sizes
    freeze_prototypes_steps=steps_per_epoch, teacher_temp_warmup_steps=2 * steps_per_epoch)
unlabelled = build_dataloader(
    ArrayDataset(images, transform=Transform.create("multi_view", views=crops)), algo, batch_size=16, shuffle=True)
run = fit(algo.build_model(), algo, unlabelled, unlabelled, output_dir="runs/dino", epochs=1, device=device,
          clip_grad_norm=3.0)
print(run.evaluate(unlabelled))             # watch the two entropies
```

- **Set the two durations.** They are in steps, and the defaults assume ImageNet's 1250 steps per epoch. In a short run
  the defaults keep part of the model frozen throughout.
- **Collapse** shows as `dino_teacher_entropy` near 1 or `dino_marginal_entropy` near 0. Try a lower `teacher_temp`, or
  a longer warmup.
- **Small crops** assume that a part of the image still shows what it is about. If your subject is small, crop less
  aggressively or leave the small views out.
- **With BatchNorm** (ResNet) the validation loss is far above the training loss, because its statistics mix large and
  small views. Judge the run by the entropies, or by a classifier on the teacher's features.
- `weights` and `export_backbone` take the teacher's backbone; `weights_prefix="student_backbone."` takes the student's.
- The paper uses AdamW with lr = 0.0005 × batch / 256, a 10-epoch warmup, weight decay rising from 0.04 to 0.4
  (`WeightDecayScheduleHook(0.04, 0.4)`), and `drop_path_rate=0.1` for ViTs.
- `teacher_targets="sinkhorn"` and `koleo_weight=0.1` add two parts of DINOv2; `masker` chooses how iBOT masks.

## Images with other bands or value ranges

```python
bands = torch.randn(48, 5, 32, 32) * 100    # five bands, negative and large values
model = build_sequential_model({"name": "resnet18", "in_channels": 5}, "global_avg_pool",
                               {"name": "vanilla_classification_head", "num_classes": 3})
dataset = ArrayDataset(bands, {"labels": labels}, [{"name": "random_rotation", "degrees": (0, 360)}, "gaussian_blur"])
```

Transforms accept any number of channels and never clip floating point images to 0..1. Those that need to know what is
black and white use the range of the image, or `value_range=(low, high)`. Bring strong contrasts down first, for
instance with an asinh stretch: `examples/04_astronomy_multiband.py` writes one in a few lines.

## Compare models

A comparison is a loop over names:

```python
head = {"name": "vanilla_classification_head", "num_classes": 3}
task = Task.create("classification_task")
for backbone in ["resnet18", {"name": "vit_tiny", "img_size": 32, "patch_size": 8, "depth": 2}]:
    seed_everything(0)
    name = backbone if isinstance(backbone, str) else backbone["name"]
    model = build_sequential_model(backbone, "global_avg_pool", head)
    run = fit(model, task, train, val, output_dir=f"runs/compare/{name}", epochs=1, device=device, config={"seed": 0})
    print(name, run.evaluate(val))
```

Each `run.yaml` holds the model, task, optimizer and scheduler with the options you gave.

## Detect objects

```python
from optastra import Architecture

scenes = [Sample(image=torch.rand(3, 64, 80), target={"boxes": torch.tensor([[8.0, 8.0, 30.0, 30.0]]),
                                                      "labels": torch.tensor([1])}) for _ in range(4)]
task = Task.create("detection_task", num_classes=2)
model = Architecture.create("faster_rcnn_r18_fpn", num_classes=2)       # the same number in both
loader = build_dataloader(scenes, task, batch_size=2, collate_kwargs={"size_divisibility": 32})

run = fit(model, task, loader, output_dir="runs/detector", epochs=1, device=device,
          optimizer={"name": "sgd", "lr": 0.01}, clip_grad_norm=10.0)
first = run.predict(loader)[0][0].target    # boxes, scores and labels of the first image
```

- Images may differ in size: they are padded, and predictions are cut to each image's own size.
- Flips, crops, resizes and rotations move boxes and masks along. They do **not** move `points` or `proposals`.
- `CocoDetectionDataset` in `optastra.data.coco` reads COCO annotations. Evaluation reports losses, not mAP.
- For DETR use `Architecture.create("detr_r50", num_classes=2)` with
  `Task.create("detection_task", num_classes=2, criterion="detr_criterion", postprocessor="detr_postprocessor")`.
  `examples/07_detr.py` also finds points, and places queries at known positions.

## Several GPUs

Start the same script with `torchrun`:

```bash
torchrun --standalone --nproc_per_node=2 train.py
```

With Slurm, start one task that launches both processes:

```bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
srun torchrun --standalone --nproc_per_node=2 train.py
```

- **`batch_size` is per GPU.** With two GPUs each step sees twice the data. Halve it, or raise the learning rate.
- Each process gets its own part of the data. Evaluation combines them exactly; `run.predict` returns only the part of
  its own process.
- Checkpoints and logs are written once. Guard your own printing and saving with `optastra.is_main_process()`.
- `sync_batchnorm=True` helps if the batch per GPU is small. Set `find_unused_parameters=True` only if PyTorch asks for it.
- An `IterableDataset` has to split itself, with `optastra.distributed.get_rank()` and `get_world_size()`.
- Without GPUs the same command runs on CPU processes, if `device="cpu"`. Good for a quick check.

**Speed.** Use `precision="bf16"`, `compile=True`, and `torch.set_float32_matmul_precision("high")` at the top of the
script. Give `build_dataloader` `num_workers=8, pin_memory=True, persistent_workers=True`. If `data_time` in the log is a
large part of `iter_time`, loading the data is what holds you up.
