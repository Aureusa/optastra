# Extending

How the parts fit together, and a recipe for each kind of part you can add. You can add parts in your own project; they
do not have to live in this repository. The snippets run from top to bottom.

## How it fits together

```text
Dataset -> Sample -> Transforms -> collate -> batch
images -> Backbone -> FeatureMaps -> Neck(s) -> FeatureMaps -> Head -> HeadOutput        the model
batch -> Task.step(model, batch) -> Step(loss, ...)                                       the task
Trainer: batches, backward, optimizer step, mixed precision, GPUs; calls Hooks            the runtime
fit: a Trainer with the usual hooks
```

Backbones know nothing about tasks, tasks nothing about devices or precision, and the Trainer nothing about models. That
is why each part can be replaced alone.

Three types connect the parts of a model (`optastra.nn.features`):

| Type | Contents |
| --- | --- |
| `FeatureMaps` | what backbones and necks return: `feature_maps` (a dict of B, C, H, W tensors), `pooled` (B, D), `patch_tokens` (B, N, D), `cls_token`, `extra` |
| `FeatureSpec` | the same, described **before** any data is seen: `channels` and `strides` per level, `embed_dim`, `num_tokens` |
| `HeadOutput` | what heads return: `logits`, `values`, `boxes`, `scores`, `masks`, `embedding`, `extra` |

Each part sets `self.out_spec`, and the next one is built from it. So a part that does not fit fails when the model is
built, not in the middle of training. Levels are called `C2` to `C5` (strides 4 to 32), and `P2` to `P5` after an FPN. A
ViT returns its tokens, `pooled`, and one spatial map, so it works with the same necks.

## Registering a part

Every kind of part is added in the same way: a config, a class, and a name.

```python
from dataclasses import dataclass
import torch
import torch.nn as nn
from optastra import Backbone
from optastra.nn.features import FeatureMaps, FeatureSpec

@dataclass
class TinyNetConfig:
    in_channels: int = 3
    width: int = 16

class TinyNet(Backbone):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.stem = nn.Conv2d(cfg.in_channels, cfg.width, 3, stride=4, padding=1)
        self.out_spec = FeatureSpec(channels={"C2": cfg.width}, strides={"C2": 4})

    def forward(self, images):
        return FeatureMaps(feature_maps={"C2": self.stem(images)})

Backbone.register(TinyNet, config=TinyNetConfig(), name="tiny_net")
Backbone.register(TinyNet, config=TinyNetConfig(width=64), name="tiny_net_wide")      # a preset is another name
```

It now works everywhere a name does:

```python
from optastra import build_sequential_model

head = {"name": "vanilla_classification_head", "num_classes": 3}
model = build_sequential_model({"name": "tiny_net", "width": 32}, "global_avg_pool", head)
assert model(torch.rand(2, 3, 32, 32)).logits.shape == (2, 3)
```

- **The config holds plain data only**: text, numbers, booleans, lists, dicts, other configs, or references to parts. Choose a class
  or function through its name. This is what makes a run writable to `run.yaml`.
- **Do not change `cfg` in the constructor** or in a factory function: that would discard the user's options.
- **Registration happens on import.** Import your module before you use the name, or call `load_run`.
- Inside optastra the registered thing is often a function decorated with `@Backbone.register(config=...)`. Its name
  then becomes the registered name. Both forms do the same.

### Parts that contain parts

A config can refer to other parts. The user then swaps them by name:

```python
from optastra import Architecture, ComponentRef, Head, Neck, component_field
from optastra.core.component_ref import ComponentRefConfigMixin

@dataclass
class TwoStepConfig(ComponentRefConfigMixin):
    backbone: ComponentRef = component_field(Backbone, default_name="resnet18")
    head: ComponentRef = component_field(Head, default_name="vanilla_classification_head")

class TwoStep(Architecture):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.backbone = cfg.backbone.resolve(Backbone)
        self.pool = Neck.create("global_avg_pool", in_spec=self.backbone.out_spec)
        self.head = cfg.head.resolve(Head, in_spec=self.pool.out_spec)

    def forward(self, images):
        return self.head(self.pool(self.backbone(images)))

Architecture.register(TwoStep, config=TwoStepConfig(), name="two_step")
model = Architecture.create("two_step", backbone="tiny_net", head={"num_classes": 5})
assert model(torch.rand(2, 3, 32, 32)).logits.shape == (2, 5)
```

`{"num_classes": 5}` without a name keeps the default part and changes one option. A different name starts from that
part's own defaults. A config cannot have fields called `name` or `overrides`.

Every created part remembers its name and options in `component_ref`. `config_to_plain` turns that into plain data for
YAML or JSON, and `config_from_plain` turns it back:

```python
from optastra import config_from_plain, config_to_plain

plain = config_to_plain(model.component_ref)
again = Architecture.create(config_from_plain(plain))
```

`model.component_ref.resolve_config(Architecture)` gives the full configuration, with all defaults filled in.

## Backbone

As above. Set `out_spec` to what `forward` really returns, use the level names `C2` to `C5` for their strides, and take
`in_channels` as an option. Necks, heads and detectors then work unchanged. `optastra.nn.blocks` has ready-made blocks.
See `examples/05_custom_backbone.py`.

## Neck and head

Their class takes the `FeatureSpec` of the part before them as first argument. State what you need from it:

```python
from optastra.nn.features import HeadOutput

@dataclass
class LinearHeadConfig:
    num_classes: int = 10

class LinearHead(Head):
    def __init__(self, in_spec, cfg):
        super().__init__()
        in_spec.require("embed_dim")            # a clear error if there is no pooling neck
        self.fc = nn.Linear(in_spec.embed_dim, cfg.num_classes)

    def forward(self, features):
        return HeadOutput(logits=self.fc(features.pooled))

Head.register(LinearHead, config=LinearHeadConfig(), name="linear_head")
model = build_sequential_model("tiny_net", "global_avg_pool", "linear_head")
```

A neck also sets `self.out_spec` and returns `FeatureMaps`. Decoders, proposal generators and region extractors follow the
same pattern.

## Task

The [guide](guide.md#use-your-own-loss) has a complete one. The methods of a `Task`:

| Method or attribute | |
| --- | --- |
| `step(model, batch) -> Step` | required. `Step(loss, losses, pred, target)`: `losses` are parts to log, by name; `pred` and `target` go to `metrics` |
| `metrics(pred, target)` | `{name: (sum, count)}` for a batch. A count of 0 leaves the batch out |
| `summarize(means)` | last change to the results of a whole evaluation. Return the other entries too |
| `predict(model, batch)` | what `run.predict` returns. The default is the output of the model |
| `collate` | how samples become a batch: `"dense"` stacks (the default does the same), `"ragged"` pads images and keeps targets as a list, `"multiview"` gives `batch["views"]` |
| `after_optimizer_step(state)` | called after every update, for instance for a moving average of the weights |
| `state_dict()`, `load_state_dict(state)` | what a resumed run needs back |

`read_output(output, "logits")` takes a field of a `HeadOutput`, or the tensor itself from a plain model.

A metric that is not one sum divided by another, such as R², needs its own evaluator, returned by `build_evaluator()`.
`optastra/tasks/regression.py` is the example. Its `sync()` adds up the numbers of all GPUs.

**The staged form.** Detection and the self-supervised algorithms use `StagedTask`, which splits `step` into eight methods
so that a subclass can change one. Use it when several tasks share most of their steps. Otherwise start from `Task`.

## Transform

```python
from optastra import Sample, Transform
from optastra.transforms import rng

@dataclass
class AddNoiseConfig:
    probability: float = 0.5
    sigma: float = 0.1

class AddNoise(Transform):
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, sample):
        if rng.rand() < self.cfg.probability:
            noise = torch.randn(sample.image.shape, generator=rng.get_generator())
            sample.image = sample.image + self.cfg.sigma * noise
        return sample

Transform.register(AddNoise, config=AddNoiseConfig(), name="add_noise")
noisy = Transform.create("add_noise", probability=1.0)(Sample(image=torch.zeros(5, 8, 8)))
```

- **Randomness** comes from `optastra.transforms.rng`, never from `random` or torch's global generator. Then
  `seed_everything` or `seed_transforms` makes it repeatable, and every loader process draws its own numbers.
- **If pixels move, the targets move too**: `boxes` (x1, y1, x2, y2 in pixels), `masks` and `mask`. The functions
  `crop_sample`, `resize_sample` and `affine_sample` in `optastra.transforms.geometric` do that for you.
- **Accept any number of channels and any value range.** Do not clip to 0..1. `infer_value_range` in
  `optastra.transforms.functional` finds black and white.
- To mix images of a batch, as MixUp does, subclass `BatchTransform`. It gets the batch, and
  `BatchTransformHook([...])` applies it.

## Hook

A hook runs your code at fixed points of the training loop. It is a plain class, without registration:

```python
from optastra.training.hooks import Hook

class LogWeightNorm(Hook):
    def after_step(self, state):
        if state.step % 10 == 0:
            norm = sum(p.detach().pow(2).sum() for p in state.model.parameters()).sqrt()
            state.storage.put_scalar("weight_norm", norm.item())
```

Pass it as `fit(..., hooks=[LogWeightNorm()])`. What you put in `state.storage` appears in the log and in
`metrics.jsonl`.

- The points: `before_train`, `before_epoch`, `before_step`, `after_step`, `after_epoch`, `before_eval`, `after_eval`,
  `after_train`. In `state` you find the model, optimizer, batch, `step` (completed steps) and `eval_results`.
- `state.should_stop = True` ends the training properly.
- With several GPUs every process runs every hook. Set `main_process_only = True` on the class if it only writes or prints.
- `priority` decides the order; lower runs first. The default is 50, saving is at 100.
- Give it `state_dict` and `load_state_dict` if a resumed run needs its state.

`optastra.training.hooks` has ready-made ones: `FreezeBackboneHook`, `EMAHook`, `WeightDecayScheduleHook`, `VisualizerHook`
and those that `fit` uses.

## Using the Trainer directly

`fit` only puts existing parts together. If you need another arrangement, do the same yourself:

```python
from optastra import ArrayDataset, Optimizer, Task, Trainer, build_dataloader
from optastra.training.hooks import CheckpointHook, EvalHook

task = Task.create("classification_task")
loader = build_dataloader(ArrayDataset(torch.rand(8, 3, 32, 32), {"labels": torch.arange(8) % 3}), task, batch_size=4)
trainer = Trainer(model, task, Optimizer.create("adamw", model, lr=1e-3), device="cpu",
                  hooks=[LogWeightNorm(), CheckpointHook("runs/by_hand", save_every=2)])
trainer.register_hooks([EvalHook(2, lambda: trainer.evaluate(loader))])
trainer.train(loader, max_iter=4)
```

The docstring of `Trainer` lists its options and the order of events.

## Self-supervised algorithm

Subclass `Algorithm`, a `StagedTask` whose batch is `{"views": [...]}`. Add `build_model()`, put moving averages and schedules
in `after_optimizer_step(state)`, and return their state from `state_dict()`. `build_encoder` in
`optastra.algorithms.base` builds any backbone with a pooled output. `optastra/algorithms/simclr/` is the shortest
example.

To change which patches iBOT hides, subclass `PatchMasker` and write `sample_mask(grid_size, count, rng)`, which returns
a boolean array with `count` patches set. To make a backbone maskable, set `supports_patch_mask = True` and accept
`patch_mask` and `mask_token` in `forward`, as `ViT` does.

## Detection

Detectors are architectures of parts: backbone, neck, `ProposalGenerator`, `RegionExtractor` and heads, or for DETR an encoder,
a `Decoder` and a head. The loss lives in a `DetectionCriterion`, which has a `Matcher` and a `Sampler`, and the
conversion to final boxes in a `Postprocessor`. All of them are registered, so each can be swapped by name.

- Boxes are x1, y1, x2, y2 in pixels; sizes are (height, width); points are (x, y).
- DETR models work inside with centre, width and height as fractions of each image's own size.
- Class numbers start at 0, and the last logit means "background".
- The keys of `extra` are constants in `optastra/detection/keys.py` and `optastra/decoders/keys.py`, with their shapes.

DETR's decoder has three kinds of query: `detr_decoder` learns an embedding per query, `conditional_detr_decoder` also
predicts a reference point from it, and in `dab_detr_decoder` the reference point itself is learned. The last two also
accept queries at positions you give: `QuerySet(reference_points=...)`.

## Adding to optastra itself

1. **One file per part**, in the directory of its family, with an explicit `__all__`. Import it in the family's
   `__init__.py`, otherwise it is never registered.
2. **Always add tests**, in `tests/<family>/`: that it can be created, its shapes, its errors, and for everything numeric
   the **values**, against a result computed by hand or by another library. Past bugs, such as shifted anchors and a
   BYOL target that never moved, passed every shape test.
3. **Use torch, `optastra.nn.layers` and `optastra.nn.blocks`** before writing a layer.
4. **List new modules in `docs/api.md`**, and describe what users will notice in the guide.

Some tests cover every registered part by themselves: that configs can be written to YAML, and that a backbone's
`out_spec` is true. The Python snippets in the README and in these pages, and the scripts in `examples/`, are tests too.

A new family is rarely needed. It is a base class with a registry of its own, imported in `optastra/core/bootstrap.py`:

```python
from optastra.core.factory import Factory
from optastra.core.registry import FamilyRegistry

class Metric(Factory["Metric"]):                # SpecFactory if it needs the FeatureSpec before it
    _registry = FamilyRegistry("metric")
```
