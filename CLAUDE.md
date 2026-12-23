# Optastra: guide for coding agents

Optastra is a modular PyTorch framework for computer vision research. Models are composed from
registered parts, and a new idea should only require writing the new part. Astronomy motivates it
(multi-band, high-dynamic-range, variable-size images), but **the core stays domain-independent**.

Principles that settle design questions: composition over inheritance; readable over clever; organise
by idea, not by paper; backbones know nothing about tasks, tasks know nothing about runtime policy, and
the Trainer knows nothing about models.

This file holds what you need before editing. Further reading:

- `docs/guide.md`: how a user trains, predicts, pretrains, detects and uses several GPUs, with `fit`
- `docs/assets/`: the logo (`logo`, `wordmark`, `banner`, `favicon`; `-dark` is for dark backgrounds)
- `docs/extending.md`: how the parts fit together and a recipe per component type
- `examples/README.md`: index of runnable CPU scripts; `01` is a full training run, `07` is DETR
- The docstring of `Trainer`: options, DDP, order of hook events

## Commands

```bash
pip install -e ".[dev]"                              # Python >= 3.10, torch >= 2.1
python -m pytest tests/<family> -q                   # while iterating
python -m pytest -q                                  # full suite (~650 test functions, many parametrized)
python -c "import optastra; print(optastra.list_all_registered_components())"   # what is registered
```

- Tests and examples need no GPU, dataset or network. The full suite builds every backbone and
  spawns 2-process DDP runs, so on a shared cluster run it on a compute node, not a login node.
- No linter or formatter is configured. Match the surrounding style.
- CI (`.github/workflows/tests.yml`) runs the full suite on CPU for every push, on Python 3.10 to 3.12.
- `.gitignore` also covers `*.json`, `*.log`, `runs/` and `main.py`. A JSON fixture needs `git add -f`.

**Other projects use this package through an editable install.** An edit to the working tree
immediately affects their scripts, including jobs that start later. They import deep paths
(`optastra.training.hooks.early_stopping`, `optastra.transforms.rng`, `optastra.nn.features`, ...), so
treat module paths, config field names, registry names and `state_dict` keys as public API. Do large
or breaking refactors on a branch or in a git worktree, and ask first.

## Tests are part of every change

**Always add tests when you develop something new**, in the same change, without being asked. This holds for
components, config options, hooks, helpers and bug fixes. Work without tests is not finished.

- Cover every new branch, including the error paths and the edge cases that occur in practice: an empty batch
  or image, a last batch of one sample, non-square images, channel counts other than 3, `bf16` autocast.
- Check **values** against a hand-computed or reference result, not only shapes or "it runs".
- For a bug fix, write the test first and see it fail on the old code.
- Line coverage was 99% in December 2026; do not let it drop. Measure with `pip install coverage`, then
  `coverage run --branch --source=optastra -m pytest tests/<family>` and `coverage report -m`.

## How data flows

```text
Dataset -> Sample -> Transform(s) -> CollateFn (chosen by task.collate) -> batch dict
        -> [BatchTransformHook] -> Trainer -> task.run_step(model, batch, stage)

model:  images -> Backbone -> FeatureMaps -> Neck(s) -> FeatureMaps -> Head -> HeadOutput
                                                  \-> Decoder -> FeatureMaps(patch_tokens) -> Head
task:   Task.step(model, batch) -> Step(loss, losses, pred, target); optional metrics(pred, target) -> {name: (sum, count)}
        StagedTask (detection, SSL): validate_batch -> split_inputs_targets -> preprocess_targets -> forward_model
        -> validate_predictions -> compute_losses -> reduce_losses -> compute_metrics -> decode_predictions
        both => TaskStepOutput(loss, losses, metrics, predictions, raw_predictions, targets), which the Trainer reads
```

The types that connect the parts are in `optastra/nn/features.py`:

| Type | When | Contents |
| --- | --- | --- |
| `FeatureSpec` | construction | `channels` and `strides` (dicts keyed by level), `embed_dim`, `num_tokens` |
| `FeatureMaps` | runtime | `feature_maps` (dict of BCHW), `pooled` (B,D), `patch_tokens` (B,N,D), `cls_token`, `extra` |
| `HeadOutput` | runtime | `logits`, `values`, `boxes`, `scores`, `masks`, `embedding`, `extra` |

- Level names: backbones emit `C2`..`C5` (strides 4..32), and FPN renames them to `P2`..`P5`. ViT emits
  one spatial map (`C4` for patch 16) as well as tokens and `pooled`. ROI features use the key `"roi"`.
- MLP heads read `pooled`, so a CNN needs a pooling neck first (`global_avg_pool`, `gem_pool`). A ViT does not.
- Keys in `extra` are constants in `detection/keys.py` and `decoders/keys.py`, documented there with
  shapes. Import the constant; never write the string. Document new keys there too.

### Batch contracts

| `task.collate` | Batch | Used by |
| --- | --- | --- |
| `dense` / `default_collate` | `inputs` (B,C,H,W); `targets` dict of stacked tensors | regression / classification |
| `ragged` | `inputs` padded bottom/right; `targets` list of per-image dicts; `image_sizes` list of (h, w); optional `rois` (R,5) | detection, point detection |
| `multiview` | `views`: list of (B,C,H,W); sizes may differ between views (DINO: global views first) | SSL algorithms |

Target keys in `Sample.target`: classification `labels` (plural); regression `values`; detection `boxes`,
`labels`, optional `masks`; point detection `points`.

### Coordinates and labels

- Targets and decoded predictions: boxes are XYXY in absolute pixels, points are (x, y) pixels.
- DETR-family raw outputs: normalised (cx, cy, w, h) and (x, y), as fractions of each image's **own**
  unpadded size. Criteria and postprocessors convert using `extra["image_sizes"]`.
- Sizes are (h, w); points and boxes are x first. ROIs are `(batch_index, x1, y1, x2, y2)`.
- Detection labels are contiguous, `0..num_classes-1`. Background / "no object" is the **last** logit, so
  heads output `num_classes + 1`.

## Registry, Factory, ComponentRef

Code in `optastra/core/`. Each family's base class owns a `FamilyRegistry` and inherits `create`,
`register`, `list_all`, `describe` and `get_default_config`.

```python
Backbone.create("resnet50", in_channels=5)            # Factory: entrypoint(cfg)
Neck.create("fpn", backbone.out_spec, out_channels=128)   # SpecFactory: entrypoint(in_spec, cfg)
```

- `create` deep-copies the registered default config and applies overrides with `dataclasses.replace`. An
  unknown field raises `TypeError` with a suggestion.
- Importing the module is what registers a component. `import optastra` loads every built-in family.
- `ComponentRef(name, overrides)` is how one config names another component. Declare the field with
  `component_field(Family, default_name=...)` on a dataclass inheriting `ComponentRefConfigMixin`, then
  build it with `cfg.backbone.resolve(Backbone)` or `cfg.neck.resolve(Neck, in_spec=spec)`. A component
  is written as `"fpn"` or `{"name": "fpn", "out_channels": 128}` everywhere (`create`, config fields, YAML);
  `("fpn", {...})` and `{"name": ..., "overrides": {...}}` also work. So no config may have a field `name` or `overrides`.
- Options for a preset's part are merged with the preset's (`merge_ref`); `{"out_channels": 128}` without a name keeps
  the preset's component. Naming another component starts from its own defaults.
- `create` records `component_ref` (name + given options) on the result, not on optimizers and schedulers.
  `config_to_plain` / `config_from_plain` convert it to and from YAML-safe data.
- A config that overrides `__post_init__` must call `super().__post_init__()` to keep the shorthands.

| Family (registry name) | Directory | Kind | `create` returns |
| --- | --- | --- | --- |
| `Backbone` | `backbones/` | Factory | module, images -> `FeatureMaps`; also takes `weights=` |
| `Neck` | `necks/` | SpecFactory | module, `FeatureMaps` -> `FeatureMaps` |
| `Decoder` | `decoders/` | SpecFactory | module, features + optional `QuerySet` -> token set |
| `Head` | `heads/` | SpecFactory | module, `FeatureMaps` -> `HeadOutput` |
| `Architecture` | `architectures/` | Factory | full model: `sequential` (backbone, necks, head), R-CNN family, DETR family |
| `ProposalGenerator`, `RegionExtractor` | `proposal_generators/`, `region_extractors/` | SpecFactory | RPN; ROIAlign |
| `DetectionCriterion` (`criterion`), `Matcher`, `Sampler`, `Postprocessor` | `detection/` | Factory | parts used by the detection tasks |
| `Task` | `tasks/` | Factory | plain object, not an `nn.Module` |
| `Algorithm` | `algorithms/` | Factory | SSL method: a `StagedTask` subclass with its own registry |
| `PatchMasker` (`patch_masker`) | `algorithms/masking.py` | Factory | callable `(batch_size, grid) -> (B, N)` bool mask, for `ibot` |
| `Optimizer` | `optim/` | custom `create(name, model, *, param_groups=None, lr_multipliers=None, **cfg)` | a real `torch.optim` optimizer |
| `Scheduler` | `optim/` | custom `create(name, optimizer, **cfg)` | a real `LRScheduler` |
| `Transform`, `BatchTransform` | `transforms/` | Factory | callable on a `Sample` / on a collated batch |
| `CollateFn` (`collate`) | `data/collate.py` | custom, no config | the function itself |

Hooks, `Compose`, datasets and the functions in `losses/` are deliberately **not** registered.
Reusable layers live in `nn/layers/` (primitives) and `nn/blocks/` (convolution, transformer, readout,
geometry). Look there before writing a layer.

## Adding a component

1. Create `optastra/<family>/<name>.py` with an explicit `__all__`:

   ```python
   @dataclass
   class MyNeckConfig:                       # plain data only: str, numbers, bool, list, tuple, dict, ComponentRef
       out_channels: int = 256

   class MyNeck(Neck):
       def __init__(self, in_spec: FeatureSpec, cfg: MyNeckConfig):
           super().__init__()
           in_spec.require("channels", "strides")   # fail at construction, not in forward
           self.cfg = cfg                           # needed by describe_instance()
           ...
           self.out_spec = FeatureSpec(...)         # must match what forward() really returns

       def forward(self, features: FeatureMaps) -> FeatureMaps: ...

   @Neck.register(config=MyNeckConfig())
   def my_neck(in_spec: FeatureSpec, cfg: MyNeckConfig) -> MyNeck:   # the function name is the registry key
       return MyNeck(in_spec, cfg)
   ```

   For variants or presets, loop: `Neck.register(MyNeck, config=cfg, name=variant)`.
2. Re-export it in the family's `__init__.py`. Without that import it is never registered.
3. Never put a class or callable in a config. Map a string to it, as `RESNET_BLOCKS` does.
4. Do not change `cfg` fields inside the factory function: that discards the user's overrides.
5. Add `tests/<family>/test_<name>.py`: registration, construction, output shapes, and the **values** of
   anything numeric against a hand-computed or reference result. Past bugs (misaligned anchors, weight
   decay silently 0, a frozen BYOL target) all passed shape tests.
6. Update the docs if users will notice: `docs/guide.md` for using it, `docs/extending.md` for building on it, the table
   in the README. List new modules in `docs/api.md`. `tests/test_docs.py` runs every Python snippet of the README and
   those two pages from top to bottom, runs all examples, and checks links and `api.md`. So snippets must work on a CPU
   with small toy data. Say a thing in one place only.

Tests that automatically cover everything registered: `tests/core/test_config_yaml.py` (configs are
YAML-safe) and `tests/backbones/test_out_spec_contract.py` (measured channels and strides match
`out_spec`, alone and under FPN).

Extra rules by type:

- **Backbone**: support `in_channels`. Emit levels with correct strides so FPN and ROIAlign work.
- **Task**: subclass `Task` and write `step`; `tasks/classification.py` is the model. `metrics` returns (sum, count)
  pairs, never means, so that results are exact over batches and processes. Read the model output with `read_output`.
  `.predictions` is filled only for stage "predict" (`Task.predict`); evaluators read `raw_predictions`. For a metric
  that is not a ratio of two sums (`RegressionEvaluator`), return an Evaluator from `build_evaluator()` with `sync()`
  through `sum_across_processes`; distributed evaluation raises without it. Do not name an attribute `step`, `metrics`,
  `summarize` or `predict`. Use `StagedTask` only for families that share stages; if the logic lives in a criterion and
  postprocessor, subclass `CriterionBasedTask`.
- **Algorithm** (a `StagedTask`): implement `build_model()`. Put EMA and schedules in `after_optimizer_step(state)` and
  resumable state in `state_dict()`. Use `build_encoder` and `encode_pooled` from `algorithms/base.py`.
- **Architecture**: take parts as `component_field`s, chain `out_spec` -> `in_spec`, and call
  `resolve_image_sizes`. `DetectionTask` calls `model(images, rois=, image_sizes=, gt_boxes=)` with only
  the keys it has, and passes `gt_boxes` only in training.
- **Transform**: draw randomness only from `optastra.transforms.rng`, at call time. If pixels move, move
  the targets too (`crop_sample`, `resize_sample`, `affine_sample` do it). Support any channel count and
  float range: no hard-coded RGB, no clamping to [0, 1].
- **Hook**: subclass `Hook` and export it from `training/hooks/__init__.py`. Set `priority` (0 = resume,
  50 = default, 100 = checkpointing; lower runs first). Set `main_process_only = True` only if it just
  writes or prints. Implement `state_dict` / `load_state_dict` if it has state.
- **New family** (rare; prefer a config option or constructor argument when there are few
  implementations): `base.py` with the class and `_registry`, an import in `core/bootstrap.py`, an export
  in `optastra/__init__.py`, and docs.

## Training runtime

`Trainer` (`training/trainer.py`) owns precision (`fp32` / `bf16` / `fp16`), gradient accumulation and
clipping, skipping non-finite steps, device moves, DDP, `torch.compile` and evaluation. Tasks must not
contain autocast, device or DDP code. Compute precision-sensitive losses in `.float()`, as existing ones do.

- One iteration is one optimizer step. `max_iter`, schedulers, checkpoints and `state.iter` all count
  these. `before_step` runs per micro-batch, `after_step` per optimizer step.
- `device` defaults to `"cuda"` and raises if there is none. Pass `device="cpu"` in tests and examples.
- `state.model` is always the plain module, never the DDP or compiled wrapper.
- Metrics go through `EventStorage`. Axis `iter` holds training scalars and `val_*` summaries; axis
  `eval_iter` holds per-batch eval scalars and is cleared at each evaluation.
- `fit()` (`training/fit.py`) is the user-facing entry: it wires a Trainer with the standard hooks, writes `run.yaml`
  and resumes, and `load_run()` rebuilds the model and task. Keep it to wiring: new behaviour belongs in a hook or the
  Trainer. It is resumed only if model, task, optimizer and scheduler match `run.yaml`.
- `Trainer.evaluate(run_hooks=False)` is for test sets: hooks take every evaluation they see for a validation.
- Share one `BestMetricTracker` between `BestCheckpointHook` and `EarlyStoppingHook`. Their
  `metric=` / `mode=` arguments are slated for removal (`training/hooks/TODO.md`).
- The Trainer calls `task.after_optimizer_step(state)` before the `after_step` hooks (BYOL target, DINO teacher), and
  checkpoints hold `task.state_dict()`. No wiring is needed for SSL runs.
- `state.iter` is the 0-based index of the current step; `state.step` counts completed steps. Hooks that act every N steps
  test `state.step % N == 0`. `ckpt_<N>.pt` holds exactly N steps, and one is always written after the last step.
- No hook runs between backward and `optimizer.step()`. To freeze a parameter for some steps, give it a zero
  gradient in the forward pass (`DINOHead`, `freeze_prototypes`); a missing gradient breaks DDP. Also drop its
  optimizer state while frozen, as `DINOTask` does: Adam counts the zero-gradient steps.
- DDP: launch the same script with `torchrun --nproc_per_node=N`. `batch_size` is per process, and
  `build_dataloader` shards the data. An `IterableDataset` must shard itself.
- Pretrained weights: `Backbone.create(name, weights=path)` accepts a state_dict or any optastra
  checkpoint and detects the key prefix. Renaming `backbone` / `online_backbone` / `teacher_backbone` attributes breaks this
  (`KNOWN_PREFIXES` in `backbones/weights.py`).

## Known traps

Current behaviour of the code. If you fix one, remove it from this list.

**Configuration**
- `num_classes` must be set on both the architecture and the task. The defaults differ:
  `fast_rcnn_*` presets use 5, `detection_task` uses 80. A mismatch raises in the criterion.
- Set `num_classes` on the architecture, not in a nested head ref: the nested form raises `TypeError`. DETR's `d_model` likewise belongs on the architecture.
- For DETR, switch both parts of the task: `Task.create("detection_task", criterion="detr_criterion",
  postprocessor="detr_postprocessor")`. The postprocessor otherwise stays the R-CNN one.
- `warmup_cosine` requires `total_steps`. `fit` fills it in; `Scheduler.create` does not. `warmup_steps` defaults to 500
  and raises if the run is shorter.
- `roi_align` takes `stage` or `stages`. The `*_fpn` presets set `stages`, so to use one level pass `stages=()` as well.
- DINO's durations (`teacher_temp_warmup_steps`, `freeze_prototypes_steps`) are in steps and default to
  ImageNet-sized epochs. In a short run the defaults keep the prototypes frozen throughout.

**Data and features**
- Geometric transforms move `boxes`, `masks` and `mask`, but **not `points` or `proposals`**. Using them with
  `point_detection_task`, or with precomputed Fast R-CNN proposals, silently corrupts the targets.
- Not every neck forwards `extra` (FPN and pooling drop it). Architectures therefore set `image_sizes`
  after the neck.
- With DDP, SimCLR negatives come only from the local process's batch; embeddings are not gathered.

**Training**
- Checkpoints restore Python's and torch's global RNG, but not the separate `transforms.rng` generator or
  the fp16 `GradScaler` state, and `persistent_workers=True` loaders shuffle differently after a resume. Such resumes
  are not bit-exact.
- `EMAHook` averages parameters only, not buffers such as BatchNorm statistics. `BYOLModel.update_target`
  does both.
- `classification_task` accepts `reduction="none"`, but the Trainer cannot use it: it needs a scalar loss.

## Not implemented

Swin, segmentation tasks, MAE, CLIP, DINOv2 as a preset (its ingredients exist as options of `dino` / `ibot`: untied
heads, Sinkhorn, KoLeo; not SwiGLU, register tokens or its efficiency work), multi-task training (a sketch is commented in
`tasks/base.py`), mAP evaluation (detection reports losses and simple per-batch metrics) and tested
multi-node training. No backbone can read torchvision or timm weights: the parameter names differ.
`docs/motivation.md` describes goals, not features.

The unmerged local branch `refactor/simplify-framework` explores different conventions (direct class
registration, objectives, typed outputs). They do not apply to `main`; do not mix them in.
