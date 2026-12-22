from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Literal, Protocol
import torch

from ..nn.features import HeadOutput
from ..core.distributed import sum_across_processes
from ..core.factory import Factory
from ..core.registry import FamilyRegistry


__all__ = ["Task", "Step", "TaskStepOutput", "Stage", "Evaluator", "MeanMetricEvaluator", "SumCountEvaluator",
           "infer_batch_size", "read_output"]


Stage = Literal["train", "val", "test", "predict"]


@dataclass
class Step:
    """What `Task.step` returns for one batch. Only `loss` is required."""
    loss: torch.Tensor                                             # scalar to minimise
    losses: dict[str, torch.Tensor] = field(default_factory=dict)  # its parts, logged by name
    pred: Any = None                                               # handed to `Task.metrics`
    target: Any = None                                             # handed to `Task.metrics`


@dataclass
class TaskStepOutput:
    """What the Trainer, evaluators and hooks read. `Task.run_step` fills it in."""
    loss: torch.Tensor | None
    losses: dict[str, torch.Tensor] = field(default_factory=dict)
    metrics: dict[str, torch.Tensor | float] = field(default_factory=dict)
    predictions: Any = None         # decoded, user-facing
    raw_predictions: Any = None     # `Step.pred`; for a StagedTask the model output
    targets: Any = None             # `Step.target`; for a StagedTask the preprocessed targets
    metric_sums: dict[str, tuple[float, float]] = field(default_factory=dict)   # `Task.metrics`: (sum, count)


class Evaluator(Protocol):
    """Accumulates per-batch TaskStepOutputs over a whole eval pass and
    reduces them to dataset-level scalars. Built by `Task.build_evaluator()`
    and driven by `Trainer.evaluate()`:

        evaluator.reset()
        for batch in loader:
            evaluator.process(task.run_step(model, batch, "val"), batch)
        results = evaluator.summarize()   # e.g. {"accuracy": 0.91, "total_loss": 0.32}

    Most tasks need not write one: the default adds up the (sum, count) pairs
    of `Task.metrics`. Write one for a metric that is not a ratio of two sums
    (R^2 per output, mAP, ...).

    Multi-process (DDP) evaluation: each process evaluates its own shard, then
    `Trainer.evaluate()` calls `sync()` before `summarize()`. `sync()` must
    combine the accumulators of all processes (in place), typically by
    summing counts and running sums with
    `optastra.core.distributed.sum_across_processes` -- which is why
    evaluators accumulate sums rather than per-batch results. Without
    `sync()`, an evaluator only works in single-process runs.
    """

    def reset(self) -> None: ...
    def process(self, output: TaskStepOutput, batch: Mapping[str, Any]) -> None: ...
    def sync(self) -> None: ...
    def summarize(self) -> dict[str, float]: ...


def infer_batch_size(batch: Mapping[str, Any]) -> int:
    """Number of samples in a collated batch: the leading dim of
    `batch["inputs"]` (or its length if it is a list), or of the first view
    for multi-view batches. Falls back to 1 (i.e. unweighted) if unknown."""
    inputs = batch.get("inputs") if isinstance(batch, Mapping) else None
    if inputs is None and isinstance(batch, Mapping) and batch.get("views"):
        inputs = batch["views"][0]
    if torch.is_tensor(inputs):
        return int(inputs.shape[0])
    if isinstance(inputs, (list, tuple)):
        return len(inputs)
    return 1


def read_output(output: Any, name: str) -> torch.Tensor:
    """The tensor a model predicted: field `name` of a `HeadOutput`, or the output itself if the model is a
    plain `nn.Module` that returns a tensor."""
    if torch.is_tensor(output):
        return output
    if not isinstance(output, HeadOutput):
        raise TypeError(f"The model must return a tensor or a HeadOutput with '{name}', got {type(output).__name__}.")
    value = getattr(output, name)
    if value is None:
        raise ValueError(f"The model's HeadOutput has no '{name}'. Does the head fit the task?")
    return value


class SumCountEvaluator:
    """Default Evaluator of a `Task`: adds up the (sum, count) pairs of `Task.metrics` over batches and
    processes, divides, and passes the means through `Task.summarize`. So the results are exact whatever the
    batch sizes, also when a metric counts only some of the samples. The loss ("total_loss") is averaged with
    the batch sizes as weights, unless `Task.metrics` returns its own "total_loss"."""

    def __init__(self, summarize=lambda means: means):
        self._summarize = summarize
        self.reset()

    def reset(self) -> None:
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, float] = defaultdict(float)

    def process(self, output: TaskStepOutput, batch: Mapping[str, Any]) -> None:
        pairs = dict(output.metric_sums)
        if output.loss is not None and "total_loss" not in pairs:
            n = infer_batch_size(batch)
            pairs["total_loss"] = (float(output.loss) * n, n)
        for name, (total, count) in pairs.items():
            self._sums[name] += total
            self._counts[name] += count

    def sync(self) -> None:
        """Add up every process's sums and counts (multi-process evaluation)."""
        total = sum_across_processes({(kind, k): v for kind, d in (("sum", self._sums), ("count", self._counts))
                                      for k, v in d.items()})
        self._sums = defaultdict(float, {k: v for (kind, k), v in total.items() if kind == "sum"})
        self._counts = defaultdict(float, {k: v for (kind, k), v in total.items() if kind == "count"})

    def summarize(self) -> dict[str, float]:
        means = {k: self._sums[k] / self._counts[k] for k in self._sums if self._counts[k] > 0}
        return self._summarize(means) if means else {}


class MeanMetricEvaluator:
    """Evaluator of a `StagedTask`: sample-weighted mean of `output.loss` (reported as
    "total_loss") and every entry of `output.metrics`. Each batch is weighted
    by its size, so the result equals the per-sample mean over the whole
    dataset even when the last batch is smaller -- assuming each per-batch
    value is itself a mean over that batch."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)

    def process(self, output: TaskStepOutput, batch: Mapping[str, Any]) -> None:
        n = infer_batch_size(batch)
        values = dict(output.metrics)
        if output.loss is not None:
            values["total_loss"] = output.loss
        for k, v in values.items():
            self._sums[k] += float(v) * n
            self._counts[k] += n

    def sync(self) -> None:
        """Add up every process's sums and counts (multi-process evaluation)."""
        total = sum_across_processes(
            {f"sum/{k}": v for k, v in self._sums.items()} | {f"count/{k}": v for k, v in self._counts.items()}
        )
        self._sums = defaultdict(float, {k[4:]: v for k, v in total.items() if k.startswith("sum/")})
        self._counts = defaultdict(int, {k[6:]: v for k, v in total.items() if k.startswith("count/")})

    def summarize(self) -> dict[str, float]:
        return {k: self._sums[k] / self._counts[k] for k in self._sums if self._counts[k] > 0}


class Task(ABC, Factory["Task"]):
    """What is computed for a batch. A new task is one method:

        class FocalTask(Task):
            def __init__(self, cfg): self.cfg = cfg

            def step(self, model, batch):
                logits, labels = read_output(model(batch["inputs"]), "logits").float(), batch["targets"]["labels"]
                ce = F.cross_entropy(logits, labels, reduction="none")
                return Step(((1 - (-ce).exp()) ** self.cfg.gamma * ce).mean(), pred=logits, target=labels)

            def metrics(self, logits, labels):          # optional
                return {"accuracy": ((logits.argmax(1) == labels).sum(), len(labels))}

        Task.register(FocalTask, config=FocalConfig(), name="focal")

    `metrics`, `summarize` and `predict` are optional, as are `collate` (how samples become a batch) and the
    per-step state at the bottom. A task is free of runtime policy: mixed precision, gradient accumulation,
    clipping and devices are the Trainer's job.

    `StagedTask` is the longer form, which splits `step` into named stages that subclasses can override one by one.
    """

    collate: str = "default_collate"
    _registry = FamilyRegistry("task")

    @abstractmethod
    def step(self, model, batch: Mapping[str, Any]) -> Step:
        """Forward pass and loss for one batch, in training and in validation."""

    def metrics(self, pred: Any, target: Any) -> dict[str, tuple[Any, Any]]:
        """Metrics of one validation batch as {name: (sum, count)}, from the `pred` and `target` of `step`.
        They are added up over batches and processes before dividing. A count of 0 leaves the batch out."""
        return {}

    def summarize(self, means: dict[str, float]) -> dict[str, float]:
        """Last change to the metrics of a whole validation pass, e.g. a square root or a mean over classes."""
        return means

    def predict(self, model, batch: Mapping[str, Any]) -> Any:
        """What `run.predict()` returns for a batch, which may have no targets. Default: the model output."""
        return model(batch["inputs"])

    # --- what the Trainer calls ---
    def run_step(self, model, batch: Mapping[str, Any], stage: Stage = "train") -> TaskStepOutput:
        if stage == "predict":
            return TaskStepOutput(loss=None, predictions=self.predict(model, batch))
        out = self.step(model, batch)
        if not isinstance(out, Step):
            raise TypeError(f"{type(self).__name__}.step must return a Step(loss, ...), got {type(out).__name__}.")
        sums = {}
        if stage != "train":
            with torch.no_grad():
                sums = {k: (float(total), float(count)) for k, (total, count) in self.metrics(out.pred, out.target).items()}
        return TaskStepOutput(
            loss=out.loss, losses=out.losses, raw_predictions=out.pred, targets=out.target, metric_sums=sums,
            metrics={k: total / count for k, (total, count) in sums.items() if count and k != "total_loss"})

    def build_evaluator(self) -> Evaluator:
        """Fresh Evaluator for one validation pass. Override only for metrics that are not a ratio of two sums."""
        return SumCountEvaluator(self.summarize)

    # --- per-step state: override for tasks that change during training ---
    def after_optimizer_step(self, state) -> None:
        """Called by the Trainer after every optimizer step, before any hook:
        the place for EMA teachers and step-driven schedules. `state` is the
        TrainerState."""

    def state_dict(self) -> dict:
        """What a resumed run needs back, e.g. a step counter. Part of every checkpoint."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


# TODO: Implement a MultiTask class that combines several tasks
# sharing one model but reading different HeadOutput keys.
# This is escpecially useful for multi-task learning scenarios where a
# single model outputs multiple types of predictions (e.g., object detection and segmentation)
# and each task has its own loss and metrics.
# In Masked R-CNN for example we have a detection task and a segmentation task
# that share the same backbone and neck but have different heads and loss functions. In such cases,
# a MultiTask class can orchestrate the training and evaluation of these tasks together,
# ensuring that the model learns to perform well on all tasks simultaneously (each head has its own task).
# class MultiTask(Task):
#     """Combines several tasks that share one model but read different HeadOutput keys."""
#     def __init__(self, tasks: dict[str, Task]):
#         self.tasks = tasks  # e.g. {"boxes": DetectionTask(...), "masks": MaskTask(...)}

#     def run_step(self, model, batch, stage="train"):
#         raw_preds = model(batch["inputs"])          # dict[str, HeadOutput]
#         outputs = {k: t.run_step_from_preds(raw_preds[k], batch, stage) for k, t in self.tasks.items()}
#         total_loss = sum(o.loss for o in outputs.values() if o.loss is not None)
#         return TaskStepOutput(loss=total_loss, losses={...}, metrics={...}, predictions=outputs)
