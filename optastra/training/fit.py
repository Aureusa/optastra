"""`fit`: a complete training run in one call, on top of the Trainer and its hooks."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
import yaml
from torch import nn

from ..algorithms.base import Algorithm
from ..architectures.base import Architecture
from ..core.component_ref import ComponentRef, coerce_to_ref, config_from_plain
from ..core.distributed import barrier, broadcast_object, env_world_size, init_distributed, is_main_process
from ..optim import Optimizer, Scheduler
from ..tasks.base import Task
from .checkpointer import Checkpointer
from .hooks import (
    BestCheckpointHook, BestMetricTracker, CheckpointHook, CommonMetricPrinterHook, EarlyStoppingHook, EvalHook, Hook,
    JSONWriterHook, ResumeHook, SchedulerHook,
)
from .logging_config import setup_logging
from .trainer import Trainer


__all__ = ["fit", "Run", "load_run", "steps_per_epoch"]

RECORD = "run.yaml"
_COMPARED = ("model", "task", "optimizer", "scheduler")    # a run continues only if these are unchanged

logger = logging.getLogger("optastra.train")
_own_handlers: list[logging.Handler] = []


def fit(
        model: nn.Module,
        task: Task,
        train_loader: Iterable,
        val_loader: Iterable | None = None,
        *,
        output_dir: str | Path,
        epochs: float | None = None,
        max_iter: int | None = None,
        optimizer: str | dict | ComponentRef | torch.optim.Optimizer = "adamw",
        scheduler: str | dict | ComponentRef | torch.optim.lr_scheduler.LRScheduler | None = None,
        eval_every: int | None = None,
        monitor: str = "val_total_loss",
        mode: Literal["min", "max"] | None = None,
        patience: int | None = None,
        save_every: int | None = None,
        keep_last: int | None = 2,
        log_every: int = 50,
        resume: bool | Literal["force"] = True,
        hooks: Iterable[Hook] = (),
        config: dict | None = None,
        **trainer_options,
    ) -> "Run":
    """
    Train `model` on `task`, with evaluation, checkpoints, logs and resuming:

        run = fit(model, task, train_loader, val_loader, output_dir="runs/a", epochs=20,
                  optimizer={"name": "adamw", "lr": 1e-3}, scheduler="warmup_cosine", patience=5, precision="bf16")
        run.evaluate(test_loader)          # with the best weights

    Running the same script again continues an interrupted run where it stopped.
    Under torchrun it trains on all processes. For anything this does not cover, add
    `hooks`, or wire a `Trainer` yourself: `fit` only puts existing parts together.

    `output_dir` gets `run.yaml` (what was trained, see `load_run`), `ckpt_<steps>.pt`,
    `ckpt_best_<monitor>.pt`, `logs/metrics.jsonl` and `train.log` (unless the script
    called `setup_logging` itself).

    :param epochs: length of the run in passes over `train_loader`, or
    :param max_iter: in optimizer steps. All periods below are in optimizer steps too.
    :param optimizer: a registered optimizer with its options, or a ready-made one.
    :param scheduler: likewise. `total_steps` defaults to the length of the run.
    :param eval_every: default once per epoch; 0 = only at the end.
    :param monitor: the validation result that decides which weights are best.
    :param mode: whether lower ("min") or higher ("max") is better. Only needed if `monitor` is not a loss.
    :param patience: stop after this many evaluations without improvement. None = never.
    :param save_every: default `eval_every`, or once per epoch without validation; 0 = never.
    :param keep_last: how many of the periodic checkpoints to keep. None = all.
    :param resume: continue the run in `output_dir`, if there is one. This raises if the model, task, optimizer
        or scheduler are not the ones it was started with; "force" continues regardless. False raises if there is a run.
    :param hooks: run after the scheduler and before logging and evaluation (`Hook.priority` still comes first).
    :param config: anything else to write to `run.yaml`: seed, data settings, command line. Not compared on resume.
    :param trainer_options: passed on to `Trainer`: device, precision, grad_accum_steps, clip_grad_norm, ...
    """
    if (epochs is None) == (max_iter is None):
        raise ValueError("Pass exactly one of `epochs` and `max_iter`.")
    if mode is None:
        if "loss" not in monitor:
            raise ValueError(f"Pass mode='max' or mode='min': is a higher or a lower {monitor!r} better?")
        mode = "min"
    if patience is not None and val_loader is None:
        raise ValueError("`patience` needs a `val_loader`.")
    if resume not in (True, False, "force"):
        raise ValueError(f"resume must be True, False or 'force', got {resume!r}.")
    if trainer_options.get("distributed", env_world_size() > 1) is not False:
        init_distributed()

    accum = trainer_options.get("grad_accum_steps", 1)
    epoch = steps_per_epoch(train_loader, accum)
    if max_iter is None:
        if epoch is None:
            raise ValueError("The training loader has no length, so `epochs` is undefined. Pass `max_iter`.")
        max_iter = max(int(epochs * _length(train_loader) / accum), 1)
    if eval_every is None and val_loader is not None:
        eval_every = _one_epoch(epoch, "eval_every")
    if save_every is None:
        save_every = eval_every if val_loader is not None else _one_epoch(epoch, "save_every")

    output_dir = str(output_dir)
    _set_up_logging(output_dir)
    checkpointer, tracker = Checkpointer(output_dir), BestMetricTracker(monitor, mode)
    record = {
        "model": _describe(model), "task": _describe(task), "optimizer": _describe(optimizer), "scheduler": _describe(scheduler),
        "max_iter": max_iter, "monitor": monitor, "trainer": _plain(trainer_options), "config": _plain(config or {}),
    }
    # One process looks at the directory and all of them hear the verdict: they must not disagree.
    error = None
    if is_main_process():
        try:
            _start_or_continue(checkpointer, record, resume)
        except Exception as e:
            error = e
    if error := broadcast_object(error):
        raise error

    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = Optimizer.create(optimizer, model)
    trainer = Trainer(model, task, optimizer, **trainer_options)

    def evaluate() -> dict[str, float]:
        results = trainer.evaluate(val_loader)
        if monitor not in trainer.state.eval_results:
            raise ValueError(f"The evaluation gave no {monitor!r} to monitor, only: {sorted(trainer.state.eval_results)}.")
        return results

    standard: list[Hook] = [ResumeHook(checkpointer), CheckpointHook(checkpointer, save_every, keep_last)]
    if scheduler is not None:
        standard.append(SchedulerHook(_build_scheduler(scheduler, optimizer, max_iter)))
    trainer.register_hooks([*standard, *hooks, CommonMetricPrinterHook(log_every), JSONWriterHook(f"{output_dir}/logs", log_every=log_every)])
    if val_loader is not None:
        trainer.register_hooks([EvalHook(eval_every, evaluate), BestCheckpointHook(checkpointer, tracker=tracker)])
        if patience is not None:
            trainer.register_hooks([EarlyStoppingHook(tracker=tracker, patience=patience)])

    trainer.train(train_loader, max_iter)
    barrier()       # rank 0 has written its last checkpoint before anyone reads it
    return Run(trainer, checkpointer, tracker)


@dataclass
class Run:
    """A finished (or early-stopped) `fit`. `trainer.state` holds the model, storage and step."""
    trainer: Trainer
    checkpointer: Checkpointer
    tracker: BestMetricTracker

    @property
    def model(self) -> nn.Module:
        return self.trainer.state.model

    @property
    def best(self) -> float:
        """The best value of the monitored metric."""
        return self.tracker.best

    def load_best(self) -> "Run":
        """Put the best weights into the model. Without validation there are none, and the last weights stay."""
        path = Path(self.checkpointer.path(self.checkpointer.best_name(self.tracker.metric)))
        if path.exists():
            Checkpointer.load_weights(self.model, path)
        return self

    def evaluate(self, loader: Iterable, prefix: str = "test", best: bool = True) -> dict[str, float]:
        """Results on `loader`, by default of the best weights (which then stay in the
        model). Does not count as a validation: nothing is saved or stopped because of it."""
        if best:
            self.load_best()
        results = self.trainer.evaluate(loader, prefix=prefix, run_hooks=False)
        logger.info("  ".join(f"{prefix}_{k}: {v:.4g}" for k, v in results.items()))
        return results

    @torch.no_grad()
    def predict(self, loader: Iterable, best: bool = True) -> list:
        """`task.decode_predictions` for every batch, on the CPU. Under DDP: of this process's part of the data."""
        if best:
            self.load_best()
        state = self.trainer.state
        state.model.eval()
        predictions = []
        for batch in loader:
            with self.trainer._autocast():
                output = state.task.run_step(state.model, self.trainer._move_to_device(batch, state.device), stage="predict")
            predictions.append(self.trainer._move_to_device(output.predictions, torch.device("cpu")))
        return predictions


def load_run(output_dir: str | Path, weights: str = "best") -> tuple[nn.Module, Task]:
    """
    Rebuild the model and task of a `fit` run from its `run.yaml`, with trained weights:

        model, task = load_run("runs/a")

    :param weights: "best" (the latest if the run had no validation), "latest", or a file name in `output_dir`.

    Components you registered yourself must have been imported. A model that was not
    built by optastra (`Architecture.create`, `build_sequential_model`, `algo.build_model()`)
    cannot be rebuilt: build it yourself and use `Checkpointer.load_weights(model, path)`.
    """
    record = yaml.safe_load(Path(output_dir, RECORD).read_text())
    model_ref, task_ref = (config_from_plain(record[key]) for key in ("model", "task"))
    if not isinstance(task_ref, ComponentRef):
        raise ValueError(f"{RECORD} names the task's class {task_ref['class']}, not a registered task: it cannot be rebuilt.")
    family = Algorithm if task_ref.name in Algorithm.list_all() else Task
    task = family.create(_without_weights(task_ref))
    if isinstance(model_ref, ComponentRef):
        model = Architecture.create(_without_weights(model_ref))
    elif family is Algorithm:
        model = task.build_model()
    else:
        raise ValueError(f"{RECORD} names the model's class {model_ref['class']}, not a registered architecture: build the "
                         "model yourself and load its weights with Checkpointer.load_weights(model, path).")

    checkpointer = Checkpointer(str(output_dir))
    path = checkpointer.path(checkpointer.best_name(record["monitor"]) if weights == "best" else weights)
    if weights == "latest" or (weights == "best" and not Path(path).exists()):
        path = checkpointer.latest()
        if path is None:
            raise FileNotFoundError(f"{output_dir} holds no checkpoint.")
    Checkpointer.load_weights(model, path)
    return model, task


def steps_per_epoch(loader: Iterable, grad_accum_steps: int = 1) -> int | None:
    """Optimizer steps in one pass over `loader` (at least 1), or None if it has no length."""
    length = _length(loader)
    return None if length is None else max(length // grad_accum_steps, 1)


# --- helpers ---------------------------------------------------------------------------------

def _length(loader: Iterable) -> int | None:
    try:
        length = len(loader)
    except TypeError:
        length = None
    return broadcast_object(length)     # the same number of steps on every process


def _one_epoch(epoch: int | None, option: str) -> int:
    if epoch is None:
        raise ValueError(f"The training loader has no length, so there is no default for `{option}`. Pass it, in steps.")
    return epoch


def _set_up_logging(output_dir: str) -> None:
    """Leaves a script's own `setup_logging` alone, but gives every `fit` in one process its own file."""
    root = logging.getLogger("optastra")
    if root.handlers and root.handlers != _own_handlers:
        return
    _own_handlers[:] = setup_logging(output_dir, filename="train.log").handlers


def _build_scheduler(scheduler: Any, optimizer: torch.optim.Optimizer, max_iter: int) -> torch.optim.lr_scheduler.LRScheduler:
    if isinstance(scheduler, torch.optim.lr_scheduler.LRScheduler):
        return scheduler
    ref = coerce_to_ref(scheduler)
    Scheduler._check_registered(ref.name)
    takes_length = "total_steps" in {f.name for f in fields(Scheduler.get_default_config(ref.name))}
    default = {"total_steps": max_iter} if takes_length else {}
    return Scheduler.create(ref.name, optimizer, **{**default, **ref.overrides})


def _describe(part: Any) -> Any:
    """How `run.yaml` names a part: a ref that builds it again, or for objects made without optastra their class."""
    if part is None:
        return None
    ref = getattr(part, "component_ref", None)
    if ref is None and isinstance(part, (str, dict, tuple, list, ComponentRef)):
        ref = coerce_to_ref(part)
    if ref is not None:
        return _plain(ref)
    described = {"class": f"{type(part).__module__}.{type(part).__qualname__}"}
    if isinstance(part, torch.optim.Optimizer):
        described["options"] = _plain(part.defaults)
    return described


def _plain(value: Any) -> Any:
    """Like `config_to_plain`, but writes `<ClassName>` for what YAML cannot hold: this is a record, not a config."""
    if isinstance(value, ComponentRef):
        return {"name": value.name, "overrides": _plain(value.overrides)}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)       # nan != nan would look like a changed setting
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (Path, torch.device, torch.dtype)):
        return str(value)
    if hasattr(value, "item") and getattr(value, "size", None) == 1:
        return _plain(value.item())     # a numpy number
    return f"<{type(value).__name__}>"


def _start_or_continue(checkpointer: Checkpointer, record: dict, resume: bool | str) -> None:
    """Writes `run.yaml`, unless the run in this directory cannot be continued."""
    path = Path(checkpointer.output_dir, RECORD)
    if checkpointer.latest() is not None:
        if not resume:
            raise FileExistsError(
                f"{checkpointer.output_dir} already holds a run. Use another output_dir, or resume=True to continue it.")
        if path.exists():
            old = yaml.safe_load(path.read_text())
            changes = [f"  {name}: {before!r} -> {after!r}" for key in _COMPARED
                       for name, before, after in _differences(old.get(key), record[key], key)]
            if changes and resume != "force":
                raise FileExistsError(
                    f"{checkpointer.output_dir} holds a run with other settings:\n" + "\n".join(changes) +
                    "\nUse another output_dir, or resume='force' to continue it anyway (the optimizer and scheduler "
                    "then keep the state, including the learning rate, they had).")
            if changes:
                logger.warning("Continuing a run with other settings:\n" + "\n".join(changes))
            if old.get("max_iter") != record["max_iter"]:
                logger.info(f"The run now ends after {record['max_iter']} steps instead of {old.get('max_iter')}.")
        else:
            logger.warning(f"{checkpointer.output_dir} has checkpoints but no {RECORD}: cannot check that the settings are the same.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False))


def _differences(old: Any, new: Any, name: str) -> list[tuple[str, Any, Any]]:
    if isinstance(old, dict) and isinstance(new, dict):
        keys = list(dict.fromkeys([*old, *new]))
        return [d for k in keys for d in _differences(old.get(k), new.get(k), name if k == "overrides" else f"{name}.{k}")]
    return [] if old == new else [(name, old, new)]


def _without_weights(value: Any) -> Any:
    """The ref without the backbone's pretrained `weights`, which the run's own checkpoint replaces."""
    if isinstance(value, ComponentRef):
        return ComponentRef(value.name, _without_weights(value.overrides))
    if isinstance(value, dict):
        return {k: _without_weights(v) for k, v in value.items() if k not in ("weights", "weights_prefix")}
    if isinstance(value, list):
        return [_without_weights(v) for v in value]
    return value
