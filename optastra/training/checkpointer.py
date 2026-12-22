from __future__ import annotations
from collections import defaultdict
from typing import Any, Iterable
import logging
import os
import random
import re
import torch
import torch.nn as nn

from .state import TrainerState
from ..core.distributed import is_main_process


__all__ = ["Checkpointer"]

logger = logging.getLogger("optastra.train")


def _values(lrs: dict) -> str:
    return ", ".join(f"{v:g}" for v in sorted(set(lrs.values())))


class Checkpointer:
    """Owns the on-disk checkpoint format: file naming, what goes into a
    checkpoint, and how it is restored. Not a hook -- hooks only decide
    *when* to save/load (CheckpointHook, BestCheckpointHook, ResumeHook)
    and delegate the *how* here, so no hook hardcodes a filename pattern.

    Naming:
      periodic: `{prefix}_{step}.pt`          -- after `step` optimizer steps; the only files latest() considers
      best:     `{prefix}_best_{metric}.pt`   -- never picked up as a resume point

    Model weights are always stored as the *uncompiled* module's state_dict
    (no `_orig_mod.` prefixes from torch.compile), so a checkpoint loads into
    compiled and uncompiled models alike. Python and torch (CPU + CUDA) RNG
    states are saved too and restored on load, so a resumed run draws the
    same random numbers (dropout, augmentation in the main process) as an
    uninterrupted one.

    The task's own per-step state (`task.state_dict()`, e.g. the momentum schedule
    of an SSL algorithm) is part of every checkpoint.
    """

    def __init__(self, output_dir: str, prefix: str = "ckpt"):
        self.output_dir = output_dir
        self.prefix = prefix
        self._periodic_re = re.compile(rf"^{re.escape(prefix)}_(\d+)\.pt$")

    @classmethod
    def resolve(cls, checkpointer: Checkpointer | str) -> Checkpointer:
        """Accepts a Checkpointer or an output directory, so hooks can take
        either (same idea as resolve_spec for FeatureSpec)."""
        return checkpointer if isinstance(checkpointer, Checkpointer) else cls(checkpointer)

    def periodic_name(self, step: int) -> str:
        return f"{self.prefix}_{step}.pt"

    def best_name(self, metric: str) -> str:
        return f"{self.prefix}_best_{metric}.pt"

    def path(self, name: str) -> str:
        return os.path.join(self.output_dir, name)

    def latest(self) -> str | None:
        """Path of the periodic checkpoint with the most steps, or None."""
        found = self.periodic()
        return found[-1] if found else None

    def periodic(self) -> list[str]:
        """Paths of all periodic checkpoints, oldest first."""
        if not os.path.isdir(self.output_dir):
            return []
        found = [
            (int(m.group(1)), f)
            for f in os.listdir(self.output_dir)
            if (m := self._periodic_re.match(f))
        ]
        return [self.path(f) for _, f in sorted(found)]

    def prune(self, keep_last: int) -> None:
        """Delete all but the `keep_last` newest periodic checkpoints. Best checkpoints are never touched."""
        for path in self.periodic()[:-keep_last]:
            os.remove(path)

    def save(self, state: TrainerState, name: str, extra: dict[str, Any] | None = None) -> str:
        path = self.path(name)
        if not is_main_process():
            # Multi-process runs: the processes hold identical model/optimizer
            # state, so rank 0 alone writes (concurrent writers would race).
            return path
        os.makedirs(self.output_dir, exist_ok=True)
        tmp_path = f"{path}.tmp"
        torch.save({
            "model": self.model_state_dict(state.model),
            "optimizer": state.optimizer.state_dict(),
            "iter": state.iter,
            "epoch": state.epoch,
            "epoch_step": state.epoch_step,
            "hooks": [
                {"name": type(hook).__name__, "state": hook.state_dict() if hasattr(hook, "state_dict") else {}}
                for hook in state.hooks
            ],
            "task": state.task.state_dict() if hasattr(state.task, "state_dict") else {},
            "rng": self._rng_state(),
            "extra": extra or {},
        }, tmp_path)
        # Atomic swap: a job killed mid-write never leaves a truncated checkpoint
        # (matters most for the best file, which is overwritten in place).
        os.replace(tmp_path, path)
        return path

    def load(self, state: TrainerState, path: str) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location="cpu")
        self.load_model_state_dict(state.model, checkpoint["model"])
        requested = self._base_lrs(state.optimizer.param_groups)
        state.optimizer.load_state_dict(checkpoint["optimizer"])
        restored = self._base_lrs(state.optimizer.param_groups)
        if set(requested) == set(restored) and requested != restored:
            logger.warning(
                f"The run asks for learning rate(s) {_values(requested)}, but {path} was written with {_values(restored)}, "
                "which the resumed run keeps using. Start in a new output directory to train with the new value."
            )
        if hasattr(state.task, "load_state_dict"):
            if "task" in checkpoint:
                state.task.load_state_dict(checkpoint["task"])
            elif state.task.state_dict():
                logger.warning(f"{path} holds no state for {type(state.task).__name__}: its per-step schedule restarts from step 0.")
        state.iter = checkpoint["iter"]
        state.step = checkpoint["iter"] + 1
        # Checkpoints are written after step `iter` completed -- continue with the next one.
        state.start_iter = checkpoint["iter"] + 1
        state.epoch = checkpoint.get("epoch", state.epoch)
        state.epoch_step = checkpoint.get("epoch_step", 0)
        self._restore_hooks(state.hooks, checkpoint.get("hooks", []))
        if "rng" in checkpoint:
            self._set_rng_state(checkpoint["rng"])
        return checkpoint

    @staticmethod
    def _base_lrs(param_groups: list[dict]) -> dict[tuple[int, str], float]:
        """The configured learning rate per group: with a scheduler that is
        `initial_lr`, since `lr` moves. Keyed by which of the two it is, so
        they are never compared with each other."""
        return {(i, key): g[key] for i, g in enumerate(param_groups) for key in ["initial_lr" if "initial_lr" in g else "lr"]}

    _COMPILE_PREFIX = "_orig_mod."

    @classmethod
    def model_state_dict(cls, model: nn.Module) -> dict[str, torch.Tensor]:
        """state_dict with torch.compile's `_orig_mod.` prefix removed (also
        from compiled submodules), i.e. what the uncompiled model expects."""
        return {k.replace(cls._COMPILE_PREFIX, ""): v for k, v in model.state_dict().items()}

    @classmethod
    def load_model_state_dict(cls, model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
        """Loads a (possibly `_orig_mod.`-prefixed) state_dict into `model`,
        compiled or not."""
        target = getattr(model, "_orig_mod", model)   # torch.compile wrapper -> real module
        target.load_state_dict({k.replace(cls._COMPILE_PREFIX, ""): v for k, v in state_dict.items()})

    @classmethod
    def load_weights(cls, model: nn.Module, path: str | os.PathLike) -> None:
        """Only the model's weights, from a training checkpoint or a plain state_dict file."""
        checkpoint = torch.load(path, map_location="cpu")
        is_checkpoint = isinstance(checkpoint.get("model"), dict)
        cls.load_model_state_dict(model, checkpoint["model"] if is_checkpoint else checkpoint)

    @staticmethod
    def _rng_state() -> dict[str, Any]:
        rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        return rng

    @staticmethod
    def _set_rng_state(rng: dict[str, Any]) -> None:
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if "cuda" in rng and torch.cuda.is_available() and len(rng["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng["cuda"])

    @staticmethod
    def _restore_hooks(hooks: Iterable[Any], saved: list[dict[str, Any]]) -> None:
        """Pairs the k-th hook of each class with the k-th saved entry of that
        class, so two hooks of the same type (e.g. two BestCheckpointHooks on
        different metrics) don't both receive the first one's state."""
        states_by_name: dict[str, list[dict]] = defaultdict(list)
        for entry in saved:
            states_by_name[entry["name"]].append(entry["state"])
        for hook in hooks:
            states = states_by_name.get(type(hook).__name__)
            if states and hasattr(hook, "load_state_dict"):
                hook.load_state_dict(states.pop(0))
