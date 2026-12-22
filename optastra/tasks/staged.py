from abc import abstractmethod
from typing import Any, Mapping

import torch

from .base import Evaluator, MeanMetricEvaluator, Stage, Step, Task, TaskStepOutput
from ..nn.features import HeadOutput


__all__ = ["StagedTask"]


class StagedTask(Task):
    """A task split into named stages, for families whose members share most of them (detection, SSL) or for a
    subclass that changes one stage. Implement the eight abstract methods below; `run_step` calls them in order.
    For a new loss, start from `Task`: it needs one method."""

    required_fields: tuple[str, ...] = ()

    def run_step(self, model, batch: Mapping[str, Any], stage: Stage = "train") -> TaskStepOutput:
        self.validate_batch(batch, stage)
        inputs, raw_targets = self.split_inputs_targets(batch, stage)
        targets = self.preprocess_targets(raw_targets) if raw_targets is not None else None

        raw_preds = self.forward_model(model, inputs)
        self.validate_predictions(raw_preds)

        losses, total_loss = {}, None
        if stage in ("train", "val") and targets is not None:
            losses = self.compute_losses(raw_preds, targets)
            total_loss = self.reduce_losses(losses)

        metrics = {}
        if stage in ("val", "test") and targets is not None:
            metrics = self.compute_metrics(raw_preds, targets)

        decoded = None
        if stage in ("val", "test", "predict"):
            decoded = self.decode_predictions(raw_preds)

        return TaskStepOutput(loss=total_loss, losses=losses, metrics=metrics,
                               predictions=decoded, raw_predictions=raw_preds, targets=targets)

    def step(self, model, batch: Mapping[str, Any]) -> Step:
        out = self.run_step(model, batch, "train")
        return Step(out.loss, out.losses, out.raw_predictions, out.targets)

    def predict(self, model, batch: Mapping[str, Any]) -> Any:
        return self.run_step(model, batch, "predict").predictions

    def build_evaluator(self) -> Evaluator:
        """Fresh Evaluator for one eval pass. The default averages loss and
        `compute_metrics` output weighted by batch size; override for metrics
        that need dataset-level accumulation (counts, mAP, ...)."""
        return MeanMetricEvaluator()

    def validate_predictions(self, raw_preds: Any) -> None:
        if not isinstance(raw_preds, HeadOutput):
            raise TypeError(f"Model output must be a HeadOutput, got {type(raw_preds)}.")
        missing = [f for f in self.required_fields if getattr(raw_preds, f, None) is None]
        if missing:
            raise ValueError(f"{type(self).__name__} requires {missing}, got {raw_preds}.")

    @abstractmethod
    def validate_batch(self, batch: Mapping[str, Any], stage: Stage = "train"):
        """Validate the batch structure and contents for the given stage."""
        raise NotImplementedError

    @abstractmethod
    def split_inputs_targets(self, batch: Mapping[str, Any], stage: Stage = "train") -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        """Split the batch into inputs and raw targets."""
        raise NotImplementedError

    @abstractmethod
    def preprocess_targets(self, raw_targets: Mapping[str, Any]) -> Mapping[str, Any]:
        """Preprocess raw targets into a format suitable for loss computation."""
        raise NotImplementedError

    @abstractmethod
    def forward_model(self, model, inputs: Mapping[str, Any]) -> Any:
        """Forward pass through the model."""
        raise NotImplementedError

    @abstractmethod
    def compute_losses(self, raw_preds: Any, targets: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Compute losses based on raw predictions and targets."""
        raise NotImplementedError

    @abstractmethod
    def reduce_losses(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        """Reduce multiple loss components into a single scalar loss."""
        raise NotImplementedError

    @abstractmethod
    def compute_metrics(self, raw_preds: Any, targets: Mapping[str, Any]) -> dict[str, torch.Tensor | float]:
        """Compute metrics based on raw predictions and targets."""
        raise NotImplementedError

    @abstractmethod
    def decode_predictions(self, raw_preds: Any) -> Any:
        """Decode raw predictions into a user-facing format."""
        raise NotImplementedError
