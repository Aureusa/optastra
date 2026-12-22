from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from .base import Step, Task, read_output


__all__ = ["ClassificationTask"]


@dataclass
class ClassificationTaskConfig:
    label_smoothing: float = 0.0
    reduction: str = "mean"  # Options: 'mean', 'sum', 'none'


class ClassificationTask(Task):
    """Cross-entropy on `HeadOutput.logits` (or a plain logits tensor) and exact accuracy. Targets are
    `{"labels": (B,)}` or a bare label tensor; MixUp/CutMix add `labels_b` and `lam`."""
    collate = "dense"

    def __init__(self, cfg: ClassificationTaskConfig = ClassificationTaskConfig()):
        self.cfg = cfg

    def step(self, model, batch: Mapping[str, Any]) -> Step:
        logits = read_output(model(batch["inputs"]), "logits").float()
        target = batch["targets"] if isinstance(batch["targets"], Mapping) else {"labels": batch["targets"]}
        loss = self.loss(logits, target, self.cfg.reduction)
        return Step(loss, {"ce_loss": loss}, pred=logits, target=target)

    def loss(self, logits: torch.Tensor, target: Mapping[str, Any], reduction: str) -> torch.Tensor:
        def ce(labels):
            return F.cross_entropy(logits, labels.long(), label_smoothing=self.cfg.label_smoothing, reduction=reduction)
        if "labels_b" not in target:
            return ce(target["labels"])
        lam = target["lam"]     # MixUp/CutMix: the two label losses in proportion to the mix
        return lam * ce(target["labels"]) + (1 - lam) * ce(target["labels_b"])

    def metrics(self, logits: torch.Tensor, target: Mapping[str, Any]) -> dict[str, tuple[Any, int]]:
        n = len(logits)
        out = {"accuracy": ((logits.argmax(1) == target["labels"]).sum(), n)}
        if self.cfg.reduction != "mean":    # still report the mean loss per sample
            out["total_loss"] = (self.loss(logits, target, "sum"), n)
        return out

    def predict(self, model, batch: Mapping[str, Any]) -> torch.Tensor:
        """The predicted class of each image."""
        return read_output(model(batch["inputs"]), "logits").argmax(1)


classification_task_config = {
    # Same as the dataclass defaults (no label smoothing) -- pass
    # label_smoothing=0.1 explicitly if you want it.
    "classification_task": ClassificationTaskConfig(label_smoothing=0.0, reduction="mean")
}

@Task.register(config=classification_task_config["classification_task"])
def classification_task(cfg: ClassificationTaskConfig) -> ClassificationTask:
    return ClassificationTask(cfg)
