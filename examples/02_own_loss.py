"""Your own loss, as a task with one method -- and the same training run as always.

Focal loss for a data set with a rare class, compared with plain cross-entropy
(gamma=0). `metrics` reports the recall of the rare class: a metric over some of
the images only, exact because it returns a sum and a count.

Run with:
    python examples/02_own_loss.py
"""
import tempfile
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from optastra import (
    ArrayDataset, Step, Task, build_dataloader, build_sequential_model, fit, load_run, read_output, seed_everything,
)


@dataclass
class FocalConfig:
    gamma: float = 2.0      # 0 is plain cross-entropy; higher looks more at images the model finds hard


class FocalTask(Task):
    def __init__(self, cfg: FocalConfig):
        self.cfg = cfg

    def step(self, model, batch) -> Step:
        logits = read_output(model(batch["inputs"]), "logits").float()
        labels = batch["targets"]["labels"]
        ce = F.cross_entropy(logits, labels, reduction="none")
        loss = ((1 - (-ce).exp()) ** self.cfg.gamma * ce).mean()
        return Step(loss, pred=logits, target=labels)

    def metrics(self, logits, labels) -> dict:
        correct, rare = logits.argmax(1) == labels, labels == 1
        return {"accuracy": (correct.sum(), len(labels)), "rare_recall": (correct[rare].sum(), rare.sum())}

    def predict(self, model, batch) -> torch.Tensor:
        """The probability of the rare class."""
        return read_output(model(batch["inputs"]), "logits").softmax(1)[:, 1]


Task.register(FocalTask, config=FocalConfig(), name="focal")


def toy_data(n: int, seed: int) -> ArrayDataset:
    """Noise; one image in ten belongs to class 1 and is slightly brighter."""
    g = torch.Generator().manual_seed(seed)
    labels = (torch.rand(n, generator=g) < 0.1).long()
    return ArrayDataset(torch.randn(n, 1, 16, 16, generator=g) + 0.3 * labels[:, None, None, None], {"labels": labels})


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="optastra_loss_") as root:
        for gamma in (0.0, 2.0):
            seed_everything(0)
            task = Task.create("focal", gamma=gamma)
            model = build_sequential_model(
                {"name": "resnet18", "in_channels": 1, "layers": [1, 1, 1, 1], "stem_channels": 16}, "global_avg_pool",
                {"name": "vanilla_classification_head", "num_classes": 2})
            train = build_dataloader(toy_data(512, 0), task, batch_size=32, shuffle=True)
            val = build_dataloader(toy_data(256, 1), task, batch_size=32)
            run = fit(model, task, train, val, output_dir=f"{root}/gamma_{gamma}", epochs=3, device="cpu",
                      optimizer={"name": "adamw", "lr": 1e-3})
            print(f"gamma={gamma}: { {k: round(v, 3) for k, v in run.evaluate(val).items()} }")
            print(f"  first predictions: {[round(p, 2) for p in run.predict(val)[0][:5].tolist()]}")

        _, task = load_run(f"{root}/gamma_2.0")         # finds the task by its name, with its option
        print(f"load_run: {type(task).__name__} with {task.cfg}")


if __name__ == "__main__":
    main()
