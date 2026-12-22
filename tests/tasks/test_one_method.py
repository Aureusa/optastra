"""The short form of a task: `step`, and optionally `metrics`, `summarize`, `predict`."""
import math
from dataclasses import dataclass

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from optastra import (
    ArrayDataset, StagedTask, Step, Task, build_dataloader, build_sequential_model, fit, load_run, read_output, seed_everything,
)
from optastra.nn.features import HeadOutput
from optastra.tasks import SumCountEvaluator, TaskStepOutput


@dataclass
class FocalConfig:
    gamma: float = 2.0


class FocalTask(Task):
    def __init__(self, cfg: FocalConfig = FocalConfig()):
        self.cfg = cfg

    def step(self, model, batch):
        logits, labels = read_output(model(batch["inputs"]), "logits").float(), batch["targets"]["labels"]
        ce = F.cross_entropy(logits, labels, reduction="none")
        return Step(((1 - (-ce).exp()) ** self.cfg.gamma * ce).mean(), pred=logits, target=labels)

    def metrics(self, logits, labels):
        return {"accuracy": ((logits.argmax(1) == labels).sum(), len(labels))}


Task.register(FocalTask, config=FocalConfig(), name="unit_test_focal")


def _batch(logits, labels):
    return {"inputs": torch.as_tensor(logits), "targets": {"labels": torch.as_tensor(labels)}}


# --- the contract with the Trainer -----------------------------------------------------------------

def test_step_is_the_only_required_method():
    with pytest.raises(TypeError, match="step"):
        type("NoStep", (Task,), {})()

    class Minimal(Task):
        def step(self, model, batch):
            return Step(model(batch["inputs"]).sum())
    out = Minimal().run_step(nn.Identity(), {"inputs": torch.ones(2, 3)}, "val")
    assert out.loss == 6 and out.losses == {} and out.metrics == {} and out.metric_sums == {}
    assert Minimal().collate == "default_collate" and Minimal().state_dict() == {}


def test_metrics_are_computed_outside_training_only_and_without_gradients():
    task, model = FocalTask(), nn.Linear(2, 2)
    batch = _batch(torch.randn(3, 2), [0, 1, 1])
    train, val = task.run_step(model, batch), task.run_step(model, batch, "val")
    assert train.metrics == {} and train.metric_sums == {} and train.loss.requires_grad
    total, count = val.metric_sums["accuracy"]
    assert count == 3 and val.metrics["accuracy"] == total / count
    assert torch.equal(val.raw_predictions, model(batch["inputs"])) and val.targets is batch["targets"]["labels"]


def test_returning_something_else_than_a_step_is_explained():
    class Bare(Task):
        def step(self, model, batch):
            return batch["inputs"].sum()
    with pytest.raises(TypeError, match=r"Bare.step must return a Step\(loss, ...\), got Tensor"):
        Bare().run_step(None, {"inputs": torch.ones(1)})


def test_predict_defaults_to_the_model_output_and_needs_no_targets():
    out = FocalTask().run_step(nn.Identity(), {"inputs": torch.eye(2)}, "predict")
    assert out.loss is None and out.metrics == {} and torch.equal(out.predictions, torch.eye(2))


def test_focal_loss_by_hand():
    out = FocalTask().step(nn.Identity(), _batch([[0.0, 0.0], [math.log(3), 0.0]], [0, 0]))      # p = 1/2, 3/4
    assert out.loss.item() == pytest.approx((0.25 * math.log(2) + 0.0625 * math.log(4 / 3)) / 2)


@pytest.mark.parametrize("output, error", [({"logits": 1}, TypeError), (HeadOutput(values=torch.zeros(1)), ValueError)])
def test_read_output(output, error):
    x = torch.ones(2)
    assert read_output(x, "logits") is x and read_output(HeadOutput(logits=x), "logits") is x
    with pytest.raises(error, match="logits"):
        read_output(output, "logits")


# --- evaluation --------------------------------------------------------------------------------------

def _evaluate(task, *batches):
    evaluator = task.build_evaluator()
    for batch in batches:
        evaluator.process(task.run_step(nn.Identity(), batch, "val"), batch)
    evaluator.sync()
    return evaluator


def test_evaluation_is_exact_for_unequal_batches_and_partly_counted_samples():
    class Masked(Task):
        """Squared error of the positive targets; a derived root."""
        def step(self, model, batch):
            pred, y = model(batch["inputs"]), batch["targets"]
            return Step((pred - y).pow(2).mean(), pred=pred, target=y)
        def metrics(self, pred, y):
            keep = y > 0
            return {"mse": ((pred - y)[keep].pow(2).sum(), keep.sum())}
        def summarize(self, means):
            return {**means, "rmse": means["mse"] ** 0.5} if "mse" in means else means

    a = {"inputs": torch.tensor([1.0, 2.0, 5.0]), "targets": torch.tensor([3.0, -1.0, -1.0])}   # counts 1: 4
    b = {"inputs": torch.tensor([1.0, 1.0]), "targets": torch.tensor([2.0, 4.0])}               # counts 2: 1, 9
    none = {"inputs": torch.tensor([0.0]), "targets": torch.tensor([-2.0])}                     # counts 0
    got = _evaluate(Masked(), a, b, none).summarize()
    assert got["mse"] == pytest.approx(14 / 3) and got["rmse"] == pytest.approx(math.sqrt(14 / 3))
    assert got["total_loss"] == pytest.approx((4 + 9 + 36 + 1 + 9 + 4) / 6)

    assert Masked().run_step(nn.Identity(), none, "val").metrics == {}      # nothing to divide by
    assert set(_evaluate(Masked(), none).summarize()) == {"total_loss"}


def test_evaluator_reset_and_a_metric_named_total_loss():
    evaluator = SumCountEvaluator()
    evaluator.process(TaskStepOutput(loss=torch.tensor(9.0), metric_sums={"total_loss": (4.0, 2.0)}), {"inputs": torch.zeros(2)})
    assert evaluator.summarize() == {"total_loss": 2.0}
    evaluator.reset()
    assert evaluator.summarize() == {}


# --- through fit ---------------------------------------------------------------------------------------

class _Net(nn.Module):
    """A plain module: no HeadOutput, no registry."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc(x.flatten(1))


def _loader(task, n=10):
    g = torch.Generator().manual_seed(0)
    return build_dataloader(ArrayDataset(torch.randn(n, 2, 2, 2, generator=g), {"labels": torch.arange(n) % 3}), task=task, batch_size=4)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_with_gamma_zero_it_trains_exactly_like_the_classification_task(tmp_path, precision):
    results = {}
    for name, options in {"classification_task": {}, "unit_test_focal": {"gamma": 0.0}}.items():
        seed_everything(0)
        task = Task.create(name, **options)
        run = fit(_Net(), task, _loader(task), _loader(task, 7), output_dir=tmp_path / name, epochs=2, device="cpu", precision=precision)
        results[name] = run.model.state_dict(), run.evaluate(_loader(task, 7)), run.predict(_loader(task, 7))
    (a, val_a, pred_a), (b, val_b, pred_b) = results.values()
    assert all(torch.allclose(a[k], b[k], atol=1e-7) for k in a)
    assert val_a == pytest.approx(val_b) and set(val_a) == {"accuracy", "total_loss"}
    assert torch.equal(torch.cat(pred_a), torch.cat(pred_b).argmax(1))      # classes; the default is the model output


def test_options_are_recorded_checked_and_rebuilt(tmp_path):
    def start(**options):
        seed_everything(0)
        task = Task.create("unit_test_focal", **options)
        backbone = {"name": "resnet18", "in_channels": 2, "layers": [1, 1, 1, 1], "stem_channels": 8}
        model = build_sequential_model(backbone, "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": 3})
        data = ArrayDataset(torch.randn(4, 2, 32, 32), {"labels": torch.arange(4) % 3})
        return fit(model, task, build_dataloader(data, task=task, batch_size=4), output_dir=tmp_path / "run", max_iter=1, device="cpu")

    run = start(gamma=1.5)
    assert yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())["task"] == {"name": "unit_test_focal", "overrides": {"gamma": 1.5}}
    model, task = load_run(tmp_path / "run")
    assert isinstance(task, FocalTask) and task.cfg.gamma == 1.5
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in run.model.state_dict().items())
    with pytest.raises(FileExistsError, match="gamma: 1.5 -> 3.0"):
        start(gamma=3.0)
    with pytest.raises(TypeError, match="Did you mean 'gamma'"):
        start(gama=1.0)


# --- the staged form answers to the same methods -------------------------------------------------------

def test_a_staged_task_offers_step_and_predict_too():
    class Staged(StagedTask):
        required_fields = ("logits",)
        def validate_batch(self, batch, stage="train"): pass
        def split_inputs_targets(self, batch, stage="train"): return batch["inputs"], batch.get("targets")
        def preprocess_targets(self, raw): return raw["labels"]
        def forward_model(self, model, inputs): return HeadOutput(logits=model(inputs))
        def compute_losses(self, raw, labels): return {"ce": F.cross_entropy(raw.logits, labels)}
        def reduce_losses(self, losses): return 2 * losses["ce"]
        def compute_metrics(self, raw, labels): return {"m": 1.0}
        def decode_predictions(self, raw): return raw.logits.argmax(1)

    batch = _batch(torch.eye(3), [0, 1, 1])
    step = Staged().step(nn.Identity(), batch)
    assert isinstance(step, Step) and step.loss == 2 * step.losses["ce"]
    assert torch.equal(step.pred.logits, batch["inputs"]) and torch.equal(step.target, batch["targets"]["labels"])
    assert Staged().predict(nn.Identity(), {"inputs": torch.eye(3)}).tolist() == [0, 1, 2]
    assert _evaluate(Staged(), batch).summarize() == {"m": 1.0, "total_loss": pytest.approx(step.loss.item())}
