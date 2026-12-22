"""fit(): the parts are the Trainer's and tested there; here, that they are put together correctly."""
import json
import logging

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from optastra import (
    Algorithm, ArrayDataset, ComponentRef, Optimizer, Scheduler, Task, Trainer, build_dataloader, build_sequential_model, fit,
    load_run, seed_everything, steps_per_epoch,
)
from optastra.nn.features import HeadOutput
from optastra.training import Checkpointer
from optastra.training.fit import _plain
from optastra.training.hooks import Hook, SchedulerHook
from optastra.training.logging_config import setup_logging

BACKBONE = {"name": "resnet18", "in_channels": 2, "layers": [1, 1, 1, 1], "stem_channels": 8}


@pytest.fixture(autouse=True)
def _fresh_logging():
    """Whatever handlers a test installs, the next one starts without."""
    root = logging.getLogger("optastra")
    before, propagate = root.handlers[:], root.propagate
    root.handlers[:] = []
    yield
    root.handlers[:], root.propagate = before, propagate


class _Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 3)

    def forward(self, x):
        return HeadOutput(logits=self.linear(x.flatten(1)))


def _data(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(n, 2, 2, 2, generator=g)
    return ArrayDataset(images, {"labels": (images.mean((1, 2, 3)) > 0).long()})


def _setup(n=16, batch_size=4):
    seed_everything(0)
    task = Task.create("classification_task")
    train = build_dataloader(_data(n), task=task, batch_size=batch_size)
    return _Linear(), task, train, build_dataloader(_data(7, 1), task=task, batch_size=4)


def _fit(tmp_path, *, setup=None, **kwargs):
    model, task, train, val = setup or _setup()
    kwargs = {"optimizer": {"name": "adamw", "lr": 0.01}, "device": "cpu", **kwargs}
    if "max_iter" not in kwargs:
        kwargs.setdefault("epochs", 2)
    return fit(model, task, train, val, output_dir=tmp_path / "run", **kwargs)


def _files(tmp_path):
    return sorted(p.name for p in (tmp_path / "run").iterdir())


def _records(tmp_path, phase):
    lines = (tmp_path / "run" / "logs" / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["phase"] == phase]


def _run_yaml(tmp_path):
    return yaml.safe_load((tmp_path / "run" / "run.yaml").read_text())


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


# --- the run -----------------------------------------------------------------------------------

def test_fit_trains_like_the_same_parts_wired_by_hand(tmp_path):
    run = _fit(tmp_path, epochs=3, scheduler={"name": "warmup_cosine", "warmup_steps": 2}, clip_grad_norm=1.0)

    model, task, train, val = _setup()
    optimizer = Optimizer.create("adamw", model, lr=0.01)
    scheduler = Scheduler.create("warmup_cosine", optimizer, warmup_steps=2, total_steps=12)
    trainer = Trainer(model, task, optimizer, hooks=[SchedulerHook(scheduler)], device="cpu", clip_grad_norm=1.0)
    trainer.train(train, max_iter=12)
    assert _same(run.model, model) and run.trainer.state.step == 12
    assert run.trainer.state.optimizer.param_groups[0]["lr"] == pytest.approx(0, abs=1e-8)      # the cosine ends with the run


def test_what_a_run_leaves_behind(tmp_path):
    _fit(tmp_path, epochs=3, log_every=1)
    assert _files(tmp_path) == ["ckpt_12.pt", "ckpt_8.pt", "ckpt_best_val_total_loss.pt", "logs", "run.yaml", "train.log"]
    assert [r["iter"] for r in _records(tmp_path, "train")] == list(range(12))
    assert [r["iter"] for r in _records(tmp_path, "eval_summary")] == [3, 7, 11]      # once per epoch
    assert "Final eval metrics" in (tmp_path / "run" / "train.log").read_text()


def test_periods_can_be_set(tmp_path):
    _fit(tmp_path, max_iter=7, eval_every=0, save_every=3, keep_last=None)
    assert [f for f in _files(tmp_path) if f.startswith("ckpt_") and "best" not in f] == ["ckpt_3.pt", "ckpt_6.pt", "ckpt_7.pt"]
    assert [r["iter"] for r in _records(tmp_path, "eval_summary")] == [6]


def test_without_validation(tmp_path):
    model, task, train, _ = _setup()
    run = fit(model, task, train, output_dir=tmp_path / "run", epochs=2, optimizer="sgd", device="cpu")
    assert _files(tmp_path) == ["ckpt_4.pt", "ckpt_8.pt", "logs", "run.yaml", "train.log"]
    assert _same(run.load_best().model, model)      # there is no best: the last weights stay


@pytest.mark.parametrize("epochs, accum, steps", [(2, 1, 10), (2, 2, 5), (0.5, 1, 2), (1, 50, 1)])
def test_epochs_are_counted_in_optimizer_steps(tmp_path, epochs, accum, steps):
    run = _fit(tmp_path, setup=_setup(n=20), epochs=epochs, grad_accum_steps=accum)
    assert run.trainer.state.step == steps


def test_early_stopping_and_a_metric_that_should_rise(tmp_path):
    run = _fit(tmp_path, max_iter=100, eval_every=1, monitor="val_accuracy", mode="max", patience=2,
               optimizer={"name": "sgd", "lr": 0.0})      # nothing ever improves after the first evaluation
    assert run.trainer.state.step == 3
    assert run.best == run.evaluate(_setup()[3])["accuracy"]
    assert "ckpt_best_val_accuracy.pt" in _files(tmp_path)

    again = _fit(tmp_path, max_iter=100, eval_every=1, monitor="val_accuracy", mode="max", patience=2,
                 optimizer={"name": "sgd", "lr": 0.0})
    assert again.trainer.state.start_iter == 3 and "ckpt_4.pt" not in _files(tmp_path)      # it had stopped, and stays so


def test_hooks_and_the_log_see_the_learning_rate_the_step_used(tmp_path):
    class Extra(Hook):
        def after_step(self, state):
            state.storage.put_scalar("twice_lr", 2 * state.storage.latest()["lr"])

    _fit(tmp_path, max_iter=4, log_every=1, scheduler={"name": "warmup_constant", "warmup_steps": 2}, hooks=[Extra()])
    assert [r["scalars"]["twice_lr"] for r in _records(tmp_path, "train")] == pytest.approx([0.0002, 0.0101, 0.02, 0.02])
    assert [r["lr"] for r in _records(tmp_path, "train")] == pytest.approx([0.0001, 0.00505, 0.01, 0.01])


def test_a_loader_without_a_length_needs_explicit_periods(tmp_path):
    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            data = _data(8)
            return iter([data[i] for i in range(8)])

    model, task, _, val = _setup()
    loader = build_dataloader(Stream(), task=task, batch_size=4)
    options = dict(output_dir=tmp_path / "run", device="cpu")
    assert steps_per_epoch(loader) is None and steps_per_epoch([1, 2, 3], 2) == 1
    with pytest.raises(ValueError, match="Pass `max_iter`"):
        fit(model, task, loader, epochs=1, **options)
    with pytest.raises(ValueError, match="`eval_every`"):
        fit(model, task, loader, val, max_iter=3, **options)
    with pytest.raises(ValueError, match="`save_every`"):
        fit(model, task, loader, max_iter=3, **options)
    assert fit(model, task, loader, max_iter=3, save_every=2, **options).trainer.state.step == 3


@pytest.mark.parametrize("options, message", [
    ({"epochs": 1, "max_iter": 1}, "exactly one"),
    ({"epochs": None, "max_iter": None}, "exactly one"),
    ({"monitor": "val_accuracy"}, "mode='max'"),
    ({"resume": "yes"}, "resume"),
    ({"monitor": "val_loss_typo"}, "no 'val_loss_typo' to monitor, only: .*val_accuracy"),
])
def test_unclear_requests_are_refused(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        _fit(tmp_path, **options)


def test_patience_needs_validation(tmp_path):
    model, task, train, _ = _setup()
    with pytest.raises(ValueError, match="val_loader"):
        fit(model, task, train, output_dir=tmp_path, epochs=1, patience=3, device="cpu")


# --- running it again ----------------------------------------------------------------------------

class _Killed(Exception):
    pass


class _KillAfter(Hook):
    def __init__(self, steps):
        self.steps = steps

    def after_step(self, state):
        if state.step == self.steps:
            raise _Killed


def test_the_same_call_continues_an_interrupted_run_exactly(tmp_path):
    options = dict(epochs=3, scheduler={"name": "warmup_cosine", "warmup_steps": 2})
    reference = _fit(tmp_path / "reference", **options)
    with pytest.raises(_Killed):
        _fit(tmp_path, hooks=[_KillAfter(6)], **options)
    resumed = _fit(tmp_path, **options)
    assert resumed.trainer.state.start_iter == 4
    assert _same(resumed.model, reference.model) and resumed.best == reference.best


def test_a_run_can_be_made_longer(tmp_path):
    _fit(tmp_path, epochs=1)
    run = _fit(tmp_path, epochs=2)
    assert (run.trainer.state.start_iter, run.trainer.state.step) == (4, 8) and _run_yaml(tmp_path)["max_iter"] == 8


def test_changed_settings_do_not_silently_continue_the_old_run(tmp_path):
    _fit(tmp_path)
    before = _run_yaml(tmp_path)
    with pytest.raises(FileExistsError, match=r"optimizer.lr: 0.01 -> 0.5"):
        _fit(tmp_path, optimizer={"name": "adamw", "lr": 0.5})
    with pytest.raises(FileExistsError, match="scheduler: None -> "):
        _fit(tmp_path, scheduler="warmup_constant")
    with pytest.raises(FileExistsError, match="already holds a run"):
        _fit(tmp_path, resume=False)
    assert _run_yaml(tmp_path) == before
    run = _fit(tmp_path, epochs=3, optimizer={"name": "adamw", "lr": 0.5}, resume="force")
    assert run.trainer.state.start_iter == 8
    assert "optimizer.lr: 0.01 -> 0.5" in (tmp_path / "run" / "train.log").read_text()


def test_checkpoints_without_a_record_are_continued_with_a_warning(tmp_path):
    _fit(tmp_path)
    (tmp_path / "run" / "run.yaml").unlink()
    assert _fit(tmp_path, epochs=3).trainer.state.start_iter == 8
    assert "no run.yaml" in (tmp_path / "run" / "train.log").read_text()


# --- logging ---------------------------------------------------------------------------------------

def test_each_run_in_a_process_has_its_own_log(tmp_path):
    _fit(tmp_path / "a")
    size = (tmp_path / "a" / "run" / "train.log").stat().st_size
    _fit(tmp_path / "b")
    assert (tmp_path / "a" / "run" / "train.log").stat().st_size == size
    assert (tmp_path / "b" / "run" / "train.log").stat().st_size > 0


def test_a_scripts_own_logging_is_left_alone(tmp_path):
    setup_logging(tmp_path / "run", filename="mine.log")
    _fit(tmp_path)
    assert "train.log" not in _files(tmp_path) and "Final eval" in (tmp_path / "run" / "mine.log").read_text()


# --- the result --------------------------------------------------------------------------------------

def test_evaluate_and_predict_use_the_best_weights(tmp_path):
    class Spoil(Hook):
        """Makes the weights useless after step 4, so the best ones are those of the first evaluation."""
        def after_step(self, state):
            if state.step > 4:
                state.model.linear.weight.data.fill_(100.0)
                state.model.linear.bias.data = torch.tensor([0.0, 0.0, 1e4])

    run = _fit(tmp_path, hooks=[Spoil()])
    val = _setup()[3]
    history = len(_records(tmp_path, "eval_summary"))
    assert run.evaluate(val, best=False)["total_loss"] > 100
    assert run.evaluate(val)["total_loss"] == pytest.approx(run.best) and run.best < 100
    assert run.trainer.storage.latest()["test_total_loss"] == pytest.approx(run.best)
    assert len(_records(tmp_path, "eval_summary")) == history      # a test is not a validation

    predictions = run.predict(val)
    with torch.no_grad():
        expected = [run.model(batch["inputs"]).logits for batch in val]
    assert len(predictions) == 2
    reference = [run.trainer.state.task.decode_predictions(HeadOutput(logits=e)) for e in expected]
    assert str(predictions) == str(reference)


# --- run.yaml ----------------------------------------------------------------------------------------

def _classifier():
    seed_everything(1)
    model = build_sequential_model(BACKBONE, "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": 3})
    task = Task.create("classification_task", label_smoothing=0.1)
    data = ArrayDataset(torch.randn(8, 2, 32, 32), {"labels": torch.arange(8) % 3})
    return model, task, build_dataloader(data, task=task, batch_size=4)


def test_a_run_can_be_rebuilt_from_its_directory(tmp_path):
    model, task, loader = _classifier()
    run = fit(model, task, loader, loader, output_dir=tmp_path / "run", epochs=2, device="cpu", config={"seed": 1, "data": tmp_path})

    record = _run_yaml(tmp_path)
    assert record["model"]["overrides"]["backbone"] == {"name": "resnet18", "overrides": {k: v for k, v in BACKBONE.items() if k != "name"}}
    assert record["optimizer"] == {"name": "adamw", "overrides": {}} and record["scheduler"] is None
    assert record["config"] == {"seed": 1, "data": str(tmp_path)} and record["trainer"] == {"device": "cpu"}

    for weights, expected in {"latest": run.model, "best": run.load_best().model}.items():
        if weights == "latest":
            expected = _classifier()[0]
            Checkpointer.load_weights(expected, tmp_path / "run" / "ckpt_4.pt")
        rebuilt, rebuilt_task = load_run(tmp_path / "run", weights)
        assert _same(rebuilt, expected) and rebuilt_task.cfg == task.cfg
    assert _same(load_run(tmp_path / "run", "ckpt_2.pt")[0], load_run(tmp_path / "run", "ckpt_2.pt")[0])


def test_rebuilding_does_not_need_the_pretrained_weights_file(tmp_path):
    model, task, loader = _classifier()
    torch.save(model.backbone.state_dict(), tmp_path / "backbone.pt")
    tuned = build_sequential_model({**BACKBONE, "weights": str(tmp_path / "backbone.pt")}, "global_avg_pool",
                                   {"name": "vanilla_classification_head", "num_classes": 3})
    run = fit(tuned, task, loader, output_dir=tmp_path / "run", max_iter=1, device="cpu")
    (tmp_path / "backbone.pt").unlink()
    assert _run_yaml(tmp_path)["model"]["overrides"]["backbone"]["overrides"]["weights"].endswith("backbone.pt")
    assert _same(load_run(tmp_path / "run")[0], run.model)


def test_an_algorithm_needs_no_wiring_and_can_be_rebuilt(tmp_path):
    seed_everything(0)
    small = {"hidden_dim": 16, "out_dim": 8}
    algo = Algorithm.create("byol", backbone=BACKBONE, projector=small, predictor=small)
    model = algo.build_model()
    target = [p.clone() for p in model.target_projector.parameters()]
    views = [{"views": [torch.randn(4, 2, 32, 32), torch.randn(4, 2, 32, 32)]} for _ in range(2)]
    run = fit(model, algo, views, output_dir=tmp_path / "run", epochs=2, device="cpu")
    assert algo.step == 4
    assert any(not torch.equal(a, b) for a, b in zip(target, model.target_projector.parameters()))
    rebuilt, rebuilt_algo = load_run(tmp_path / "run")
    assert _same(rebuilt, run.model) and rebuilt_algo.cfg == algo.cfg


def test_ready_made_objects_are_accepted_and_recorded_by_class(tmp_path):
    setup = _setup()
    optimizer = torch.optim.SGD(setup[0].parameters(), lr=0.1)
    _fit(tmp_path, setup=setup, optimizer=optimizer, scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 1))
    record = _run_yaml(tmp_path)
    assert record["model"]["class"].endswith("test_fit._Linear")
    assert record["optimizer"]["class"].endswith("SGD") and record["optimizer"]["options"]["lr"] == 0.1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 ** 9)
    with pytest.raises(ValueError, match=r"Checkpointer.load_weights"):
        load_run(tmp_path / "run")
    setup = _setup()
    with pytest.raises(FileExistsError, match="lr: 0.1 -> 0.2"):
        _fit(tmp_path, setup=setup, optimizer=torch.optim.SGD(setup[0].parameters(), lr=0.2),
             scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 1))


def test_what_load_run_cannot_do_is_explained(tmp_path):
    record = {"model": None, "task": {"class": "mine.Task"}, "monitor": "val_total_loss"}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(record))
    with pytest.raises(ValueError, match="mine.Task"):
        load_run(tmp_path)
    model = {"name": "sequential", "overrides": {"backbone": BACKBONE, "necks": ["global_avg_pool"], "head": "vanilla_regression_head"}}
    (tmp_path / "run.yaml").write_text(yaml.safe_dump({**record, "model": model, "task": {"name": "regression_task", "overrides": {}}}))
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        load_run(tmp_path)


def test_the_record_holds_whatever_it_is_given():
    assert _plain({1: (np.float32(0.5), np.int64(3)), "t": torch.zeros(3), "nan": float("nan"), "d": torch.device("cpu")}) == {
        "1": [0.5, 3], "t": "<Tensor>", "nan": "nan", "d": "cpu"}
    assert _plain(ComponentRef("fpn", {"x": ("P2",)})) == {"name": "fpn", "overrides": {"x": ["P2"]}}


# --- the small parts ------------------------------------------------------------------------------------

def test_array_dataset():
    images, labels = np.arange(24, dtype=np.float64).reshape(2, 3, 2, 2), [4, 5]
    data = ArrayDataset(images, {"labels": labels}, transform=[{"name": "random_hflip", "p": 1.0}])
    sample = data[1]
    assert len(data) == 2 and sample.image.dtype == torch.float32 and sample.target["labels"].item() == 5
    assert sample.image[0].tolist() == [[13, 12], [15, 14]]
    ArrayDataset(images)[0].image.zero_()
    assert images[0].sum() > 0
    assert ArrayDataset(images.astype(np.uint8), transform=lambda s: s)[0].image.dtype == torch.uint8
    with pytest.raises(ValueError, match="2 images but 3 values for 'labels'"):
        ArrayDataset(images, {"labels": [1, 2, 3]})


def test_warmup_constant():
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=2.0)
    scheduler = Scheduler.create("warmup_constant", optimizer, warmup_steps=4, warmup_start_factor=0.2)
    lrs = []
    for _ in range(6):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step(), scheduler.step()
    assert lrs == pytest.approx([0.4, 0.8, 1.2, 1.6, 2.0, 2.0])


def test_load_weights_takes_a_checkpoint_or_a_plain_state_dict(tmp_path):
    source, a, b = _Linear(), _Linear(), _Linear()
    torch.save(source.state_dict(), tmp_path / "plain.pt")
    torch.save({"model": source.state_dict(), "iter": 3}, tmp_path / "ckpt.pt")
    Checkpointer.load_weights(a, tmp_path / "plain.pt")
    Checkpointer.load_weights(b, str(tmp_path / "ckpt.pt"))
    assert _same(a, source) and _same(b, source)
