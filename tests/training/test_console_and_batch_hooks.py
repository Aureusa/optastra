"""Hooks that print, draw or edit the batch, and early stopping's start-of-training behaviour."""
import logging

import pytest
import torch
import torch.nn as nn

from optastra.nn.features import HeadOutput
from optastra.tasks import Task
from optastra.training import Checkpointer
from optastra.training.hooks import (
    BatchTransformHook, BestMetricTracker, CommonMetricPrinterHook, ConsoleLoggerHook, EarlyStoppingHook, Hook,
    JSONWriterHook, SchedulerHook, VisualizerHook, default_hooks,
)
from optastra.training.state import TrainerState
from optastra.training.storage import EventStorage
from optastra.training.trainer import Trainer
from optastra.transforms import BatchTransform


@pytest.fixture
def log(monkeypatch):
    """Messages of the optastra.train logger, whatever setup_logging() did to the tree before."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)      # the printer adds max_mem on GPU machines
    messages = []
    handler = logging.Handler()
    handler.emit = lambda record: messages.append(record.getMessage())
    logger = logging.getLogger("optastra.train")
    logger.addHandler(handler)
    yield messages
    logger.removeHandler(handler)


def _state(it=0, max_iter=100) -> TrainerState:
    model = nn.Linear(2, 2)
    state = TrainerState(model=model, task=None, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                         storage=EventStorage(), device=torch.device("cpu"), max_iter=max_iter)
    state.iter = state.storage.iter = it
    return state


class _Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 4 * 4, 3)

    def forward(self, x):
        return HeadOutput(logits=self.fc(x.flatten(1)))


def _batch(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"inputs": torch.rand(n, 3, 4, 4, generator=g), "targets": {"labels": torch.arange(n) % 3}}


def _trainer(hooks):
    model = _Classifier()
    return Trainer(model, Task.create("classification_task"), torch.optim.SGD(model.parameters(), lr=0.1),
                   hooks=hooks, device="cpu")


# ---- printers ----------------------------------------------------------------

def test_metric_printer_train_line(log):
    state = _state(it=40)
    for loss in (1.0, 3.0):
        state.storage.put_scalars(total_loss=loss, ce_loss=loss, iter_time=2.0, data_time=0.5, lr=1e-3)
    state.storage.put_scalar("val_accuracy", 0.9)
    state.eval_results = {"val_accuracy": 0.9}

    hook = CommonMetricPrinterHook(log_every=20)
    hook.after_step(state)
    assert len(log) == 1
    assert "eta: 0:02:00" in log[0] and "iter: 40/100" in log[0]     # 60 steps left at 2 s
    assert "total_loss: 2" in log[0] and "ce_loss: 3" in log[0]      # smoothed / latest
    assert "avg_iter_time: 2.0000 s" in log[0] and "avg_data_time: 0.5000 s" in log[0] and "lr: 1.00e-03" in log[0]
    assert "val_accuracy" not in log[0]                              # printed once, by after_eval

    state.iter = 41
    hook.after_step(state)
    assert len(log) == 1


def test_metric_printer_without_timings(log):
    state = _state()
    state.storage.put_scalar("total_loss", 1.5)
    CommonMetricPrinterHook().after_step(state)
    assert log == ["eta: N/A  iter: 0/100  total_loss: 1.5"]


def test_metric_printer_eval_lines(log):
    state = _state(it=7)
    hook = CommonMetricPrinterHook(log_every=2)
    s = state.storage
    s.max_eval_iter = 5
    for s.eval_iter in range(3):
        s.put_scalars(axis="eval_iter", val_step_acc=s.eval_iter / 4, val_step_total_loss=9.0, eval_time=3.0, eval_data_time=1.0)
        hook.after_eval_step(state)
    assert len(log) == 2     # batches 0 and 2
    assert "[eval @ iter 7]" in log[1] and "eval_iter: 3/5" in log[1] and "eta: 0:00:06" in log[1]
    assert "val_step_acc: 0.5" in log[1] and "avg_iter_time: 3.0000 s" in log[1] and "avg_data_time: 1.0000 s" in log[1]
    assert "loss" not in log[1]

    s.reset_eval()
    s.max_eval_iter = 0      # a loader without len()
    s.put_scalar("val_step_acc", 1.0, axis="eval_iter")
    hook.after_eval_step(state)
    assert log[-1] == "[eval @ iter 7]  eta: N/A  eval_iter: 1/?  val_step_acc: 1"


def test_metric_printer_eval_summary(log):
    state = _state(it=7)
    hook = CommonMetricPrinterHook()
    hook.after_eval(state)
    state.eval_results = {"val_total_loss": 0.25, "val_accuracy": 0.5}
    hook.after_eval(state)
    assert log == ["[eval @ iter 7] No eval metrics were produced.",
                   "[eval @ iter 7] Final eval metrics: val_accuracy: 0.5  val_total_loss: 0.25"]


def test_console_logger_respects_its_period_and_prints_eval_batches(log):
    state = _state(it=3)
    hook = ConsoleLoggerHook(log_every=2)
    hook.after_step(state)
    state.storage.eval_iter = 1
    hook.after_eval_step(state)
    assert log == []

    state.storage.eval_iter = 2
    hook.after_eval_step(state)
    assert log == []         # nothing written for this batch
    state.storage.put_scalars(axis="eval_iter", val_step_acc=0.5, eval_time=1.0, eval_data_time=1.0)
    hook.after_eval_step(state)
    assert log == ["[eval @ iter 3] batch 3/?  val_step_acc=0.5000"]


def test_period_zero_turns_periodic_hooks_off(tmp_path, log):
    hooks = default_hooks(log_every=0, checkpoint_every=0, output_dir=str(tmp_path), resume=False)
    trainer = _trainer([*hooks, ConsoleLoggerHook(log_every=0)])
    trainer.train([_batch()], max_iter=3)
    trainer.evaluate([_batch()])
    assert not list(tmp_path.glob("*.pt"))
    assert len(log) == 1 and "Final eval metrics" in log[0]


# ---- default hooks / scheduler / writer --------------------------------------

def test_default_hooks_options(tmp_path):
    names = lambda **kw: [type(h).__name__ for h in default_hooks(output_dir=str(tmp_path), **kw)]
    base = ["CheckpointHook", "CommonMetricPrinterHook", "JSONWriterHook"]
    assert names(resume=False) == base
    assert names(best_metric="val_accuracy", best_mode="max") == [*base, "BestCheckpointHook", "ResumeHook"]


def test_resume_from_a_named_checkpoint(tmp_path):
    state = _state()
    checkpointer = Checkpointer(str(tmp_path))
    for it, name in ((5, checkpointer.periodic_name(5)), (3, "mine.pt")):
        state.iter = it
        checkpointer.save(state, name)
    [resume] = [h for h in default_hooks(output_dir=str(tmp_path), checkpoint_name="mine.pt") if type(h).__name__ == "ResumeHook"]
    resume.before_train(state)
    assert state.iter == 3 and state.start_iter == 4


def test_only_the_main_process_writes_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr("optastra.training.checkpointer.is_main_process", lambda: False)
    path = Checkpointer(str(tmp_path / "out")).save(_state(), "x.pt")
    assert path.endswith("x.pt") and not (tmp_path / "out").exists()


def test_scheduler_hook_state_round_trip():
    def make():
        state = _state()
        return state, SchedulerHook(torch.optim.lr_scheduler.StepLR(state.optimizer, step_size=2, gamma=0.1))
    state, hook = make()
    for _ in range(3):
        state.optimizer.step()
        hook.after_step(state)
    assert state.storage.latest()["lr"] == pytest.approx(0.01)

    resumed_state, resumed = make()
    resumed.load_state_dict(hook.state_dict())
    assert resumed.scheduler.last_epoch == 3


def test_json_writer_skips_eval_batches_without_values(tmp_path):
    hook = JSONWriterHook(str(tmp_path), log_every=2)
    state = _state(it=1)
    hook.after_step(state)              # not a logging step
    hook.after_eval_step(state)         # nothing was written for this batch
    hook.after_eval(state)              # no results
    state.storage.eval_iter = 1
    hook.after_eval_step(state)
    assert not (tmp_path / "metrics.jsonl").exists()


def test_hook_info_names_the_class_and_module():
    assert ConsoleLoggerHook().info() == "ConsoleLoggerHook (module: optastra.training.hooks.logging)"
    assert Hook().state_dict() == {}


# ---- early stopping ----------------------------------------------------------

def _stopped_hook(**kw):
    hook = EarlyStoppingHook(metric="val_loss", patience=2, **kw)
    hook.load_state_dict({"tracker": {"best": 0.5}, "bad_evals": 2})     # as ResumeHook does
    return hook


def test_a_resumed_run_that_had_already_stopped_stays_stopped():
    state = _state()
    _stopped_hook().before_train(state)
    assert state.should_stop


def test_reset_gives_a_resumed_run_fresh_patience():
    state, hook = _state(), _stopped_hook(reset=True)
    hook.before_train(state)
    assert not state.should_stop and hook.bad_evals == 0 and hook.tracker.best == float("inf")


def test_early_stopping_ignores_an_eval_that_did_not_write_the_metric():
    state, hook = _state(), EarlyStoppingHook(metric="val_loss", patience=1)
    hook.after_eval(state)
    assert hook.bad_evals == 0 and not state.should_stop


def test_early_stopping_ends_trainer_train():
    class _NeverImproves(Hook):
        def after_step(self, state):
            state.storage.put_scalar("val_loss", 1.0)
            stopper.after_eval(state)

    stopper = EarlyStoppingHook(metric="val_loss", patience=3)
    trainer = _trainer([stopper, _NeverImproves()])
    trainer.train([_batch()], max_iter=50)
    assert trainer.state.iter == 3      # one best eval, then three bad ones


def test_tracker_rejects_unknown_mode():
    with pytest.raises(ValueError, match="min"):
        BestMetricTracker("val_loss", mode="lowest")


# ---- batch transforms --------------------------------------------------------

def test_batch_transforms_run_in_order_before_the_task_sees_the_batch():
    class Recorder(Hook):
        priority = 60       # after BatchTransformHook
        def before_step(self, state):
            self.seen = state.current_batch["inputs"].clone()

    add = lambda b: {**b, "inputs": b["inputs"] + 1}
    double = lambda b: {**b, "inputs": b["inputs"] * 2}
    recorder, batch = Recorder(), _batch()
    _trainer([recorder, BatchTransformHook([add, double])]).train([batch], max_iter=1)
    assert torch.allclose(recorder.seen, (batch["inputs"] + 1) * 2)


@pytest.mark.parametrize("name", ["mixup", "cutmix"])
def test_label_mixing_reaches_the_loss(name):
    trainer = _trainer([BatchTransformHook([BatchTransform.create(name, p=1.0)])])
    trainer.train([_batch()], max_iter=1)
    targets, logits = trainer.state.last_output.targets, trainer.state.last_output.raw_predictions.logits
    ce = nn.functional.cross_entropy
    expected = targets["lam"] * ce(logits, targets["labels"]) + (1 - targets["lam"]) * ce(logits, targets["labels_b"])
    assert trainer.state.last_output.loss.item() == pytest.approx(expected.item(), rel=1e-6)


# ---- visualizer --------------------------------------------------------------

@pytest.mark.parametrize("channels", [1, 2, 3, 5])
def test_visualizer_hook_draws_the_batch_before_and_after_the_transforms(tmp_path, channels):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    hook = VisualizerHook(str(tmp_path / "vis"), visualize_every=2)
    drawn = []
    state = _state()
    for it in range(4):
        state.iter = it
        state.current_batch = {"inputs": torch.full((2, channels, 4, 6), 0.25)}
        hook.before_step(state)
        if hook.vis is not None and it == 2:
            drawn.append(hook.vis.ax[0, 0].images[0].get_array())
        state.current_batch = {"inputs": state.current_batch["inputs"] * 2}
        hook.after_step(state)
    drawn.append(hook.vis.ax[0, 1].images[0].get_array())
    assert [p.name for p in (tmp_path / "vis").iterdir()] == ["visualization_iter_2.png"]
    assert drawn[0].shape[:2] == (4, 6)
    assert float(drawn[0].max()) == 0.25 and float(drawn[1].max()) == 0.5


def test_visualizer_hook_reads_the_first_view_of_multiview_batches(tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    hook, state = VisualizerHook(str(tmp_path), visualize_every=1), _state(it=1)
    state.current_batch = {"views": [torch.zeros(2, 3, 4, 4), torch.ones(2, 3, 2, 2)]}
    hook.before_step(state)
    hook.after_step(state)
    assert (tmp_path / "visualization_iter_1.png").exists()
