"""When things are saved, evaluated, stopped and resumed: end to end through Trainer.train()."""
import logging
import warnings

import pytest
import torch
import torch.nn as nn

from optastra import Algorithm, Optimizer, seed_everything
from optastra.tasks.base import TaskStepOutput
from optastra.training import Checkpointer, Trainer
from optastra.training.hooks import (
    BestMetricTracker, CheckpointHook, EarlyStoppingHook, EvalHook, Hook, ResumeHook, SchedulerHook,
)
from optastra.transforms import rng


class _Task:
    def run_step(self, model, batch, stage="train"):
        loss = ((model(batch["inputs"]) - batch["targets"]) ** 2).mean()
        return TaskStepOutput(loss=loss, losses={"mse": loss})


def _batches(n=4):
    g = torch.Generator().manual_seed(0)
    return [{"inputs": torch.randn(4, 3, generator=g), "targets": torch.randn(4, 1, generator=g)} for _ in range(n)]


def _trainer(hooks=(), lr=0.01):
    torch.manual_seed(0)
    model = nn.Linear(3, 1)
    return Trainer(model, _Task(), torch.optim.Adam(model.parameters(), lr=lr), hooks=hooks, device="cpu")


def _files(path):
    return sorted(p.name for p in path.glob("*.pt"))


def _adam_steps(path):
    return int(next(iter(torch.load(path)["optimizer"]["state"].values()))["step"])


@pytest.fixture
def log():
    """Records of the optastra.train logger, whatever setup_logging() did to the tree before."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger = logging.getLogger("optastra.train")
    logger.addHandler(handler)
    yield records
    logger.removeHandler(handler)


# --- checkpoints -------------------------------------------------------------------------

@pytest.mark.parametrize("save_every, max_iter, steps", [(4, 4, [4]), (4, 8, [4, 8]), (5, 8, [5, 8]), (100, 3, [3])])
def test_checkpoints_hold_as_many_steps_as_their_name_says_and_include_the_last(tmp_path, save_every, max_iter, steps):
    _trainer([CheckpointHook(str(tmp_path), save_every)]).train(_batches(), max_iter)
    assert _files(tmp_path) == sorted(f"ckpt_{s}.pt" for s in steps)
    assert [_adam_steps(tmp_path / f"ckpt_{s}.pt") for s in steps] == steps


def test_a_per_epoch_checkpoint_resumes_exactly(tmp_path):
    """save_every == batches per epoch: resuming starts the next epoch, so nothing is seen twice."""
    reference = _trainer()
    reference.train(_batches(), 12)
    _trainer([CheckpointHook(str(tmp_path), 4)]).train(_batches(), 8)
    resumed = _trainer([ResumeHook(str(tmp_path))])
    resumed.train(_batches(), 12)
    assert (resumed.state.start_iter, resumed.state.step, resumed.state.epoch) == (8, 12, 2)
    assert torch.equal(resumed.state.model.weight, reference.state.model.weight)


def test_rerunning_a_finished_run_trains_no_further(tmp_path):
    hooks = lambda: [ResumeHook(str(tmp_path)), CheckpointHook(str(tmp_path), 4)]
    first = _trainer(hooks())
    first.train(_batches(), 6)
    written = {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.pt")}
    again = _trainer(hooks())
    again.train(_batches(), 6)
    assert torch.equal(again.state.model.weight, first.state.model.weight) and again.state.step == 6
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.glob("*.pt")} == written     # nothing rewritten


def test_keep_last_removes_old_periodic_checkpoints_only(tmp_path):
    tmp_path.joinpath("ckpt_best_val_loss.pt").touch()
    tmp_path.joinpath("other_1.pt").touch()
    _trainer([CheckpointHook(str(tmp_path), 2, keep_last=2)]).train(_batches(), 9)
    assert _files(tmp_path) == ["ckpt_8.pt", "ckpt_9.pt", "ckpt_best_val_loss.pt", "other_1.pt"]


def test_keep_last_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="keep_last"):
        CheckpointHook(str(tmp_path), keep_last=0)


def test_nothing_is_saved_without_a_period_or_without_steps(tmp_path):
    _trainer([CheckpointHook(str(tmp_path), 0)]).train(_batches(), 3)
    _trainer([CheckpointHook(str(tmp_path), 1)]).train(_batches(), 0)
    assert _files(tmp_path) == []


# --- evaluation and early stopping ------------------------------------------------------------

def test_evaluation_runs_after_every_period_and_once_at_the_end():
    steps = []
    trainer = _trainer()
    trainer.register_hooks([EvalHook(3, lambda: steps.append(trainer.state.step) or {})])
    trainer.train(_batches(), 7)
    assert steps == [3, 6, 7]


def test_two_evaluations_in_one_step_use_up_patience_once():
    trainer = _trainer(lr=0.0)      # never improves
    val = _batches(1)
    trainer.register_hooks([
        EarlyStoppingHook(tracker=BestMetricTracker("val_total_loss"), patience=3),
        EvalHook(2, lambda: (trainer.evaluate(val), trainer.evaluate(val, prefix="test"))[0]),
    ])
    trainer.train(_batches(), 50)
    assert trainer.state.step == 8      # best at 2, then no improvement at 4, 6 and 8


def test_re_evaluating_after_a_resume_does_not_use_up_patience(tmp_path):
    val = _batches(1)

    def run(max_iter):
        trainer = _trainer(lr=0.0)
        stopper = EarlyStoppingHook(tracker=BestMetricTracker("val_total_loss"), patience=5)
        trainer.register_hooks([ResumeHook(str(tmp_path)), stopper, CheckpointHook(str(tmp_path), 2),
                                EvalHook(2, lambda: trainer.evaluate(val))])
        trainer.train(_batches(), max_iter)
        return stopper.bad_evals

    assert [run(4), run(4), run(6)] == [1, 1, 2]


# --- resuming with other settings ----------------------------------------------------------------

@pytest.mark.parametrize("scheduled", [False, True])
def test_resuming_warns_when_the_learning_rate_asked_for_is_not_the_one_used(tmp_path, log, scheduled):

    def run(lr, max_iter):
        trainer = _trainer(lr=lr)
        trainer.register_hooks([ResumeHook(str(tmp_path)), CheckpointHook(str(tmp_path), 2)])
        if scheduled:
            trainer.register_hooks([SchedulerHook(torch.optim.lr_scheduler.LambdaLR(trainer.state.optimizer, lambda s: 1 / (s + 1)))])
        log.clear()
        trainer.train(_batches(), max_iter)
        return [r.getMessage() for r in log if r.levelno == logging.WARNING]

    assert run(0.01, 2) == [] and run(0.01, 4) == []
    [message] = run(1e-5, 6)
    assert "0.01" in message and "1e-05" in message


# --- per-step task updates -------------------------------------------------------------------------

def _byol():
    seed_everything(0)
    mlp = {"hidden_dim": 8, "out_dim": 4}
    algo = Algorithm.create("byol", backbone="resnet18", projector=mlp, predictor=mlp)
    model = algo.build_model()
    return algo, model, Trainer(model, algo, Optimizer.create("sgd", model, lr=0.1), device="cpu")


def test_byol_target_moves_without_any_extra_wiring(tmp_path):
    algo, model, trainer = _byol()
    before = {k: v.clone() for k, v in model.target_backbone.named_parameters()}
    views = [{"views": [torch.randn(4, 3, 32, 32), torch.randn(4, 3, 32, 32)]}]
    seen = []

    class Record(Hook):
        priority = 0        # even the first hook already sees the updated target

        def after_step(self, state):
            seen.append((algo.steps_done, state.storage.latest()["byol_momentum"]))

    trainer.register_hooks([Record(), CheckpointHook(str(tmp_path), 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trainer.train(views, 2)
    assert all(not torch.equal(v, before[k]) for k, v in model.target_backbone.named_parameters())
    assert [step for step, _ in seen] == [1, 2]

    algo2, _, trainer2 = _byol()
    Checkpointer(str(tmp_path)).load(trainer2.state, str(tmp_path / "ckpt_2.pt"))
    assert algo2.steps_done == 2


def test_a_checkpoint_without_task_state_is_reported(tmp_path, log):
    algo, _, trainer = _byol()
    path = Checkpointer(str(tmp_path)).save(trainer.state, "ckpt_1.pt")
    old = torch.load(path)
    del old["task"]
    torch.save(old, path)
    Checkpointer(str(tmp_path)).load(trainer.state, path)
    assert any("BYOLTask" in r.getMessage() and "restarts" in r.getMessage() for r in log)


# --- seeding ----------------------------------------------------------------------------------------

def test_seed_everything_covers_python_numpy_torch_and_the_transforms():
    import random
    import numpy as np
    draw = lambda: (random.random(), np.random.rand(), torch.rand(()).item(), rng.rand())
    seed_everything(3)
    first = draw()
    assert draw() != first
    seed_everything(3)
    assert draw() == first
