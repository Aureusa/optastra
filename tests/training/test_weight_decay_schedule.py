import pytest
import torch
import torch.nn as nn

from optastra import Optimizer, Task, Trainer
from optastra.nn.features import HeadOutput
from optastra.training.hooks import Hook, WeightDecayScheduleHook


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2)

    def forward(self, x):
        return HeadOutput(values=self.linear(x))


class _Record(Hook):
    """The (decayed, undecayed) weight decay each step really used."""

    def __init__(self):
        self.seen = []

    def before_step(self, state):
        groups = state.optimizer.param_groups
        self.seen.append(sorted((g["weight_decay"] for g in groups), reverse=True))


def _run(hook, start_iter=0, weight_decay=0.01, max_iter=4):
    model, record = _Model(), _Record()
    optimizer = Optimizer.create("adamw", model, lr=0.1, weight_decay=weight_decay)
    trainer = Trainer(model, Task.create("regression_task"), optimizer, hooks=[hook, record], device="cpu")
    trainer.state.start_iter = start_iter
    trainer.train([{"inputs": torch.randn(2, 3), "targets": {"values": torch.randn(2, 2)}}], max_iter=max_iter)
    return record.seen, trainer


def test_every_step_uses_the_cosine_value_and_biases_stay_undecayed():
    seen, trainer = _run(WeightDecayScheduleHook(0.04, 0.4))
    expected = [0.04, 0.04 + 0.36 * (1 - 0.5 ** 0.5) / 2, 0.22, 0.04 + 0.36 * (1 + 0.5 ** 0.5) / 2]
    assert [s[0] for s in seen] == pytest.approx(expected)
    assert [s[1] for s in seen] == [0.0] * 4
    assert trainer.storage.latest()["weight_decay"] == pytest.approx(0.4)


def test_a_resumed_run_continues_the_schedule():
    full, _ = _run(WeightDecayScheduleHook(0.04, 0.4))
    resumed, _ = _run(WeightDecayScheduleHook(0.04, 0.4), start_iter=2)
    assert resumed == full[2:]


def test_misuse_is_reported():
    with pytest.raises(ValueError, match="must be > 0"):
        WeightDecayScheduleHook(0.0, 0.4)
    with pytest.raises(ValueError, match="no parameter group"):
        _run(WeightDecayScheduleHook(0.04, 0.4), weight_decay=0.0)
