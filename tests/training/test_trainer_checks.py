"""Trainer and distributed-helper behaviour that needs no process group."""
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from optastra.core import distributed as D
from optastra.tasks.base import TaskStepOutput
from optastra.training import trainer as trainer_module
from optastra.training.trainer import Trainer


class _Task:
    def run_step(self, model, batch, stage="train"):
        return TaskStepOutput(loss=model(batch).mean())


def _trainer(**kw):
    model = kw.pop("model", None) or nn.Linear(2, 1)
    return Trainer(model, kw.pop("task", _Task()), torch.optim.SGD(model.parameters(), lr=0.1), device="cpu", **kw)


def test_grad_accum_steps_must_be_positive():
    with pytest.raises(ValueError, match="grad_accum_steps"):
        _trainer(grad_accum_steps=0)


def test_a_gpu_index_this_process_does_not_have_is_reported(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert Trainer._resolve_device("cuda:1") == torch.device("cuda", 1)
    with pytest.raises(RuntimeError, match="2 GPU"):
        Trainer._resolve_device("cuda:2")


def test_sync_batchnorm_on_cpu_is_rejected(monkeypatch):
    monkeypatch.setattr(trainer_module, "init_distributed", lambda: True)
    with pytest.raises(ValueError, match="needs GPUs"):
        _trainer(distributed=True, sync_batchnorm=True)


def test_distributed_evaluation_needs_an_evaluator_with_sync(monkeypatch):
    class Evaluator:
        def reset(self): ...

    task = _Task()
    task.build_evaluator = Evaluator
    monkeypatch.setattr(trainer_module, "init_distributed", lambda: True)
    with pytest.raises(TypeError, match="sync"):
        _trainer(distributed=True, task=task).evaluate([])


def test_distributed_requested_without_torchrun_runs_as_one_process(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    trainer = _trainer(distributed=True)
    trainer.train([torch.ones(4, 2)], max_iter=1)
    assert trainer.distributed is False and trainer._ddp_model is None


def test_single_process_answers(monkeypatch):
    for name in ("WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    x = torch.tensor([1.0, 2.0])
    assert D.init_distributed() is False and not D.is_distributed()
    assert (D.get_rank(), D.get_local_rank(), D.get_world_size(), D.env_world_size()) == (0, 0, 1, 1)
    assert D.is_main_process()
    assert D.all_reduce_mean(x) is x and D.all_reduce_sum(x) is x
    assert D.broadcast_object({"a": 1}) == {"a": 1} and D.sum_across_processes({"a": 2}) == {"a": 2}
    D.barrier()
    D.cleanup()
    monkeypatch.setenv("LOCAL_RANK", "3")
    assert D.get_local_rank() == 3
    monkeypatch.setattr(dist, "is_available", lambda: False)
    assert D.init_distributed() is False
