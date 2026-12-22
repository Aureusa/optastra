import pytest
import torch

from optastra.tasks.base import MeanMetricEvaluator, TaskStepOutput, infer_batch_size


@pytest.mark.parametrize("batch, size", [
    ({"inputs": torch.zeros(3, 2)}, 3), ({"inputs": [1, 2]}, 2), ({"views": [torch.zeros(5, 1), torch.zeros(5, 1)]}, 5),
    ({"inputs": {"a": 1}}, 1), ({}, 1), (None, 1),
])
def test_infer_batch_size(batch, size):
    assert infer_batch_size(batch) == size


def test_mean_evaluator_weights_by_batch_size_and_counts_each_metric_separately():
    evaluator = MeanMetricEvaluator()
    evaluator.process(TaskStepOutput(loss=torch.tensor(1.0), metrics={"m": 2.0}), {"inputs": torch.zeros(3, 1)})
    evaluator.process(TaskStepOutput(loss=torch.tensor(5.0)), {"inputs": torch.zeros(1, 1)})
    evaluator.sync()     # a no-op in a single process
    assert evaluator.summarize() == {"total_loss": 2.0, "m": 2.0}
