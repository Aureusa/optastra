import re

import pytest
import torch
import torch.nn as nn

from optastra.core.build import build_experiment_from_config, build_sequential_model
from optastra.core.component_ref import ComponentRef
from optastra.core.describe import count_parameters, print_experiment
from optastra.core.experiment import ExperimentConfig


def _experiment(**kw):
    return ExperimentConfig(
        architecture=ComponentRef("faster_rcnn_r18_fpn", {"num_classes": 2}),
        task=ComponentRef("detection_task", {"num_classes": 2}),
        optimizer=ComponentRef("sgd", {"lr": 0.05}),
        **kw,
    )


def test_experiment_config_builds_parts_that_train_together():
    built = build_experiment_from_config(_experiment(scheduler=ComponentRef("warmup_cosine", {"total_steps": 10, "warmup_steps": 2})))
    model, task, optimizer = built["model"], built["task"], built["optimizer"]
    assert built["scheduler"].optimizer is optimizer
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}

    batch = {"inputs": torch.randn(1, 3, 64, 64),
             "targets": [{"boxes": torch.tensor([[8.0, 8, 40, 40]]), "labels": torch.tensor([1])}]}
    before = model.roi_head.cls_score.bias.detach().clone()
    task.run_step(model, batch).loss.backward()
    optimizer.step()
    assert not torch.equal(before, model.roi_head.cls_score.bias)


def test_scheduler_is_optional_and_print_experiment_shows_resolved_values(capsys):
    cfg = _experiment(scheduler=None)
    assert build_experiment_from_config(cfg)["scheduler"] is None
    print_experiment(cfg)
    out = capsys.readouterr().out
    assert "name: faster_rcnn_r18_fpn" in out and "num_classes: 2" in out


def test_count_parameters_counts_trainable_ones_only():
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2, bias=False))
    model[1].weight.requires_grad_(False)
    assert count_parameters(model) == 3 * 4 + 4


def test_sequential_model_accepts_every_shorthand_and_describes_itself(capsys):
    model = build_sequential_model(
        "resnet18", ["global_avg_pool"],
        {"name": "vanilla_classification_head", "overrides": {"num_classes": 7, "hidden_features": 8}}, describe=True)
    assert model.eval()(torch.randn(2, 3, 32, 32)).logits.shape == (2, 7)
    out = capsys.readouterr().out
    assert out.index("Backbone:") < out.index("Neck 0:") < out.index("Head:")
    assert re.search(r"num_classes: .*int.* = 7\n", out)


def test_sequential_model_without_necks():
    vit = ("vit_tiny", {"img_size": 16, "patch_size": 8, "depth": 1})
    model = build_sequential_model(vit, None, ComponentRef("vanilla_regression_head", {"num_outputs": 2}))
    assert model(torch.randn(1, 3, 16, 16)).values.shape == (1, 2)


def test_unusable_component_reference_is_reported():
    with pytest.raises(TypeError, match="Cannot interpret"):
        build_sequential_model(3, None, "vanilla_regression_head")
