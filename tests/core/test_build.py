import re

import pytest
import torch
import torch.nn as nn

from optastra.core.build import build_sequential_model
from optastra.core.component_ref import ComponentRef
from optastra.core.describe import count_parameters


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
