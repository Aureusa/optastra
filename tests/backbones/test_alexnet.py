import torch
import pytest

from optastra.backbones import Backbone


def test_alexnet_backbone_forward_shape():
    model = Backbone.create("alexnet")
    x = torch.randn(2, 3, 224, 224)
    out = model(x)

    assert "out" in out.feature_maps
    assert out.feature_maps["out"].shape == (2, 256, 6, 6)


def test_alexnet_create_with_overrides_applies_config():
    model = Backbone.create("alexnet", in_channels=1, channels=[32, 64, 128, 128, 128])

    assert model.cfg.in_channels == 1
    assert model.cfg.channels == [32, 64, 128, 128, 128]

    x = torch.randn(2, 1, 224, 224)
    out = model(x)
    assert out.feature_maps["out"].shape == (2, 128, 6, 6)


def test_alexnet_create_with_unknown_override_raises_type_error():
    with pytest.raises(TypeError, match="has no option 'not_a_real_field'"):
        Backbone.create("alexnet", not_a_real_field=123)


def test_alexnet_create_override_does_not_mutate_default_config():
    default_cfg = Backbone.get_default_config("alexnet")
    assert default_cfg.in_channels == 3
    assert default_cfg.channels == [96, 256, 384, 256, 256]

    _ = Backbone.create("alexnet", in_channels=1)

    assert Backbone.get_default_config("alexnet").in_channels == 3


def test_alexnet_default_is_faithful_conv_relu_lrn_without_batchnorm():
    model = Backbone.create("alexnet")
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    first_conv = model.features[0].conv
    assert first_conv.bias is not None      # no norm follows -> the conv keeps its bias

    from optastra.nn.blocks.convolution import LocalResponseNorm
    assert sum(isinstance(m, LocalResponseNorm) for m in model.modules()) == 2


def test_alexnet_can_opt_into_batchnorm_without_lrn():
    model = Backbone.create("alexnet", norm="batchnorm", lrn=False)
    assert sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules()) == 5
    from optastra.nn.blocks.convolution import LocalResponseNorm
    assert not any(isinstance(m, LocalResponseNorm) for m in model.modules())
