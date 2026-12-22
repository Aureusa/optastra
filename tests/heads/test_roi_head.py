import pytest
import torch

from optastra.heads import Head
from optastra.nn.features import FeatureMaps, FeatureSpec

SPEC = FeatureSpec(channels={"roi": 4}, strides={"roi": 1}, embed_dim=4, num_tokens=9)


def _head(spec=SPEC, **overrides):
    return Head.create("roi_box_head", spec, num_classes=2, fc_hidden_features=8, **overrides)


@pytest.mark.parametrize("mode, in_features", [("flatten", 4 * 9), ("pooled", 4)])
def test_trunk_reads_the_configured_roi_features(mode, in_features):
    head = _head(roi_features=mode)
    assert head.trunk[0].in_features == in_features
    features = FeatureMaps(feature_maps={"roi": torch.randn(5, 4, 3, 3)}, pooled=torch.randn(5, 4))
    out = head(features)
    assert out.logits.shape == (5, 3) and out.values.shape == (5, 4)
    x = features.feature_maps["roi"].flatten(1) if mode == "flatten" else features.pooled
    assert torch.equal(out.logits, head.cls_score(head.trunk(x)))


def test_class_specific_regression_and_no_trunk():
    head = _head(class_agnostic_box_regression=False, fc_num_layers=0)
    out = head(FeatureMaps(feature_maps={"roi": torch.randn(5, 4, 3, 3)}))
    assert head.cls_score.in_features == 36 and out.values.shape == (5, 8)


def test_missing_inputs_are_reported():
    with pytest.raises(ValueError, match="'roi' feature maps"):
        _head(FeatureSpec(channels={"P3": 4}, num_tokens=9))
    with pytest.raises(ValueError, match="embed_dim"):
        _head(FeatureSpec(channels={"roi": 4}), roi_features="pooled")
    with pytest.raises(ValueError, match="'flatten' or 'pooled'"):
        _head(roi_features="mean")
    with pytest.raises(ValueError, match="ROI feature maps"):
        _head()(FeatureMaps(pooled=torch.zeros(1, 4)))
    with pytest.raises(ValueError, match="pooled"):
        _head(roi_features="pooled")(FeatureMaps(feature_maps={"roi": torch.zeros(1, 4, 3, 3)}))


def test_mask_head_missing_inputs_and_no_conv_tower():
    with pytest.raises(ValueError, match="'roi' feature maps"):
        Head.create("mask_rcnn_head", FeatureSpec(channels={"P3": 4}))
    head = Head.create("mask_rcnn_head", SPEC, conv_dims=(), upsample_dim=8, num_classes=3)
    assert head(FeatureMaps(feature_maps={"roi": torch.randn(2, 4, 7, 7)})).masks.shape == (2, 3, 14, 14)
    with pytest.raises(ValueError, match="ROI feature maps"):
        head(FeatureMaps())
