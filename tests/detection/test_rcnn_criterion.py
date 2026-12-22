"""ROI losses of the R-CNN criterion against hand-computed values."""
import math

import pytest
import torch
import torch.nn.functional as F

from optastra.core.component_ref import ComponentRef
from optastra.detection import DetectionCriterion, keys
from optastra.nn.blocks.geometry.boxes import encode_boxes
from optastra.nn.features import FeatureMaps, HeadOutput

C = 3   # foreground classes; label 3 is background


def _criterion(**overrides):
    return DetectionCriterion.create("rcnn_criterion", num_classes=C, **overrides)


def _preds(rois, logits=None, deltas=None, masks=None, **extra):
    rois = torch.tensor(rois, dtype=torch.float32).reshape(-1, 5)
    R = rois.shape[0]
    logits = torch.zeros(R, C + 1) if logits is None else logits
    deltas = torch.zeros(R, 4) if deltas is None else deltas
    return HeadOutput(logits=logits, values=deltas, masks=masks, extra={keys.ROI_BOXES: rois, **extra})


def _target(boxes, labels, masks=None):
    out = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(labels, dtype=torch.long)}
    return out if masks is None else {**out, "masks": masks}


def test_classification_loss_averages_over_foreground_and_background_rois():
    # ROI 0 is the object (class 2), ROI 1 is background.
    logits = torch.tensor([[0.0, 0.0, 2.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    preds = _preds([[0, 10, 10, 30, 30], [0, 50, 50, 60, 60]], logits)
    loss = _criterion().compute_losses(preds, [_target([[10, 10, 30, 30]], [2])])["roi_cls_loss"]
    expected = (-math.log(math.exp(2) / (math.exp(2) + 3)) - math.log(1 / (math.e + 3))) / 2
    assert loss.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("class_specific", [False, True])
def test_box_loss_reads_the_deltas_of_the_matched_class(class_specific):
    roi, gt = [12, 10, 32, 30], [10, 10, 30, 30]
    wanted = encode_boxes(torch.tensor([roi]).float(), torch.tensor([gt]).float())[0]
    if class_specific:
        deltas = torch.full((2, 4 * C), 50.0)   # the other classes' deltas must not matter
        deltas[0, 8:12] = wanted + 1.0
    else:
        deltas = torch.full((2, 4), 50.0)       # nor the background ROI's
        deltas[0] = wanted + 1.0
    preds = _preds([[0, *roi], [0, 50, 50, 60, 60]], deltas=deltas)
    loss = _criterion().compute_losses(preds, [_target([gt], [2])])["roi_box_loss"]
    assert loss.item() == pytest.approx(4 * 0.5, rel=1e-5)   # smooth L1 at distance beta = 1, four coordinates


def test_rois_are_matched_to_the_targets_of_their_own_image():
    gt = [[4, 4, 14, 14]], [[4, 4, 14, 14]]
    logits = torch.full((2, C + 1), -20.0)
    logits[0, 1], logits[1, 0] = 20.0, 20.0     # image 1's ROI is listed first
    preds = _preds([[1, 4, 4, 14, 14], [0, 4, 4, 14, 14]], logits)
    losses = _criterion().compute_losses(preds, [_target(gt[0], [0]), _target(gt[1], [1])])
    assert losses["roi_cls_loss"].item() == pytest.approx(0.0, abs=1e-5)


def _half_mask():
    """An object filling the top half of the box (2, 2, 6, 6) of an 8x8 image, and that mask seen by a 4x4 ROI grid."""
    mask = torch.zeros(1, 8, 8)
    mask[0, 2:4, 2:6] = 1.0
    grid = torch.zeros(4, 4)
    grid[:2] = 1.0
    return mask, grid


@pytest.mark.parametrize("channels", [1, C])
def test_mask_loss_compares_the_matched_class_channel_with_the_mask_inside_the_roi(channels):
    mask, grid = _half_mask()
    target = [_target([[2, 2, 6, 6]], [1], mask)]
    logit = torch.randn(4, 4, generator=torch.Generator().manual_seed(0))
    masks = torch.full((1, channels, 4, 4), 30.0)
    masks[0, 1 if channels > 1 else 0] = logit
    preds = _preds([[0, 2, 2, 6, 6]], masks=masks)

    loss = _criterion(mask_loss_weight=2.0).compute_losses(preds, target)["roi_mask_loss"]
    assert loss.item() == pytest.approx(2 * F.binary_cross_entropy_with_logits(logit, grid).item(), rel=1e-5)

    masks[0, 1 if channels > 1 else 0] = 40.0 * (2 * grid - 1)     # a perfect prediction
    assert _criterion().compute_losses(preds, target)["roi_mask_loss"].item() == pytest.approx(0.0, abs=1e-6)


def test_mask_loss_skips_images_without_masks():
    mask, grid = _half_mask()
    masks = torch.zeros(2, C, 4, 4, requires_grad=True)
    preds = _preds([[0, 2, 2, 6, 6], [1, 2, 2, 6, 6]], masks=masks)
    targets = [_target([[2, 2, 6, 6]], [1]), _target([[2, 2, 6, 6]], [1], mask)]

    loss = _criterion().compute_losses(preds, targets)["roi_mask_loss"]
    loss.backward()
    assert loss.item() == pytest.approx(math.log(2), rel=1e-5)
    assert masks.grad[0].abs().sum() == 0 and masks.grad[1, 1].abs().sum() > 0

    no_masks = _criterion().compute_losses(preds, [_target([[2, 2, 6, 6]], [1])] * 2)["roi_mask_loss"]
    assert no_masks.item() == 0.0


@pytest.mark.parametrize("rois, boxes, labels", [
    ([], [[2, 2, 6, 6]], [1]),                 # no ROI at all
    ([[0, 2, 2, 6, 6]], [], []),               # an image without objects
])
def test_degenerate_batches_give_finite_losses_connected_to_every_output(rois, boxes, labels):
    R = len(rois)
    logits, deltas = torch.zeros(R, C + 1, requires_grad=True), torch.zeros(R, 4, requires_grad=True)
    masks = torch.zeros(R, C, 4, 4, requires_grad=True)
    losses = _criterion().compute_losses(_preds(rois, logits, deltas, masks), [_target(boxes, labels)])
    assert losses["roi_box_loss"].item() == losses["roi_mask_loss"].item() == 0.0
    assert losses["roi_cls_loss"].item() == pytest.approx(math.log(C + 1) if R else 0.0)
    sum(losses.values()).backward()
    # a missing gradient would break DDP
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (logits, deltas, masks))


def test_rpn_losses_are_zero_but_differentiable_when_nothing_is_sampled():
    objectness, deltas = torch.zeros(1, 2, requires_grad=True), torch.zeros(1, 2, 4, requires_grad=True)
    rpn = FeatureMaps(extra={keys.OBJECTNESS_LOGITS: objectness, keys.BBOX_DELTAS: deltas,
                             keys.ANCHORS: torch.tensor([[0.0, 0, 8, 8], [8.0, 8, 16, 16]])})
    criterion = _criterion(rpn_sampler=ComponentRef("rpn_balanced_sampler", {"batch_size": 0}))
    losses = criterion._rpn_losses(rpn, [_target([], [])])
    sum(losses.values()).backward()
    assert losses["rpn_objectness_loss"].item() == losses["rpn_box_loss"].item() == 0.0
    assert objectness.grad is not None and deltas.grad is not None


def test_foreground_ratio_metric():
    logits = torch.eye(C + 1)[[0, 3, 3, 1]]
    metrics = _criterion().compute_metrics(_preds([[0, 0, 0, 1, 1]] * 4, logits), None)
    assert metrics == {"pred_fg_ratio": 0.5}
    assert _criterion().compute_metrics(HeadOutput(), None) == {}


def test_malformed_predictions_are_rejected():
    criterion = _criterion()
    rois = [[0, 0, 0, 4, 4]]
    criterion.validate_predictions(_preds(rois))
    with pytest.raises(ValueError, match="requires fields"):
        criterion.validate_predictions(HeadOutput(logits=torch.zeros(1, C + 1)))
    with pytest.raises(ValueError, match=keys.ROI_BOXES):
        criterion.validate_predictions(HeadOutput(logits=torch.zeros(1, C + 1), values=torch.zeros(1, 4)))
    with pytest.raises(ValueError, match="Box deltas"):
        criterion.validate_predictions(_preds(rois, deltas=torch.zeros(1, 8)))
    with pytest.raises(ValueError, match="Mask predictions"):
        criterion.validate_predictions(_preds(rois, masks=torch.zeros(1, 2, 4, 4)))
    with pytest.raises(ValueError, match="logits and values"):
        criterion.compute_losses(HeadOutput(extra={keys.ROI_BOXES: torch.zeros(0, 5)}), [])
