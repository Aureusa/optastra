import pytest
import torch

from optastra.detection import DetectionCriterion, Matcher, Postprocessor, Sampler, keys
from optastra.detection.postprocessing.rcnn_postprocessor import paste_masks_in_image
from optastra.nn.features import HeadOutput


def test_low_quality_matches_give_every_reachable_gt_one_positive():
    proposals = torch.tensor([[0.0, 0, 10, 10], [0.0, 0, 10, 4], [50.0, 50, 60, 60]])
    gt = torch.tensor([[0.0, 0, 10, 10], [0.0, 0, 10, 1], [90.0, 90, 95, 95]])   # the last one overlaps nothing
    labels = torch.tensor([4, 5, 6])

    on, matched = Matcher.create("iou_matcher").match(proposals, gt, labels, background_label=9)
    assert on.tolist() == [4, 5, 9] and matched[:2].tolist() == [0, 1]
    off, _ = Matcher.create("iou_matcher", allow_low_quality_matches=False).match(proposals, gt, labels, background_label=9)
    assert off.tolist() == [4, 9, 9]
    far, _ = Matcher.create("iou_matcher").match(proposals, gt[2:], labels[2:], background_label=9)
    assert far.tolist() == [9, 9, 9]


def test_rpn_matcher_ignores_anchors_between_the_thresholds():
    proposals = torch.tensor([[0.0, 0, 10, 10], [0.0, 0, 10, 5], [0.0, 0, 10, 1]])   # IoU 1, 0.5, 0.1
    labels, _ = Matcher.create("rpn_iou_matcher").match(
        proposals, torch.tensor([[0.0, 0, 10, 10]]), torch.tensor([1]), background_label=0)
    assert labels.tolist() == [1, -1, 0]


def test_paste_masks_clips_boxes_that_leave_the_image():
    masks = paste_masks_in_image(
        torch.ones(3, 2, 2), torch.tensor([[-2.0, -2, 2, 2], [3.0, 3, 9, 9], [10.0, 10, 14, 14]]), (4, 4))
    expected = torch.zeros(3, 4, 4)
    expected[0, :2, :2] = 1
    expected[1, 3:, 3:] = 1
    assert torch.equal(masks, expected)       # the third box is entirely outside


def _preds(R=1, C=2, **kw):
    fields = {"logits": torch.zeros(R, C + 1), "values": torch.zeros(R, 4),
              "extra": {keys.ROI_BOXES: torch.tensor([[0.0, 0, 0, 4, 4]] * R), keys.IMAGE_SIZES: [(4, 4)]}}
    return HeadOutput(**{**fields, **kw})


def test_rcnn_postprocessor_input_checks():
    post = Postprocessor.create("rcnn_postprocessor")
    assert post.process(HeadOutput(), num_classes=2) == []
    with pytest.raises(ValueError, match=keys.IMAGE_SIZES):
        post.process(_preds(extra={}), num_classes=2)
    with pytest.raises(ValueError, match="class logits"):
        post.process(_preds(), num_classes=5)
    with pytest.raises(ValueError, match="box deltas"):
        post.process(_preds(values=torch.zeros(1, 6)), num_classes=2)


@pytest.mark.parametrize("channels", [1, 2])
def test_soft_masks_are_kept_when_there_is_no_threshold(channels):
    logits = torch.tensor([[0.0, 9.0, 0.0]])            # class 1
    masks = torch.full((1, channels, 2, 2), 7.0)
    masks[0, -1] = 0.0                                  # probability 0.5 in the detected class's channel
    out = Postprocessor.create("rcnn_postprocessor", mask_threshold=None).process(_preds(logits=logits, masks=masks), 2)
    assert out[0].target["labels"].tolist() == [1]
    assert torch.allclose(out[0].target["masks"], torch.full((1, 4, 4), 0.5))


def test_set_prediction_parts_need_image_sizes():
    preds = HeadOutput(logits=torch.zeros(2, 1, 3), boxes=torch.full((2, 1, 4), 0.5))
    targets = [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0)}] * 2
    criterion = DetectionCriterion.create("detr_criterion", num_classes=2)
    with pytest.raises(ValueError, match="image_sizes"):
        criterion.compute_losses(preds, targets)
    with pytest.raises(ValueError, match="image_sizes"):
        Postprocessor.create("detr_postprocessor").process(preds, 2)
    preds.extra[keys.IMAGE_SIZES] = [(8, 8)]
    with pytest.raises(ValueError, match="1 image sizes for a batch of 2"):
        criterion.compute_losses(preds, targets)


def test_set_prediction_parts_accept_image_sizes_as_a_tensor():
    preds = HeadOutput(logits=torch.tensor([[[9.0, 0.0, 0.0]]]), boxes=torch.tensor([[[0.5, 0.5, 0.5, 1.0]]]),
                       extra={keys.IMAGE_SIZES: torch.tensor([[10, 20]])})     # h=10, w=20
    boxes = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
    out = Postprocessor.create("detr_postprocessor").process(preds, 2)
    assert torch.allclose(out[0].target["boxes"], boxes)
    losses = DetectionCriterion.create("detr_criterion", num_classes=2).compute_losses(
        preds, [{"boxes": boxes, "labels": torch.tensor([0])}])
    assert losses["loss_bbox"].item() == pytest.approx(0, abs=1e-6)
    assert losses["loss_giou"].item() == pytest.approx(0, abs=1e-6)


def test_set_prediction_metrics_are_empty_without_targets():
    sizes = {keys.IMAGE_SIZES: [(8, 8)]}
    detr = DetectionCriterion.create("detr_criterion", num_classes=2)
    assert detr.compute_metrics(HeadOutput(logits=torch.zeros(1, 2, 3), boxes=torch.full((1, 2, 4), 0.5), extra=sizes),
                                [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0)}]) == {}
    points = DetectionCriterion.create("point_set_criterion")
    assert points.compute_metrics(HeadOutput(scores=torch.zeros(1, 2), extra={**sizes, keys.POINTS: torch.zeros(1, 2, 2)}),
                                  [{"points": torch.zeros(0, 2)}]) == {}


@pytest.mark.parametrize("call", [
    lambda: Matcher().match(None, None, None, background_label=0),
    lambda: Sampler().sample(None),
    lambda: Postprocessor().process(None, 1),
    lambda: DetectionCriterion().compute_losses(None, None),
])
def test_base_classes_are_abstract(call):
    with pytest.raises(NotImplementedError):
        call()
    assert DetectionCriterion().compute_metrics(None, None) == {}
