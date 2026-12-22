import pytest
import torch

from optastra.architectures import Architecture
from optastra.architectures.base import resolve_image_sizes
from optastra.architectures.faster_rcnn import FasterRCNN
from optastra.nn.features import FeatureMaps
from optastra.tasks import Task


@pytest.mark.parametrize("name, parts", [
    ("fast_rcnn_r18_fpn", ["Backbone) ResNet", "Neck) FPN", "Region Extractor) ROIAlign", "ROI Head) ROIBoxHead"]),
    ("faster_rcnn_r18_fpn", ["Backbone) ResNet", "Neck) FPN", "Proposal Generator) RPN", "ROI Head) ROIBoxHead"]),
    ("mask_rcnn_r18_fpn", ["Proposal Generator) RPN", "Mask Region Extractor) ROIAlign", "Mask Head) MaskRCNNHead"]),
    ("mask_rcnn_r18_c5", ["Backbone) ResNet", "Mask Head) MaskRCNNHead"]),
])
def test_info_lists_every_part(name, parts):
    info = Architecture.create(name).info()
    assert all(part in info for part in parts), info
    assert ("(Neck)" in info) == name.endswith("fpn")


def test_image_sizes_accept_a_tensor_and_must_match_the_batch():
    images = torch.zeros(2, 3, 8, 8)
    assert resolve_image_sizes(images, torch.tensor([[8, 6], [4, 8]])) == [(8, 6), (4, 8)]
    with pytest.raises(ValueError, match="1 image sizes for a batch of 2"):
        resolve_image_sizes(images, [(8, 8)])


def test_missing_proposals_are_reported():
    with pytest.raises(ValueError, match="requires proposal boxes"):
        FasterRCNN._resolve_rois(None, FeatureMaps())
    with pytest.raises(NotImplementedError):
        class Empty(Architecture): ...
        Empty()(None)


def test_fast_rcnn_without_a_neck_pools_from_the_backbone():
    model = Architecture.create("fast_rcnn_r18_fpn", neck=None, region_extractor=("roi_align", {"stage": "C5", "stages": ()})).eval()
    out = model(torch.randn(1, 3, 64, 64), rois=torch.tensor([[0.0, 0, 0, 32, 32]]))
    assert out.logits.shape == (1, 6) and out.values.shape == (1, 4)


def test_mask_rcnn_trains_and_predicts_through_the_detection_task():
    torch.manual_seed(0)
    model = Architecture.create("mask_rcnn_r18_fpn", num_classes=2)
    task = Task.create("detection_task", num_classes=2, postprocessor=("rcnn_postprocessor", {"score_thresh": 0.0}))
    mask = torch.zeros(1, 64, 64, dtype=torch.uint8)
    mask[0, 8:40, 8:40] = 1
    batch = {"inputs": torch.randn(2, 3, 64, 64), "image_sizes": [(64, 64), (48, 40)],
             "targets": [{"boxes": torch.tensor([[8.0, 8, 40, 40]]), "labels": torch.tensor([1]), "masks": mask}] * 2}
    out = task.run_step(model, batch, "train")
    out.loss.backward()
    assert set(out.losses) == {"roi_cls_loss", "roi_box_loss", "rpn_objectness_loss", "rpn_box_loss", "roi_mask_loss"}
    assert out.losses["roi_mask_loss"].item() > 0
    assert all(p.grad is not None for p in model.mask_head.parameters())

    out = task.run_step(model.eval(), {k: v for k, v in batch.items() if k != "targets"}, "predict")
    assert out.loss is None and len(out.predictions) == 2
    for sample, (h, w) in zip(out.predictions, batch["image_sizes"]):
        assert len(sample.target["boxes"]) > 0
        assert sample.target["masks"].shape == (len(sample.target["boxes"]), h, w) and sample.target["masks"].dtype == torch.bool
