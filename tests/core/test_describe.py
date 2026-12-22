from optastra import Architecture, ComponentRef, Task


def test_resolve_config_expands_nested_components():
    architecture = ComponentRef("mask_rcnn_r50_fpn", {
        "num_classes": 20, "backbone": ComponentRef("resnet50", {"stem_channels": 32}),
    }).resolve_config(Architecture)
    assert architecture["num_classes"] == 20
    assert architecture["backbone"]["name"] == "resnet50" and architecture["backbone"]["stem_channels"] == 32
    assert "layers" in architecture["backbone"]
    assert architecture["neck"]["name"] == "fpn"
    assert architecture["proposal_generator"]["name"] == "rpn"
    assert architecture["roi_box_head"]["name"] == "roi_box_head" and architecture["roi_box_head"]["num_classes"] == 80
    assert architecture["mask_head"]["name"] == "mask_rcnn_head"

    task = ComponentRef("detection_task", {"num_classes": 2}).resolve_config(Task)
    assert task["num_classes"] == 2
    assert task["criterion"]["name"] == "rcnn_criterion" and task["criterion"]["num_classes"] == 80
    assert task["postprocessor"]["name"] == "rcnn_postprocessor" and "bbox_reg_weights" in task["postprocessor"]
