"""Components refuse an impossible wiring when they are built, and say why."""
import pytest
import torch

from optastra import Backbone, Head, Neck, ProposalGenerator, RegionExtractor
from optastra.backbones import weights
from optastra.data.collate import CollateFn
from optastra.data.sample import Sample
from optastra.nn.features import FeatureMaps, FeatureSpec
from optastra.optim import Optimizer

PYRAMID = FeatureSpec(channels={"P2": 4, "P3": 4, "P5": 4, "X": 8}, strides={"P2": 4, "P3": 8, "P5": 32, "X": 16})


@pytest.mark.parametrize("build, message", [
    (lambda: Backbone.create("resnet18", block="nope"), "Unknown ResNet block"),
    (lambda: Backbone.create("alexnet", channels=(8, 8)), "exactly 5"),
    (lambda: Neck.create("global_avg_pool", PYRAMID, pool_type="nope"), "pool_type"),
    (lambda: Neck.create("fpn", FeatureSpec(channels={"C3": 4, "C4": 4}, strides={"C3": 8})), r"missing strides for \['C4'\]"),
    (lambda: Neck.create("fpn", PYRAMID, in_features=("C9",)), "C9"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID, in_features=("P9",)), "P9"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID), "same channel count"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID, in_features=("P2",), num_anchors=7), "num_anchors"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID, in_features=("P2",), box_dim=5), "box_dim"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID, in_features=("P2",), conv_dims=(0,)), "must be > 0"),
    (lambda: ProposalGenerator.create("rpn", PYRAMID, in_features=("P2",), conv_dims=(4, 0)), "must be > 0"),
    (lambda: RegionExtractor.create("roi_align", PYRAMID, stage="P9"), "P9"),
    (lambda: RegionExtractor.create("roi_align", PYRAMID, stages=("P2", "X")), "equal channel counts"),
    (lambda: RegionExtractor.create("roi_align", PYRAMID, stages=("P2", "P5")), "double from level to level"),
    (lambda: RegionExtractor.create("roi_align", PYRAMID, stages=("P2", "P3"), spatial_scale=0.5), "single-level"),
    (lambda: RegionExtractor.create("roi_align", PYRAMID, stages=("P2", "P3"), stage="P2"), "not both"),
])
def test_impossible_configurations(build, message):
    with pytest.raises(ValueError, match=message):
        build()


def test_roi_align_checks_its_inputs():
    pool = RegionExtractor.create("roi_align", PYRAMID, stage="P2", output_size=2)
    maps = {"P2": torch.zeros(1, 4, 8, 8)}
    with pytest.raises(ValueError, match="required stage 'P2'"):
        pool(FeatureMaps(), torch.zeros(1, 5))
    with pytest.raises(ValueError, match="shape"):
        pool(FeatureMaps(feature_maps={"P2": torch.zeros(4, 8, 8)}), torch.zeros(1, 5))
    with pytest.raises(ValueError, match="num_rois, 5"):
        pool(FeatureMaps(feature_maps=maps), torch.zeros(1, 4))
    assert pool(FeatureMaps(feature_maps=maps), torch.zeros(0, 5)).pooled.shape == (0, 4)


@pytest.mark.parametrize("head", ["vanilla_classification_head", "vanilla_regression_head"])
def test_mlp_heads_ask_for_a_pooling_neck(head):
    with pytest.raises(ValueError, match="pooling neck"):
        Head.create(head, FeatureSpec(embed_dim=4))(FeatureMaps(feature_maps={"C5": torch.zeros(1, 4, 2, 2)}))


def test_unregistered_optimizer_and_family_base_forward():
    with pytest.raises(ValueError, match="optimizer 'nope' is not registered"):
        Optimizer.create("nope", torch.nn.Linear(1, 1))
    with pytest.raises(NotImplementedError):
        Head.forward(None, None)


def test_collates():
    samples = [Sample(image=torch.full((1, 2, 2), float(i)), target={"y": torch.tensor(i)}) for i in range(2)]
    batch = CollateFn.create("default_collate")(samples)
    assert batch["inputs"][:, 0, 0, 0].tolist() == [0, 1] and batch["targets"]["y"].tolist() == [0, 1]


def test_weight_file_problems_are_reported(tmp_path):
    with pytest.raises(ValueError, match="Expected a state_dict"):
        weights.read_state_dict({"epoch": 3})
    path = tmp_path / "w.pt"
    torch.save({"encoder.x": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match=r"\['encoder.'\]"):
        weights.export_backbone(path, tmp_path / "out.pt")
    with pytest.raises(ValueError, match="No keys start with 'nope.'"):
        weights.export_backbone(path, tmp_path / "out.pt", prefix="nope.")
    assert weights.export_backbone(path, tmp_path / "sub" / "out.pt", prefix="encoder.").keys() == {"x"}
