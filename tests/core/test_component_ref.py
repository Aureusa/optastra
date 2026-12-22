"""One notation for naming a component, everywhere: name + the options that differ from its preset."""
import dataclasses
from dataclasses import dataclass, field

import pytest
import torch.nn as nn
import yaml

import optastra
from optastra import Algorithm, Architecture, Backbone, ComponentRef, Head, Neck, Optimizer, Scheduler, Task, Transform
from optastra.core.component_ref import coerce_to_ref, config_from_plain, config_to_plain, merge_ref
from optastra.core.factory import FACTORIES
from optastra.nn.features import FeatureSpec
from optastra.transforms import Compose

SPEC = FeatureSpec(channels={"C3": 8, "C4": 16, "C5": 32}, strides={"C3": 8, "C4": 16, "C5": 32})


# --- the accepted forms ------------------------------------------------------------------

@pytest.mark.parametrize("value", [
    ("fpn", {"out_channels": 64}),
    ["fpn", {"out_channels": 64}],                               # a tuple after a trip through YAML / JSON
    {"name": "fpn", "out_channels": 64},
    {"name": "fpn", "overrides": {"out_channels": 64}},
    ComponentRef("fpn", {"out_channels": 64}),
])
def test_every_form_means_the_same(value):
    assert coerce_to_ref(value) == ComponentRef("fpn", {"out_channels": 64})


def test_short_forms():
    assert coerce_to_ref("fpn") == coerce_to_ref({"name": "fpn", "overrides": None}) == ComponentRef("fpn")
    assert coerce_to_ref({"out_channels": 64}) == ComponentRef("", {"out_channels": 64})   # name: that of the preset
    assert coerce_to_ref(None) is None


def test_the_input_is_not_shared_or_changed():
    options = {"name": "fpn", "out_channels": 64}
    coerce_to_ref(options).overrides["out_channels"] = 1
    assert options == {"name": "fpn", "out_channels": 64}


@pytest.mark.parametrize("value, message", [
    (3, "Cannot interpret 3"),
    (("fpn", 3), "Cannot interpret"),
    (["fpn"], "Cannot interpret"),
    ({"name": 3}, "Cannot interpret"),
    ({"name": "fpn", "overrides": {"out_channels": 1}, "out_channels": 2}, "'out_channels'.*twice"),
])
def test_unusable_values_are_reported(value, message):
    with pytest.raises(TypeError, match=message):
        coerce_to_ref(value)


def test_no_option_is_called_name_or_overrides():
    """Those two keys are reserved by the flat form {"name": ..., option: value}."""
    for family in FACTORIES.values():
        for name in family.list_all():
            cfg = family.get_default_config(name)
            assert not dataclasses.is_dataclass(cfg) or not {"name", "overrides"} & {f.name for f in dataclasses.fields(cfg)}, name


# --- overrides land on top of the preset ---------------------------------------------------

def test_options_of_the_same_part_are_merged():
    preset = ComponentRef("roi_align", {"stages": ("P2",), "output_size": 7})
    expected = ComponentRef("roi_align", {"stages": ("P2",), "output_size": 14})
    assert merge_ref(preset, {"output_size": 14}) == expected
    assert merge_ref(preset, ("roi_align", {"output_size": 14})) == expected
    assert preset.overrides["output_size"] == 7
    assert merge_ref(preset, "roi_align") == preset


def test_another_part_replaces_the_preset():
    preset = ComponentRef("roi_align", {"output_size": 7})
    assert merge_ref(preset, "roi_pool") == ComponentRef("roi_pool")
    assert merge_ref(preset, None) is None
    assert merge_ref(None, "fpn") == ComponentRef("fpn")
    with pytest.raises(TypeError, match="needs a 'name'"):
        merge_ref(None, {"out_channels": 64})


def test_nested_parts_are_merged_too():
    preset = ComponentRef("a", {"part": ComponentRef("b", {"x": 1, "y": 2}), "z": 3})
    assert merge_ref(preset, {"part": {"y": 5}}) == ComponentRef("a", {"part": ComponentRef("b", {"x": 1, "y": 5}), "z": 3})


def test_a_model_preset_keeps_what_was_not_overridden():
    default = Architecture.get_default_config("faster_rcnn_r18_fpn").region_extractor.overrides
    model = Architecture.create("faster_rcnn_r18_fpn", region_extractor={"output_size": 14})
    assert model.region_extractor.output_size == 14
    assert model.cfg.region_extractor == ComponentRef("roi_align", {**default, "output_size": 14})
    assert Architecture.get_default_config("faster_rcnn_r18_fpn").region_extractor.overrides == default


def test_parts_of_a_config_without_the_mixin_accept_every_form():
    task = Task.create("detection_task", criterion={"roi_sampler": {"batch_size": 7}})
    assert task.criterion.roi_sampler.cfg.batch_size == 7


# --- building ------------------------------------------------------------------------------

def test_create_accepts_a_ref_in_every_form():
    for ref in (ComponentRef("fpn", {"out_channels": 64}), {"name": "fpn", "out_channels": 64}, ("fpn", {"out_channels": 64})):
        assert Neck.create(ref, SPEC).cfg.out_channels == 64
    assert Neck.create({"name": "fpn", "out_channels": 64}, SPEC, out_channels=32).cfg.out_channels == 32
    assert Transform.create({"name": "random_hflip", "p": 0.25}).cfg.p == 0.25
    model = nn.Linear(2, 2)
    optimizer = Optimizer.create({"name": "sgd", "lr": 0.5, "lr_multipliers": {"weight": 0.1}}, model)
    assert sorted(g["lr"] for g in optimizer.param_groups) == [0.05, 0.5]
    assert Scheduler.create({"name": "warmup_cosine", "total_steps": 7, "warmup_steps": 2}, optimizer) is not None


def test_backbone_weights_can_come_from_a_ref():
    source = Backbone.create("resnet18", in_channels=1)
    copy = Backbone.create({"name": "resnet18", "in_channels": 1, "weights": source.state_dict()})
    assert all((a == b).all() for a, b in zip(source.state_dict().values(), copy.state_dict().values()))


def test_a_component_knows_what_it_was_built_from():
    algo = Algorithm.create("byol", backbone={"name": "resnet18", "in_channels": 1})
    assert algo.component_ref == ComponentRef("byol", {"backbone": ComponentRef("resnet18", {"in_channels": 1})})
    plain = yaml.safe_load(yaml.safe_dump(config_to_plain(algo.component_ref)))
    again = Algorithm.create(config_from_plain(plain))
    assert again.cfg == algo.cfg and again.component_ref == algo.component_ref
    assert Backbone.create("resnet18", weights=None).component_ref == ComponentRef("resnet18")
    assert Neck.create("fpn", SPEC, out_channels=8).component_ref == ComponentRef("fpn", {"out_channels": 8})


def test_the_recorded_ref_is_a_snapshot():
    layers = [1, 1, 1, 1]
    backbone = Backbone.create("resnet18", layers=layers)
    layers.append(9)
    assert backbone.component_ref.overrides == {"layers": [1, 1, 1, 1]}


def test_compose_accepts_refs():
    built = Compose(["random_hflip", {"name": "random_hflip", "p": 0.25}, Transform.create("to_float")])
    assert [type(t).__name__ for t in built.transforms][:2] == ["RandomHFlip"] * 2 and built.transforms[1].cfg.p == 0.25


# --- mistakes ------------------------------------------------------------------------------

def test_misspelled_names_and_options_are_explained():
    with pytest.raises(ValueError, match="backbone 'resnet_18' is not registered. Did you mean 'resnet18'"):
        Backbone.create("resnet_18")
    with pytest.raises(ValueError, match=r"backbone 'qqqq' is not registered. Backbone.list_all\(\)"):
        Backbone.create("qqqq")
    with pytest.raises(TypeError, match="'fpn' has no option 'out_chanels'. Did you mean 'out_channels'"):
        Neck.create("fpn", SPEC, out_chanels=3)
    with pytest.raises(TypeError, match="'fpn' has no option 'zzz'. Its options: .*out_channels"):
        Neck.create("fpn", SPEC, zzz=3)
    with pytest.raises(ValueError, match="neck needs a 'name'"):
        Neck.create({"out_channels": 3}, SPEC)


def test_an_option_the_model_sets_itself_is_explained():
    with pytest.raises(TypeError, match="'num_classes'.*set.*itself"):
        Architecture.create("faster_rcnn_r18_fpn", roi_box_head={"num_classes": 3})


# --- the whole model as one ref -------------------------------------------------------------

def _sequential(**kwargs):
    return Architecture.create(
        "sequential", backbone={"name": "resnet18", "in_channels": 1}, necks=["global_avg_pool"],
        head={"name": "vanilla_regression_head", "num_outputs": 2}, **kwargs)


def test_a_sequential_model_is_a_registered_architecture():
    model = _sequential()
    assert model.backbone.cfg.in_channels == 1 and model.head.cfg.num_outputs == 2 and len(model) == 3
    plain = yaml.safe_load(yaml.safe_dump(config_to_plain(model.component_ref)))
    again = Architecture.create(config_from_plain(plain))
    assert again.component_ref == model.component_ref
    assert {k: v.shape for k, v in again.state_dict().items()} == {k: v.shape for k, v in model.state_dict().items()}
    assert optastra.build_sequential_model(**model.component_ref.overrides).component_ref == model.component_ref


@pytest.mark.parametrize("necks", ["global_avg_pool", {"name": "global_avg_pool"}, ("global_avg_pool", {}), ComponentRef("global_avg_pool")])
def test_one_neck_needs_no_list(necks):
    model = optastra.build_sequential_model("resnet18", necks, "vanilla_regression_head")
    assert len(model) == 3


def test_a_sequential_model_needs_a_backbone_and_a_head():
    with pytest.raises(ValueError, match="backbone needs a 'name'"):
        Architecture.create("sequential", head="vanilla_regression_head")
    with pytest.raises(ValueError, match="head needs a 'name'"):
        Architecture.create("sequential", backbone="resnet18", necks=["global_avg_pool"])


def test_resolve_config_shows_every_option_with_the_overrides_applied():
    shown = ComponentRef("faster_rcnn_r18_fpn", {
        "region_extractor": {"output_size": 14}, "backbone": {"name": "resnet18", "weights": "w.pt"},
    }).resolve_config(Architecture)
    assert shown["region_extractor"]["output_size"] == 14 and shown["region_extractor"]["stages"]
    assert shown["backbone"]["weights"] == "w.pt" and shown["backbone"]["in_channels"] == 3
    assert ComponentRef("sgd", {"lr_multipliers": {"a": 1}}).resolve_config(Optimizer)["lr_multipliers"] == {"a": 1}
