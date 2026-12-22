from dataclasses import dataclass, field

import pytest

from optastra import get_component_parameters
from optastra.backbones import Backbone
from optastra.core.component_ref import ComponentRef, ComponentRefConfigMixin, _serialize_config, component_field
from optastra.core.factory import Factory, list_all_registered_components, list_all_registered_families
from optastra.core.registry import FamilyRegistry
from optastra.data.collate import CollateFn
from optastra.decoders import Decoder
from optastra.heads import Head
from optastra.necks import Neck
from optastra.nn.features import FeatureSpec
from optastra.proposal_generators import ProposalGenerator
from optastra.region_extractors import RegionExtractor


class _Widget(Factory["_Widget"]):
    _registry = FamilyRegistry("unit_test_widget")


@dataclass
class _WidgetConfig:
    sizes: list[int] = field(default_factory=lambda: [1, 2])
    nested: dict = field(default_factory=lambda: {"a": [1]})


@_Widget.register(config=_WidgetConfig())
def widget(cfg):
    return cfg


@_Widget.register
def configless_widget():
    return "built"


for _name, _cfg in {"widget_small": _WidgetConfig(sizes=[1]), "widget_big": _WidgetConfig(sizes=[8])}.items():
    _Widget.register(widget, config=_cfg, name=_name)


def test_register_with_name_in_a_loop():
    assert _Widget.list_all(filter="widget_") == ["widget_big", "widget_small"]
    assert _Widget.create("widget_big").sizes == [8]


def test_created_config_is_a_deep_copy_of_the_default():
    cfg = _Widget.create("widget")
    cfg.sizes.append(3)
    cfg.nested["a"].append(2)

    fresh = _Widget.create("widget")
    assert fresh.sizes == [1, 2]
    assert fresh.nested == {"a": [1]}


def test_get_default_config_returns_a_copy():
    _Widget.get_default_config("widget").sizes.clear()
    assert _Widget.get_default_config("widget").sizes == [1, 2]


def test_configless_component_builds_without_cfg_and_rejects_overrides():
    assert _Widget.create("configless_widget") == "built"
    assert _Widget.get_default_config("configless_widget") is None
    assert get_component_parameters("configless_widget", family="unit_test_widget") == {}
    with pytest.raises(TypeError, match="takes no overrides"):
        _Widget.create("configless_widget", size=3)


def test_describe_configless(capsys):
    _Widget.describe("configless_widget")
    assert "(no config)" in capsys.readouterr().out


def test_backbone_factory_functions_are_not_injected_into_package_exports():
    import optastra.backbones as backbones
    import optastra.backbones.resnet as resnet

    assert "resnet50" not in resnet.__all__
    assert "ResNetConfig" in backbones.__all__
    assert Backbone.create("resnet18") is not None


# ---- package-wide helpers ----------------------------------------------------

def test_list_all_registered_components_filters():
    assert "resnet18" in list_all_registered_components()["backbone"]
    assert list_all_registered_components(family="neck", filter="^fpn$") == {"neck": ["fpn"]}
    assert list_all_registered_components(family="nope") == {}
    found = list_all_registered_components(filter="^resnet18$")
    assert found == {"backbone": ["resnet18"]}              # families without a hit are left out
    assert set(list_all_registered_families()) >= {"backbone", "neck", "head", "task", "algorithm", "optimizer"}


def test_get_component_parameters():
    assert get_component_parameters("fpn")["out_channels"] == 256
    assert get_component_parameters("fpn", family="neck") == get_component_parameters("fpn")
    assert get_component_parameters("dense", family="collate") == {}     # no config
    with pytest.raises(ValueError, match="Family 'nope'"):
        get_component_parameters("fpn", family="nope")
    with pytest.raises(ValueError, match="not registered in any family"):
        get_component_parameters("nope")


def test_registry_reports_the_defining_module():
    assert Backbone._registry.get_module("resnet18") == "resnet"
    assert "resnet18" in Backbone.list_all(module="resnet") and "vgg16" not in Backbone.list_all(module="resnet")
    assert Backbone.list_all(filter="resnet(") == []        # an invalid regex is taken literally


def test_describe_prints_defaults_and_describe_instance_the_actual_values(capsys):
    Neck.describe("fpn")
    assert "out_channels: int = 256" in capsys.readouterr().out
    Neck.create("fpn", FeatureSpec(channels={"C3": 4}, strides={"C3": 8}), out_channels=16).describe_instance()
    assert "out_channels: int = 16" in capsys.readouterr().out


def test_one_family_name_cannot_have_two_factories():
    with pytest.raises(ValueError, match="already registered by Backbone"):
        class Impostor(Factory):
            _registry = FamilyRegistry("backbone")


def test_spec_factories_take_a_feature_spec():
    with pytest.raises(TypeError, match="FeatureSpec"):
        Neck.create("fpn", {"C3": 4})


@pytest.mark.parametrize("family, args", [
    (Backbone, ()), (Neck, (FeatureSpec(embed_dim=1),)), (Decoder, (FeatureSpec(embed_dim=1),)),
    (ProposalGenerator, (FeatureSpec(embed_dim=1),)), (RegionExtractor, (FeatureSpec(embed_dim=1),)),
])
def test_components_without_out_spec_are_rejected_by_name(family, args):
    class Forgetful(family):
        pass

    name = f"forgetful_{family.__name__}"
    family.register(lambda *a: Forgetful(), name=name)
    try:
        with pytest.raises(ValueError, match="Forgetful must .*out_spec"):
            family.create(name, *args)
        with pytest.raises(NotImplementedError):
            Forgetful().forward(*[None] * (2 if family is RegionExtractor else 1))
    finally:
        del family._registry._components[name]


def test_component_refs_work_in_frozen_configs_and_expand_for_display():
    @dataclass(frozen=True)
    class Cfg(ComponentRefConfigMixin):
        neck: ComponentRef = component_field(Neck, default_name="fpn", default_overrides={"out_channels": 8})
        collate: ComponentRef = component_field(CollateFn, default_name="dense")
        head: ComponentRef | None = component_field(Head, optional=True)

    cfg = Cfg(neck=("fpn", {"out_channels": 32}))
    assert cfg.neck == ComponentRef("fpn", {"out_channels": 32}) and cfg.head is None
    shown = _serialize_config(cfg)
    assert shown["neck"] == {"name": "fpn", "out_channels": 32, "in_features": []}
    assert shown["collate"] == {"name": "dense"} and shown["head"] is None
    assert _serialize_config([ComponentRef("x", {"cls": Cfg})]) == [{"name": "x", "cls": "Cfg"}]
