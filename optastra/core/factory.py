from __future__ import annotations
import copy
import difflib
from dataclasses import replace, fields, asdict
from typing import Any, ClassVar, Generic, TypeVar

from .component_ref import ComponentRef, coerce_to_ref, merge_ref
from .registry import FamilyRegistry

T = TypeVar("T")


FACTORIES: dict[str, type] = {}


def _suggest(word: str, known) -> str:
    match = difflib.get_close_matches(word, known, n=1)
    return f" Did you mean {match[0]!r}?" if match else ""


def _snapshot(value: Any) -> Any:
    """Copies the containers, so later changes to the caller's list or dict do
    not reach the result; the leaves (possibly a state_dict's tensors) are shared."""
    if isinstance(value, ComponentRef):
        return ComponentRef(value.name, _snapshot(value.overrides))
    if type(value) in (list, tuple):
        return type(value)(_snapshot(v) for v in value)
    if type(value) is dict:
        return {k: _snapshot(v) for k, v in value.items()}
    return value


class Factory(Generic[T]):
    """
    Shared create/describe/config/list machinery for any registry-backed
    component family with no upstream wiring (Backbone, Task, Algorithm).
    Subclasses only need to set `_registry` and, optionally, override
    `_post_create` to validate the built instance.

    Components are normally registered with a default config dataclass and
    built as `entrypoint(cfg)`. A component registered without a config is
    "configless": it is built as `entrypoint()` and accepts no overrides.

    `create` takes a name plus options, or anything `coerce_to_ref` understands.
    What it built is recorded on the result as `component_ref`: the name and the
    options that were given, which `create` turns into an equal component again.
    """

    _registry: ClassVar[FamilyRegistry]
    # Options that `create` of this family handles itself, next to the config's fields.
    _extra_options: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        registry = cls.__dict__.get("_registry")   # only if THIS class sets it
        if registry is None:
            return   # intermediate/abstract subclasses (e.g. SpecFactory itself) don't register
        if registry.family in FACTORIES and FACTORIES[registry.family] is not cls:
            raise ValueError(
                f"Family '{registry.family}' already registered by "
                f"{FACTORIES[registry.family].__name__}, cannot also register {cls.__name__}."
            )
        FACTORIES[registry.family] = cls

    @classmethod
    def _check_registered(cls, name: str) -> None:
        if not name:
            raise ValueError(f"The {cls._registry.family} needs a 'name'. {cls.__name__}.list_all() shows the choices.")
        if not cls._registry.is_registered(name):
            hint = _suggest(name, cls.list_all()) or f" {cls.__name__}.list_all() shows the choices."
            raise ValueError(f"{cls._registry.family} '{name}' is not registered.{hint}")

    @classmethod
    def _to_ref(cls, name: Any, overrides: dict) -> ComponentRef:
        """`create`'s arguments as one ref, independent of the caller's objects."""
        ref = coerce_to_ref(name) or ComponentRef("")
        cls._check_registered(ref.name)
        return _snapshot(ComponentRef(ref.name, {**ref.overrides, **overrides}))

    @classmethod
    def register(cls, fn=None, *, config: Any | None = None, name: str | None = None):
        """
        Register a component under this family's registry. Use directly on
        the family base class -- no need to import a registry module or a
        separate register_x function:

            @Transform.register
            def my_transform(): ...

            @Backbone.register(config=MyBackboneConfig())
            def my_backbone(cfg): ...

        `name` overrides the registry key (default: the function's __name__),
        which lets a table of variants be registered in a loop:

            for variant, cfg in my_configs.items():
                Backbone.register(MyBackbone, config=cfg, name=variant)
        """
        def decorator(inner_fn):
            return cls._registry.register(inner_fn, default_config=config, name=name)
        return decorator(fn) if fn is not None else decorator

    @classmethod
    def _configure(cls, name: Any, overrides: dict) -> tuple[ComponentRef, Any]:
        """The ref to record, and the registry default with its options applied.

        The config is a fresh deep copy: mutating a built component's cfg (e.g.
        `model.cfg.layers.append(...)`) can never leak back into the default.
        An option for a nested component is merged with the default's, see `merge_ref`."""
        ref = cls._to_ref(name, overrides)
        default = cls.get_default_config(ref.name)
        if default is None:
            if ref.overrides:
                raise TypeError(
                    f"{cls._registry.family} '{ref.name}' has no config, so it takes no overrides "
                    f"(got {sorted(ref.overrides)})."
                )
            return ref, None
        options = [f.name for f in fields(default)]
        merged = {}
        for key, value in ref.overrides.items():
            if key not in options:
                known = [*options, *cls._extra_options]
                hint = _suggest(key, known) or f" Its options: {', '.join(known)}."
                raise TypeError(f"{cls._registry.family} '{ref.name}' has no option '{key}'.{hint}")
            preset = getattr(default, key)
            if isinstance(preset, ComponentRef):
                merged[key] = merge_ref(preset, value)
                if value is not None:
                    ref.overrides[key] = ComponentRef(merged[key].name, coerce_to_ref(value).overrides)
            else:
                merged[key] = _snapshot(value)
        return ref, replace(default, **merged)

    @classmethod
    def _finish(cls, instance: T, ref: ComponentRef) -> T:
        instance = cls._post_create(instance)
        if hasattr(instance, "__dict__"):
            instance.component_ref = ref
        return instance

    @classmethod
    def create(cls, name: str | dict | ComponentRef, **overrides) -> T:
        ref, cfg = cls._configure(name, overrides)
        entrypoint = cls._registry.get_entrypoint(ref.name)
        return cls._finish(entrypoint(cfg) if cfg is not None else entrypoint(), ref)

    @classmethod
    def _post_create(cls, instance: T) -> T:
        """
        Optional hook for subclasses to validate the created instance.
        """
        return instance

    @classmethod
    def describe(cls, name: str) -> None:
        cfg = cls._registry.get_default_config(name)
        print(f"{name}:")
        if cfg is None:
            print("  (no config)")
            return
        for f in fields(cfg):
            print(f"  {f.name}: {f.type} = {getattr(cfg, f.name)!r}")

    def describe_instance(self) -> None:
        """
        Describe the current instance using its configuration.
        """
        if not hasattr(self, "cfg"):
            print("  (no config)")
            return
        for f in fields(self.cfg):
            print(f"  {f.name}: {f.type} = {getattr(self.cfg, f.name)!r}")

    def info(self) -> str:
        """One line naming the component and its configuration."""
        return f"{type(self).__name__}({getattr(self, 'cfg', '')})"

    @classmethod
    def get_default_config(cls, name: str) -> Any:
        """A deep copy of the registered default config (None if configless)."""
        return copy.deepcopy(cls._registry.get_default_config(name))

    @classmethod
    def list_all(cls, module: str | None = None, filter: str | None = None) -> list[str]:
        """
        List all registered components in this family, optionally filtering by module and/or substring.
        """
        return cls._registry.list_component(module=module, filter=filter)


class SpecFactory(Factory[T]):
    """
    Same as Factory, but entrypoint(in_spec, cfg) -- for anything wired
    against an upstream FeatureSpec (Neck, Head, ProposalGenerator,
    RegionExtractor). Pass the upstream module's ``out_spec``.
    """
    @staticmethod
    def _validate_in_spec(in_spec: Any) -> None:
        from ..nn.features import FeatureSpec
        if not isinstance(in_spec, FeatureSpec):
            raise TypeError(f"'in_spec' must be a FeatureSpec, got {type(in_spec)}.")

    @classmethod
    def create(cls, name: str | dict | ComponentRef, in_spec, **overrides) -> T:
        cls._validate_in_spec(in_spec)
        ref, cfg = cls._configure(name, overrides)
        entrypoint = cls._registry.get_entrypoint(ref.name)
        return cls._finish(entrypoint(in_spec, cfg) if cfg is not None else entrypoint(in_spec), ref)


def list_all_registered_components(module: str | None = None, filter: str | None = None, family: str | None = None) -> dict[str, list[str]]:
    """
    List all registered components in every family, optionally filtering by module and/or substring.
    """
    if family is not None:
        cls = FACTORIES.get(family)
        if cls is None:
            return {}
        return {family: cls.list_all(module=module, filter=filter)}

    result = {}
    for family, cls in FACTORIES.items():
        r = cls.list_all(module=module, filter=filter)
        if r:
            result[family] = r
    return result


def list_all_registered_families() -> list[str]:
    """
    List all registered component families.
    """
    return list(FACTORIES.keys())


def get_component_parameters(name: str, family: str | None = None) -> dict[str, Any]:
    """
    Get the default config parameters for a registered component
    ({} for a configless component).
    """
    def _params(cls) -> dict[str, Any]:
        cfg = cls.get_default_config(name)
        return asdict(cfg) if cfg is not None else {}

    if family is not None:
        cls = FACTORIES.get(family)
        if cls is None:
            raise ValueError(f"Family '{family}' is not registered.")
        return _params(cls)

    for family, cls in FACTORIES.items():
        if cls._registry.is_registered(name):
            return _params(cls)

    raise ValueError(f"Component '{name}' is not registered in any family.")
