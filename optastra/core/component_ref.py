from __future__ import annotations
from dataclasses import dataclass, field, fields as dc_fields, is_dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .factory import Factory


def coerce_to_ref(value: Any) -> Any:
    """
    Normalise every way of naming a component to a ComponentRef:

        "fpn"
        {"name": "fpn", "out_channels": 128}                  # the usual form, in Python and in YAML
        {"name": "fpn", "overrides": {"out_channels": 128}}   # what config_to_plain writes
        ("fpn", {"out_channels": 128})                        # or a list, as YAML and JSON have no tuples
        {"out_channels": 128}                                 # the preset's own component, with this changed

    None passes through (valid for optional fields).
    """
    if value is None or isinstance(value, ComponentRef):
        return value
    if isinstance(value, str):
        return ComponentRef(value)
    if isinstance(value, (tuple, list)) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], dict):
        return ComponentRef(value[0], dict(value[1]))
    if isinstance(value, dict) and isinstance(value.get("name", ""), str):
        options = {k: v for k, v in value.items() if k not in ("name", "overrides")}
        overrides = value.get("overrides") or {}
        if twice := sorted(options.keys() & overrides.keys()):
            raise TypeError(f"{value!r} gives {', '.join(map(repr, twice))} twice: directly and in 'overrides'.")
        return ComponentRef(value.get("name", ""), {**overrides, **options})

    raise TypeError(
        f"Cannot interpret {value!r} as a component. Use its name, or {{'name': ..., option: value}} "
        f"for a component with options."
    )


def merge_ref(base: ComponentRef | None, value: Any) -> ComponentRef | None:
    """
    What a component field holds after `value` is given for a preset's `base`:
    the same component (or no name at all) keeps the preset's other options,
    at every depth; a different one starts from its own defaults.
    """
    new = coerce_to_ref(value)
    if new is None:
        return None
    if base is None or new.name not in ("", base.name):
        if not new.name:
            raise TypeError(f"{value!r} needs a 'name': there is no preset component whose options it could change.")
        return new
    overrides = dict(base.overrides)
    for key, option in new.overrides.items():
        overrides[key] = merge_ref(overrides[key], option) if isinstance(overrides.get(key), ComponentRef) else option
    return ComponentRef(base.name, overrides)


def component_field(
        factory: type[Factory],
        *,
        default_name: str | None = None,
        default_overrides: dict | None = None,
        optional: bool = False,
        **kwargs
    ) -> Any:
    """
    Declares a ComponentRef field and which Factory describes it -- read by
    resolve_config()/_serialize_config() to expand this field's defaults
    when printing a fully-resolved config. Building is a separate,
    explicit step: the call site does `cfg.<field>.resolve(SomeFactory)`
    directly (it already knows which Factory it needs -- that's not
    something that has to be rediscovered through this metadata).
    """
    if optional and default_name is None:
        maker = lambda: None
    else:
        maker = lambda: ComponentRef(default_name or "", dict(default_overrides or {}))
    return field(default_factory=maker, metadata={"factory": factory}, **kwargs)


class ComponentRefConfigMixin:
    """
    Mixin: coerces every component_field() on this dataclass from a
    friendly shorthand into a real ComponentRef, once, right after
    construction -- so callers never have to import ComponentRef for the
    common case.

    This is used for configs of components that themselves have component fields,
    e.g. Faster RCNN has a backbone and a head field, both of which are ComponentRefs.
    """
    def __post_init__(self):
        for f in dc_fields(self):
            if "factory" not in f.metadata:
                continue
            current = getattr(self, f.name)
            coerced = coerce_to_ref(current)
            if getattr(type(self), "__dataclass_fields__", None) and self.__dataclass_params__.frozen:
                object.__setattr__(self, f.name, coerced)
            else:
                setattr(self, f.name, coerced)


@dataclass
class ComponentRef:
    """Names a registered component + overrides. Carries no factory --
    the factory is context (which field this ref sits in), not data."""
    name: str
    overrides: dict[str, Any] = field(default_factory=dict)

    def resolve(self, factory: type[Factory], **extras) -> Any:
        """Build the component. `extras` are what the enclosing component passes on."""
        if clash := sorted(extras.keys() & self.overrides.keys()):
            raise TypeError(
                f"{', '.join(map(repr, clash))} of {self.name!r} is set by the component that contains it, itself: "
                f"give the option to that component instead."
            )
        return factory.create(self.name, **self.overrides, **extras)

    def resolve_config(self, factory: type[Factory] | None) -> dict[str, Any]:
        """Every option with its value, defaults included, as plain data for display."""
        if factory is None or not self.name:
            return {"name": self.name, **_serialize_config(self.overrides)}
        extra = {k: v for k, v in self.overrides.items() if k in factory._extra_options}
        ref, cfg = factory._configure(self.name, {k: v for k, v in self.overrides.items() if k not in extra})
        return {"name": ref.name, **_serialize_config(cfg if cfg is not None else {}), **_serialize_config(extra)}


def _serialize_config(value: Any) -> Any:
    """Recursively flatten dataclasses/dicts/lists to YAML-safe values, for
    DISPLAY: dataclass fields typed as ComponentRef are expanded to their full
    resolved config via their own declared factory metadata. The result is not
    meant to be loaded back -- use config_to_plain() for a round-trippable dump."""
    if isinstance(value, ComponentRef):
        return {"name": value.name, **_serialize_config(value.overrides)}
    if is_dataclass(value) and not isinstance(value, type):
        result = {}
        for f in dc_fields(value):
            v = getattr(value, f.name)
            if isinstance(v, ComponentRef):
                result[f.name] = v.resolve_config(f.metadata.get("factory"))
            else:
                result[f.name] = _serialize_config(v)
        return result
    if isinstance(value, dict):
        return {k: _serialize_config(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_config(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    return value


def config_to_plain(value: Any) -> Any:
    """
    Convert a config (dataclass / ComponentRef / dict / list, nested) to plain
    YAML-safe data that can be loaded back with `config_from_plain` -- unlike
    `_serialize_config`, which expands defaults for *display* and is one-way.

    - ComponentRef -> {"name": ..., "overrides": {...}} (overrides only, not expanded)
    - dataclass    -> {field: value, ...}
    - tuple        -> list (YAML has no tuples)
    - a class or any other non-plain object -> TypeError, instead of silently
      writing something that cannot be loaded back.
    """
    if isinstance(value, ComponentRef):
        return {"name": value.name, "overrides": config_to_plain(value.overrides)}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: config_to_plain(getattr(value, f.name)) for f in dc_fields(value)}
    if isinstance(value, dict):
        return {k: config_to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [config_to_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"Config value {value!r} of type {type(value).__name__} is not YAML-safe. "
        f"Use a plain value (e.g. a string name) instead."
    )


def config_from_plain(value: Any) -> Any:
    """
    Inverse of `config_to_plain` for ComponentRefs: every
    {"name": str, "overrides": dict} mapping (at any depth) becomes a ComponentRef
    again; everything else is returned as plain data.
    """
    if isinstance(value, dict):
        if set(value) == {"name", "overrides"} and isinstance(value["name"], str) and isinstance(value["overrides"], dict):
            return ComponentRef(value["name"], config_from_plain(value["overrides"]))
        return {k: config_from_plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [config_from_plain(v) for v in value]
    return value
