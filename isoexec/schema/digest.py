"""Canonical model JSON and its SHA256, including a narrow legacy-schema extension.

The original fields remain mandatory and serialize exactly as before. Later
fields have explicit legacy defaults: Attn.qkv_bias=False, Mlp.routed_scale=1.0,
Mlp.shared_expert_gate=True, and GDN.output_activation="silu". Their default spelling is omission so existing
Qwen receipts retain their fingerprints. Nondefault values always serialize and
hash. The decoder accepts both omitted defaults and explicit values; unknown or
missing original fields still refuse. No numerical field is excluded from the
hash: changing any of these defaults changes the serialized document.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Mapping

from .model import GDN, MIXER_KINDS, Attn, Mlp, ModelConfig, Mtp


class ConfigFormatError(ValueError):
    """A JSON document that is not a config: bad shape, unknown field, unknown mixer kind."""


_LEGACY_EXTENSION_DEFAULTS = {
    Attn: {"qkv_bias": False},
    Mlp: {"routed_scale": 1.0, "shared_expert_gate": True},
    GDN: {"output_activation": "silu"},
}


def config_json(cfg: ModelConfig) -> str:
    """Canonical JSON; only explicitly versioned legacy defaults are omitted."""
    plain = dataclasses.asdict(cfg)
    for (mixer, mlp), row in zip(cfg.layers, plain["layers"]):
        for spec, record in ((mixer, row[0]), (mlp, row[1])):
            for name, default in _LEGACY_EXTENSION_DEFAULTS.get(type(spec), {}).items():
                if record[name] == default:
                    del record[name]
    return json.dumps(plain, sort_keys=True)


def config_digest(cfg: ModelConfig) -> str:
    """``sha256(config_json(cfg))`` -- the config digest."""
    return hashlib.sha256(config_json(cfg).encode("utf-8")).hexdigest()


def _fields(cls: type) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(cls))


def _build(cls: type, plain: Mapping[str, Any], path: str):
    if not isinstance(plain, Mapping):
        raise ConfigFormatError(f"{path}: expected an object for {cls.__name__}, got {type(plain).__name__}")
    names = _fields(cls)
    unknown = sorted(set(plain) - set(names))
    if unknown:
        raise ConfigFormatError(f"{path}: unknown field(s) {unknown} for {cls.__name__}")
    defaults = _LEGACY_EXTENSION_DEFAULTS.get(cls, {})
    missing = sorted(set(names) - set(plain) - set(defaults))
    if missing:
        raise ConfigFormatError(f"{path}: missing field(s) {missing} for {cls.__name__}")
    return cls(**{n: plain[n] if n in plain else defaults[n] for n in names})


def _mixer(plain: Mapping[str, Any], path: str) -> Attn | GDN:
    if not isinstance(plain, Mapping) or "kind" not in plain:
        raise ConfigFormatError(f"{path}: a mixer row must be an object carrying a 'kind' tag")
    cls = MIXER_KINDS.get(plain["kind"])
    if cls is None:
        raise ConfigFormatError(f"{path}: unknown mixer kind {plain['kind']!r}; known {sorted(MIXER_KINDS)}")
    mixer = _build(cls, plain, path)
    if cls is Attn and mixer.mrope_section is not None:
        mixer = dataclasses.replace(mixer, mrope_section=tuple(mixer.mrope_section))
    return mixer


def config_from_json(text: str) -> ModelConfig:
    """Rebuild a ``ModelConfig`` from ``config_json`` text (strict; tuples restored)."""
    plain = json.loads(text)
    if not isinstance(plain, dict):
        raise ConfigFormatError(f"expected an object at the root, got {type(plain).__name__}")
    rows = plain.get("layers")
    if not isinstance(rows, list):
        raise ConfigFormatError("layers: expected a list of [mixer, mlp] rows")
    layers = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 2:
            raise ConfigFormatError(f"layers[{i}]: expected a [mixer, mlp] pair")
        layers.append((_mixer(row[0], f"layers[{i}][0]"), _build(Mlp, row[1], f"layers[{i}][1]")))
    mtp = plain.get("mtp")
    return _build(
        ModelConfig,
        {**plain, "layers": tuple(layers), "mtp": None if mtp is None else _build(Mtp, mtp, "mtp")},
        "config",
    )


__all__ = ["ConfigFormatError", "config_json", "config_digest", "config_from_json"]
