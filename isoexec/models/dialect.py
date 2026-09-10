"""Generic HF-dialect normalization helpers for one-way config importers (01 section 7, lint L3/L5).

An importer reads a plain ``dict`` (the parsed ``config.json``) through an ``HFConfigReader``:

* every key it needs is ``take()``-n explicitly with a pinned default -- there is no
  ``getattr(config, "x", default)`` anywhere (L3); every default actually filled is recorded in
  ``assumed_defaults`` under a dotted path, as is every key deliberately ignored;
* when the importer is done, ``finish()`` REFUSES on any key that was neither consumed nor on the
  allowlist of architecture-irrelevant keys, naming the key (01 section 7 "unknown keys refuse");
* the input dict is never mutated (L5).

Plus the shared normalizations: ``normalize_rope`` (``rope_theta`` / ``rope_scaling`` /
``rope_parameters`` -> one dict) and ``expand_layer_types`` (``full_attention_interval`` -> the
materialized ``layer_types`` list, cross-checked when both are present).
"""

from __future__ import annotations

import fnmatch
from typing import Any, Mapping

# Keys that carry no architectural or numerical information for the forward pass. Anything not
# here and not consumed by the importer refuses. Globs are fnmatch patterns.
ARCH_IRRELEVANT_KEYS: tuple[str, ...] = (
    "dtype",
    "torch_dtype",
    "use_cache",
    "initializer_range",
    "transformers_version",
    "*_token_id",
    "attention_dropout",  # dropout is inert in the contracted forward; nonzero would be a trainer fact
    "_name_or_path",
    "_attn_implementation",
    "return_dict",
    "output_attentions",
    "output_hidden_states",
    "output_router_logits",
    "chunk_size_feed_forward",
    "is_encoder_decoder",
    "id2label",
    "label2id",
    "problem_type",
    "tokenizer_class",
    "use_sliding_window",  # HF-family flag; a real window would appear as sliding_window (refused)
)

_MISSING = object()


class DialectError(ValueError):
    """The importer cannot map this config: an unknown architecture-relevant key, an unsupported
    value, or an internally inconsistent config."""


class UnknownHFKeyError(DialectError):
    def __init__(self, keys: list[str], dialect: str):
        self.keys = keys
        super().__init__(
            f"{dialect}: unknown architecture-relevant HF config key(s) {keys}. Every key an engine might read "
            f"must be an explicit field with a pinned default (lint L3); extend the importer or the "
            f"ARCH_IRRELEVANT_KEYS allowlist deliberately."
        )


class HFConfigReader:
    """Explicit-read view over an HF config dict (never mutated)."""

    def __init__(
        self,
        raw: Mapping[str, Any],
        *,
        dialect: str,
        prefix: str = "",
        assumed: dict[str, Any] | None = None,
    ):
        if not isinstance(raw, Mapping):
            raise DialectError(f"{dialect}: expected a mapping at {prefix or '<root>'}, got {type(raw).__name__}")
        self._raw = raw
        self.dialect = dialect
        self.prefix = prefix
        self._consumed: set[str] = set()
        self.assumed_defaults: dict[str, Any] = {} if assumed is None else assumed

    def _path(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def has(self, key: str) -> bool:
        return key in self._raw

    def take(self, key: str, default: Any = _MISSING, *, record: bool = True) -> Any:
        """Read ``key``. Absent + no default -> refuse. Absent + default -> the default, recorded in
        ``assumed_defaults`` (unless ``record=False``)."""
        if key in self._raw:
            self._consumed.add(key)
            return self._raw[key]
        if default is _MISSING:
            raise DialectError(f"{self.dialect}: required HF config key {self._path(key)!r} is absent")
        if record:
            self.assumed_defaults[self._path(key)] = default
        return default

    def take_pinned(self, key: str, allowed: tuple, default: Any = _MISSING, *, why: str = "") -> Any:
        """``take`` restricted to the values the importer can express; anything else refuses."""
        value = self.take(key, default)
        if value not in allowed:
            hint = f" ({why})" if why else ""
            raise DialectError(
                f"{self.dialect}: {self._path(key)!r} = {value!r} is not representable; supported values {list(allowed)}{hint}"
            )
        return value

    def ignore(self, key: str, reason: str) -> None:
        """Consume a present key WITHOUT using it, recording why (e.g. a vision tower the text-only
        v1 does not model). Absent keys record nothing."""
        if key in self._raw:
            self._consumed.add(key)
            self.assumed_defaults[self._path(key)] = f"ignored: {reason}"

    def sub(self, key: str) -> "HFConfigReader":
        """A reader over a nested mapping (e.g. ``text_config``), sharing the assumed_defaults record."""
        value = self.take(key)
        return HFConfigReader(
            value,
            dialect=self.dialect,
            prefix=f"{self._path(key)}.",
            assumed=self.assumed_defaults,
        )

    def unconsumed(self) -> list[str]:
        out = []
        for key in self._raw:
            if key in self._consumed:
                continue
            if any(fnmatch.fnmatchcase(key, pat) for pat in ARCH_IRRELEVANT_KEYS):
                continue
            out.append(self._path(key))
        return sorted(out)

    def finish(self) -> None:
        """Refuse on any unconsumed key outside the allowlist."""
        left = self.unconsumed()
        if left:
            raise UnknownHFKeyError(left, self.dialect)


# --------------------------------------------------------------------------------------------------
# rope normalization
# --------------------------------------------------------------------------------------------------

_ROPE_KEYS = (
    "rope_type",
    "type",
    "rope_theta",
    "partial_rotary_factor",
    "mrope_section",
    "mrope_interleaved",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
    "attention_factor",
)


def normalize_rope(reader: HFConfigReader, *, default_partial_rotary_factor: float = 1.0) -> dict[str, Any]:
    """One rope fact set from the three HF spellings. Returns
    ``{rope_type, rope_theta, partial_rotary_factor, mrope_section, mrope_interleaved, scaling}``
    where ``scaling`` is the raw non-default rope_type parameters (yarn etc.) or None.

    * ``rope_parameters`` (transformers v5) is the primary spelling;
    * top-level ``rope_theta`` (v4) must AGREE with ``rope_parameters.rope_theta`` when both exist
      (the v5 silent-fallback lesson: no theta is ever inferred);
    * ``rope_scaling`` (v4) is folded into ``scaling``; ``{"type"/"rope_type": "default"}`` means none.
    """
    params = dict(reader.take("rope_parameters", {})) if reader.has("rope_parameters") else None
    top_theta = reader.take("rope_theta", None, record=False) if reader.has("rope_theta") else None
    scaling_v4 = (
        dict(reader.take("rope_scaling")) if reader.has("rope_scaling") and reader._raw["rope_scaling"] else None
    )
    if reader.has("rope_scaling") and not reader._raw["rope_scaling"]:
        reader.take("rope_scaling")  # explicit null/empty: no scaling

    if params is None and top_theta is None:
        raise DialectError(f"{reader.dialect}: no rope_theta / rope_parameters; a theta is never inferred")
    params = params if params is not None else {}
    unknown = sorted(set(params) - set(_ROPE_KEYS))
    if unknown:
        raise DialectError(f"{reader.dialect}: unknown rope_parameters key(s) {unknown}")

    # transformers 5.x may spell partial_rotary_factor BOTH at the text level and inside
    # rope_parameters (the tiny oracle checkpoints do); both must agree, never silently prefer one.
    top_prf = reader.take("partial_rotary_factor", None, record=False) if reader.has("partial_rotary_factor") else None
    if (
        top_prf is not None
        and params.get("partial_rotary_factor") is not None
        and float(top_prf) != float(params["partial_rotary_factor"])
    ):
        raise DialectError(
            f"{reader.dialect}: partial_rotary_factor {top_prf!r} disagrees with rope_parameters.partial_rotary_factor "
            f"{params['partial_rotary_factor']!r}"
        )
    if top_prf is not None and params.get("partial_rotary_factor") is None:
        params["partial_rotary_factor"] = top_prf

    theta = params.get("rope_theta", top_theta)
    if theta is None:
        raise DialectError(f"{reader.dialect}: rope_parameters lacks rope_theta and no top-level rope_theta")
    if (
        top_theta is not None
        and params.get("rope_theta") is not None
        and float(top_theta) != float(params["rope_theta"])
    ):
        raise DialectError(
            f"{reader.dialect}: rope_theta {top_theta!r} disagrees with rope_parameters.rope_theta {params['rope_theta']!r}"
        )

    rope_type = params.get("rope_type", params.get("type", "default"))
    if scaling_v4 is not None:
        v4_type = scaling_v4.get("rope_type", scaling_v4.get("type", "default"))
        if rope_type != "default" and v4_type != rope_type:
            raise DialectError(
                f"{reader.dialect}: rope_scaling type {v4_type!r} disagrees with rope_parameters {rope_type!r}"
            )
        rope_type = v4_type
        for k, v in scaling_v4.items():
            if k in ("rope_type", "type"):
                continue
            if k in params and params[k] != v:
                raise DialectError(
                    f"{reader.dialect}: rope_scaling.{k}={v!r} disagrees with rope_parameters.{k}={params[k]!r}"
                )
            params[k] = v

    if "partial_rotary_factor" in params:
        prf = float(params["partial_rotary_factor"])
    else:
        prf = float(default_partial_rotary_factor)
        reader.assumed_defaults[f"{reader.prefix}rope_parameters.partial_rotary_factor"] = prf

    scaling = None
    if rope_type != "default":
        scaling = {
            k: v
            for k, v in params.items()
            if k
            not in (
                "rope_type",
                "type",
                "rope_theta",
                "partial_rotary_factor",
                "mrope_section",
                "mrope_interleaved",
            )
        }
        scaling["rope_type"] = rope_type

    mrope_section = params.get("mrope_section")
    return {
        "rope_type": rope_type,
        "rope_theta": float(theta),
        "partial_rotary_factor": prf,
        "mrope_section": tuple(int(s) for s in mrope_section) if mrope_section is not None else None,
        "mrope_interleaved": params.get("mrope_interleaved"),
        "scaling": scaling,
    }


# --------------------------------------------------------------------------------------------------
# layer_types
# --------------------------------------------------------------------------------------------------

LAYER_TYPE_VOCAB = ("full_attention", "linear_attention", "sliding_attention")


def expand_layer_types(
    reader: HFConfigReader,
    num_layers: int,
    *,
    vocab: tuple[str, ...] = LAYER_TYPE_VOCAB,
) -> tuple[str, ...]:
    """The materialized per-layer type list. ``layer_types`` wins when present (length and vocabulary
    checked); otherwise it is derived from ``full_attention_interval`` (layer i is full iff
    ``(i + 1) % interval == 0``, the HF Qwen3-Next/3.5 rule) and the derivation is recorded. When
    both are present they must agree -- HF's advisory-only validation becomes mandatory here."""
    interval = reader.take("full_attention_interval", None) if reader.has("full_attention_interval") else None
    derived = None
    if interval is not None:
        if not isinstance(interval, int) or interval < 1:
            raise DialectError(f"{reader.dialect}: full_attention_interval {interval!r} is not a positive int")
        derived = tuple("full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers))
    if reader.has("layer_types"):
        given = tuple(reader.take("layer_types"))
        if len(given) != num_layers:
            raise DialectError(f"{reader.dialect}: layer_types has {len(given)} entries for {num_layers} layers")
        bad = sorted(set(given) - set(vocab))
        if bad:
            raise DialectError(f"{reader.dialect}: layer_types values {bad} not in {list(vocab)}")
        if derived is not None and given != derived:
            raise DialectError(
                f"{reader.dialect}: layer_types disagrees with full_attention_interval={interval} at layers "
                f"{[i for i, (a, b) in enumerate(zip(given, derived)) if a != b]}"
            )
        return given
    if derived is None:
        raise DialectError(f"{reader.dialect}: neither layer_types nor full_attention_interval present")
    reader.assumed_defaults[f"{reader.prefix}layer_types"] = f"derived from full_attention_interval={interval}"
    return derived


def round_up(value: int, multiple: int) -> int:
    if multiple < 1:
        raise ValueError(f"multiple must be >= 1, got {multiple}")
    return ((value + multiple - 1) // multiple) * multiple


__all__ = [
    "ARCH_IRRELEVANT_KEYS",
    "LAYER_TYPE_VOCAB",
    "DialectError",
    "UnknownHFKeyError",
    "HFConfigReader",
    "normalize_rope",
    "expand_layer_types",
    "round_up",
]
