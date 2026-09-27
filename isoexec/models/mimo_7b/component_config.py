"""MiMo-7B-RL configuration: the HF fields this architecture reads, and nothing else.

The config is the model's INPUT. There is no ``(mixer, mlp)`` row table here, because every row of
this checkpoint is the same row -- biased-QKV softmax GQA over a dense SwiGLU MLP, thirty-six times
-- and ``num_hidden_layers`` is the checkpoint's own field for how many. Materializing 36 identical
rows so a generic interpreter could walk them was the layer table's job, and :mod:`.model` builds
the rows from the integer instead.

Every HF key is read explicitly with a pinned default and an unknown architecture-relevant key
refuses by name (``models/dialect.py``); the HF dict is never mutated. ``import_hf(hf)`` returns the
config, ``import_hf_report(hf)`` returns it with the provenance -- every default the importer filled
and every key it ignored by design -- which is import history rather than model definition.

What is NOT a field, and why
============================

``norm``, the activation, the rope style and the vocabulary padding granule are FAMILY CONSTANTS
below. A field exists when a checkpoint can vary it; each of these has exactly one value on every
MiMo checkpoint, and a one-legal-value field is a value two places can disagree about.

:data:`NORM` is the one that differs from the Qwen families and it is worth saying out loud.
MiMo's decoder RMSNorm is the ordinary HF ``Qwen2RMSNorm``: it stores gamma and computes
``x_hat * gamma``. The Qwen3.5 norm stores ``gamma - 1`` and computes ``x_hat * (1 + w)``. The two
differ by exactly 1, they are both plausible, and loading one into the other diverges slowly rather
than failing -- which is why the convention travels with the parameter's owner
(``isoexec.nn.RMSNorm(convention=...)``) and is checked against the resolved kernel's own
declaration at placement rather than being inferred anywhere.

MTP
===

The released checkpoint declares ``num_nextn_predict_layers: 1`` and ships sixteen tensors under
``model.mtp_layers.0.``. IsoExec's policy for this family is that the decoder contract stops at the
decoder: those tensors are EXCLUDED at import, the model holds none of them, and MTP training is
unsupported. :attr:`MiMoConfig.declared_mtp_depth` records what the checkpoint said so the exclusion
is a decision in the record rather than a silence, and :mod:`.weights` names the sixteen keys
exactly. This is not the Qwen3.5 policy, where the MTP row's parameters ARE held -- loaded, sharded
and synced -- as ``isoexec.nn.Unexecuted``; see :mod:`.model` for what that difference costs here
(nothing) and :mod:`.weights` for what it costs there (a closed allowlist instead of a prefix).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..dialect import DialectError, HFConfigReader, normalize_rope, round_up

#: The checkpoint dialect this folder speaks. The incumbent folder speaks the same one, on purpose:
#: the two produce the same logical names for the same checkpoint and PROOF 3 compares them.
HF_DIALECT = "hf_mimo"

#: The model id this folder publishes. ``import_hf`` extends it with the geometry it read.
MODEL_ID = "mimo"

#: The ``model_type`` value that IS this architecture.
MODEL_TYPES = ("mimo",)

#: The ``architectures`` entries this folder recognises. An unknown one refuses rather than guesses.
ARCHITECTURES = frozenset({"MiMoForCausalLM"})

# -- family constants: one value on every checkpoint, so not fields --------------------------------

#: Every RMSNorm of this family stores gamma itself and the kernel computes ``x_hat * gamma``. See
#: the module docstring: this is the one architectural fact that separates MiMo from Qwen3.5 at the
#: level of the weights. It reaches the arithmetic as the convention ``isoexec.nn.RMSNorm`` is
#: constructed with, which ``isoexec.ops.table.OpTable.bind`` SELECTS the implementation on
#: (``tests/test_resolved_ops_cpu.py::test_both_tiers_place_mimo_at_the_plain_gamma_convention``).
NORM = "rms"

#: ``silu(gate) * up``, folded in fp32 and rounded once -- the op ``mlp.act`` names.
ACTIVATION = "silu_mul"

#: Rotate halves (NeoX), full width, no scaling. MiMo's ``rope_theta`` is 640000 on the release.
ROPE_STYLE = "neox"

#: TP-INDEPENDENT vocabulary padding granule, as everywhere else in the fleet: a padded row enters
#: the softmax normalizer of every logprob, so it must not vary with the layout. 151680 is already a
#: multiple of 128, so the shipped checkpoint gets no padding at all.
VOCAB_PAD_MULTIPLE = 128

#: The next-token depths this folder can express. Anything deeper is an architecture it has not read.
SUPPORTED_MTP_DEPTHS = (0, 1)


@dataclass(frozen=True, kw_only=True)
class MiMoConfig:
    """The validated configuration of one MiMo dense decoder checkpoint.

    ``num_layers`` is the decoder, and every row of it is the same row: there is no ``layer_types``
    here because the checkpoint has no such field and this architecture has no second kind of row.

    ``declared_mtp_depth`` is what the CHECKPOINT declares, not what the model builds. The model
    builds none of it (see the module docstring); the field exists so that "MiMo ships an MTP head
    and IsoExec does not run it" is a value in the config rather than a comment in a weights file.
    """

    model_id: str
    hidden: int
    vocab: int
    padded_vocab: int
    rms_eps: float
    tied_head: bool
    num_layers: int

    # the softmax attention row every layer runs
    heads: int
    kv_heads: int
    head_dim: int
    rope_theta: float
    qkv_bias: bool

    # the dense MLP every layer runs
    intermediate: int

    declared_mtp_depth: int = 0

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise DialectError(f"{self.model_id}: a decoder with no layers")
        if self.heads % self.kv_heads:
            raise DialectError(
                f"{self.model_id}: {self.heads} query heads is not a whole multiple of {self.kv_heads} kv heads"
            )
        if self.padded_vocab < self.vocab:
            raise DialectError(f"{self.model_id}: padded_vocab {self.padded_vocab} is below vocab {self.vocab}")
        if self.declared_mtp_depth not in SUPPORTED_MTP_DEPTHS:
            raise DialectError(
                f"{self.model_id}: declared next-token depth {self.declared_mtp_depth} is outside "
                f"{list(SUPPORTED_MTP_DEPTHS)}; a deeper MTP head is an architecture this importer has not read"
            )

    @property
    def q_dim(self) -> int:
        """The width the q projection writes and the out projection contracts."""
        return self.heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim


def _rope(reader: HFConfigReader) -> float:
    """The rope base, and the refusal for every rope this architecture does not have.

    MiMo ropes the FULL head width with the default schedule. A partial rotary factor, a scaling
    rule or an MRoPE section would each be a different angle table, so each refuses by name rather
    than being read and ignored.
    """
    rope = normalize_rope(reader, default_partial_rotary_factor=1.0)
    if rope["rope_type"] != "default" or rope["scaling"] is not None:
        raise DialectError(
            f"{HF_DIALECT}: rope_type {rope['rope_type']!r} / scaling is not supported for MiMo (default only)"
        )
    if float(rope["partial_rotary_factor"]) != 1.0:
        raise DialectError(
            f"{HF_DIALECT}: partial_rotary_factor {rope['partial_rotary_factor']!r}; MiMo rotates the full head"
        )
    if rope["mrope_section"] is not None:
        raise DialectError(f"{HF_DIALECT}: mrope_section is not part of MiMo (text positions only)")
    return float(rope["rope_theta"])


def import_hf_report(
    hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT
) -> tuple[MiMoConfig, dict[str, object]]:
    """``import_hf`` plus its provenance: the defaults filled and the keys ignored, by dotted path."""
    if dialect != HF_DIALECT:
        raise DialectError(f"unknown dialect {dialect!r}; this importer speaks {HF_DIALECT!r}")
    r = HFConfigReader(hf_config, dialect=dialect)
    assumed = r.assumed_defaults

    model_type = r.take("model_type")
    if model_type not in MODEL_TYPES:
        raise DialectError(
            f"{dialect}: model_type {model_type!r} is not this folder's architecture (known {list(MODEL_TYPES)})"
        )
    archs = tuple(r.take("architectures"))
    unknown = sorted(set(archs) - ARCHITECTURES)
    if unknown:
        raise DialectError(f"{dialect}: unknown architectures {unknown}; known {sorted(ARCHITECTURES)}")
    assumed["architectures"] = list(archs)
    r.ignore("auto_map", "HF remote-code registration; decoder geometry is read explicitly")

    hidden = int(r.take("hidden_size"))
    num_layers = int(r.take("num_hidden_layers"))
    heads = int(r.take("num_attention_heads"))
    kv_heads = int(r.take("num_key_value_heads"))
    head_dim = int(r.take("head_dim", hidden // heads))
    vocab = int(r.take("vocab_size"))

    r.take_pinned("hidden_act", ("silu",), why=f"every MiMo MLP activation is {ACTIVATION}")
    r.take_pinned("use_mrope", (False,), False, why="MiMo positions are text-only 1-D")
    r.take_pinned(
        "use_sliding_window", (False,), False, why="MiMo attends the full causal prefix at every layer"
    )
    r.ignore("sliding_window", "inactive because use_sliding_window=False")
    r.ignore("max_window_layers", "inactive because use_sliding_window=False")
    r.ignore("max_position_embeddings", "capacity fact (host/engine sizing), not model numerics")

    # The gate FUNCTION and the q/k norm are architecture, not defaults: MiMo has neither, and a
    # checkpoint that grew one would be a different row, so the absence is pinned rather than assumed.
    qkv_bias = bool(
        r.take_pinned("attention_bias", (True,), True, why="MiMo's q/k/v projections carry a bias")
    )

    depth = int(r.take("num_nextn_predict_layers", 0))
    if depth not in SUPPORTED_MTP_DEPTHS:
        raise DialectError(
            f"{dialect}: num_nextn_predict_layers={depth} is outside {list(SUPPORTED_MTP_DEPTHS)}"
        )
    # Recorded unconditionally, including at depth 0: the POLICY is what the record has to carry, and
    # a checkpoint that ships no MTP head and one whose MTP head is dropped must be told apart.
    assumed["num_nextn_predict_layers"] = (
        f"declared {depth}; decoder-only: the checkpoint's MTP tensors are excluded by name "
        f"(weights.py::EXCLUDED_MTP_KEYS) and MTP training is unsupported"
    )
    assumed["padded_vocab"] = f"round_up(vocab_size, {VOCAB_PAD_MULTIPLE}); TP-independent"
    assumed["norm"] = (
        f"{NORM}: MiMo stores gamma and executes x_hat * gamma (HF Qwen2RMSNorm), NOT the "
        f"zero-centered (1 + w) form the Qwen3.5 families hold"
    )

    cfg = MiMoConfig(
        model_id=f"{MODEL_ID}/{num_layers}x{hidden}",
        hidden=hidden,
        vocab=vocab,
        padded_vocab=round_up(vocab, VOCAB_PAD_MULTIPLE),
        rms_eps=float(r.take("rms_norm_eps")),
        tied_head=bool(r.take_pinned("tie_word_embeddings", (False,), False)),
        num_layers=num_layers,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        rope_theta=_rope(r),
        qkv_bias=qkv_bias,
        intermediate=int(r.take("intermediate_size")),
        declared_mtp_depth=depth,
    )
    r.finish()
    return cfg, dict(sorted(assumed.items()))


def import_hf(hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT) -> MiMoConfig:
    """One-way import of a MiMo ``config.json`` dict into this folder's config."""
    return import_hf_report(hf_config, dialect=dialect)[0]


#: The name ``models/__init__.py`` resolves a checkpoint folder through. This folder is deliberately
#: NOT in ``models/__init__.py::SUPPORTED`` -- it is the second port of the component tier, not a
#: second production entry for the same checkpoint -- so nothing dispatches here yet.
config_from_hf = import_hf


__all__ = [
    "ACTIVATION",
    "ARCHITECTURES",
    "HF_DIALECT",
    "MODEL_ID",
    "MODEL_TYPES",
    "NORM",
    "ROPE_STYLE",
    "SUPPORTED_MTP_DEPTHS",
    "VOCAB_PAD_MULTIPLE",
    "MiMoConfig",
    "config_from_hf",
    "import_hf",
    "import_hf_report",
]
