"""Qwen3.5/3.6 hybrid configuration: the HF fields this architecture reads, and nothing else.

The config is the model's INPUT, not a description of its layout. There is no ``(mixer, mlp)`` row
table here: ``layer_types`` is the checkpoint's own native field and :mod:`.model` is the only thing
that interprets it, exactly as ``num_experts`` is a field and the mixture is a module. Materializing
40 rows so that a generic interpreter could walk them was the layer table's job, and the layer table
is what this folder exists to do without.

Every HF key is read explicitly with a pinned default and an unknown architecture-relevant key
refuses by name (``models/dialect.py``); the HF dict is never mutated. ``import_hf(hf)`` returns the
config, ``import_hf_report(hf)`` returns it with the provenance -- every default the importer filled
and every key it ignored by design -- which is import history rather than model definition and so
does not live on the config.

ONE IMPORTER FOR THE WHOLE FAMILY
=================================

This importer reads ``qwen3_5_moe`` (35B-A3B: the 256-expert mixture) AND ``qwen3_5`` (9B, and
Qwen3.6-27B: the same hybrid over a dense SwiGLU MLP). It used to refuse the dense members with
"a different folder, not a branch here", and that refusal was wrong in the direction that costs
most: the two differ in the MLP FIELDS and in nothing else -- same GDN/attention hybrid, same
zero-centred norms, same gated GQA, same MTP row, same checkpoint dialect -- so a second folder
would have been a second copy of the importer, of ``model.py`` and of ``weights.py``, and the thing
those copies would drift about is HOW A CHECKPOINT KEY IS READ. That is the drift the base-folder
importer exists to make impossible, and it is exactly the arrangement the incumbent tier already
has (``models/qwen3_5_35b_a3b/config.py`` is the family importer;
``models/qwen3_5_9b``/``qwen3_6_27b`` are its Tier-0 clients).

So the folder is named after its base member and serves the family, and ``num_experts == 0`` is
what "this checkpoint's rows are dense" is spelled as -- the same discriminator
``schema.Mlp.is_moe`` uses on the incumbent side. :data:`MODEL_TYPES` maps each spelled
``model_type`` to that answer, so the MLP kind is READ off the checkpoint rather than inferred from
which keys happen to be present.

What is NOT a field, and why
============================

``norm``, the GDN out-norm convention, the routing function, the activation and the expert-bias
policy are FAMILY CONSTANTS below. A field exists when a checkpoint can vary it; each of these has
exactly one value on every Qwen3.5 checkpoint, and a one-legal-value field is a value two places can
disagree about. The cpr chunk length is not here either: it is the kernel's ``FLA_CHUNK_SIZE`` and
the only thing a second copy ever bought was a comparison against the first
(``isoexec/nn/gdn.py``).

The output GATE FUNCTION is a field, and it is the one place Qwen3.6-27B differs numerically from
Qwen3.5: that checkpoint declares ``output_gate_type: "swish"`` where Qwen3.5 gates with sigmoid.
It is read and never inferred, because inferring it would execute the wrong function while every
shape, every name and every gate stayed green.

Text-only: ``vision_config`` is recorded as ignored by design. The MRoPE facts ARE kept, because a
multimodal forward reads them and because for text-only inputs all three position rows coincide, so
interleaved MRoPE reduces exactly to the 1-D rope the text layers run.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..dialect import DialectError, HFConfigReader, expand_layer_types, normalize_rope, round_up

#: The checkpoint dialect this folder speaks.
HF_DIALECT = "hf_qwen3_5"

#: The model id this folder publishes. ``import_hf`` extends it with the geometry it read.
MODEL_ID = "qwen3_5_moe"

#: Every ``model_type`` that IS this architecture -- composite and bare, mixture and dense -- mapped
#: to whether its rows run a MIXTURE. The mapping is the dispatch: the MLP kind is read off the
#: checkpoint's declared type, never guessed from which MLP keys the file happens to carry.
MODEL_TYPES: dict[str, bool] = {
    "qwen3_5_moe": True,
    "qwen3_5_moe_text": True,
    "qwen3_5": False,
    "qwen3_5_text": False,
}

#: The ``architectures`` entries this folder recognises. An unknown one refuses rather than guesses.
ARCHITECTURES = frozenset(
    {
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
    }
)

#: The two layer kinds of the hybrid, spelled as HF spells them.
LINEAR, FULL = "linear_attention", "full_attention"

# -- family constants: one value on every checkpoint, so not fields --------------------------------

#: Every decoder RMSNorm of this family stores ``gamma - 1`` and the kernel applies ``1 + w``.
NORM = "rms_zero_centered"
#: The GDN gated out-norm is HELD zero-centred too -- but its checkpoint value is not. See
#: :mod:`.weights` sharp edge 2: the loader subtracts 1 in fp32 before the bf16 cast.
GDN_OUT_NORM = "gated_rms_zero_centered"
#: fp32 softmax over the router logits, top-k, renormalize. HF 5.8 renormalizes unconditionally.
ROUTING = "softmax_renorm"
#: TP-INDEPENDENT vocabulary padding granule. mcore's ``make_vocab_size_divisible_by * TP`` would
#: make the padding vary with the layout, and a padded row enters the softmax normalizer of every
#: logprob. 248320 is already a multiple of 128, so the shipped checkpoint gets no padding at all.
VOCAB_PAD_MULTIPLE = 128


@dataclass(frozen=True, kw_only=True)
class Qwen35Config:
    """The validated configuration of one Qwen3.5/3.6 hybrid checkpoint, mixture or dense.

    ``layer_types`` is the decoder, one entry per layer, each :data:`LINEAR` or :data:`FULL`. The
    MTP rows are not in it: ``mtp_depth`` says how many there are, and they MIRROR the last decoder
    row (mcore's clone-of-last convention -- HF ships no MTP geometry), which is a fact about how
    this family's MTP is built and therefore lives in the constructor that builds it.

    ``intermediate`` is the SwiGLU width of one MLP: the per-expert width on a mixture checkpoint
    and the dense fc1 width on a dense one. One field rather than two because it is one number with
    one meaning -- ``isoexec.nn.MoE`` and ``isoexec.nn.MLP`` both call their constructor argument
    ``intermediate``, and ``schema.Mlp.intermediate_size`` is the same single field on the incumbent
    side. :attr:`is_moe` is the discriminator, and it reads ``num_experts``.
    """

    model_id: str
    hidden: int
    vocab: int
    padded_vocab: int
    rms_eps: float
    tied_head: bool
    layer_types: tuple[str, ...]

    # softmax attention rows
    heads: int
    kv_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary: float
    mrope_section: tuple[int, ...] | None
    mrope_interleaved: bool
    out_gate: str

    # gated delta-net rows
    key_heads: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel: int

    # the MLP every row runs: the SwiGLU width, and the mixture fields a dense row leaves at zero
    intermediate: int
    num_experts: int = 0
    top_k: int = 0
    shared_intermediate: int = 0

    mtp_depth: int = 0

    def __post_init__(self) -> None:
        bad = sorted(set(self.layer_types) - {LINEAR, FULL})
        if bad:
            raise DialectError(f"{self.model_id}: layer_types values {bad} are not {[LINEAR, FULL]}")
        if not self.layer_types:
            raise DialectError(f"{self.model_id}: a decoder with no layers")
        if self.padded_vocab < self.vocab:
            raise DialectError(f"{self.model_id}: padded_vocab {self.padded_vocab} is below vocab {self.vocab}")
        if self.intermediate < 1:
            raise DialectError(f"{self.model_id}: MLP intermediate width {self.intermediate} is not positive")
        if self.num_experts < 0:
            raise DialectError(f"{self.model_id}: num_experts {self.num_experts} is negative")
        if self.is_moe:
            if not 1 <= self.top_k <= self.num_experts:
                raise DialectError(
                    f"{self.model_id}: top_k {self.top_k} selects outside the {self.num_experts} routed experts"
                )
        elif (self.top_k, self.shared_intermediate) != (0, 0):
            # A dense row has no router to select with and no shared expert to add. Carrying either
            # value beside num_experts=0 would be a mixture field two readers could disagree about.
            raise DialectError(
                f"{self.model_id}: a dense row (num_experts=0) carries top_k={self.top_k} and "
                f"shared_intermediate={self.shared_intermediate}; both are mixture fields"
            )
        if self.mtp_depth < 0:
            raise DialectError(f"{self.model_id}: mtp_depth {self.mtp_depth} is negative")
        if self.mtp_depth and self.tied_head:
            # MTP reads ``lm.embed.weight`` as a declared replica; a tied head would make the head a
            # second alias of the same object and the tie declaration ambiguous about its owner.
            raise DialectError(f"{self.model_id}: a tied head beside MTP rows is not expressible")

    @property
    def num_layers(self) -> int:
        """Decoder layers. The MTP rows are counted by ``mtp_depth``."""
        return len(self.layer_types)

    @property
    def is_moe(self) -> bool:
        """Whether every row's MLP is a mixture. ``schema.Mlp.is_moe`` asks the same question the
        same way, so the two sides of every proof in ``tests/`` agree by construction."""
        return self.num_experts > 0


def _rope(reader: HFConfigReader, head_dim: int) -> dict[str, Any]:
    """The rope fields, checked against the head geometry they will run on."""
    rope = normalize_rope(reader, default_partial_rotary_factor=1.0)
    if rope["rope_type"] != "default" or rope["scaling"] is not None:
        raise DialectError(
            f"{HF_DIALECT}: rope_type {rope['rope_type']!r} / scaling not supported for Qwen3.5 (default only)"
        )
    out: dict[str, Any] = {
        "rope_theta": float(rope["rope_theta"]),
        "partial_rotary": float(rope["partial_rotary_factor"]),
        "mrope_section": None,
        "mrope_interleaved": False,
    }
    if rope["mrope_section"] is not None:
        half = int(head_dim * rope["partial_rotary_factor"]) // 2
        if sum(rope["mrope_section"]) != half:
            raise DialectError(
                f"{HF_DIALECT}: mrope_section {rope['mrope_section']} sums to {sum(rope['mrope_section'])}, "
                f"expected rotary_dim/2 = {half}"
            )
        if rope["mrope_interleaved"] is None:
            raise DialectError(f"{HF_DIALECT}: mrope_section without mrope_interleaved; the layout is never inferred")
        out["mrope_section"] = tuple(rope["mrope_section"])
        out["mrope_interleaved"] = bool(rope["mrope_interleaved"])
    return out


def import_hf_report(
    hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT
) -> tuple[Qwen35Config, dict[str, object]]:
    """``import_hf`` plus its provenance: the defaults filled and the keys ignored, by dotted path."""
    if dialect != HF_DIALECT:
        raise DialectError(f"unknown dialect {dialect!r}; this importer speaks {HF_DIALECT!r}")
    root = HFConfigReader(hf_config, dialect=dialect)
    assumed = root.assumed_defaults

    model_type = root.take("model_type")
    if model_type not in MODEL_TYPES:
        raise DialectError(
            f"{dialect}: model_type {model_type!r} is not this family's architecture "
            f"(known {sorted(MODEL_TYPES)})"
        )
    is_moe = MODEL_TYPES[model_type]
    if root.has("text_config"):
        text = root.sub("text_config")
        text_type = text.take("model_type", f"{model_type}_text")
        if text_type not in MODEL_TYPES:
            raise DialectError(f"{dialect}: text_config.model_type {text_type!r} is not {sorted(MODEL_TYPES)}")
        if MODEL_TYPES[text_type] != is_moe:
            # The two halves of a composite checkpoint disagreeing about the MLP kind is not a
            # thing to resolve in favour of either: one of the two files is not this checkpoint's.
            raise DialectError(
                f"{dialect}: text_config.model_type {text_type!r} does not match model_type {model_type!r} "
                f"about whether the rows are a mixture"
            )
        root.ignore("vision_config", "vision tower not modeled in text-only v1 (multimodal=None)")
        root.ignore(
            "language_model_only",
            "composite-checkpoint flag (whether the vision tower ships); text-only v1 models the text half either way",
        )
    else:
        text = root

    archs = tuple(root.take("architectures", ()))
    unknown = sorted(set(archs) - ARCHITECTURES)
    if unknown:
        raise DialectError(f"{dialect}: unknown architectures {unknown}; known {sorted(ARCHITECTURES)}")
    assumed["architectures"] = list(archs)

    # tie_word_embeddings may sit at either level (v4 vs v5 layouts); both must agree.
    tie_root = root.take("tie_word_embeddings", None, record=False) if root.has("tie_word_embeddings") else None
    tie_text = (
        text.take("tie_word_embeddings", None, record=False)
        if text is not root and text.has("tie_word_embeddings")
        else None
    )
    if tie_root is not None and tie_text is not None and tie_root != tie_text:
        raise DialectError(
            f"{dialect}: tie_word_embeddings disagrees between root ({tie_root}) and text_config ({tie_text})"
        )
    tie = tie_root if tie_root is not None else tie_text
    if tie is None:
        tie, assumed["tie_word_embeddings"] = False, False

    hidden = int(text.take("hidden_size"))
    num_layers = int(text.take("num_hidden_layers"))
    heads = int(text.take("num_attention_heads"))
    head_dim = int(text.take("head_dim", hidden // heads))
    vocab = int(text.take("vocab_size"))

    if bool(text.take("attention_bias", False)):
        raise DialectError(f"{dialect}: attention_bias is False on every Qwen3.5 checkpoint; a biased QKV has no impl")
    text.take_pinned("hidden_act", ("silu",), "silu", why="activation is silu_mul in every Qwen3.5 MLP")
    text.take_pinned(
        "attn_output_gate", (True,), True, why="HF 5.8 Qwen3.5 attention gates its output unconditionally"
    )
    # The gate FUNCTION is architecture, not a default: Qwen3.5 applies sigmoid and Qwen3.6-27B
    # declares ``output_gate_type: "swish"``. Inferring "sigmoid" from the older checkpoints would
    # execute the wrong function on 3.6 and every logprob would be wrong while every gate looked green.
    out_gate = text.take_pinned(
        "output_gate_type",
        ("sigmoid", "swish"),
        "sigmoid",
        why="absent on Qwen3.5 checkpoints, whose gate is sigmoid; Qwen3.6 states it",
    )
    text.take_pinned(
        "mamba_ssm_dtype", ("float32",), "float32", why="ssm state dtype is a gdn.core region pin (fp32)"
    )
    text.ignore("max_position_embeddings", "capacity fact (host/engine sizing), not model numerics")
    text.ignore("router_aux_loss_coef", "trainer-side loss coefficient, not model numerics")

    # Present in BOTH the mixture and the dense configs, always empty. A non-empty list would make
    # SOME rows dense with a geometry neither arm of the MLP read below expresses.
    mlp_only = text.take("mlp_only_layers", [])
    if list(mlp_only) != []:
        raise DialectError(f"{dialect}: mlp_only_layers={list(mlp_only)} not supported (Qwen3.5 has a uniform MLP)")
    text.take_pinned(
        "mtp_use_dedicated_embeddings", (False,), False, why="MTP reads lm.embed.weight as a declared replica"
    )

    # The MLP fields, read on the arm the checkpoint's own model_type selected. The mixture pins
    # are taken only on the mixture arm: ``decoder_sparse_step`` and ``norm_topk_prob`` are router
    # facts, and a dense config that spelled either would be refused by ``finish()`` as the unknown
    # architecture-relevant key it is, rather than quietly pinned and ignored.
    mlp_fields: dict[str, int]
    if is_moe:
        text.take_pinned("norm_topk_prob", (True,), True, why="Qwen3.5 renormalizes top-k probs unconditionally")
        text.take_pinned("decoder_sparse_step", (1,), 1, why="every row of a Qwen3.5 MoE checkpoint is MoE")
        mlp_fields = {
            "intermediate": int(text.take("moe_intermediate_size")),
            "num_experts": int(text.take("num_experts")),
            "top_k": int(text.take("num_experts_per_tok")),
            "shared_intermediate": int(text.take("shared_expert_intermediate_size")),
        }
    else:
        mlp_fields = {"intermediate": int(text.take("intermediate_size"))}

    layer_types = expand_layer_types(text, num_layers)
    if "sliding_attention" in layer_types:
        raise DialectError(f"{dialect}: sliding_attention layers are not part of Qwen3.5")

    mtp_depth = int(text.take("mtp_num_hidden_layers", 0))
    if mtp_depth:
        assumed["mtp.row"] = "mirrors the last decoder row (mcore clone-of-last; HF ships no MTP config)"
        assumed["mtp.proj"] = "fused_eh (mtp.fc over concat(enorm(embed), hnorm(hidden)))"
    assumed["padded_vocab"] = f"round_up(vocab_size, {VOCAB_PAD_MULTIPLE}); TP-independent"
    assumed["linear_attn.out_norm"] = (
        f"{GDN_OUT_NORM}: HF RMSNormGated stores ones-centered fp32 gamma; the model holds bf16 "
        f"(gamma - 1) and executes (1 + w) -- the production trainer/engine numerics (weights.py sharp edge 2)"
    )

    cfg = Qwen35Config(
        model_id=f"{model_type}/{num_layers}x{hidden}",
        hidden=hidden,
        vocab=vocab,
        padded_vocab=round_up(vocab, VOCAB_PAD_MULTIPLE),
        rms_eps=float(text.take("rms_norm_eps")),
        tied_head=bool(tie),
        layer_types=tuple(layer_types),
        heads=heads,
        kv_heads=int(text.take("num_key_value_heads")),
        head_dim=head_dim,
        out_gate=out_gate,
        key_heads=int(text.take("linear_num_key_heads")),
        value_heads=int(text.take("linear_num_value_heads")),
        key_head_dim=int(text.take("linear_key_head_dim")),
        value_head_dim=int(text.take("linear_value_head_dim")),
        conv_kernel=int(text.take("linear_conv_kernel_dim")),
        mtp_depth=mtp_depth,
        **mlp_fields,
        **_rope(text, head_dim),
    )
    text.finish()
    if text is not root:
        root.finish()
    return cfg, dict(sorted(assumed.items()))


def import_hf(hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT) -> Qwen35Config:
    """One-way import of a Qwen3.5/3.6 hybrid ``config.json`` dict into this family's config."""
    return import_hf_report(hf_config, dialect=dialect)[0]


#: The name ``models/__init__.py`` resolves a checkpoint folder through.
config_from_hf = import_hf


__all__ = [
    "ARCHITECTURES",
    "FULL",
    "GDN_OUT_NORM",
    "HF_DIALECT",
    "LINEAR",
    "MODEL_ID",
    "MODEL_TYPES",
    "NORM",
    "ROUTING",
    "VOCAB_PAD_MULTIPLE",
    "Qwen35Config",
    "config_from_hf",
    "import_hf",
    "import_hf_report",
]
