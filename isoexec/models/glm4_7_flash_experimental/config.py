"""GLM-4.7-Flash configuration: the HF fields this architecture reads, and nothing else.

The config is the model's INPUT. There is no ``(mixer, mlp)`` row table here: every row runs the
same MLA mixer, and which rows are dense is the checkpoint's own ``first_k_dense_replace`` -- one
integer, interpreted by :mod:`.model` and by nothing else. Materializing 47 rows so a generic
interpreter could walk them was the layer table's job.

Every HF key is read explicitly with a pinned default and an unknown architecture-relevant key
refuses by name (``models/dialect.py``); the HF dict is never mutated. ``import_hf(hf)`` returns the
config, ``import_hf_report(hf)`` returns it with the provenance -- every default the importer filled
and every key it ignored by design -- which is import history rather than model definition.

What is NOT a field, and why
============================

``norm``, the activation, the routing function, the shared expert's missing gate and the group-wise
routing GLM does not use are FAMILY CONSTANTS below. A field exists when a checkpoint can vary it;
each of these has exactly one value on every GLM-4.7-Flash checkpoint, and a one-legal-value field
is a value two places can disagree about.

:data:`NORM` is ``"rms"``: GLM stores gamma and computes ``x_hat * gamma``, like MiMo and unlike the
Qwen3.5 families, which store ``gamma - 1``. The two differ by exactly 1, they are both plausible,
and loading one into the other diverges slowly -- so the convention travels with the parameter's
owner (``isoexec.nn.RMSNorm(convention=...)``, and the MLA mixer's own ``norms.mla``) and is checked
against the resolved kernel's declaration at placement.

THE ROTARY LANE ORDER, WHICH THE RELEASED CONFIG DOES NOT STATE
===============================================================

``rope_interleave`` is ABSENT from the released ``config.json`` and its native default is ``true``.
The importer therefore pins the default to ``True`` and records it, and :class:`GLMConfig` carries
``rope_style="interleaved"``: the checkpoint stores the rotary lanes as adjacent ``(real, imag)``
pairs, and the mixer gathers even and odd lanes into rotate-half coordinates before rotating.
Assuming ``false`` reads the same bytes in a different order and yields incoherent generation from a
model whose every shape, name and digest field is correct.

VOCABULARY PADDING
==================

There is none, and that is read off the incumbent rather than invented: ``padded_vocab == vocab``.
The released vocabulary, 154880, is already a multiple of the fleet's 128 granule, so for this
checkpoint the two agree; for any other vocabulary they would not, and choosing a granule here
would be choosing how many padded rows enter the softmax normalizer of every logprob. That is a
numerics decision about the family, not about a port, so this importer states what the incumbent
states and nothing more.

MTP
===

The released checkpoint declares ``num_nextn_predict_layers: 1`` and ships 212 auxiliary tensors
under ``model.layers.47.``. IsoExec's GLM contract is that the decoder contract stops at the
decoder: those tensors are EXCLUDED at import, the model holds none of them, and MTP training is
unsupported. :attr:`GLMConfig.declared_mtp_depth` records what the checkpoint said so the exclusion
is a decision in the record rather than a silence, and :mod:`.weights` says exactly which keys are
dropped. This is MiMo's policy, not Qwen3.5's -- where the MTP row's parameters ARE held, loaded,
sharded and synced as :class:`~isoexec.nn.Unexecuted`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..dialect import DialectError, HFConfigReader

#: The checkpoint dialect this folder speaks. The incumbent folder speaks the same one, on purpose:
#: the two produce the same logical names for the same checkpoint and PROOF 3 compares them.
HF_DIALECT = "hf_glm4_7_flash"

#: The model id this folder publishes. ``import_hf`` extends it with the geometry it read.
MODEL_ID = "glm4_7_flash"

#: The ``model_type`` value that IS this architecture.
MODEL_TYPES = ("glm4_moe_lite",)

#: The ``architectures`` entry this folder recognises. An unknown one refuses rather than guesses.
ARCHITECTURES = frozenset({"Glm4MoeLiteForCausalLM"})

# -- family constants: one value on every checkpoint, so not fields --------------------------------

#: Every RMSNorm of this family -- the two row norms, the final norm, and the MLA q/kv latent norms
#: -- stores gamma itself and the kernel computes ``x_hat * gamma``.
NORM = "rms"

#: ``silu(gate) * up``, folded in fp32 and rounded once -- the op ``mlp.act`` names.
ACTIVATION = "silu_mul"

#: fp32 sigmoid over the router logits; the checkpoint's ``e_score_correction_bias`` steers
#: SELECTION only, and the selected UNBIASED scores renormalize and then scale by ``routed_scale``.
ROUTING = "sigmoid_noaux_bias_select"

#: GLM's always-on shared expert has NO sigmoid gate over the residual, where Qwen3.5's does. It is
#: a constant rather than a field because no GLM checkpoint ships the gate tensor.
SHARED_EXPERT_GATE = False

#: The next-token depths this folder can express. Anything deeper is an architecture it has not read.
SUPPORTED_MTP_DEPTHS = (0, 1)


@dataclass(frozen=True, kw_only=True)
class GLMConfig:
    """The validated configuration of one GLM-4.7-Flash checkpoint.

    ``num_layers`` is the decoder and ``first_k_dense`` splits it: rows ``[0, first_k_dense)`` run a
    dense SwiGLU MLP and the rest run the mixture. There is no ``layer_types`` here because the
    checkpoint has no such field -- it has an integer, and :mod:`.model` is what interprets it.

    ``declared_mtp_depth`` is what the CHECKPOINT declares, not what the model builds. The model
    builds none of it (see the module docstring).
    """

    model_id: str
    hidden: int
    vocab: int
    padded_vocab: int
    rms_eps: float
    tied_head: bool
    num_layers: int

    # the absorbed latent-attention row every layer runs
    heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    rope_style: str

    # the two MLPs, and where the boundary between them is
    first_k_dense: int
    dense_intermediate: int
    expert_intermediate: int
    num_experts: int
    top_k: int
    num_shared_experts: int
    routed_scale: float

    declared_mtp_depth: int = 0

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise DialectError(f"{self.model_id}: a decoder with no layers")
        if not 0 <= self.first_k_dense <= self.num_layers:
            raise DialectError(
                f"{self.model_id}: first_k_dense_replace {self.first_k_dense} is outside the "
                f"{self.num_layers} decoder rows"
            )
        if self.padded_vocab < self.vocab:
            raise DialectError(f"{self.model_id}: padded_vocab {self.padded_vocab} is below vocab {self.vocab}")
        if not 1 <= self.top_k <= self.num_experts:
            raise DialectError(
                f"{self.model_id}: top_k {self.top_k} selects outside the {self.num_experts} routed experts"
            )
        if self.num_shared_experts < 0:
            raise DialectError(f"{self.model_id}: num_shared_experts {self.num_shared_experts} is negative")
        if min(self.q_lora_rank, self.kv_lora_rank, self.qk_nope_head_dim, self.qk_rope_head_dim) < 1:
            raise DialectError(f"{self.model_id}: every MLA rank and head width must be >= 1")
        if self.declared_mtp_depth not in SUPPORTED_MTP_DEPTHS:
            raise DialectError(
                f"{self.model_id}: declared next-token depth {self.declared_mtp_depth} is outside "
                f"{list(SUPPORTED_MTP_DEPTHS)}; a deeper MTP head is an architecture this importer has not read"
            )

    @property
    def head_dim(self) -> int:
        """The query/key width one head carries: the un-rotated half plus the rotated half."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def shared_intermediate(self) -> int:
        """The always-on shared expert's SwiGLU width: the per-expert width times how many."""
        return self.num_shared_experts * self.expert_intermediate

    def is_moe_row(self, index: int) -> bool:
        """Whether decoder row ``index`` runs the mixture. The first ``first_k_dense`` do not."""
        return index >= self.first_k_dense


def import_hf_report(
    hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT
) -> tuple[GLMConfig, dict[str, object]]:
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

    hidden = int(r.take("hidden_size"))
    num_layers = int(r.take("num_hidden_layers"))
    heads = int(r.take("num_attention_heads"))
    # MLA has ONE shared latent key/value stream, so HF spells the kv head count equal to the query
    # head count. A checkpoint that spelled anything else is a grouped-query row, not this one.
    kv_heads = int(r.take("num_key_value_heads"))
    if kv_heads != heads:
        raise DialectError(
            f"{dialect}: num_key_value_heads {kv_heads} != num_attention_heads {heads}; an MLA row shares "
            f"one latent kv stream across every query head and has no separate kv head count"
        )
    vocab = int(r.take("vocab_size"))

    if bool(r.take_pinned("attention_bias", (False,), False, why="no GLM projection carries a bias")):
        raise DialectError(f"{dialect}: attention_bias is False on every GLM checkpoint")
    r.take_pinned("hidden_act", ("silu",), "silu", why=f"every GLM MLP activation is {ACTIVATION}")
    r.take_pinned(
        "topk_method", ("noaux_tc",), "noaux_tc", why=f"GLM routes {ROUTING}: sigmoid scores, bias-steered selection"
    )
    r.take_pinned("norm_topk_prob", (True,), True, why="GLM renormalizes the selected probabilities")
    # n_group / topk_group are DeepSeek's grouped selection. GLM ships 1/1, which is the same
    # function as ungrouped; a checkpoint that shipped anything else selects differently and this
    # importer has not read that mechanism.
    r.take_pinned("n_group", (1,), 1, why="grouped expert selection is not part of GLM-4.7-Flash")
    r.take_pinned("topk_group", (1,), 1, why="grouped expert selection is not part of GLM-4.7-Flash")
    r.take_pinned("rope_scaling", (None,), None, why="GLM ropes the full head with the default schedule")
    r.take_pinned("partial_rotary_factor", (1.0,), 1.0, why="the MLA row's rotary half IS qk_rope_head_dim")
    r.ignore("max_position_embeddings", "capacity fact (host/engine sizing), not model numerics")

    # The lane order the released config does NOT state. See the module docstring: the native
    # default is true, and assuming false reads the same bytes in a different order.
    rope_interleave = bool(
        r.take_pinned(
            "rope_interleave",
            (False, True),
            True,
            why="absent on the released config, whose native default is true (interleaved pairs)",
        )
    )

    depth = int(r.take_pinned("num_nextn_predict_layers", SUPPORTED_MTP_DEPTHS, 0))
    # Recorded unconditionally, including at depth 0: the POLICY is what the record has to carry, and
    # a checkpoint that ships no MTP head and one whose MTP head is dropped must be told apart.
    assumed["num_nextn_predict_layers"] = (
        f"declared {depth}; decoder-only: the checkpoint's auxiliary MTP tensors are excluded by name "
        f"(weights.py::excluded_mtp_keys) and MTP training is unsupported"
    )
    assumed["padded_vocab"] = "vocab_size; this family declares no padding granule (see config.py)"
    assumed["norm"] = (
        f"{NORM}: GLM stores gamma and executes x_hat * gamma, NOT the zero-centered (1 + w) form "
        f"the Qwen3.5 families hold"
    )
    assumed["mlp.shared_expert_gate"] = (
        f"{SHARED_EXPERT_GATE}: GLM's shared expert is added ungated, where Qwen3.5's carries a sigmoid gate"
    )

    expert_width = int(r.take("moe_intermediate_size"))
    cfg = GLMConfig(
        model_id=f"{MODEL_ID}/{num_layers}x{hidden}",
        hidden=hidden,
        vocab=vocab,
        padded_vocab=vocab,
        rms_eps=float(r.take("rms_norm_eps")),
        tied_head=bool(r.take_pinned("tie_word_embeddings", (False,), False)),
        num_layers=num_layers,
        heads=heads,
        q_lora_rank=int(r.take("q_lora_rank")),
        kv_lora_rank=int(r.take("kv_lora_rank")),
        qk_nope_head_dim=int(r.take("qk_nope_head_dim")),
        qk_rope_head_dim=int(r.take("qk_rope_head_dim")),
        v_head_dim=int(r.take("v_head_dim")),
        rope_theta=float(r.take("rope_theta")),
        rope_style="interleaved" if rope_interleave else "neox",
        first_k_dense=int(r.take("first_k_dense_replace")),
        dense_intermediate=int(r.take("intermediate_size")),
        expert_intermediate=expert_width,
        num_experts=int(r.take("n_routed_experts")),
        top_k=int(r.take("num_experts_per_tok")),
        num_shared_experts=int(r.take("n_shared_experts")),
        routed_scale=float(r.take("routed_scaling_factor")),
        declared_mtp_depth=depth,
    )
    r.finish()
    return cfg, dict(sorted(assumed.items()))


def import_hf(hf_config: Mapping[str, Any], *, dialect: str = HF_DIALECT) -> GLMConfig:
    """One-way import of a GLM-4.7-Flash ``config.json`` dict into this folder's config."""
    return import_hf_report(hf_config, dialect=dialect)[0]


#: The name ``models/__init__.py`` resolves a checkpoint folder through. This folder is deliberately
#: NOT in ``models/__init__.py::SUPPORTED`` -- it is the component-tier port of a checkpoint that
#: already has a production entry -- so nothing dispatches here yet.
config_from_hf = import_hf


__all__ = [
    "ACTIVATION",
    "ARCHITECTURES",
    "HF_DIALECT",
    "MODEL_ID",
    "MODEL_TYPES",
    "NORM",
    "ROUTING",
    "SHARED_EXPERT_GATE",
    "SUPPORTED_MTP_DEPTHS",
    "GLMConfig",
    "config_from_hf",
    "import_hf",
    "import_hf_report",
]
