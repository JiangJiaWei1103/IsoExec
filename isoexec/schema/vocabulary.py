"""Per-kind logical sub-tensor vocabularies (design 01 section 3, registration gate item (a)).

The kind OWNS its vocabulary: every logical tensor of a kind, with its full logical shape, the dtype
the MODEL HOLDS it in, and its ``ShardAxis``. :func:`sub_tensor_table` folds a ``ModelConfig`` into
all of them, in construction order; a model folder's ``weights.py`` derives its HF dialect map
against the same rows (``models/qwen3_5_35b_a3b/weights.py`` delegates here), so names cannot drift.

WHY IT SITS IN ``schema/`` AND NOT BESIDE A MODEL
=================================================

This fold is the INDEPENDENT inventory oracle. ``nn/inspect.py::inventory`` reads the same
:class:`~isoexec.schema.LogicalTensor` rows off a live tree by walking it; this module derives them
from the config alone, and the two are compared -- by the Megatron checkpoint writer, by the HF
export, and by one test per model family (``test_inventory_equality_cpu.py``). A comparison is only
worth running while the two sides cannot reach each other, so this module must not be able to see
the tree it validates: ``schema/`` imports nothing above it, and the lint edge says so. It lived in
``common/`` while ``common.Stack`` constructed its parameters from these rows; the Stack is gone and
this stayed, because it was never the Stack's.

Importing it touches no torch (:func:`~isoexec.schema.torch_dtype` imports it lazily, inside the
call), so it holds ``schema/``'s import-time rule exactly as the rest of the package does.

Held dtypes that differ from the HF checkpoint (all recorded as sharp edges in weights.py):
  * GDN ``A_log``: HF fp32 -> held bf16 (the production trainer holds it bf16 and syncs that value to
    the engine, so bf16 IS the production semantics; the kernel upcasts in fp32).
  * GDN ``dt_bias``: bf16 in both.
  * GDN ``out_norm``: HF ones-centered fp32 gamma -> held ZERO-CENTERED bf16 ``gamma - 1``
    (``GDN.out_norm == "gated_rms_zero_centered"``); the loader subtracts 1 in fp32
    before the cast, exactly as Megatron-Bridge does.
  * MoE ``router.weight``: bf16 in the checkpoint -> held fp32 (exact upcast; the router GEMM is fp32).
"""

from __future__ import annotations

from .model import GDN, MLA, Attn, Mlp, ModelConfig, Row, decoder_rows, layer_ns, mtp_depths, mtp_rows
from .params import LogicalTensor, TieDecl, col, expert, replicated, row


class VocabularyError(ValueError):
    """A spec the vocabulary cannot express (unknown projection topology, etc.)."""


#: The three axes with no per-kind parameters. ``SUM_OVER_TP`` is the replicated axis of a gamma
#: applied PER SHARDED UNIT (a per-head q/k norm, the GDN gated out-norm over value heads): every TP
#: rank computes a partial weight gradient over its own heads, so the grads carry a TP SUM.
REPL = replicated()
SUM_OVER_TP = replicated(reduce="sum_over_tp")
ROW1 = row()
EXPERT = expert()


def attention_vocabulary(ns: str, spec: Attn, hidden: int) -> tuple[LogicalTensor, ...]:
    q_dim, kv_dim = spec.num_q_heads * spec.head_dim, spec.num_kv_heads * spec.head_dim
    out = [
        LogicalTensor(f"{ns}.mixer.q", (q_dim, hidden), "bf16", col()),
        LogicalTensor(f"{ns}.mixer.k", (kv_dim, hidden), "bf16", col(units=spec.num_kv_heads)),
        LogicalTensor(f"{ns}.mixer.v", (kv_dim, hidden), "bf16", col(units=spec.num_kv_heads)),
    ]
    if spec.out_gate is not None:
        out.append(LogicalTensor(f"{ns}.mixer.gate", (q_dim, hidden), "bf16", col()))
    if spec.qkv_bias:
        out += [
            LogicalTensor(f"{ns}.mixer.q_bias", (q_dim,), "bf16", col()),
            LogicalTensor(f"{ns}.mixer.k_bias", (kv_dim,), "bf16", col(units=spec.num_kv_heads)),
            LogicalTensor(f"{ns}.mixer.v_bias", (kv_dim,), "bf16", col(units=spec.num_kv_heads)),
        ]
    if spec.qk_norm is not None:
        out += [
            LogicalTensor(f"{ns}.mixer.q_norm", (spec.head_dim,), "bf16", SUM_OVER_TP),
            LogicalTensor(f"{ns}.mixer.k_norm", (spec.head_dim,), "bf16", SUM_OVER_TP),
        ]
    out.append(LogicalTensor(f"{ns}.mixer.o", (hidden, q_dim), "bf16", ROW1))
    return tuple(out)


def mla_vocabulary(ns: str, spec: MLA, hidden: int) -> tuple[LogicalTensor, ...]:
    h, q, kv = spec.num_q_heads, spec.q_lora_rank, spec.kv_lora_rank
    return (
        LogicalTensor(f"{ns}.mixer.q_down", (q, hidden), "bf16", REPL),
        LogicalTensor(f"{ns}.mixer.q_norm", (q,), "bf16", REPL),
        LogicalTensor(f"{ns}.mixer.q_up", (h * spec.head_dim, q), "bf16", col(units=h)),
        LogicalTensor(f"{ns}.mixer.kv_down", (kv + spec.qk_rope_head_dim, hidden), "bf16", REPL),
        LogicalTensor(f"{ns}.mixer.kv_norm", (kv,), "bf16", REPL),
        LogicalTensor(f"{ns}.mixer.kv_up", (h * (spec.qk_nope_head_dim + spec.v_head_dim), kv), "bf16", col(units=h)),
        LogicalTensor(f"{ns}.mixer.o", (hidden, h * spec.v_head_dim), "bf16", ROW1),
    )


def gdn_vocabulary(ns: str, spec: GDN, hidden: int) -> tuple[LogicalTensor, ...]:
    hk, hv = spec.num_key_heads, spec.num_value_heads
    key_dim, value_dim = spec.key_dim, spec.value_dim
    return (
        LogicalTensor(f"{ns}.mixer.q", (key_dim, hidden), "bf16", col(units=hk)),
        LogicalTensor(f"{ns}.mixer.k", (key_dim, hidden), "bf16", col(units=hk)),
        LogicalTensor(f"{ns}.mixer.v", (value_dim, hidden), "bf16", col(units=hv)),
        LogicalTensor(f"{ns}.mixer.z", (value_dim, hidden), "bf16", col(units=hv)),
        LogicalTensor(f"{ns}.mixer.beta", (hv, hidden), "bf16", col(units=hv)),
        LogicalTensor(f"{ns}.mixer.alpha", (hv, hidden), "bf16", col(units=hv)),
        # channel axis = q | k | v concat, and the three segments do NOT have the same unit count:
        # q and k count key heads, v counts value heads (weights.py sharp edge 7).
        LogicalTensor(
            f"{ns}.mixer.conv_w",
            (2 * key_dim + value_dim, 1, spec.conv_kernel),
            "bf16",
            col(segments=((key_dim, hk), (key_dim, hk), (value_dim, hv))),
        ),
        LogicalTensor(f"{ns}.mixer.A_log", (hv,), "bf16", col(units=hv)),
        LogicalTensor(f"{ns}.mixer.dt_bias", (hv,), "bf16", col(units=hv)),
        LogicalTensor(f"{ns}.mixer.out_norm", (spec.value_head_dim,), "bf16", SUM_OVER_TP),
        LogicalTensor(f"{ns}.mixer.o", (hidden, value_dim), "bf16", ROW1),
    )


def moe_vocabulary(ns: str, spec: Mlp, hidden: int) -> tuple[LogicalTensor, ...]:
    inter = spec.intermediate_size
    out = [LogicalTensor(f"{ns}.mlp.router.weight", (spec.num_experts, hidden), "fp32", REPL)]
    if spec.routing == "sigmoid_noaux_bias_select":
        out.append(LogicalTensor(f"{ns}.mlp.router.expert_bias", (spec.num_experts,), "fp32", REPL))
    for e in range(spec.num_experts):
        out += [
            LogicalTensor(f"{ns}.mlp.experts.{e}.gate", (inter, hidden), "bf16", EXPERT),
            LogicalTensor(f"{ns}.mlp.experts.{e}.up", (inter, hidden), "bf16", EXPERT),
            LogicalTensor(f"{ns}.mlp.experts.{e}.down", (hidden, inter), "bf16", EXPERT),
        ]
    if spec.shared_intermediate:
        si = spec.shared_intermediate
        out += [
            LogicalTensor(f"{ns}.mlp.shared.gate", (si, hidden), "bf16", col()),
            LogicalTensor(f"{ns}.mlp.shared.up", (si, hidden), "bf16", col()),
            LogicalTensor(f"{ns}.mlp.shared.down", (hidden, si), "bf16", ROW1),
            # the shared expert's own sigmoid gate: one row of weights over the residual
        ]
        if spec.shared_expert_gate:
            out.append(LogicalTensor(f"{ns}.mlp.shared.expert_gate", (1, hidden), "bf16", REPL))
    return tuple(out)


def dense_vocabulary(ns: str, spec: Mlp, hidden: int) -> tuple[LogicalTensor, ...]:
    return (
        LogicalTensor(f"{ns}.mlp.gate", (spec.intermediate_size, hidden), "bf16", col()),
        LogicalTensor(f"{ns}.mlp.up", (spec.intermediate_size, hidden), "bf16", col()),
        LogicalTensor(f"{ns}.mlp.down", (hidden, spec.intermediate_size), "bf16", ROW1),
    )


def row_vocabulary(ns: str, layer: Row, hidden: int) -> tuple[LogicalTensor, ...]:
    """Every logical tensor of ONE ``(mixer, mlp)`` row under ``ns``."""
    mixer, mlp = layer
    out: list[LogicalTensor] = [LogicalTensor(f"{ns}.pre_attn_norm.weight", (hidden,), "bf16", REPL)]
    if isinstance(mixer, Attn):
        out += attention_vocabulary(ns, mixer, hidden)
    elif isinstance(mixer, GDN):
        out += gdn_vocabulary(ns, mixer, hidden)
    elif isinstance(mixer, MLA):
        out += mla_vocabulary(ns, mixer, hidden)
    else:
        raise VocabularyError(f"{ns}: no vocabulary for mixer {type(mixer).__name__}")
    out.append(LogicalTensor(f"{ns}.pre_mlp_norm.weight", (hidden,), "bf16", REPL))
    out += moe_vocabulary(ns, mlp, hidden) if mlp.is_moe else dense_vocabulary(ns, mlp, hidden)
    return tuple(out)


def stack_vocabulary(cfg: ModelConfig) -> tuple[LogicalTensor, ...]:
    h, v = cfg.hidden, cfg.padded_vocab
    out = [
        LogicalTensor("lm.embed.weight", (v, h), "bf16", col()),
        LogicalTensor("lm.final_norm.weight", (h,), "bf16", REPL),
    ]
    if not cfg.tied_head:
        out.append(LogicalTensor("lm.head.weight", (v, h), "bf16", col()))
    return tuple(out)


def mtp_glue_vocabulary(cfg: ModelConfig, d: int) -> tuple[LogicalTensor, ...]:
    h = cfg.hidden
    return (
        LogicalTensor(f"mtp.{d}.enorm.weight", (h,), "bf16", REPL),
        LogicalTensor(f"mtp.{d}.hnorm.weight", (h,), "bf16", REPL),
        LogicalTensor(f"mtp.{d}.proj.weight", (h, 2 * h), "bf16", col()),
        LogicalTensor(f"mtp.{d}.final_norm.weight", (h,), "bf16", REPL),
    )


def sub_tensor_table(cfg: ModelConfig) -> dict[str, LogicalTensor]:
    """Every logical tensor of the model, FQN -> LogicalTensor, in deterministic construction order:
    embed, decoder rows, final_norm, head, then each MTP row (glue + row)."""
    stack = stack_vocabulary(cfg)
    table: list[LogicalTensor] = [stack[0]]
    for i, layer in enumerate(decoder_rows(cfg)):
        table += row_vocabulary(layer_ns(cfg, i), layer, cfg.hidden)
    table += stack[1:]
    n = len(decoder_rows(cfg))
    for d in mtp_depths(cfg):  # higher depths are ALIASES of mtp.0.* when weights are shared (A29)
        glue = mtp_glue_vocabulary(cfg, d)
        table += glue[:3]
        table += row_vocabulary(layer_ns(cfg, n + d), mtp_rows(cfg)[d], cfg.hidden)
        table.append(glue[3])
    out: dict[str, LogicalTensor] = {}
    for t in table:
        if t.name in out:
            raise VocabularyError(f"duplicate logical tensor {t.name!r}")
        out[t.name] = t
    return out


def ties_for(cfg: ModelConfig) -> tuple[TieDecl, ...]:
    """The tied-tensor declarations of a config. ``tied_head`` is the only tie any shipped model
    declares, and it is a bool on the config rather than a name table because there is exactly one
    pair it could name: the embedding and the output head."""
    if not cfg.tied_head:
        return ()
    return (TieDecl(logical="lm.embed.weight", aliases=("lm.head.weight",), owner="first"),)


__all__ = [
    "VocabularyError",
    "REPL",
    "SUM_OVER_TP",
    "ROW1",
    "EXPERT",
    "attention_vocabulary",
    "gdn_vocabulary",
    "moe_vocabulary",
    "dense_vocabulary",
    "row_vocabulary",
    "stack_vocabulary",
    "mtp_glue_vocabulary",
    "sub_tensor_table",
    "ties_for",
]
