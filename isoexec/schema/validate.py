"""Central validation of a ``ModelConfig``: the rules that are true of EVERY model.

Model-specific structure (Qwen3.5's 3:1 GDN/attention pattern, its vocab padding multiple) lives in
the model's profile, not here. What lives here is arithmetic that any consumer of the config would
otherwise have to re-derive and could get wrong silently -- a query-head count that does not group
over the kv heads, an mrope section that does not cover the rotary half, a top-k larger than the
expert count.

Closed Literal choices are checked when each frozen dataclass is constructed, including by the
strict JSON reader. This validator adds the arithmetic relationships between fields.

Every violation raises ``SchemaValidationError`` naming the offending field (``.field``).
Import-time rule (lint L2): stdlib only.
"""

from __future__ import annotations

from .model import GDN, MLA, Attn, Mlp, ModelConfig, n_decoder


class SchemaValidationError(ValueError):
    """A config that is arithmetically impossible. ``.field`` names the offending field."""

    def __init__(self, field: str, message: str):
        self.field = field
        super().__init__(f"{field}: {message}")


def _fail(field: str, message: str) -> None:
    raise SchemaValidationError(field, message)


def _validate_attn(spec: Attn, where: str) -> None:
    if spec.num_q_heads < 1 or spec.num_kv_heads < 1:
        _fail(f"{where}.num_q_heads", f"head counts must be >= 1; got {spec.num_q_heads}/{spec.num_kv_heads}")
    if spec.num_q_heads % spec.num_kv_heads:
        _fail(
            f"{where}.num_q_heads",
            f"{spec.num_q_heads} q heads do not group over {spec.num_kv_heads} kv heads",
        )
    if spec.head_dim < 1:
        _fail(f"{where}.head_dim", f"must be >= 1; got {spec.head_dim}")
    if not 0.0 < spec.partial_rotary <= 1.0:
        _fail(f"{where}.partial_rotary", f"must lie in (0, 1]; got {spec.partial_rotary}")
    if spec.rope_theta <= 0.0:
        _fail(f"{where}.rope_theta", f"must be > 0; got {spec.rope_theta}")
    rotary = spec.rotary_dim
    if rotary < 2 or rotary % 2:
        _fail(f"{where}.partial_rotary", f"rotary dim {rotary} must be even and >= 2")
    if spec.mrope_section is None:
        if spec.mrope_interleaved:
            _fail(f"{where}.mrope_interleaved", "set without an mrope_section")
    else:
        if len(spec.mrope_section) != 3 or any(s < 1 for s in spec.mrope_section):
            _fail(f"{where}.mrope_section", f"expected three sections >= 1; got {spec.mrope_section}")
        if sum(spec.mrope_section) != rotary // 2:
            _fail(
                f"{where}.mrope_section",
                f"sections sum to {sum(spec.mrope_section)}, expected rotary_dim/2 = {rotary // 2}",
            )


def _validate_gdn(spec: GDN, where: str) -> None:
    if spec.num_key_heads < 1 or spec.num_value_heads < 1:
        _fail(
            f"{where}.num_key_heads",
            f"head counts must be >= 1; got {spec.num_key_heads}/{spec.num_value_heads}",
        )
    if spec.num_value_heads % spec.num_key_heads:
        _fail(
            f"{where}.num_value_heads",
            f"{spec.num_value_heads} value heads do not group over {spec.num_key_heads} key heads",
        )
    if spec.key_head_dim < 1 or spec.value_head_dim < 1:
        _fail(f"{where}.key_head_dim", f"head dims must be >= 1; got {spec.key_head_dim}/{spec.value_head_dim}")
    if spec.conv_kernel < 2:
        _fail(f"{where}.conv_kernel", f"a causal conv needs a window >= 2; got {spec.conv_kernel}")
    if spec.chunk_size < 1:
        _fail(f"{where}.chunk_size", f"must be >= 1; got {spec.chunk_size}")


def _validate_mlp(spec: Mlp, where: str) -> None:
    import math
    if not math.isfinite(spec.routed_scale) or spec.routed_scale <= 0:
        _fail(f"{where}.routed_scale", "must be finite and positive")
    if spec.routing == "softmax_renorm" and spec.routed_scale != 1.0:
        _fail(f"{where}.routed_scale", "softmax_renorm requires unit scale")
    if spec.intermediate_size < 1:
        _fail(f"{where}.intermediate_size", f"must be >= 1; got {spec.intermediate_size}")
    if spec.shared_intermediate < 0:
        _fail(f"{where}.shared_intermediate", f"must be >= 0; got {spec.shared_intermediate}")
    if spec.num_experts < 0:
        _fail(f"{where}.num_experts", f"must be >= 0; got {spec.num_experts}")
    if spec.is_moe:
        if not 1 <= spec.top_k <= spec.num_experts:
            _fail(f"{where}.top_k", f"{spec.top_k} outside 1..num_experts ({spec.num_experts})")
    else:
        if spec.top_k or spec.shared_intermediate:
            _fail(f"{where}.top_k", "a dense MLP routes nothing and has no shared expert")


def validate_config(cfg: ModelConfig) -> None:
    """Refuse a config no model could be built from."""
    if not cfg.model_id:
        _fail("model_id", "empty")
    if cfg.hidden < 1:
        _fail("hidden", f"must be >= 1; got {cfg.hidden}")
    if cfg.vocab < 1:
        _fail("vocab", f"must be >= 1; got {cfg.vocab}")
    if cfg.padded_vocab < cfg.vocab:
        _fail("padded_vocab", f"{cfg.padded_vocab} < vocab {cfg.vocab}")
    if cfg.rms_eps <= 0.0:
        _fail("rms_eps", f"must be > 0; got {cfg.rms_eps}")
    if not cfg.layers:
        _fail("layers", "empty layer table")
    if cfg.mtp is not None:
        if cfg.mtp.depth < 1:
            _fail("mtp.depth", "an Mtp with depth 0 must be None")
        if n_decoder(cfg) < 1:
            _fail("mtp.depth", f"{cfg.mtp.depth} mtp rows leave no decoder rows in a {len(cfg.layers)}-row table")
    for i, (mixer, mlp) in enumerate(cfg.layers):
        where = f"layers[{i}]"
        if isinstance(mixer, Attn):
            _validate_attn(mixer, f"{where}.mixer")
        elif isinstance(mixer, GDN):
            _validate_gdn(mixer, f"{where}.mixer")
        elif isinstance(mixer, MLA):
            import math
            for field in ("num_q_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"):
                if getattr(mixer, field) <= 0:
                    _fail(f"{where}.mixer.{field}", "must be positive")
            if mixer.qk_rope_head_dim % 2:
                _fail(f"{where}.mixer.qk_rope_head_dim", "requires even rotary width")
            if not math.isfinite(mixer.rope_theta) or mixer.rope_theta <= 0:
                _fail(f"{where}.mixer.rope_theta", "must be finite and positive")
        else:
            _fail(f"{where}.mixer", f"unknown mixer type {type(mixer).__name__}")
        if not isinstance(mlp, Mlp):
            _fail(f"{where}.mlp", f"unknown mlp type {type(mlp).__name__}")
        _validate_mlp(mlp, f"{where}.mlp")


__all__ = ["SchemaValidationError", "validate_config"]
