"""Architecture adapters for the independent flat-table parity oracle only."""

from __future__ import annotations

from isoexec.tests.incumbent.bindings import OpBinding


def bind_norms_sm90(entries: dict, cfg) -> None:
    """Bind architecture-selected norms into the incumbent table for parity tests."""
    from isoexec.ops.norms.norms_sm90.integration import GATED_IMPL, RMS_IMPL, RMS_STAGES, gated, rms
    from isoexec.ops.norms.norms_sm90.ops import supported_width

    rms_w, mla_w, gated_w = _widths(cfg)
    bad = sorted(n for n in rms_w | mla_w | gated_w if not supported_width(n))
    if bad:
        raise ValueError(f"norms_sm90 recipe v1 has no forward for widths {bad}; this model has no sm90 norm")
    if cfg.norm not in ("rms", "rms_zero_centered"):
        raise ValueError(f"norms_sm90: unsupported norm convention {cfg.norm!r}")
    zc = cfg.norm == "rms_zero_centered"
    for op_id in RMS_STAGES:
        if op_id in entries:
            entries[op_id] = OpBinding(rms(zc), RMS_IMPL, pins={"convention": cfg.norm})
    if "norms.mla" in entries:
        entries["norms.mla"] = OpBinding(rms(False), RMS_IMPL, pins={"convention": "rms"})
    if "norms.gated_out" in entries:
        conv = (entries["norms.gated_out"].pins or {}).get("convention", "gated_rms_zero_centered")
        if conv != "gated_rms_zero_centered":
            raise ValueError(f"norms_sm90: unsupported gated convention {conv!r}")
        entries["norms.gated_out"] = OpBinding(gated(True), GATED_IMPL, pins={"convention": conv})


def bind_rope_sm90(entries: dict, cfg) -> None:
    """Bind architecture-selected RoPE and fused Q/K norms into the incumbent table."""
    from isoexec.ops.attention.rope_sm90.integration import QK_IMPL, ROPE_IMPL, qk_norm_rope, rope_apply
    from isoexec.schema import Attn

    qk_rows = [m for m, _ in cfg.layers if isinstance(m, Attn) and m.qk_norm is not None]
    if qk_rows and "norms.qk" in entries:
        if any(m.qk_norm != "rms_zero_centered" for m in qk_rows):
            raise ValueError("rope_sm90: only zero-centred q/k norm rows are bound")
        entries["norms.qk"] = OpBinding(
            qk_norm_rope(cfg),
            QK_IMPL,
            owns={"rope.apply": QK_IMPL},
            pins={"convention": "rms_zero_centered"},
        )
        entries.pop("rope.apply", None)
        return
    if "rope.apply" in entries:
        entries["rope.apply"] = OpBinding(rope_apply(cfg), ROPE_IMPL)


def bind_moe_sm90(entries: dict, cfg) -> None:
    """Bind architecture-selected expert MLPs and activation pins; dense models have no expert
    region.
    """
    from isoexec.ops.moe.moe_sm90.integration import ACT, IMPL, expert_mlp

    incumbent = entries.get("moe.expert_mlp")
    if incumbent is None or not any(m.is_moe for _, m in cfg.layers):
        return
    # `leaves` is the ETP=1 fc2 leaf count the contract pins on this entry; shard() divides it later.
    leaves = int((incumbent.pins or {}).get("leaves", 8))
    entries["moe.expert_mlp"] = OpBinding(expert_mlp, IMPL, pins={"leaves": leaves, "leaf_dtype": "bf16", "act": ACT})


def bind_gdn_sm90(entries: dict, cfg=None) -> None:
    """Retag GDN and its owned stages with the selected implementation IDs. Preserve the existing
    callables and pins.
    """
    from isoexec.ops.gdn import integration

    _OWNED, IMPL = integration._OWNED, integration.IMPL

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k in _OWNED else v) for k, v in b.owns.items()}
        if op_id == "gdn.core":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))


def bind_conv_sm90(entries: dict, cfg=None) -> None:
    """Retag both standalone and GDN-owned convolution entries without replacing their callables."""
    from isoexec.ops.gdn.conv_sm90.integration import IMPL

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k == "conv.short" else v) for k, v in b.owns.items()}
        if op_id == "conv.short":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))


def bind_logprobs_sm90(entries: dict, cfg=None) -> None:
    """Bind the selected log-softmax implementation into the incumbent table."""
    from isoexec.ops.logprobs.logprobs_sm90.integration import IMPL

    b = entries.get("logprobs.log_softmax")
    if b is None:
        return
    entries["logprobs.log_softmax"] = OpBinding(b.fn, IMPL, owns=dict(b.owns), pins=dict(b.pins or {}))


_ADAPTERS = {
    "norms.norms_sm90": bind_norms_sm90,
    "attention.rope_sm90": bind_rope_sm90,
    "moe.moe_sm90": bind_moe_sm90,
    "gdn.gdn_sm90": bind_gdn_sm90,
    "gdn.gdn_cpr_sm90": bind_gdn_sm90,
    "gdn.conv_sm90": bind_conv_sm90,
    "logprobs.logprobs_sm90": bind_logprobs_sm90,
}


def bind_arch_impls(entries: dict, cfg) -> None:
    from isoexec.ops._dispatch import FAMILIES, selected

    for family in sorted(FAMILIES):
        package = selected(family)
        if package is not None:
            _ADAPTERS[package](entries, cfg)


def _widths(cfg):
    from isoexec.schema import MLA

    rms_w = {int(cfg.hidden)}
    mla_w, gated_w = set(), set()
    for mixer, _ in cfg.layers:
        if isinstance(mixer, MLA):
            if mixer.q_lora_rank:
                mla_w.add(int(mixer.q_lora_rank))
            mla_w.add(int(mixer.kv_lora_rank))
        elif type(mixer).__name__ == "GDN":
            gated_w.add(int(mixer.value_head_dim))
    return rms_w, mla_w, gated_w
