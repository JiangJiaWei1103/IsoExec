"""Architecture adapters for the independent flat-table parity oracle only."""

from __future__ import annotations

from .bindings import OpBinding


def bind_norms_sm90(entries: dict, cfg) -> None:
    """Rebind the norm entries of a host table IN PLACE (call through ``ops/_dispatch``).

    THE TREE PATH IS ``ops/norms/resolve.py``. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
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
    """Rebind the rope / q-k-norm entries of a host table IN PLACE (call through ``ops/_dispatch``).

    THE TREE PATH IS ``ops/attention/resolve.py`` for ``rope.apply`` and ``ops/norms/resolve.py`` for the fused
    ``norms.qk``, each answering for the op id its own family owns. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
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
    """Bind ``moe.expert_mlp`` on a host table IN PLACE (call through ``ops/_dispatch``).

    A dense model has no expert region to bind.

    THE TREE PATH IS ``ops/moe/resolve.py``, which states ``ACT`` on the resolution the same way this pins it. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
    from isoexec.ops.moe.moe_sm90.integration import ACT, IMPL, expert_mlp

    incumbent = entries.get("moe.expert_mlp")
    if incumbent is None or not any(m.is_moe for _, m in cfg.layers):
        return
    # `leaves` is the ETP=1 fc2 leaf count the contract pins on this entry; shard() divides it later.
    leaves = int((incumbent.pins or {}).get("leaves", 8))
    entries["moe.expert_mlp"] = OpBinding(expert_mlp, IMPL, pins={"leaves": leaves, "leaf_dtype": "bf16", "act": ACT})


def bind_gdn_sm90(entries: dict, cfg=None) -> None:
    """Retag ``gdn.core`` on a host table IN PLACE (call through ``ops/_dispatch``).

    The callables are unchanged: the trainer's already dispatches to :func:`gdn_sm90_core` and the
    engine's builds ``Sm90GDN`` on the arch that selects this package; this names what they run.
    Pins are kept as the host set them -- the digest reads only the inputs this impl declares, and
    it declares none.

    The retag follows the op ids WHEREVER they occur, including as values inside another binding's
    ``owns``: the one kernel computes the l2norm and the gate too, so a binding that folds them in
    must name THIS impl id for them, not the eager core's. That used to be smuggled in by both
    impls sharing one twin class, which is what let one class name four ops.

    THE TREE PATH IS ``ops/gdn/resolve.py``, which reads this module's ``IMPL`` and ``_OWNED``. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
    from isoexec.ops.gdn.gdn_sm90.integration import _OWNED, IMPL

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k in _OWNED else v) for k, v in b.owns.items()}
        if op_id == "gdn.core":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))


def bind_conv_sm90(entries: dict, cfg=None) -> None:
    """Retag ``conv.short`` IN PLACE (call through ``ops/_dispatch``); the callable is unchanged --
    it resolves the conv :func:`install` rebound.

    ``conv.short`` occurs two ways and both are retagged: standalone, as the trainer binds it, and
    as a value inside the engine's ``gdn.core.owns``, where the fused core computes the conv rather
    than calling it. They are the same op id naming the same kernel, so the seam rewrites both.

    THE TREE PATH IS ``ops/gdn/resolve.py``. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
    from isoexec.ops.gdn.conv_sm90.integration import IMPL

    for op_id, b in list(entries.items()):
        owned = {k: (IMPL if k == "conv.short" else v) for k, v in b.owns.items()}
        if op_id == "conv.short":
            entries[op_id] = OpBinding(b.fn, IMPL, owns=owned, pins=dict(b.pins or {}))
        elif owned != dict(b.owns):
            entries[op_id] = OpBinding(b.fn, b.impl_id, owns=owned, pins=dict(b.pins or {}))


def bind_logprobs_sm90(entries: dict, cfg=None) -> None:
    """Bind the architecture-selected log-softmax implementation to a host table.

    THE TREE PATH IS ``ops/logprobs/resolve.py``. This retagger and that resolver make ONE statement about
    the same selected package, which is why both read the impl id from the module constant above:
    they cannot name different kernels for one op without that constant changing under both.
    ``bind`` is the host-``OpTable`` path only; a placed ``isoexec.nn`` tree never reaches it.
    """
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
    "gdn.conv_sm90": bind_conv_sm90,
    "logprobs.logprobs_sm90": bind_logprobs_sm90,
}


def bind_arch_impls(entries: dict, cfg) -> None:
    from ...ops._dispatch import FAMILIES, selected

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
