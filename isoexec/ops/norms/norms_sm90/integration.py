"""OpTable bindings for norms_sm90, selected on both hosts by ``ops/_dispatch`` (arch ``sm90``).

Recipe v1 is a different rounding schedule from ``norms.rms:eager_zero_centered / fused /
eager_torch_rms``, ``norms.mla:eager_torch_rms`` and ``norms.gated_out:eager / fused``, so the trainer
and the engine must switch together: both hosts' table builders call ``bind_arch_impls``, which
reaches :func:`bind` here.

What :func:`bind` installs (widths are checked at bind time; an unsupported width refuses rather
than falling back to a different recipe):

* ``norms.rms.{pre_attn,pre_mlp,final}`` -> ``sm90_rms_v1`` (plain or zero-centred per ``cfg.norm``)
* ``norms.mla``                          -> ``sm90_rms_v1`` (plain; GLM q_a / kv_a latent norms)
* ``norms.gated_out``                    -> ``sm90_gated_v1`` (GDN output norm)

``norms.qk`` belongs to rope_sm90 and is not touched. The fused residual-add + norm
(``ops.add_rms_norm``) has no table seam yet: ``common/block.py`` adds the residual in its own op.
"""

from __future__ import annotations

RMS_IMPL = "sm90_rms_v1"
GATED_IMPL = "sm90_gated_v1"
RMS_STAGES = ("norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final")


def rms(zero_centered: bool):
    """``norms.rms.*`` / ``norms.mla`` callable: ``fn(x, w, eps) -> y`` (same shape as ``x``)."""
    from .ops import rms_norm

    def fn(x, w, eps):
        return rms_norm(x, w, eps, zero_centered)

    return fn


def gated(zero_centered: bool = True):
    """``norms.gated_out`` callable: ``fn(x [T, hv, dv], z [T, hv, dv], w, eps) -> [T, hv*dv]``."""
    from .ops import gated_rms_norm

    def fn(x, z, w, eps):
        return gated_rms_norm(x, z, w, eps, zero_centered)

    return fn


def _widths(cfg):
    from ....schema import MLA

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


def bind(entries: dict, cfg) -> None:
    """Rebind the norm entries of a host table IN PLACE (call through ``ops/_dispatch``).

    THE TREE PATH IS ``ops/norms/resolve.py``. This retagger and that resolver make ONE statement about the same
    selected package, which is why both read the impl id from the module constant above rather than
    spelling it twice: they cannot name different kernels for one op without that constant changing
    under both. ``bind`` stays for as long as a host assembles an ``OpTable`` (``runtimes/*/``) and
    goes with the host tables in migration step 8 (``docs/nn-component-api.md`` section 9); a placed
    ``isoexec.nn`` tree never reaches it.
    """
    from ....core.bindings import OpBinding
    from .ops import supported_width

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


__all__ = ["GATED_IMPL", "RMS_IMPL", "bind", "gated", "rms"]
