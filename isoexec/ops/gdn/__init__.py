"""Architecture-neutral gdn API; importing the facade does not load kernel providers."""

from .._dispatch import exported as _exported

_EXPORTS = {
    "CPR_LAYERS": ("gdn_cpr_state", "CPR_LAYERS"),
    "GDN_CPR_MIN_STATE_SHAPES": ("gdn_ops", "GDN_CPR_MIN_STATE_SHAPES"),
    "IMPL": ("integration", "IMPL"),
    "Plan": ("ops", "Plan"),
    "RecurrentGDN": ("gdn_recurrent_state", "RecurrentGDN"),
    "_HOST_BOOKKEEPING_STATS": ("gdn_recurrent_state", "_HOST_BOOKKEEPING_STATS"),
    "causal_conv1d_metadata": ("packed_meta_cache", "causal_conv1d_metadata"),
    "choose_plan": ("ops", "choose_plan"),
    "chunked_prefill_enabled": ("gdn_recurrent_state", "chunked_prefill_enabled"),
    "conv_metadata": ("conv_metadata", None),
    "cpr_mode": ("gdn_ops", "cpr_mode"),
    "decode": ("ops", "decode"),
    "defer_ab": ("gdn_fused_split", "defer_ab"),
    "fla_chunk_size": ("gdn_ops", "fla_chunk_size"),
    "flush_slot_maps": ("gdn_recurrent_state", "flush_slot_maps"),
    "fused_rows_census": ("gdn_cpr_rows", "fused_rows_census"),
    "fused_split_census": ("gdn_fused_split", "fused_split_census"),
    "gdn_batch_invariant": ("gdn_batch_invariant", None),
    "gdn_conv_vjp_triton": ("gdn_conv_vjp_triton", None),
    "gdn_cpr": ("gdn_cpr", None),
    "gdn_cpr_min_pages": ("gdn_ops", "gdn_cpr_min_pages"),
    "gdn_cpr_rows": ("gdn_cpr_rows", None),
    "gdn_cpr_scatter": ("gdn_cpr_scatter", None),
    "gdn_cpr_sleep": ("gdn_cpr_sleep", None),
    "gdn_cpr_state": ("gdn_cpr_state", None),
    "gdn_fla_backward": ("gdn_fla_backward", None),
    "gdn_fused_split": ("gdn_fused_split", None),
    "gdn_matched_prep_gate": ("gdn_matched_prep_gate", None),
    "gdn_native_conv": ("gdn_ops", "gdn_native_conv"),
    "gdn_native_core_bv64": ("gdn_native_core_bv64", None),
    "gdn_native_cpr": ("gdn_ops", "gdn_native_cpr"),
    "gdn_native_kernels_enabled": ("gdn_ops", "gdn_native_kernels_enabled"),
    "gdn_ops": ("gdn_ops", None),
    "gdn_recurrent_state": ("gdn_recurrent_state", None),
    "integration": ("integration", None),
    "layer_batched_resync": ("gdn_cpr_state", "layer_batched_resync"),
    "native_core_census": ("gdn_native_core_bv64", "native_core_census"),
    "native_cpr_entry_census": ("gdn_ops", "native_cpr_entry_census"),
    "native_state_enabled": ("gdn_recurrent_state", "native_state_enabled"),
    "ops": ("ops", None),
    "packed_meta_cache": ("packed_meta_cache", None),
    "pin_fla_autotune_configs": ("gdn_batch_invariant", "pin_fla_autotune_configs"),
    "pin_gdn_rmsnorm_rows_per_block": ("gdn_batch_invariant", "pin_gdn_rmsnorm_rows_per_block"),
    "prefill": ("ops", "prefill"),
    "recurrent_mode": ("gdn_ops", "recurrent_mode"),
    "reference": ("reference", None),
}

__all__ = list(_EXPORTS)
__all__ += ["build_state_pool", "gdn_core", "refuse_incompatible_flags"]


def gdn_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size):
    """Packed GDN core with the selected provider, or the existing reference composition."""
    import torch

    from .._dispatch import backend_module, selected

    if selected("gdn") is not None:
        return backend_module("gdn", "").gdn_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens.to(torch.int32))
    reference = backend_module("gdn", "gdn_ops", reference=True)
    if int(reference.fla_chunk_size()) != int(chunk_size):
        raise ValueError(f"GDN.chunk_size {chunk_size} != the kernel's pinned chunk {reference.fla_chunk_size()}")
    hv, hk = v.shape[1], q.shape[1]
    rep = hv // hk
    if rep > 1:
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
    out = reference.gdn_native_cpr(
        q.unsqueeze(0).contiguous(),
        k.unsqueeze(0).contiguous(),
        v.unsqueeze(0).contiguous(),
        alpha.unsqueeze(0).contiguous(),
        beta.unsqueeze(0).contiguous(),
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens.to(torch.int32),
    )
    return out.squeeze(0)


def build_state_pool(**kwargs):
    """Construct the state implementation matching the selected GDN arithmetic."""
    from .._dispatch import backend_module, selected

    if selected("gdn") is not None:
        return backend_module("gdn", "").build_state_pool(**kwargs)
    return backend_module("gdn", "gdn_cpr_state", reference=True).build_cpr_gdn(**kwargs)


def refuse_incompatible_flags():
    """Validate selected-provider flags; the CPU/reference path installs no GPU state provider."""
    from .._dispatch import backend_module, selected

    if selected("gdn") is not None:
        backend_module("gdn", "").refuse_incompatible_flags()


def __getattr__(name):
    return _exported("gdn", name, _EXPORTS)


def __dir__():
    return sorted(set(globals()) | set(__all__))
