"""Use SGLang's mamba slot lifecycle without allocating its unused native GDN tensors."""

from __future__ import annotations

import os
from dataclasses import fields
from functools import wraps

from isoexec.runtimes.engine_ops import BindingError


def align_mamba_track(req, entry, chunk_size: int):
    """Keep the cache key and its CPR snapshot at the same absolute chunk boundary.

    SGLang otherwise tracks relative to an unfinished prefill's prefix, which
    need not itself end at a CPR chunk boundary.
    """
    if not entry.track_mask:
        return entry
    position = req.kv.mamba_last_track_seqlen // chunk_size * chunk_size
    if position <= req.prefix_len:
        raise BindingError("GDN tracked position must advance beyond the active prefix")
    req.kv.mamba_last_track_seqlen = position
    return entry._replace(track_seqlen=position)


def mamba_track_for_request_state(prepare):
    """Wrap the scheduler's track plan only for SglangModel's request-owned state."""
    @wraps(prepare)
    def tracked(self, req):
        entry = prepare(self, req)
        if not entry.track_mask or getattr(self.model_config.hf_config, "isoexec", None) is None:
            return entry
        from ._binding import request_state_enabled

        if not request_state_enabled():
            return entry
        from isoexec.ops import gdn

        return align_mamba_track(req, entry, int(gdn.fla_chunk_size()))

    return tracked


def gdn_metadata_for_request_state(initialize):
    """The bound GDN pool produces its snapshots; FlashInfer's h indices are unused."""
    @wraps(initialize)
    def initialized(self, runner):
        initialize(self, runner)
        work_bytes = getattr(runner.model, "state_work_bytes_per_request", lambda: 0)
        if work_bytes():
            self.kernel_dispatcher.extend_kernel.uses_state_checkpoints = False

    return initialized


class _StateParams:
    def __init__(self, native, bytes_per_slot: int):
        self._native = native
        self.mamba_cache_per_req = bytes_per_slot

    def __getattr__(self, name):
        return getattr(self._native, name)


class _StateConfig:
    def __init__(self, native, bytes_per_slot: int, layer_ids: tuple[int, ...]):
        self._native = native
        self.mamba2_cache_params = _StateParams(native.mamba2_cache_params, bytes_per_slot)
        self.isoexec_mamba_layer_ids = layer_ids

    def __getattr__(self, name):
        return getattr(self._native, name)


def _request_capacity(config, schedule, total_rest_memory, remaining, slots, ratio, state_bytes):
    """Spend KV bytes on request state only when existing KV capacity constraints still fit."""
    if (os.environ.get("ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY", "1") == "0"
            or config.pp_size != 1 or not callable(getattr(config, "config_from_budget", None))):
        return remaining
    native = config.mambaish_config.isoexec_native_slot_bytes
    context_len = getattr(config.model_config, "context_len", 0)
    fraction = schedule.mamba_full_memory_ratio
    if native <= 0 or context_len <= 0 or fraction <= 0:
        return remaining
    budget = total_rest_memory * (1 << 30) * fraction / (1 + fraction)
    target = int((budget - native) // native)
    candidate = total_rest_memory - state_bytes(target) / (1 << 30)
    if target <= slots or candidate <= 0:
        return remaining
    requests = target // ratio
    requested = getattr(schedule, "max_running_requests", None)
    if requested is not None:
        requests = min(requests, max(1, requested // config.attn_dp_size))
    if requests <= slots // ratio:
        return remaining
    required_tokens = max(context_len, 2 * requests, getattr(schedule, "max_prefill_tokens", 0) or 0)
    from sglang.srt.mem_cache.kv_cache_configurator import get_context

    context = get_context()
    accepted = False
    try:
        context.override("isoexec.gdn.request_capacity_candidate", max_mamba_cache_size=target)
        kv = config.config_from_budget(int(candidate * (1 << 30)))
        accepted = kv.max_total_num_tokens >= required_tokens
        if accepted:
            print(f"[ISOEXEC-SGLANG] GDN request capacity: slots={slots}->{target}, "
                  f"request_cap={slots // ratio}->{requests}, "
                  f"KV_tokens={kv.max_total_num_tokens}, minimum_KV_tokens={required_tokens}, "
                  f"additional_state_bytes={state_bytes(target) - state_bytes(slots)}", flush=True)
            return candidate
    except (ValueError, NotImplementedError) as exc:
        print(f"[ISOEXEC-SGLANG] GDN request capacity declined: {exc}; retaining slots={slots}", flush=True)
    finally:
        if not accepted:
            context.override("isoexec.gdn.request_capacity_declined", max_mamba_cache_size=slots)
    return remaining


def configure_state_pool(runner, whole_model_bytes_per_slot: int, whole_model_work_bytes: int = 0) -> None:
    """Change this runner's sizing and factory inputs before any mamba tensor is allocated.

    The existing MambaPool still owns slot clear/copy and registered sibling states. Passing zero
    native layer IDs makes its conv/temporal tensors zero-sized while preserving their dtype and
    trailing dimensions, which SGLang's metadata backend reads. CPR supplies the actual state.
    """
    if whole_model_bytes_per_slot <= 0:
        return
    args = runner.server_args
    if not getattr(args, "disable_radix_cache", True) and getattr(args, "mamba_radix_cache_strategy", None) != "extra_buffer":
        raise BindingError("SglangModel GDN radix cache requires extra_buffer")
    refused = ("enable_int8_mamba_checkpoint", "enable_unified_memory", "enable_page_major_kv_layout",
               "enable_linear_replayssm", "enable_linear_replayssm_spec", "enable_hierarchical_cache", "enable_mixed_chunk")
    enabled = [name for name in refused if getattr(args, name, False)]
    if enabled or getattr(args, "speculative_algorithm", None) is not None:
        raise BindingError(f"SglangModel GDN state does not serve these options: {enabled}; speculative decoding must be off")
    if getattr(args, "disaggregation_mode", "null") not in (None, "null"):
        raise BindingError("SglangModel GDN state does not serve PD disaggregation")
    config = runner.kv_cache_configurator
    native = config.mambaish_config
    if native is None:
        raise BindingError("GDN layers require SGLang's mamba pool configuration")
    if getattr(native, "short_conv_layer_ids", ()) or getattr(native, "ngram_context_len", 0):
        raise BindingError("SglangModel GDN state does not serve PLE side states")
    ids = tuple(config._get_mamba_layer_ids_for_req_pool())
    # KVCacheConfigurator uses slots. Override the factory input on a runner-local subclass,
    # retaining all initialized dataclass fields without rerunning __post_init__ or modifying the
    # shared class. In particular, neither arbitrary attributes nor instance methods can be added
    # to the original configurator.
    class CPRConfigurator(type(config)):
        __slots__ = ()

        def _get_mamba_layer_ids_for_req_pool(self):
            return []

        def _handle_max_mamba_cache(self, total_rest_memory):
            from sglang.srt.mem_cache.kv_cache_configurator import get_schedule

            schedule = get_schedule()
            automatic = schedule.max_mamba_cache_size is None
            remaining = super()._handle_max_mamba_cache(total_rest_memory)
            work = self.mambaish_config.isoexec_work_bytes
            if not work:
                return remaining
            # The inherited solver charges open rows at 1 / ratio per mamba
            # slot. Correct its padding to cover a whole extra request row.
            # Bound requests by K // ratio; explicit lower R can only save bytes.
            slots = get_schedule().max_mamba_cache_size
            ratio = self._calculate_mamba_ratio()
            params = self.mambaish_config
            scale = params.isoexec_stage_scale
            charged = int(params.mamba2_cache_params.mamba_cache_per_req * scale) * (slots + 1)
            def state_bytes(count):
                return (int(params.isoexec_slot_bytes * scale) * (count + 1)
                        + int(work * scale) * (count // ratio + 1))

            remaining += (charged - state_bytes(slots)) / (1 << 30)
            if automatic and not args.disable_radix_cache:
                remaining = _request_capacity(self, schedule, total_rest_memory, remaining, slots, ratio, state_bytes)
            return remaining

    replacement = object.__new__(CPRConfigurator)
    for field in fields(config):
        if hasattr(config, field.name):
            setattr(replacement, field.name, getattr(config, field.name))
    # Only this configurator sees CPR's bytes; the model/native config object is unchanged.
    ratio = config._calculate_mamba_ratio() if whole_model_work_bytes else 1
    # Uniform per-layer rounding preserves SGLang's PP byte accounting.
    layers = len(native.mamba2_cache_params.layers)
    per_layer_work = (whole_model_work_bytes + max(layers, 1) - 1) // max(layers, 1)
    priced = whole_model_bytes_per_slot + ((per_layer_work + ratio - 1) // ratio) * layers
    replacement.mambaish_config = _StateConfig(native, priced, ids)
    replacement.mambaish_config.isoexec_slot_bytes = whole_model_bytes_per_slot
    replacement.mambaish_config.isoexec_work_bytes = whole_model_work_bytes
    replacement.mambaish_config.isoexec_native_slot_bytes = int(native.mamba2_cache_params.mamba_cache_per_req)
    # Same largest-stage fraction used by SGLang's inherited memory solver.
    scale = 1.0
    if whole_model_work_bytes and config.pp_size > 1:
        from sglang.srt.mem_cache.kv_cache_configurator import get_pp_indices

        layer_ids = native.mamba2_cache_params.layers
        scale = max(sum(start <= layer < end for layer in layer_ids)
                    for start, end in (get_pp_indices(config.model_config.num_hidden_layers, rank, config.pp_size)
                                       for rank in range(config.pp_size))) / max(layers, 1)
    replacement.mambaish_config.isoexec_stage_scale = scale
    replacement.extra_mamba_cache_bytes_per_req = 0
    # The pool factory creates empty native buffers from this list. Its scheduler-visible map is
    # restored after allocation, before metadata backends or graph capture are initialized.
    runner.kv_cache_configurator = replacement


def finish_state_pool(runner) -> None:
    """Check that native state allocated zero bytes and restore the stage's layer metadata."""
    ids = getattr(runner.kv_cache_configurator.mambaish_config, "isoexec_mamba_layer_ids", None)
    if ids is None:
        return
    request_pool = runner.req_to_token_pool
    mamba = request_pool.mamba_pool
    native_bytes = mamba.mamba_cache.mem_usage_bytes()
    if native_bytes != 0:
        raise BindingError(f"unused SGLang GDN tensors allocated {native_bytes} bytes; expected zero")
    request_pool.mamba_map = {layer_id: index for index, layer_id in enumerate(ids)}
    mamba.mamba_layer_ids = list(ids)

    def refuse_native_state(*args, **kwargs):
        raise BindingError("SglangModel reads its CPR slot state; SGLang native GDN tensors are not allocated")

    mamba.mamba2_layer_cache = refuse_native_state
    print(f"[ISOEXEC-SGLANG] SGLang native GDN state: layers={len(ids)}, allocated_bytes={native_bytes}", flush=True)
