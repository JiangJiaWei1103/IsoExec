"""Debug-mode hook installation: wrap installed region impls with digest capture.

Rebinds the module or class attribute holding the currently installed impl, so whatever kernel each
side actually runs is what gets traced. No-op unless ``ISOEXEC_DEBUG_TRACE`` is set; a door
whose module is absent is skipped, never raised. A door must be the SAME mathematical point on both
sides or the comparator compares different quantities; doors whose installer asserts on the identity
of the live binding are listed in :data:`NOT_HOOKED` instead of wrapped.
"""

from __future__ import annotations

import importlib
import sys
from typing import Callable, Dict, List, Optional, Tuple

import torch

from . import trace

_wrapper_cache: Dict[Tuple[str, int], Callable] = {}

_IX = "isoexec"


def _shared_wrap(region: str, fn: Callable, **kw) -> Callable:
    """One wrapper per (region, underlying function), so multi-namespace rebinding shares one."""
    if getattr(fn, trace._WRAP_ATTR, None) is not None:
        return fn
    key = (region, id(fn))
    w = _wrapper_cache.get(key)
    if w is None or getattr(w, "_isoexec_debug_inner", None) is not fn:
        w = trace.wrap_region(region, fn, **kw)
        _wrapper_cache[key] = w
    return w


# -- case labels ------------------------------------------------------------------------------


def _engine_batch_case() -> Optional[str]:
    """decode / prefill / mixed from vLLM's forward context -- the batch composition itself.

    ``attn_metadata`` is a dict keyed by layer prefix; every entry describes the same batch.
    """
    try:
        from vllm.forward_context import get_forward_context

        md = get_forward_context().attn_metadata
    except Exception:  # noqa: BLE001 -- no vLLM, or called outside a forward context
        return None
    if isinstance(md, dict):
        md = next(iter(md.values()), None)
    nd, npf = getattr(md, "num_decodes", None), getattr(md, "num_prefills", None)
    if nd is None and npf is None:
        return None
    if nd and npf:
        return "engine_mixed"
    if nd:
        return "engine_decode"
    if npf:
        return "engine_prefill"
    return None


def _case(args, kwargs, out) -> str:
    """Region case label. Trainer: fwd vs score (grad mode). Engine: the batch composition."""
    tr = trace.get_tracer()
    if tr is None:
        return "unknown"
    if tr.side != "engine":
        return tr.default_case()
    ctx = _engine_batch_case()
    if ctx is not None:
        return ctx
    # Structural fallback: varlen kernels take a real cu_seqlens, state kernels take cu_seqlens=None
    # alongside ssm_state. Reads the call site rather than the batch, so it never overrides the above.
    cu = kwargs.get("cu_seqlens")
    if isinstance(cu, torch.Tensor) and cu.numel() >= 2:
        return "engine_prefill"
    if "cu_seqlens" in kwargs and cu is None and "ssm_state" in kwargs:
        return "engine_decode"
    return "engine"


_gdn_case = _case  # historical name for the gdn.core case function


def _out_kwarg(name: str) -> Callable:
    """Digest the buffer a void door filled, since it returns None."""

    def pick(args, kwargs, out):
        return out if out is not None else kwargs.get(name)

    return pick


def _first(args, kwargs, out):
    """Doors that return ``(tensor, bias|None)``: the bias is a Parameter, not a region output."""
    return out[0] if isinstance(out, tuple) and out else out


# -- the door table ---------------------------------------------------------------------------
#
# (region, module path, attribute, import_ok, kwargs for wrap_region). ``attribute`` may be
# "Class.method"; ``import_ok`` False means "wrap only if already imported" (vLLM, which must never
# be imported into a trainer process).

DOORS: Tuple[Tuple[str, str, str, bool, dict], ...] = (
    # -- attention -------------------------------------------------------------------------
    ("attention.core.gqa", f"{_IX}.ops.attention.megatron_varlen_attn", "TorchVarlenCoreAttn.forward", True, {}),
    ("attention.core.gqa", f"{_IX}.runtimes.vllm.gptmodel_vllm", "MegatronCoreAttnToVLLM.forward", False, {}),
    # -- collectives -----------------------------------------------------------------------
    (
        "collectives.row_parallel",
        "megatron.core.tensor_parallel.layers",
        "RowParallelLinear.forward",
        True,
        {"out_fn": _first},
    ),
    ("collectives.tree_all_reduce", f"{_IX}.ops.collectives.pik.allreduce", "tree_all_reduce", True, {}),
    ("collectives.tree_all_reduce", f"{_IX}.ops.collectives.pik.linear", "tree_all_reduce", True, {}),
    # -- gdn -------------------------------------------------------------------------------
    ("conv.short", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_causal_conv", True, {}),
    ("conv.short", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_causal_conv_batched", True, {}),
    ("conv.short", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_native_conv", True, {}),
    ("conv.short", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_causal_conv", True, {}),
    ("conv.short", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr_state", "gdn_causal_conv", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_core", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_native_core", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_native_cpr", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_recurrent_kernel", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_native_core_kernel", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_core", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_recurrent_kernel", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_native_core_kernel", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr", "gdn_native_cpr", True, {}),
    ("gdn.core", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr_state", "gdn_native_cpr", True, {}),
    ("gdn.gating", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_gate_and_beta", True, {}),
    ("gdn.gating", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_gate_and_beta", True, {}),
    ("gdn.gating", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr", "native_matched_prep", True, {}),
    ("gdn.gating", "megatron.core.ssm.gated_delta_net", "GatedDeltaNet._compute_g_and_beta", True, {}),
    ("gdn.l2norm", f"{_IX}.ops.gdn.gdn_sm90.gdn_ops", "gdn_l2norm", True, {}),
    ("gdn.l2norm", f"{_IX}.ops.gdn.gdn_sm90.gdn_recurrent_state", "gdn_l2norm", True, {}),
    ("gdn.state", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr", "chunk_boundary_states", True, {}),
    ("gdn.state", f"{_IX}.ops.gdn.gdn_sm90.gdn_cpr_state", "entry_read", True, {}),
    # -- logprobs --------------------------------------------------------------------------
    (
        "logprobs.lm_head_slice",
        f"{_IX}.runtimes.vllm.gptmodel_vllm",
        "GPTModelVLLMWrapper.compute_logits",
        False,
        {},
    ),
    (
        "logprobs.log_softmax",
        "skyrl.backends.skyrl_train.distributed.megatron.model_utils",
        "_ix_logprobs_apply",
        True,
        {},
    ),
    ("logprobs.log_softmax", "vllm.v1.sample.sampler", "Sampler.compute_logprobs", False, {}),
    # -- mm (allow-listed off by default: fires on every projection of every layer) ---------
    ("mm", "vllm.model_executor.layers.batch_invariant", "matmul_persistent", False, {}),
    # -- moe -------------------------------------------------------------------------------
    ("moe.combine", "megatron.core.transformer.moe.moe_utils", "unpermute", True, {}),
    ("moe.combine", "megatron.core.transformer.moe.token_dispatcher", "unpermute", True, {}),
    (
        "moe.route_mechanics",
        "megatron.core.transformer.moe.token_dispatcher",
        "MoEAllGatherTokenDispatcher.dispatch_postprocess",
        True,
        {},
    ),
    (
        "moe.epilogue",
        f"{_IX}.ops.moe.moe_sm90.moe_epilogue_kernel",
        "invoke_fused_moe_fc1_glu_kernel",
        True,
        {"out_fn": _out_kwarg("C")},
    ),
    ("moe.expert_mlp", "megatron.core.transformer.moe.experts", "SequentialMLP.forward", True, {"out_fn": _first}),
    # SELECTION, not scoring: `topk_routing_with_score_function` and `TopKRouter.routing` both
    # take LOGITS and return the routing map, which schema 3 puts in `moe.route_mechanics`. The
    # scoring half (`TopKRouter.gating`, the fp32 GEMM) is what `moe.route_score` names, and it has
    # no door: on the unified path it is a stage callable the staged executor digests itself.
    ("moe.route_mechanics", "megatron.core.transformer.moe.moe_utils", "topk_routing_with_score_function", True, {}),
    ("moe.route_mechanics", "megatron.core.transformer.moe.router", "topk_routing_with_score_function", True, {}),
    (
        "moe.route_mechanics",
        "megatron.core.transformer.moe.token_dispatcher",
        "topk_routing_with_score_function",
        True,
        {},
    ),
    ("moe.route_mechanics", "megatron.core.transformer.moe.router", "TopKRouter.routing", True, {}),
    ("moe.weights", f"{_IX}.ops.moe.moe_sm90.moe_fused_weights", "fused_expert_weights", True, {}),
    # -- norms -----------------------------------------------------------------------------
    ("norms.gated_out", "megatron.core.ssm.gated_delta_net", "GatedDeltaNet._apply_gated_norm", True, {}),
    ("rope.apply", "megatron.core.models.common.embeddings.rope_utils", "_apply_rotary_pos_emb_bshd", True, {}),
)

# Region -> why there is no door. Read together with DOORS this covers every registry region.
_UNIFIED_ONLY = (
    "schema-3 region of the unified model only: the bridge-built path executes this stage inside a "
    "megatron module with no dedicated callable to wrap, and the unified model's staged executor "
    "(common/, runtimes/eager/) publishes stage-boundary hashes itself (round-4 D7), so a door here "
    "would digest nothing the old path runs and duplicate what the new path records."
)
NOT_HOOKED: Dict[str, str] = {
    "logprobs_sm90.log_softmax": (
        "the standalone declaration of the SM90 fp32 log-softmax (ops/logprobs/logprobs_sm90, recipe v1). No "
        "door: no OpTable binds THIS op id. Both hosts bind the SAME impl on the existing "
        "`logprobs.log_softmax` seam instead (ops/logprobs/logprobs_sm90/integration.bind, reached from "
        "ops/_dispatch), and that region carries its own door -- so a door here would digest "
        "the same kernel twice under a name no table resolves. The op id is kept because it is what "
        "the family's contract test reads its ImplSpec off."
    ),
    "gdn_sm90.core": (
        "the standalone declaration of the SM90 token recurrence (ops/gdn/gdn_sm90, recipe v1). No door: no "
        "OpTable binds THIS op id. Both hosts bind the existing `gdn.core` seam instead -- which SUBSUMES "
        "the conv, the l2norm and the gating -- and that region carries its own doors, so a door here "
        "would digest the same kernel again under a name no table resolves. The op id is kept because it "
        "is what the family's contract test reads its ImplSpec off."
    ),
    "moe_sm90.fc1": (
        "the first expert GEMM without the GLU epilogue (backward recompute) (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "moe_sm90.fc1_glu": (
        "the fused first expert GEMM + SiLU-mul + probs epilogue (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "moe_sm90.fc2": (
        "the second expert GEMM with the fixed-width fc2 leaf tree (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "moe_sm90.route": (
        "the routing plan build (counts, offsets, permuted row ids) (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "moe_sm90.dispatch": (
        "the row gather into permuted order (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "moe_sm90.combine": (
        "the k-order fp32 fold back to token order (ops/moe/moe_sm90, recipe v1). No door: no OpTable binds THIS op id -- it is a "
        "SUB-STAGE of the `moe.expert_mlp` / `moe.combine` regions, which are what both hosts bind "
        "and which carry their own doors. A door here would digest the same kernel again under a "
        "name no table resolves. The op id is kept because it is what the family's contract test "
        "reads its ImplSpec off."
    ),
    "norms_sm90.add_rms": (
        "the standalone fused residual-add + RMSNorm of ops/norms/norms_sm90 (recipe v1). No door: no "
        "OpTable binds it yet -- common/block.py adds the residual in its own `residual.add.*` op, "
        "so the fused form has no seam to be installed at, and the trainer/engine norm sites that "
        "ARE bound (norms.rms.*, norms.mla, norms.gated_out) carry their own doors."
    ),
    "moe.route_score": (
        "the schema-3 SCORE half -- mcore TopKRouter.gating's fp32 `torch.mm`, and nothing else. "
        "No door: it is a bare aten call inside a method, so the only wrappable callable is the "
        "`mm` provider the mm door already covers, and on the unified path it is a stage callable "
        "the staged executor digests itself (round-4 D7). The bridge doors that used to be filed "
        "under this region -- topk_routing_with_score_function, TopKRouter.routing -- take LOGITS "
        "and return the routing map, so they are `moe.route_mechanics` doors and are listed there."
    ),
    "mlp.act": (
        "the dense-MLP activation stage. No door: the unified path binds it as a stage callable of "
        "the staged executor (common/mlp.py), which the layer-level door already digests, and the "
        "bridge-built dense path that would have needed its own door is deleted."
    ),
    "collectives.tp_copy": (
        "the trainer's column-parallel input wire (ops/collectives/tp_bytes.py). Its FORWARD is "
        "``x.view_as(x)``: there is no value to digest that the module's own stage-boundary hash "
        "does not already carry, since the tensor it returns IS the tensor that went in. Its "
        "BACKWARD is a reduction, and the backward tier is outside the forward bitwise contract -- the gradient gate compares it, not a door."
    ),
    "collectives.all_gather": (
        "the trainer's kv activation gather (ops/collectives/tp_bytes.py). No door: it is "
        "installed as a per-module ATTRIBUTE partially applied to that row's rank-slot window "
        "(``Attention.kv_gather``), so there is no single module-level callable to wrap; its output "
        "is the ``k``/``v`` the mixer's own stage boundary already hashes, and its adjoint is "
        "backward-tier."
    ),
    "attention.gate": _UNIFIED_ONLY,
    "attention.core.mla": _UNIFIED_ONLY,
    "embed.lookup": _UNIFIED_ONLY,
    "logprobs.head": _UNIFIED_ONLY,
    "moe.shared_expert": _UNIFIED_ONLY,
    "norms.qk": _UNIFIED_ONLY,
    "norms.rms.pre_attn": _UNIFIED_ONLY,
    "norms.rms.pre_mlp": _UNIFIED_ONLY,
    "norms.rms.final": _UNIFIED_ONLY,
    "norms.mla": _UNIFIED_ONLY,
    "residual.add.attn": _UNIFIED_ONLY,
    "residual.add.mlp": _UNIFIED_ONLY,
}

# Regions whose door only partially covers the op, recorded so coverage never overstates itself.
PARTIAL: Dict[str, str] = {
    "gdn.state": (
        "read side only (gdn_cpr.chunk_boundary_states, gdn_cpr_state.entry_read). The state is "
        "mutated IN PLACE in the private pool / vLLM mamba kv-cache; every write door returns "
        "None or a row count, so there is no value to digest at the write."
    ),
    "gdn.gating": "subsumed by gdn.core in both of its impls (registry subsumption).",
    "gdn.l2norm": "subsumed by gdn.core in both of its impls (registry subsumption).",
    "moe.expert_mlp": (
        "the fused stages (moe.weights / moe.epilogue, no longer regions) keep their own door "
        "labels so per-stage digests stay comparable; the trainer's SequentialMLP.forward door is "
        "the region-level one."
    ),
    "logprobs.lm_head_slice": "engine only, and a pure passthrough unless SPLIT_LM_HEAD is on.",
    "mm": "hooked but OFF by default -- see trace.HIGH_VOLUME_REGIONS; enable with ISOEXEC_DEBUG_REGIONS=+mm.",
}


def _resolve(module_path: str, attr: str, import_ok: bool):
    """(holder, name, current value) for a module or ``Class.method`` attribute, or None."""
    mod = sys.modules.get(module_path)
    if mod is None:
        if not import_ok:
            return None
        try:
            mod = importlib.import_module(module_path)
        except Exception:  # noqa: BLE001 -- an absent runtime is a skipped door, not a failure
            return None
    holder, name = mod, attr
    if "." in attr:
        cls_name, name = attr.split(".", 1)
        holder = getattr(mod, cls_name, None)
        if holder is None:
            return None
    if isinstance(holder, type):
        # Through __dict__, not getattr: getattr runs the descriptor protocol and a staticmethod
        # would come back as a plain function, then be rebound as an ordinary method. The MRO walk
        # keeps inherited doors resolvable; setattr still lands on `holder`.
        cur = next((k.__dict__[name] for k in holder.__mro__ if name in k.__dict__), None)
    else:
        cur = getattr(holder, name, None)
    return (holder, name, cur) if cur is not None else None


def _install_door(region: str, module_path: str, attr: str, import_ok: bool, kw: dict) -> bool:
    res = _resolve(module_path, attr, import_ok)
    if res is None:
        return False
    holder, name, cur = res
    raw = cur.__func__ if isinstance(cur, (staticmethod, classmethod)) else cur
    if not callable(raw) or getattr(raw, trace._WRAP_ATTR, None) is not None:
        return False
    wrapped = _shared_wrap(region, raw, case_fn=_case, **kw)
    if isinstance(cur, staticmethod):
        wrapped = staticmethod(wrapped)
    elif isinstance(cur, classmethod):
        wrapped = classmethod(wrapped)
    try:
        setattr(holder, name, wrapped)
    except Exception:  # noqa: BLE001 -- a read-only binding is a skipped door, not a failure
        return False
    return True


#: Door labels that are FUSED STAGES rather than registry regions, and the region each folds into.
#: ``moe.expert_mlp:fused`` absorbs the weight staging, the epilogue and the block map into one
#: kernel, so a door on any of the three is a door on the expert MLP.
FOLDED_DOOR_LABELS: Dict[str, str] = {
    "moe.weights": "moe.expert_mlp",
    "moe.epilogue": "moe.expert_mlp",
    # M6.4 retired the `gdn.state` OpSpec: state is HOST-owned (design 00 section 2.5), so it was a
    # binding that no OpTable could hold and no digest could see. Its two read doors survive and are
    # attributed to the region whose kernel owns the state -- which is what `region_ids` said too.
    "gdn.state": "gdn.core",
}


def _door_targets(label: str, registry) -> List[str]:
    """The registry regions a door label covers: itself when it is a registered op; every
    ``<label>.<stage>`` op for a FAMILY label (the class-level RMSNorm door); the owning op for a
    label that a fused engine kernel absorbed (``FOLDED_DOOR_LABELS``)."""
    if registry.has_op(label):
        return [label]
    family = [name for name in registry.ops if name.startswith(label + ".")]
    if family:
        return family
    # A retired id that folds into a host region: the fused kernel absorbed the stage, so the door
    # covers the owner. The map lived in `core/region_ids.FOLDED_OP_IDS`, which existed to
    # canonicalize install ATTESTATIONS onto the ids the contract named; the attestations went with
    # the contract and this file is the last reader, so the three rows live here now.
    owner = FOLDED_DOOR_LABELS.get(label)
    return [owner] if owner and registry.has_op(owner) else []


def coverage() -> Dict[str, dict]:
    """Region -> {status, doors, note}: what this table covers and what it deliberately does not.

    Door labels are schema-3 region ids, a family label (``norms.rms``) or a fused-stage label
    (``moe.weights``); each is attributed to the registry region(s) it covers, so the partition over
    the registry is exact. A label covering more than its own region is ``partial`` and says why.
    """
    from ..core.registry_build import build_registry

    reg = build_registry()
    out: Dict[str, dict] = {}
    for label, mod, attr, _imp, _kw in DOORS:
        targets = _door_targets(label, reg) or [label]
        for region in targets:
            note = PARTIAL.get(region) or (PARTIAL.get(label) if label != region else None)
            ent = out.setdefault(region, {"status": "hooked", "doors": [], "note": note})
            ent["doors"].append(f"{mod}:{attr}" if label == region else f"{mod}:{attr} [as {label}]")
            if region in PARTIAL or label != region:
                ent["status"] = "partial"
                ent["note"] = ent["note"] or note
    for region, why in NOT_HOOKED.items():
        out[region] = {"status": "not_hooked", "doors": [], "note": why}
    return out


def _decoder_layers(obj) -> List:
    """Every decoder layer reachable from ``obj``: a module, or an iterable of them.

    Megatron's virtual pipeline gives a list of GPTModel chunks with no ``.decoder``; each chunk's
    layers carry the global ``layer_number``, so a flat walk is correct.
    """
    if obj is None:
        return []
    # Unwrap the .module chain first: a chunk usually arrives inside DistributedDataParallel and
    # Float16Module, neither of which forwards `.decoder`.
    inner, depth = obj, 0
    while inner is not None and depth < 8:
        layers = getattr(getattr(inner, "decoder", None), "layers", None)
        if layers is not None:
            return list(layers)
        inner, depth = getattr(inner, "module", None), depth + 1
    if isinstance(obj, torch.nn.Module):
        return []
    try:
        chunks = list(obj)
    except TypeError:  # not a module and not iterable: nothing to walk
        return []
    out: List = []
    for chunk in chunks:
        out.extend(_decoder_layers(chunk))
    return out


def install_layer_context_hooks(gpt_modules) -> int:
    """Publish the running decoder layer's index to every region door inside its forward.

    ``gpt_modules`` may be one GPTModel or the list of virtual-pipeline chunks. Wraps
    ``layer.forward`` with a thread-local ``layer_context`` only; it records nothing itself.
    ``layer_number`` is megatron's 1-based index INCLUDING the pipeline offset, so ``- 1`` is a
    global layer id and trainer (PP>1) and engine (PP=1) records align.
    """
    if not trace.enabled():
        return 0
    n = 0
    for i, layer in enumerate(_decoder_layers(gpt_modules)):
        cur = getattr(layer, "forward", None)
        if cur is None or getattr(cur, "_isoexec_debug_layer_ctx", None) is not None:
            continue
        num = getattr(layer, "layer_number", None)
        idx = num - 1 if isinstance(num, int) else i

        def wrapped(*args, _fn=cur, _idx=idx, **kwargs):
            with trace.layer_context(_idx):
                return _fn(*args, **kwargs)

        wrapped._isoexec_debug_layer_ctx = idx
        wrapped.__name__ = getattr(cur, "__name__", "forward")
        wrapped.__wrapped__ = cur
        try:
            layer.forward = wrapped
        except Exception:  # noqa: BLE001 -- a frozen module is a skipped layer, not a failure
            continue
        n += 1
    return n


# Historical name; the engine call site in runtimes/vllm/gptmodel_vllm.py still uses it.
install_gdn_layer_hooks = install_layer_context_hooks


def install_debug_hooks(model=None) -> int:
    """Install every region door reachable in this process. Returns bindings wrapped (0 = off).

    ``model`` (optional) is this process's GPTModel; passing it installs the layer-index context
    on both sides. Without it the trainer falls back to ``layer_src="call_order"``.
    """
    if not trace.enabled():
        return 0
    tr = trace.get_tracer()
    n = 0
    hooked: Dict[str, int] = {}
    for region, mod, attr, import_ok, kw in DOORS:
        if not tr.wants(region):
            continue
        if _install_door(region, mod, attr, import_ok, kw):
            n += 1
            hooked[region] = hooked.get(region, 0) + 1
    tr.regions_hooked.update(hooked)
    nlayer = install_layer_context_hooks(model) if model is not None else 0
    from . import thash

    backend = "unknown"
    try:
        thash.preload()  # compile now, not inside the first traced forward
        backend = thash.digest_backend(_probe_device())
    except Exception as e:  # noqa: BLE001 -- JIT on first use is a slowdown, not a failure
        backend = f"unprobed ({type(e).__name__})"
    cov = coverage()
    off = sorted(r for r in cov if r not in hooked)
    print(
        f"[ISOEXEC-DEBUG] tracing ON: {n} binding(s) over {len(hooked)} region(s) wrapped, "
        f"{nlayer} layer-context hook(s), side={tr.side}, rank={tr.rank} (via {tr.rank_src}), "
        f"sample=1/{tr.sample}, ladder={'on' if tr.ladder else 'off'}, "
        f"segments={tr.segment_rows or 'off'}, digest={backend} "
        f"-> {tr.path}\n[ISOEXEC-DEBUG] regions live: {sorted(hooked)}\n"
        f"[ISOEXEC-DEBUG] regions with no door here: {off}",
        flush=True,
    )
    return n


def _probe_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _install_moe_router() -> int:
    """Back-compat shim for the pre-table API; installs just the routing doors (schema-3
    `moe.route_mechanics` -- the pre-split `moe.router`'s doors all wrap SELECTION)."""
    return sum(_install_door(r, m, a, i, k) for r, m, a, i, k in DOORS if r == "moe.route_mechanics")


def _install_gdn_core() -> int:
    """Back-compat shim for the pre-table API; installs just the gdn.core doors."""
    return sum(_install_door(r, m, a, i, k) for r, m, a, i, k in DOORS if r == "gdn.core")


def smoke_install_report() -> List[Tuple[str, str, str, bool]]:
    """(region, module, attr, resolved) for every door -- the import-only arming check."""
    return [(r, m, a, _resolve(m, a, i) is not None) for r, m, a, i, _k in DOORS]
