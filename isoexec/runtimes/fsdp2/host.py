"""FSDP2 host for the unified model (design 04 section 5, Stage 4; round-4 D4; A41/A42).

The host applies exactly two transforms to the meta-constructed model, in this order:

  1. ``runtimes/parallel.py::shard_component(model, placement)`` -- the plan, ``nn.place``, TP/EP via
     pik, materialize, load. At TP=1 this is the trivial placement (== the eager host). Every
     contracted reduction lives here.
  2. ``torch.distributed.fsdp.fully_shard`` PER TRANSFORMER LAYER (``nn.DecoderBlock``), with the embedding,
     the lm head and the final norm as three separate top-level groups (and each MTP row as its own,
     never-gathered group in v1). FSDP2/DTensor is STORAGE + DP ONLY: it chunks the TP-local logical
     tensors along dim 0 across the DP mesh and all-gathers the bytes back before each group's forward;
     it never reduces a forward-relevant value. The DP gradient reduce-scatter is part of the
     uncontracted backward tier. Two scheduling knobs ride on that grouping and move no byte's value:
     the LAST group in forward order is not resharded after its forward (its backward needs it right
     away and there is nothing left to overlap the re-all-gather with), and every group issues the
     next group's all-gather explicitly (``set_modules_to_forward_prefetch``) instead of relying on
     FSDP2's implicit one-deep lookahead.

The stack's embed / final_norm / head stages read their weights as attributes (``lm.embed.weight``),
so a ``fully_shard`` on those parameter-holder modules would never see a forward; the host wraps each in
a thin STAGE MODULE whose forward IS the bound stage callable, and applies ``fully_shard`` to the
wrapper. The wrapper registers the very same ``nn.Module`` the unified model holds, so FSDP2's
parameter swap (sharded DTensor <-> unsharded plain parameter around the stage forward) is visible
through ``unified.named_parameters()`` too -- the logical FQNs are untouched.

Parameters whose dtype differs from their layer's dominant dtype (the fp32 router weight inside a bf16
MoE layer) are FSDP2 ``ignored_params``: FSDP2's reduce-scatter demands a uniform gradient dtype per
group (``_fsdp_collectives.foreach_reduce``). They stay dense REPLICATED parameters and the host
averages their gradients over the DP mesh at the end of every backward (an autograd Function on the
forward output queues the all-reduce with ``Variable._execution_engine.queue_callback``, the same
mechanism FSDP2 uses for its own root callback) -- a declared, visible step, never a silent gap.

Recompute: every span of ``recompute_span`` layers runs under
``torch.utils.checkpoint.checkpoint(use_reentrant=False)``; the first call of a span is the forward,
every later call is the re-entry, which asserts that the composition fingerprint (the ops
``nn.place`` resolved onto the tree) is unchanged since build and then re-runs the IDENTICAL layer calls -- same
``SequenceContext``, same bindings, only the aux dict it writes into is dropped. The host records
every span entry in ``recompute_log`` so a gate can prove the re-entry happened.
``recompute_span`` is pinned at 1 and any other value is refused (``_check_recompute_span``): a span is
one ``fully_shard`` unit because that is the only shape in which activation checkpointing composes with
FSDP2 at all.

Buffers: FSDP2 neither shards nor reduces them -- it collects them only to move them to the device
(``_fsdp_init.py:345-366``, ``:371-382``) and refuses to IGNORE a module that holds any
(``:237-238``). A registered buffer is therefore per-rank state that nothing keeps in step across the
DP mesh, so this host owns the step: ``broadcast_buffers(model)`` copies rank 0's bytes to every DP
rank, at build and after any weight ingress. ``_build_fsdp2_model`` is the only weight ingress this
host has today (there is no in-place ``load`` on an FSDP2-hosted model: writing through the
``unshard()`` view would be dropped by ``reshard()``), so M5's ``api.load`` must call
``broadcast_buffers`` itself when it grows one.

Weight sync: ``unsharded_for_sync(model)`` performs the explicit FSDP2 ``unshard()`` on every group so
``unified.named_parameters()`` are the TP-local LOGICAL tensors ``sync/weights.extract_weights``
expects, and ``reshard()``s on exit. ``sync_weights`` is the one-call form.

Backward: the eager-VJP tier (the autograd of the bound kernels; ``RunConfig.backward_tier == "eager"``
is the only tier this host binds). Importing this module has no side effects (A20): the FSDP2 API is
imported inside the functions that apply it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn


from ..positions import positions_from_cu_seqlens
from ...schema import (
    ModelConfig,
    Placement,
    PlacementSpec,
    RunConfig,
)
from ..parallel import ShardError, placement_spec_of, shard_component
from ..sharded import ShardedHostError, ShardedOutput, ShardedUnifiedModel
from ..sharded import broadcast_buffers as broadcast_buffers
from ..sharded import composition_fingerprint as composition_fingerprint
from ..sharded import placement_from_mesh as _placement_from_mesh

from ..sharded import dominant_dtype as _dominant_dtype
from ..sharded import sequence_context as sequence_context

HOST_NAME = "fsdp2"
EAGER_BACKWARD_TIER = "eager"


class Fsdp2InstallError(ShardedHostError):
    """A refusal at install (never a silent fallback)."""


def placement_from_mesh(*args, **kwargs):
    try:
        return _placement_from_mesh(*args, **kwargs)
    except ShardedHostError as exc:
        raise Fsdp2InstallError(str(exc)) from exc


RECOMPUTE_SPAN: int = 1  # the only admitted span; see _check_recompute_span


def _check_recompute_span(recompute_span: int) -> int:
    """Refuse any recompute span other than one ``fully_shard`` unit.

    Activation checkpointing composes with FSDP2 through exactly one mechanism: the
    ``_training_state == TrainingState.PRE_BACKWARD`` short-circuit in FSDP2's pre-forward
    (torch ``_fully_shard/_fsdp_state.py:296-304``) and post-forward (``:329-331``) hooks, which the
    checkpointed module's OWN pre-backward hook sets. Under a span of k > 1 ``fully_shard`` units in
    one ``torch.utils.checkpoint`` region the short-circuit holds for the FIRST unit only; units
    2..k re-enter the normal forward path (``:305-322``), run their full pre-/post-forward, reshard at
    the end of the re-forward and lose the backward's reverse-forward prefetch ordering. torchtitan
    nests the other way round -- ``checkpoint`` INSIDE each ``fully_shard`` unit
    (``activation_checkpoint.py:152-163`` applied per block, then ``fsdp.py:274-278``) -- which is
    span == 1 here. FSDP2 audit 2026-09-05, finding 4.
    """
    span = int(recompute_span)
    if span != RECOMPUTE_SPAN:
        raise Fsdp2InstallError(
            f"recompute_span={span}: this host admits {RECOMPUTE_SPAN} only. A recompute span is one "
            "fully_shard unit -- activation checkpointing composes with FSDP2 only through the "
            "_training_state == PRE_BACKWARD short-circuit set by the checkpointed module's own "
            "pre-backward hook (torch _fully_shard/_fsdp_state.py:296-304, :329-331); a wider span "
            "re-enters the normal forward for every unit after the first (:305-322), which reshards "
            "mid-re-forward and drops the backward prefetch order. Wrap each fully_shard unit "
            "separately (torchtitan activation_checkpoint.py:152-163 + fsdp.py:274-278)."
        )
    return span


# ======================================================================================================
# run config + the composition fingerprint
# ======================================================================================================


def default_run_config(placement: PlacementSpec, *, precision_variant: str = "bf16_cublaslt") -> RunConfig:
    """The FSDP2 host's ``RunConfig`` for a placement: CPR, the eager backward tier, no capture."""
    return RunConfig(
        profile_variant="cpr",
        precision_variant=precision_variant,
        host=HOST_NAME,
        placement=placement,
        backward_tier=EAGER_BACKWARD_TIER,
        capture_regime="none",
    )


def check_run_config(run_config: RunConfig, placement: Placement) -> None:
    """Refuse a ``RunConfig`` this host cannot honour or that disagrees with the live Placement."""
    if run_config.host != HOST_NAME:
        raise Fsdp2InstallError(f"RunConfig.host is {run_config.host!r}; this is the {HOST_NAME!r} host")
    if run_config.backward_tier != EAGER_BACKWARD_TIER:
        raise Fsdp2InstallError(
            f"backward_tier {run_config.backward_tier!r}: the FSDP2 host binds the eager-VJP tier only in v1 "
            "(a fast-backward tier is uncontracted and not implemented; refusing rather than aliasing)"
        )
    if run_config.capture_regime != "none":
        raise Fsdp2InstallError(f"capture_regime {run_config.capture_regime!r}: a trainer host captures nothing")
    p = run_config.placement
    live = placement_spec_of(placement)
    if p != live:
        raise Fsdp2InstallError(f"RunConfig.placement {p} != the live Placement's spec {live}")


# ``composition_fingerprint`` stood here, as a second copy of ``sharded.py``'s, hashing this host's
# derived ``OpTable``. There is no derived table any more -- the component tier resolves its own ops
# -- and the shared one hashes what ``nn.place`` filled, so it is re-exported above rather than
# restated. It remains this host's recompute RE-ENTRY latch and is still not a cross-host digest.


# ======================================================================================================
# stage modules
# ======================================================================================================

# There are none. The stages a storage host wraps are the model's own components -- ``nn.Embedding``
# is the lookup, ``nn.RMSNorm`` is the norm stage -- and ``sharded.py::_HeadStage`` is the single
# remaining wrapper, for the one call (the raw head GEMM) that is a method rather than a forward.


@dataclass
class Fsdp2Output(ShardedOutput):
    """The public FSDP2 result type."""


class FSDP2UnifiedModel(ShardedUnifiedModel):
    """Composable FSDP2 storage with shared unified-model execution."""

    install_error = Fsdp2InstallError
    output_type = Fsdp2Output
    validate_recompute_span = staticmethod(_check_recompute_span)
    borrowed_weight_storage = True

    def local_gradient(self, parameter):
        from torch.distributed.tensor import DTensor

        gradient = parameter.grad
        return gradient._local_tensor if isinstance(gradient, DTensor) else gradient

    def stream_weights(self, *, dst, synced_buffers, full_provider=None):
        return stream_weights(self, dst=dst, synced_buffers=synced_buffers, full_provider=full_provider)


# ======================================================================================================
# applying FSDP2
# ======================================================================================================


def _fsdp_modules(model: nn.Module) -> list:
    from torch.distributed.fsdp import FSDPModule

    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def _check_mp_policy(mp_policy, managed: Sequence[tuple[str, nn.Parameter]]) -> None:
    """The mixed-precision rule: what a ``MixedPrecisionPolicy`` may say on this host, and why.

    ``output_dtype`` -- REFUSED. FSDP2 casts the module's forward OUTPUT with it (torch
    ``_fully_shard/_fsdp_state.py:329-331`` and ``:357-362``): a forward-relevant value moved outside
    the contract.

    ``param_dtype`` -- admitted only when it equals the dtype of EVERY FSDP2-managed parameter
    (``managed`` = the logical parameters minus the off-dtype ``ignored_params``). FSDP2 then clamps
    it to ``None`` per parameter (``_fsdp_param.py:594-599``), the all-gather runs in the original
    dtype (``_fsdp_common.py``'s ``_to_dtype_if_needed(..., None)``) and nothing casts -- the
    declaration is a documented no-op. Any other value casts the unsharded parameter, hence the
    forward, hence a contracted value: refused, naming the parameters that disagree.

    ``reduce_dtype`` -- admitted unconditionally, including fp32. It types and sizes the GRADIENT
    reduce-scatter buffer only (``_fsdp_collectives.py:529``, ``:560``, ``:599``, ``:614``); with
    ``param_dtype=None`` FSDP2 keeps it (``_fsdp_param.py:592-593`` clamps it only when it equals
    ``param_dtype``). The DP gradient reduction is outside the forward bitwise contract,
    so a wider accumulation dtype is admissible.

    ``cast_forward_inputs`` -- inert while ``param_dtype`` is ``None`` (``_fsdp_state.py:349-355``
    returns the inputs unchanged), so it needs no rule of its own.

    """
    if mp_policy.output_dtype is not None:
        raise Fsdp2InstallError(
            f"MixedPrecisionPolicy.output_dtype={mp_policy.output_dtype}: refused. FSDP2 casts the module's "
            "forward output with it (torch _fully_shard/_fsdp_state.py:329-331, :357-362) -- that is a "
            "forward-relevant value, and this host never casts one outside the contract"
        )
    if mp_policy.param_dtype is not None:
        off = sorted(n for n, p in managed if p.dtype != mp_policy.param_dtype)
        if off:
            raise Fsdp2InstallError(
                f"MixedPrecisionPolicy.param_dtype={mp_policy.param_dtype}: admitted only when it equals the "
                f"dtype of every FSDP2-managed parameter (FSDP2 then clamps it to None, _fsdp_param.py:594-599, "
                f"so it casts nothing); {len(off)} managed parameter(s) disagree, first: {off[:4]} "
                f"(dtypes {sorted({str(p.dtype) for n, p in managed if n in set(off)})}). A param_dtype that "
                "actually casts would move the forward"
            )


def apply_fsdp2(
    model: FSDP2UnifiedModel,
    device_mesh,
    *,
    reshard_after_forward: bool = True,
    mp_policy=None,
) -> dict[str, Any]:
    """``fully_shard`` per transformer layer + the three stack groups (+ one per MTP row) + the root.

    ``device_mesh`` may be 1-D ``("dp",)`` or 2-D ``("dp", "tp")``; FSDP2 is handed the DP dim only.
    FSDP2 is storage + DP only. ``mp_policy`` defaults to ``MixedPrecisionPolicy()`` (no casting at
    all) and is checked by ``_check_mp_policy`` against the parameters FSDP2 will actually manage:
    ``output_dtype`` is refused, ``param_dtype`` is admitted only where FSDP2 clamps it to a no-op,
    ``reduce_dtype`` is admitted (backward-only). Off-dtype parameters of a layer become
    ``ignored_params`` (dense, replicated, host-averaged grads; see the module docstring). Returns the
    grouping report.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if getattr(model, "mesh", None) is not None:
        raise Fsdp2InstallError("apply_fsdp2 was already applied to this host module")
    names = tuple(device_mesh.mesh_dim_names or ())
    if names not in (("dp",), ("dp", "tp")):
        raise Fsdp2InstallError(f"the FSDP2 host takes a mesh with dims ('dp',) or ('dp', 'tp'), got {names!r}")
    # FSDP2 shards over the DP dim ONLY: the TP dim is the model-parallel axis shard() already cut,
    # and handing fully_shard the 2-D mesh would chunk each TP-local tensor over both.
    dp_mesh = device_mesh["dp"]
    dp = model.unified.placement.dp.size
    if dp_mesh.size() != dp:
        raise Fsdp2InstallError(f"mesh['dp'] size {dp_mesh.size()} != Placement.dp.size {dp}")
    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy()
    logical = {p: n for n, p in model.unified.named_parameters()}
    # Plan the off-dtype (ignored) sets FIRST: the mixed-precision rule is stated over the parameters
    # FSDP2 manages, i.e. every logical parameter minus the per-group ignored set.
    ignored_by_module: dict[int, set[nn.Parameter]] = {}
    replicated: dict[str, nn.Parameter] = {}
    for module in list(model.layers) + list(model.mtp):
        dom = _dominant_dtype(p for _, p in module.named_parameters())
        ignored = {p for _, p in module.named_parameters() if p.dtype != dom}
        ignored_by_module[id(module)] = ignored
        for p in ignored:
            replicated[logical[p]] = p
    rep_ids = {id(p) for p in replicated.values()}
    _check_mp_policy(mp_policy, [(n, p) for n, p in model.unified.named_parameters() if id(p) not in rep_ids])
    # FSDP owns both its persistent shards and its transient all-gather storage.
    # Lazy packing must not mistake the temporary full parameters for free storage.
    from ...ops.mm.packed_proj import release_to_storage_owner as release_projections
    from ...ops.moe import release_to_storage_owner as release_experts

    release_projections(model)
    release_experts(model)
    kw: dict[str, Any] = dict(mesh=dp_mesh, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy)
    # The LAST group in forward order (the head, or the tied embed+head group) is kept unsharded after
    # its forward: its backward is the first thing the backward pass needs, so the re-all-gather has
    # nothing to overlap with (torchtitan ``distributed/fsdp.py:162,177`` does the same for the output
    # layer). Bytes and their order are untouched -- this only decides when FSDP2 frees the all-gather
    # output. BOOL form only: an int ``reshard_after_forward`` (reshard to a smaller world) is a
    # ``NotImplementedError`` on an SPMD mesh (torch ``_fully_shard/_fully_shard.py:249-258``), and this
    # host must stay composable with a (dp, tp) mesh.
    last_kw: dict[str, Any] = dict(kw, reshard_after_forward=False)
    groups: dict[str, list[str]] = {}
    chain: list[tuple[str, nn.Module]] = []  # forward order, one entry per distinct FSDP group
    for layer in model.layers:
        params = list(layer.named_parameters())
        ignored = ignored_by_module[id(layer)]
        fully_shard(layer, ignored_params=ignored or None, **kw)
        groups[layer.site] = sorted(logical[p] for _, p in params if p not in ignored)
        chain.append((layer.site, layer))
    for row in model.mtp:
        params = list(row.named_parameters())
        ignored = ignored_by_module[id(row)]
        fully_shard(row, ignored_params=ignored or None, **kw)
        groups[row.layers.site.rsplit(".layers", 1)[0]] = sorted(logical[p] for _, p in params if p not in ignored)
    if model.tied_head:
        # one group holding the tied tensor, entered by both stage forwards (grouped fully_shard);
        # it is BOTH the first and the last group in forward order, so it takes the last group's rule
        # and stays unsharded for the whole forward. It is left out of the prefetch chain: the two
        # stage modules share one FSDPState, so a prefetch set on the embedding would fire again at the
        # head, and there is nothing to prefetch for a group that never reshards.
        fully_shard([model.embed_stage, model.head_stage], **last_kw)
        groups["lm.embed+lm.head(tied)"] = ["lm.embed.weight"]
        last_group = "lm.embed+lm.head(tied)"
    else:
        fully_shard(model.embed_stage, **kw)
        fully_shard(model.head_stage, **last_kw)
        groups["lm.embed"] = ["lm.embed.weight"]
        groups["lm.head"] = ["lm.head.weight"]
        chain.insert(0, ("lm.embed", model.embed_stage))
        last_group = "lm.head"
    fully_shard(model.final_norm_stage, **kw)
    groups["lm.final_norm"] = ["lm.final_norm.weight"]
    chain.append(("lm.final_norm", model.final_norm_stage))
    if not model.tied_head:
        chain.append(("lm.head", model.head_stage))
    # the root: owns no parameter of its own (every one is in a group above); it coordinates the
    # per-iteration FSDP state and the root post-backward callback
    fully_shard(model, **kw)
    # Explicit forward prefetch: each group issues the NEXT group's all-gather right after its own
    # all-gather copy-out (torch ``_fully_shard/_fully_shard.py:513-531``) instead of leaving it to
    # FSDP2's implicit lookahead. Required to get any overlap once the groups are not a simple chain
    # (torchtitan ``distributed/fsdp.py:298-336`` under EP). Numerics-neutral by construction: it
    # changes WHEN a byte is all-gathered, never which byte.
    prefetch = {src: [dst] for (src, _), (dst, _) in zip(chain, chain[1:])}
    for (_, src_mod), (_, dst_mod) in zip(chain, chain[1:]):
        src_mod.set_modules_to_forward_prefetch([dst_mod])
    # the MTP rows are their own never-gathered groups in v1: no forward, hence no prefetch edge
    model.mesh = device_mesh
    model.dp_group = dp_mesh.get_group() if dp > 1 else None
    model.replicated_params = replicated
    n_dtensor = sum(1 for _, p in model.unified.named_parameters() if id(p) not in rep_ids)
    report = {
        "dp": dp,
        "tp": model.unified.placement.tp.size,
        "mesh_dims": list(names),
        "reshard_after_forward": reshard_after_forward,
        "reshard_after_forward_last_group": False,
        "last_group": last_group,
        "forward_prefetch": prefetch,
        "mp_policy": {
            "param_dtype": str(mp_policy.param_dtype),
            "reduce_dtype": str(mp_policy.reduce_dtype),
            "output_dtype": str(mp_policy.output_dtype),
            "cast_forward_inputs": bool(mp_policy.cast_forward_inputs),
        },
        "groups": groups,
        "n_groups": len(groups),
        "replicated_params": sorted(replicated),
        "n_dtensor_params": n_dtensor,
        "n_replicated_params": len(replicated),
    }
    model.fsdp_report = report
    return report


# ======================================================================================================
# build
# ======================================================================================================


def _build_fsdp2_model(
    cfg: ModelConfig,
    run_config: RunConfig | None,
    device_mesh,
    *,
    leaves: int,
    leaf_dtype: str = "bf16",
    weights: str | Mapping[str, torch.Tensor] | None,
    device,
    recompute: bool = False,
    recompute_span: int = 1,
    reshard_after_forward: bool = True,
    mp_policy=None,
    freeze_mtp: bool = True,
    component_model: nn.Module,
) -> FSDP2UnifiedModel:
    """mesh -> ``Placement`` -> ``shard_component(placement)`` -> per-layer ``fully_shard`` over the
    mesh's DP dim -> the host module.

    ``component_model`` is the model: an UNPLACED, meta-constructed ``isoexec.nn`` tree a model
    folder ships, which the caller builds from the checkpoint's own config
    (``models.build_component_model``). ``cfg`` beside it is the CARRIER ``ModelConfig`` and not a
    second statement of what the model is.

    The Placement is built HERE, from the mesh (``placement_from_mesh``), rather than taken as an
    argument: the mesh is the ground truth for both axes and their groups, and the caller that used
    to pass a Placement alongside a mesh could disagree with it. ``run_config=None`` means the host's
    default for the placement; a given one is checked against it and against this host's tiers.
    ``recompute_span`` is refused before any work when it is not 1 (``_check_recompute_span``);
    ``mp_policy`` (``None`` = no casting) is checked by ``_check_mp_policy`` once the managed
    parameter set is known. Registered buffers are DP-broadcast from rank 0 before the model is
    returned (``broadcast_buffers``)."""
    _check_recompute_span(recompute_span)
    placement = placement_from_mesh(device_mesh, leaves=leaves, leaf_dtype=leaf_dtype)
    if placement.ep.size > 1:
        raise Fsdp2InstallError(
            f"ep={placement.ep.size}: expert parallelism on the FSDP2 host is not wired (the token-owner "
            "all-to-all needs an EP group the mesh does not carry); run EP on the Megatron host"
        )
    run_config = run_config if run_config is not None else default_run_config(placement_spec_of(placement))
    check_run_config(run_config, placement)
    # Taken of the WHOLE meta tree, before `shard_component` places it: placement prunes the experts
    # other EP ranks own, so a snapshot read afterwards would describe this rank's model.
    from ...checks.config import config_snapshot as _snapshot

    config_snapshot = _snapshot(component_model)
    try:
        unified = shard_component(component_model, placement, device=device, weights=weights)
    except ShardError as e:
        raise Fsdp2InstallError(f"shard_component() refused: {e}") from e
    fingerprint = composition_fingerprint(unified)
    if freeze_mtp:
        # v1: forward excludes the MTP rows; a trainable parameter that never produces a gradient
        # would break A42 -- so the rows are frozen, not silently absent.
        for n, p in unified.named_parameters():
            if n.startswith("mtp."):
                p.requires_grad_(False)
    model = FSDP2UnifiedModel(
        unified, cfg=cfg, recompute=recompute, recompute_span=recompute_span, fingerprint=fingerprint
    )
    model.run_config = run_config
    apply_fsdp2(model, device_mesh, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy)
    broadcast_buffers(model)  # FSDP2 never touches buffers; the DP replicas are ours to keep in step
    # THE END OF INSTALL (see the Megatron host's twin). ``composition_fingerprint`` above stays: it
    # is this host's own recompute RE-ENTRY latch -- "the table did not change between the forward
    # and its recompute" -- and it hashes ``describe()``, host-added pins and all, which is exactly
    # what that question wants and exactly what a CROSS-host digest must not compare.
    from ...checks.handshake import attach, state_for
    from ...models import precision_for

    variant = run_config.precision_variant
    attach(
        model,
        state_for(
            host="fsdp2",
            model=unified,
            config=config_snapshot,
            precision=precision_for(cfg, variant),
            scoring="contracted",
            placement=placement,
            precision_variant=variant,
        ),
    )
    return model


# ======================================================================================================
# the weight-sync boundary: explicit unshard
# ======================================================================================================


def stream_weights(model: FSDP2UnifiedModel, *, dst, synced_buffers, full_provider=None):
    """Export canonical weights with at most one unsharded FSDP storage group.

    Yielded tensors borrow the current group's storage. Consume each tensor before
    advancing the iterator; advancing to the next group invalidates that storage.
    Closing the iterator also reshards the active group.
    """
    from torch.distributed.tensor import DTensor
    from ...runtimes.parallel import placement_spec_of
    from ...sync.weights import extract_weights

    if model.mesh is None:
        raise Fsdp2InstallError("stream_weights: apply_fsdp2 was not applied")
    # Retain names and module owners, never a snapshot of live Parameters: FSDP
    # replaces each Parameter when its storage group is unsharded or resharded.
    canonical = {id(param): name for name, param in model.unified.named_parameters()}
    owners = {}
    groups = []
    for module in (model.embed_stage, *model.layers, model.final_norm_stage, model.head_stage, *model.mtp):
        new_owner = False
        for param in module.parameters():
            name = canonical[id(param)]
            if name not in owners:
                owners[name] = module
                new_owner = True
        if new_owner:
            groups.append(module)
    # A scoring forward may intentionally retain its final group's storage. Start
    # the export from shards so it cannot overlap with a second resident group.
    for module in groups:
        module.reshard()
    active = None
    visited = set()

    def parameter(name):
        nonlocal active
        owner = owners[name]
        if owner is not active:
            if active is not None:
                active.reshard()
                active = None
            if id(owner) in visited:
                raise Fsdp2InstallError(f"stream_weights.{name}: canonical plan revisits a storage group")
            active = owner
            visited.add(id(owner))
            owner.unshard()
        value = model.unified.get_parameter(name)
        if isinstance(value, DTensor):
            raise Fsdp2InstallError(f"stream_weights.{name}: owning group did not expose a plain parameter")
        if value.is_cuda:
            # Consumers enqueue bucket copies on the current stream before
            # advancing. Reshard may free on FSDP's all-gather stream, so record
            # that consumer stream before exposing its borrowed storage.
            value.record_stream(torch.cuda.current_stream(value.device))
        return value

    try:
        yield from extract_weights(
            model.unified,
            dst_placement_spec=placement_spec_of(dst),
            dst_rank=dst.tp.rank,
            dst_ep_rank=dst.ep.rank,
            synced_buffers=synced_buffers,
            full_provider=full_provider,
            parameter_provider=parameter,
        )
    finally:
        if active is not None:
            active.reshard()


@contextlib.contextmanager
def unsharded_for_sync(model: FSDP2UnifiedModel) -> Iterator[nn.Module]:
    """Explicit FSDP2 ``unshard()`` on every group so ``model.unified.named_parameters()`` are the
    TP-local LOGICAL tensors (plain, dense) ``sync/weights`` reshards to the engine layout;
    ``reshard()`` on exit. Must not be entered inside a forward/backward."""
    mods = _fsdp_modules(model)
    if not mods:
        raise Fsdp2InstallError("unsharded_for_sync: apply_fsdp2 was not applied")
    for m in mods:
        m.unshard()
    try:
        for n, p in model.unified.named_parameters():
            if isinstance(p, torch.distributed.tensor.DTensor):
                raise RuntimeError(f"{n} is still a DTensor after unshard()")
        yield model.unified
    finally:
        for m in mods:
            m.reshard()


def sync_weights(
    model: FSDP2UnifiedModel,
    *,
    dst_placement_spec: PlacementSpec,
    dst_rank: int = 0,
    dst_ep_rank: int = 0,
    **kw,
) -> list[tuple[str, torch.Tensor]]:
    """``weights.extract_weights`` under the explicit unshard; the stream is materialized (CPU-free,
    device tensors cloned) before the reshard frees the unsharded storage."""
    from ...sync.weights import extract_weights

    with unsharded_for_sync(model) as unified:
        return [
            (name, t.clone())
            for name, t in extract_weights(
                unified, dst_placement_spec=dst_placement_spec, dst_rank=dst_rank, dst_ep_rank=dst_ep_rank, **kw
            )
        ]


__all__ = [
    "HOST_NAME",
    "RECOMPUTE_SPAN",
    "Fsdp2InstallError",
    "Fsdp2Output",
    "FSDP2UnifiedModel",
    "apply_fsdp2",
    "broadcast_buffers",
    "check_run_config",
    "placement_from_mesh",
    "composition_fingerprint",
    "default_run_config",
    "sequence_context",
    "sync_weights",
    "unsharded_for_sync",
    "positions_from_cu_seqlens",
]
