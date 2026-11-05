"""FSDP2 storage groups over a model already placed and sharded for TP/EP. Fully sharded groups
preserve forward dtypes; the host synchronizes replicated gradients and buffers and exports
weights through explicit unsharding.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn


from isoexec.runtimes.positions import positions_from_cu_seqlens
from isoexec.schema import (
    ModelConfig,
    Placement,
    PlacementSpec,
    RunConfig,
)
from isoexec.runtimes.parallel import ShardError, placement_spec_of, shard_component
from isoexec.runtimes.sharded import ShardedHostError, ShardedOutput, ShardedUnifiedModel
from isoexec.runtimes.sharded import broadcast_buffers as broadcast_buffers
from isoexec.runtimes.sharded import composition_fingerprint as composition_fingerprint
from isoexec.runtimes.sharded import placement_from_mesh as _placement_from_mesh

from isoexec.runtimes.sharded import dominant_dtype as _dominant_dtype
from isoexec.runtimes.sharded import sequence_context as sequence_context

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
    """Require one fully_shard unit per checkpoint region. Larger spans re-enter normal forward
    hooks for later units, resharding storage needed by backward and disrupting reverse prefetch
    order.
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


# run config + the composition fingerprint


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


# stage modules

# Storage wraps components directly; only the raw head method needs _HeadStage.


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


# applying FSDP2


def _fsdp_modules(model: nn.Module) -> list:
    from torch.distributed.fsdp import FSDPModule

    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def _check_mp_policy(mp_policy, managed: Sequence[tuple[str, nn.Parameter]]) -> None:
    """Validate that mixed precision leaves forward values unchanged. Reject output_dtype; allow
    param_dtype only when it matches every managed parameter, making the cast a no-op.
    Gradient-only reduce_dtype is unrestricted, and cast_forward_inputs is inert without a
    parameter cast.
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
    """Apply fully_shard to decoder layers, embedding/norm/head groups, held MTP groups and the
    root, using only the mesh's DP axis.

    Return the grouping report. Reject policies that cast forward values; off-dtype parameters
    remain replicated with host-averaged gradients. Retain the last forward group for backward
    and prefetch distinct groups in order.
    """
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if getattr(model, "mesh", None) is not None:
        raise Fsdp2InstallError("apply_fsdp2 was already applied to this host module")
    names = tuple(device_mesh.mesh_dim_names or ())
    if names not in (("dp",), ("dp", "tp")):
        raise Fsdp2InstallError(f"the FSDP2 host takes a mesh with dims ('dp',) or ('dp', 'tp'), got {names!r}")
    # FSDP2 shards over the DP dim only: the TP dim is the model-parallel axis shard() already cut,
    # and handing fully_shard the 2-D mesh would chunk each TP-local tensor over both.
    dp_mesh = device_mesh["dp"]
    dp = model.unified.placement.dp.size
    if dp_mesh.size() != dp:
        raise Fsdp2InstallError(f"mesh['dp'] size {dp_mesh.size()} != Placement.dp.size {dp}")
    if mp_policy is None:
        mp_policy = MixedPrecisionPolicy()
    logical = {p: n for n, p in model.unified.named_parameters()}
    # Plan the off-dtype (ignored) sets first: the mixed-precision rule is stated over the parameters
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
    from isoexec.ops.mm.packed_proj import release_to_storage_owner as release_projections
    from isoexec.ops.moe import release_to_storage_owner as release_experts

    release_projections(model)
    release_experts(model)
    kw: dict[str, Any] = dict(mesh=dp_mesh, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy)
    # Keep the last forward group unsharded for immediate backward use.
    # Use boolean reshard_after_forward; integer resharding is unsupported on SPMD meshes.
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
        # The tied embed/head group stays unsharded throughout forward. Exclude it
        # from prefetch: both calls share one FSDPState and would trigger the same edge twice.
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
    # Prefetch the next distinct group after all-gather copy-out for overlap.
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


# build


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
    op_table=None,
) -> FSDP2UnifiedModel:
    """Build placement from the mesh, shard/load the supplied meta model, then apply FSDP2 on its
    DP axis. ``cfg`` carries schema metadata.

    Validate recompute_span=1 before work, check mixed precision against managed parameters, and
    broadcast registered buffers from DP rank zero before returning.
    """
    _check_recompute_span(recompute_span)
    placement = placement_from_mesh(device_mesh, leaves=leaves, leaf_dtype=leaf_dtype)
    if placement.ep.size > 1:
        raise Fsdp2InstallError(
            f"ep={placement.ep.size}: expert parallelism on the FSDP2 host is not wired (the token-owner "
            "all-to-all needs an EP group the mesh does not carry); run EP on the Megatron host"
        )
    run_config = run_config if run_config is not None else default_run_config(placement_spec_of(placement))
    check_run_config(run_config, placement)
    # Taken of the whole meta tree, before `shard_component` places it: placement prunes the experts
    # other EP ranks own, so a snapshot read afterwards would describe this rank's model.
    from isoexec.checks.config import config_snapshot as _snapshot

    config_snapshot = _snapshot(component_model)
    try:
        unified = shard_component(component_model, placement, device=device, weights=weights, op_table=op_table)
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
    broadcast_buffers(model)  # Broadcast buffers across DP; FSDP2 does not synchronize them.; The composition fingerprint checks local recompute re-entry, not cross-host identity.
    # the END of INSTALL (see the Megatron host's twin). ``composition_fingerprint`` above stays: it
    # is this host's own recompute RE-entry latch -- "the table did not change between the forward
    # and its recompute" -- and it hashes ``describe()``, host-added pins and all, which is exactly
    # what that question wants and exactly what a CROSS-host digest must not compare.
    from isoexec.checks.handshake import attach, state_for
    from isoexec.models.v1.registry import precision_for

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


# the weight-sync boundary: explicit unshard


def stream_weights(model: FSDP2UnifiedModel, *, dst, synced_buffers, full_provider=None):
    """Export canonical weights with at most one unsharded FSDP storage group.

    Yielded tensors borrow the current group's storage. Consume each tensor before
    advancing the iterator; advancing to the next group invalidates that storage.
    Closing the iterator also reshards the active group.
    """
    from torch.distributed.tensor import DTensor
    from isoexec.runtimes.parallel import placement_spec_of
    from isoexec.sync.weights import extract_weights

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
    TP-local logical tensors (plain, dense) ``sync/weights`` reshards to the engine layout;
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
    from isoexec.sync.weights import extract_weights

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
