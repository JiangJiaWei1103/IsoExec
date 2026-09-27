"""Classic FSDP storage groups with shared IsoExec model execution."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from torch import nn

from ...schema import ModelConfig, RunConfig
from ..parallel import ShardError, placement_spec_of, shard_component
from ..sharded import (
    ShardedHostError,
    ShardedOutput,
    ShardedUnifiedModel,
    broadcast_buffers,
    dominant_dtype,
    placement_from_mesh,
)

HOST_NAME = "fsdp"


class FsdpInstallError(ShardedHostError):
    """Classic FSDP cannot preserve the requested configuration."""


@dataclass
class FsdpOutput(ShardedOutput):
    """The public classic FSDP result type."""


def _check_storage_options(reshard_after_forward, cpu_offload):
    if reshard_after_forward is not True:
        raise FsdpInstallError(
            "reshard_after_forward: classic FSDP currently requires True; retained full groups "
            "cannot be released for bounded export through the public summon API"
        )
    if cpu_offload:
        raise FsdpInstallError("cpu_offload=True: classic FSDP CPU gradient/offload lifecycle is not certified")


class _TiedStages(nn.Module):
    """The embedding and the head as ONE storage group, when the checkpoint ties them.

    A tie is one ``nn.Parameter`` under two names, so two groups would each all-gather the same
    bytes and each reduce a partial gradient for them. Holding both components here registers the
    tensor once (``parameters()`` is identity-deduplicated) and puts both calls behind one group's
    unshard.

    Both calls go through the components' own methods -- ``Embedding.forward`` and
    ``LMHead.head_output`` -- rather than through callables lifted off the model, because the seams
    those methods apply (the head's ``tp_copy``, whose backward sums the partial ``dx`` over the TP
    group) live in the slots ``nn.place`` filled and nowhere a host can reach them separately.
    """

    def __init__(self, embed: nn.Module, head: nn.Module):
        super().__init__()
        self.embed = embed
        self.head = head  # the SAME Parameter, registered under this module's second name

    def forward(self, value, *, head: bool):
        return self.head.head_output(value) if head else self.embed(value)


class _StageCall(nn.Module):
    """Enter the shared storage owner without registering it a second time."""

    def __init__(self, group, *, head):
        super().__init__()
        self._group = (group,)
        self._head = head

    def forward(self, value):
        return self._group[0](value, head=self._head)


class _ExecutionRoot(nn.Module):
    """Give stage wrappers one native FSDP root without owning more parameters."""

    def __init__(self, owner):
        super().__init__()
        self._owner = (owner,)
        # Move registration to the execution root. The host keeps ordinary
        # aliases so the shared forward still resolves its stages unchanged.
        for name, module in list(owner.named_children()):
            delattr(owner, name)
            self.add_module(name, module)
            object.__setattr__(owner, name, module)

    def forward(self, *args, **kwargs):
        return ShardedUnifiedModel.forward(self._owner[0], *args, **kwargs)


class FSDPUnifiedModel(ShardedUnifiedModel):
    install_error = FsdpInstallError
    output_type = FsdpOutput
    borrowed_weight_storage = True

    def __init__(self, unified, **kwargs):
        super().__init__(unified, **kwargs)
        # Classic wrappers change module paths. The logical tree must retain its
        # canonical original modules while this execution tree owns the wrappers.
        self.layers = nn.ModuleList(list(self.layers))
        self.mtp = nn.ModuleList(list(self.mtp))
        self.storage_groups = ()

    def forward(self, *args, **kwargs):
        if self.mesh is None:
            return super().forward(*args, **kwargs)
        return self._execution_root(*args, **kwargs)

    def local_gradient(self, parameter):
        return parameter.grad

    @contextlib.contextmanager
    def no_sync(self):
        previous = self.requires_replicated_gradient_sync
        self.set_requires_replicated_gradient_sync(False)
        try:
            with self._execution_root.no_sync():
                yield
        finally:
            self.set_requires_replicated_gradient_sync(previous)

    def stream_weights(self, *, dst, synced_buffers, full_provider=None):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from ...sync.weights import extract_weights

        canonical = {id(p): name for name, p in self.unified.named_parameters()}
        owners = {}
        for group in self.storage_groups:
            for p in group.parameters():
                owners[canonical[id(p)]] = group
        active = None
        scope = None
        visited = set()

        def parameter(name):
            nonlocal active, scope
            owner = owners[name]
            if owner is not active:
                if scope is not None:
                    scope.__exit__(None, None, None)
                    scope = None
                    active = None
                if id(owner) in visited:
                    raise FsdpInstallError(f"stream_weights.{name}: canonical plan revisits a storage group")
                scope = FSDP.summon_full_params(owner, recurse=False, writeback=False)
                scope.__enter__()
                active = owner
                visited.add(id(owner))
            value = self.unified.get_parameter(name)
            if value.is_cuda:
                value.record_stream(torch.cuda.current_stream(value.device))
            return value

        try:
            yield from extract_weights(
                self.unified,
                dst_placement_spec=placement_spec_of(dst),
                dst_rank=dst.tp.rank,
                dst_ep_rank=dst.ep.rank,
                synced_buffers=synced_buffers,
                full_provider=full_provider,
                parameter_provider=parameter,
            )
        finally:
            if scope is not None:
                scope.__exit__(None, None, None)


def apply_fsdp(model, mesh, *, reshard_after_forward=True, mp_policy=None, cpu_offload=False):
    from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy
    from ...ops.mm.packed_proj import release_to_storage_owner as release_projections
    from ...ops.moe import release_to_storage_owner as release_experts

    _check_storage_options(reshard_after_forward, cpu_offload)
    if model.mesh is not None:
        raise FsdpInstallError("apply_fsdp: storage is already managed")
    dp_mesh = mesh["dp"]
    if dp_mesh.size() != model.unified.placement.dp.size:
        raise FsdpInstallError("device_mesh.dp: size differs from the logical placement")
    logical = {id(p): n for n, p in model.unified.named_parameters()}
    replicated = {}
    ignored_by_module = {}
    for module in (*model.layers, *model.mtp):
        dtype = dominant_dtype(module.parameters())
        ignored = [p for p in module.parameters() if p.dtype != dtype]
        ignored_by_module[id(module)] = ignored
        replicated.update((logical[id(p)], p) for p in ignored)
    if mp_policy is None:
        mp_policy = MixedPrecision(param_dtype=None, reduce_dtype=None, buffer_dtype=None, cast_forward_inputs=False)
    if mp_policy.buffer_dtype is not None:
        raise FsdpInstallError("MixedPrecision.buffer_dtype: buffer casting moves contracted values")
    if mp_policy.param_dtype is not None:
        mismatched = [
            n for n, p in model.unified.named_parameters() if n not in replicated and p.dtype != mp_policy.param_dtype
        ]
        if mismatched:
            raise FsdpInstallError(f"MixedPrecision.param_dtype: would cast parameters {mismatched[:3]}")
    release_projections(model)
    release_experts(model)
    kwargs = dict(
        process_group=dp_mesh.get_group(),
        use_orig_params=True,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        cpu_offload=CPUOffload(offload_params=False),
        device_id=next(model.parameters()).device,
        limit_all_gathers=True,
    )
    groups, report = [], {}

    def wrap(name, module):
        names = [logical[id(p)] for p in module.parameters()]
        group = FSDP(module, ignored_states=ignored_by_module.get(id(module)), **kwargs)
        groups.append(group)
        report[name] = names
        return group

    for i, layer in enumerate(model.layers):
        model.layers[i] = wrap(layer.site, layer)
    for i, row in enumerate(model.mtp):
        model.mtp[i] = wrap(f"mtp.{i}", row)
    if model.tied_head:
        del model.embed_stage
        del model.head_stage
        model.tied_stage = wrap("lm.embed+lm.head(tied)", _TiedStages(model.unified.lm.embed, model.unified.lm.head))
        model.embed_stage = _StageCall(model.tied_stage, head=False)
        model.head_stage = _StageCall(model.tied_stage, head=True)
    else:
        model.embed_stage = wrap("lm.embed", model.embed_stage)
        model.head_stage = wrap("lm.head", model.head_stage)
    model.final_norm_stage = wrap("lm.final_norm", model.final_norm_stage)
    model.storage_groups = tuple(groups)  # already registered by their execution owners
    # Standalone stage wrappers would each be a root: native FULL_SHARD keeps
    # root all-gather buffers after forward. One parameterless coordinator
    # makes stages true children and releases those buffers between layers.
    model._execution_root = FSDP(_ExecutionRoot(model), ignored_states=list(replicated.values()), **kwargs)
    # Initialize the hierarchy through a public API before an initial weight
    # export can independently initialize one child as an FSDP root.
    with FSDP.summon_full_params(model._execution_root, recurse=False, writeback=False):
        pass
    model.mesh = mesh
    model.dp_group = dp_mesh.get_group() if dp_mesh.size() > 1 else None
    model.replicated_params = replicated
    model.fsdp_report = dict(
        host="fsdp",
        groups=report,
        n_groups=len(groups),
        dp=dp_mesh.size(),
        tp=model.unified.placement.tp.size,
        use_orig_params=True,
        reshard_after_forward=reshard_after_forward,
        cpu_offload=False,
        replicated_params=sorted(replicated),
    )
    return model.fsdp_report


def _build_fsdp_model(
    cfg: ModelConfig,
    run_config,
    device_mesh,
    *,
    leaves,
    weights,
    device,
    leaf_dtype="bf16",
    recompute=False,
    recompute_span=1,
    reshard_after_forward=True,
    mp_policy=None,
    freeze_mtp=True,
    cpu_offload=False,
    component_model: nn.Module,
    op_table=None,
):
    """mesh -> ``Placement`` -> ``shard_component(placement)`` -> per-layer FSDP -> the host module.

    ``component_model`` is the model: an UNPLACED, meta-constructed ``isoexec.nn`` tree a model
    folder ships, which the caller builds from the checkpoint's own config
    (``models.build_component_model``). ``cfg`` beside it is the CARRIER ``ModelConfig`` -- the
    published precision variant resolves against it and a scoring caller reads its vocabulary off
    it -- and is not a second statement of what the model is.
    """
    FSDPUnifiedModel.validate_recompute_span(recompute_span)
    _check_storage_options(reshard_after_forward, cpu_offload)
    placement = placement_from_mesh(device_mesh, leaves=leaves, leaf_dtype=leaf_dtype)
    run_config = run_config or RunConfig(
        profile_variant="cpr",
        precision_variant="bf16_cublaslt",
        host="fsdp",
        placement=placement_spec_of(placement),
        backward_tier="eager",
        capture_regime="none",
    )
    if run_config.host != "fsdp":
        raise FsdpInstallError(f"RunConfig.host={run_config.host!r}: expected 'fsdp'")
    if run_config.capture_regime != "none" or run_config.backward_tier != "eager":
        raise FsdpInstallError("RunConfig.capture_regime/backward_tier: classic FSDP requires none/eager")
    if run_config.placement != placement_spec_of(placement):
        raise FsdpInstallError("RunConfig.placement: differs from device_mesh")
    # Taken of the WHOLE meta tree, before `shard_component` places it: placement prunes the experts
    # other EP ranks own, so a snapshot read afterwards would describe this rank's model.
    from ...checks.config import config_snapshot as _snapshot

    config_snapshot = _snapshot(component_model)
    try:
        unified = shard_component(component_model, placement, device=device, weights=weights, op_table=op_table)
    except ShardError as e:
        raise FsdpInstallError(f"shard_component() refused: {e}") from e
    if freeze_mtp:
        for name, parameter in unified.named_parameters():
            if name.startswith("mtp."):
                parameter.requires_grad_(False)
    model = FSDPUnifiedModel(unified, cfg=cfg, recompute=recompute, recompute_span=recompute_span)
    model.run_config = run_config
    apply_fsdp(
        model, device_mesh, reshard_after_forward=reshard_after_forward, mp_policy=mp_policy, cpu_offload=cpu_offload
    )
    broadcast_buffers(model)
    from ...checks.handshake import attach, state_for
    from ...models import precision_for

    attach(
        model,
        state_for(
            host="fsdp",
            model=unified,
            config=config_snapshot,
            precision=precision_for(cfg, run_config.precision_variant),
            scoring="contracted",
            placement=placement,
            precision_variant=run_config.precision_variant,
            score_temperature=run_config.score_temperature,
        ),
    )
    return model
