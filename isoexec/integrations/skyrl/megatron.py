"""SkyRL Megatron lifecycle around IsoExec's host-owned model and optimizer."""

from functools import wraps
import math
from typing import Any, List, cast
import torch
import torch.nn as nn
import megatron.core.parallel_state as mpu
from loguru import logger
from skyrl.train.config import get_config_as_dict

from isoexec.integrations.skyrl import model_folder


def channel_config(mc):
    """Configure the framework's original groups before MCore creates them."""
    import os
    import tempfile
    from isoexec.ops.collectives.nccl_channels import channel_plan, write_channel_yaml
    from isoexec.ops.collectives.nccl_identity import declare_per_communicator

    for name in ("NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS"):
        os.environ.pop(name, None)
    world = torch.distributed.get_world_size()
    tp, pp, cp = mc.tensor_model_parallel_size, mc.pipeline_model_parallel_size, mc.context_parallel_size
    plan = channel_plan(tp, mc.expert_model_parallel_size, pp, world // (tp * pp * cp))
    declare_per_communicator(plan)
    if not plan:
        return None
    return write_channel_yaml(plan, os.path.join(tempfile.gettempdir(), f"isoexec-nccl-{os.getpid()}.yaml"))


def isoexec_placement_spec(tp, ep=1, dp=1, *, side="trainer", etp=None, leaves=8, leaf_dtype="bf16"):
    from isoexec.schema import PlacementSpec

    return PlacementSpec(
        tp=tp, ep=ep, dp=dp, leaves=leaves, leaf_dtype=leaf_dtype, side=side, etp=(tp if ep == 1 else 1) if etp is None else etp
    )


def validate_mesh(worker, mc, lora_config):
    if lora_config is not None:
        raise ValueError("enable_isoexec does not support trainer.policy.model.lora")
    # Qualify CP degree and model rows separately; only the supported two-rank layout is admitted.
    cp = mc.context_parallel_size
    if cp not in (1, 2):
        raise ValueError(f"enable_isoexec admits context_parallel_size 1 or 2, got {cp!r}")
    if cp == 2 and mc.expert_model_parallel_size != 1:
        raise ValueError(
            "enable_isoexec: context_parallel_size=2 with expert_model_parallel_size="
            f"{mc.expert_model_parallel_size} is unqualified (expert dispatch under a CP-cut token set)"
        )
    # Weight synchronization and HF export gather the stages into a complete model stream.
    ep, tp = mc.expert_model_parallel_size, mc.tensor_model_parallel_size
    etp = mc.expert_tensor_parallel_size
    # Global tensor ownership distinguishes dense ETP=1 from the EP=1 expert
    # layout. Check that model-dependent coupling before materialization below.
    allowed = (1, tp) if ep == 1 else (1,)
    if etp is not None and etp not in allowed:
        raise ValueError(f"expert_tensor_parallel_size={etp} must be one of {allowed} "
                         f"for expert_model_parallel_size={ep}")
    if ep > 1:
        # Validate expert-data-parallel replication against the qualified degrees.
        from isoexec.runtimes.megatron.host import _topology_qualifying_declared
        from isoexec.runtimes.parallel import expert_data_parallel_degree, expert_data_parallel_refusal

        dp = mpu.get_data_parallel_world_size(with_context_parallel=False)
        expert_dp = expert_data_parallel_degree(tp, dp, ep)
        if expert_dp > 1:
            refusal = expert_data_parallel_refusal(
                expert_dp,
                int(mpu.get_expert_data_parallel_world_size()),
            torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_expert_model_parallel_group())),
            torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_tensor_model_parallel_group())),
                qualifying=_topology_qualifying_declared(),
            )
            if refusal:
                raise ValueError(refusal)
            print(
                f"[ISOEXEC-TOPOLOGY] QUALIFYING expert data parallelism: tp={tp} dp={dp} ep={ep} expert_dp={expert_dp} "
                f"ep_group={sorted(torch.distributed.get_process_group_ranks(cast(torch.distributed.ProcessGroup, mpu.get_expert_model_parallel_group())))} "
                f"expert_dp_rank={int(mpu.get_expert_data_parallel_rank())}",
                flush=True,
            )


def _context_parallel_axis():
    """The live CP axis WITH its group at cp > 1 (the attention gather communicates on it); the
    trivial axis otherwise, so a CP=1 placement is exactly what it was."""
    from isoexec.schema import Axis

    size = int(mpu.get_context_parallel_world_size())
    if size == 1:
        return Axis(1, 0, None)
    return Axis(size, int(mpu.get_context_parallel_rank()), mpu.get_context_parallel_group())


def validate_model_options(mc):
    from skyrl.train.config.config import DEFAULT_TRANSFORMER_CONFIG_KWARGS

    for name in ("fp8", "fp8_recipe", "fp8_param", "fp8_amax_compute_algo"):
        if getattr(mc, name) is not None:
            raise ValueError(f"enable_isoexec does not support megatron_config.{name}")
    if mc.model_config_kwargs:
        raise ValueError("enable_isoexec does not support megatron_config.model_config_kwargs")
    if mc.mtp_num_layers not in (None, 0):
        raise ValueError("enable_isoexec does not support megatron_config.mtp_num_layers")
    if mc.moe_router_load_balancing_type not in ("none", "aux_loss"):
        raise ValueError("IsoExec Megatron auxiliary loss supports only 'none' or 'aux_loss'")
    coefficient = mc.moe_aux_loss_coeff
    if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
            or not math.isfinite(coefficient) or coefficient < 0):
        raise ValueError("moe_aux_loss_coeff must be a finite nonnegative number")
    if (
        mc.moe_router_dtype != "fp32"
        or mc.moe_router_score_function not in (None, "softmax")
        or mc.moe_router_enable_expert_bias
    ):
        raise ValueError("enable_isoexec requires checkpoint router semantics and moe_router_dtype='fp32'")
    # wrap_ddp_and_optimizer installs dtype-grouped gradient statistics for
    # precision-aware Adam. Checkpoint restrictions remain owned by that host.
    for name, value in mc.transformer_config_kwargs.items():
        if name == "recompute_num_layers":
            if not isinstance(value, int) or value < 1:
                raise ValueError("megatron_config.transformer_config_kwargs.recompute_num_layers must be positive")
        elif name == "sequence_parallel":
            # IsoExec owns SP over the TP group: V1 keeps Megatron's flag off; native stages read it.
            if not isinstance(value, bool):
                raise ValueError("megatron_config.transformer_config_kwargs.sequence_parallel must be a bool")
            if value and mc.tensor_model_parallel_size < 2:
                raise ValueError("sequence_parallel=true needs tensor_model_parallel_size >= 2 (SP shards over the TP group)")
        elif name == "deterministic_mode":
            if type(value) is not bool:
                raise ValueError("megatron_config.transformer_config_kwargs.deterministic_mode must be a bool")
        elif name not in DEFAULT_TRANSFORMER_CONFIG_KWARGS or value != DEFAULT_TRANSFORMER_CONFIG_KWARGS[name]:
            raise ValueError(
                f"enable_isoexec does not support megatron_config.transformer_config_kwargs.{name}={value!r}"
            )


def _install_trainer_kernels(model_path: str, *, deterministic_attention_backward: bool) -> dict[str, Any]:
    from isoexec.runtimes.trainer_installs import install_trainer_kernels

    installs = install_trainer_kernels(
        model_path,
        deterministic_attention_backward=deterministic_attention_backward,
    )
    from isoexec.ops.collectives.pik_tp_invariant import select_trainer_transport

    installs["pik_transport_intent"] = select_trainer_transport("TRAINER")
    return installs


def build_module(self, *, wrap_with_ddp: bool, ddp_config, lora_config, bf16: bool) -> List[nn.Module]:
    section = getattr(self.cfg, self._isoexec_section_name)
    selected = model_folder.source_config(self.isoexec_model, self.cfg, section.model.path)
    if selected is not None:
        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.process_groups_config import ProcessGroupCollection

        from isoexec.runtimes.megatron.factory import build_model, wrap_ddp_and_optimizer
        from skyrl.backends.skyrl_train.distributed.megatron.optimizer import init_megatron_optim_config

        mc = section.megatron_config
        validate_mesh(self, mc, lora_config)
        validate_model_options(mc)
        if not bf16:
            raise ValueError("Native SkyRL model construction requires trainer.bf16=True")
        recompute = bool(self.cfg.gradient_checkpointing)
        deterministic = mc.transformer_config_kwargs.get("deterministic_mode", False)
        _install_trainer_kernels(section.model.path, deterministic_attention_backward=deterministic)
        model = build_model(
            *selected, checkpoint_path=section.model.path, training=wrap_with_ddp,
            max_tokens=self.cfg._isoexec_config.trainer_capture_max_tokens,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            transformer_config_kwargs={
                "tensor_model_parallel_size": mc.tensor_model_parallel_size,
                "pipeline_model_parallel_size": mc.pipeline_model_parallel_size,
                "context_parallel_size": mc.context_parallel_size,
                "expert_model_parallel_size": mc.expert_model_parallel_size,
                "expert_tensor_parallel_size": mc.expert_tensor_parallel_size,
                "sequence_parallel": mc.transformer_config_kwargs.get("sequence_parallel", False),
                "deterministic_mode": deterministic,
                "recompute_granularity": "full" if recompute else None,
                "recompute_method": "uniform" if recompute else None,
                "recompute_num_layers": mc.transformer_config_kwargs.get("recompute_num_layers", 1) if recompute else None,
            },
        )
        self._isoexec_optimizer = None
        if not wrap_with_ddp:
            return [model]
        ddp_options = {"use_distributed_optimizer": True}
        if ddp_config is not None:
            ddp_options.update(get_config_as_dict(ddp_config))
        optim_config = init_megatron_optim_config(section.optimizer_config, mc.optimizer_config_kwargs)
        ddp, optimizer = wrap_ddp_and_optimizer(
            model, ddp_config=DistributedDataParallelConfig(**ddp_options), optimizer_config=optim_config,
        )
        self._isoexec_optimizer = optimizer
        return [ddp]

    from isoexec import api
    from isoexec.models import config_for
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.host import (
        IsoExecModel,
        default_ddp_config,
        mpu_process_groups,
        pg_collection_report,
        rng_tracker_initialized,
        wrap_ddp_and_optimizer,
    )
    from isoexec.runtimes.parallel import placement_from_spec
    from isoexec.schema import Axis
    section = getattr(self.cfg, self._isoexec_section_name)
    mc = section.megatron_config
    validate_mesh(self, mc, lora_config)
    validate_model_options(mc)
    from isoexec.sync.native_weight_sync import declare_engine_placement

    _iso = self.cfg._isoexec_config
    declare_engine_placement(tp=_iso.engine_tp, ep=_iso.engine_ep if _iso.engine_ep > 1 else None)
    if not bf16:
        raise NotImplementedError(
            "enable_isoexec=true builds a bf16 carrier (params_dtype/pipeline_dtype pinned bf16 by the host's config-field contract); trainer.bf16=false is not wired."
        )
    model_path = section.model.path
    # Install before model construction: imported kernels read these production flags.
    deterministic = mc.transformer_config_kwargs.get("deterministic_mode", False)
    installs = _install_trainer_kernels(model_path, deterministic_attention_backward=deterministic)
    from isoexec.models import component_model_for
    profile = model_folder.execution_profile(self.cfg, model_path)
    component_model = component_model_for(model_path, execution_profile=profile)
    cfg_model = config_for(model_path, execution_profile=profile)
    from isoexec.nn.inspect import inventory
    from isoexec.runtimes.megatron.mesh import validate_expert_mesh

    native_etp = mpu.get_expert_tensor_parallel_world_size()
    if native_etp is None:
        raise ValueError("Megatron expert tensor parallel groups must be initialized before model admission")
    validate_expert_mesh(inventory(component_model), tp=int(mc.tensor_model_parallel_size),
                         ep=int(mc.expert_model_parallel_size), etp=int(native_etp))
    tp = mpu.get_tensor_model_parallel_world_size()
    dp = mpu.get_data_parallel_world_size(with_context_parallel=False)
    ep = int(mc.expert_model_parallel_size)
    ep_group = mpu.get_expert_model_parallel_group() if ep > 1 else None
    ep_rank = mpu.get_expert_model_parallel_rank() if ep > 1 else 0
    if ep > 1 and int(mpu.get_expert_model_parallel_world_size()) != ep:
        raise ValueError(
            f"expert_model_parallel_size={ep} but the live mcore EP group has world {mpu.get_expert_model_parallel_world_size()}: the strategy initialized a different mesh than the config asks for; refusing before shard() plans over it."
        )
    tp_axis = Axis(tp, mpu.get_tensor_model_parallel_rank(), mpu.get_tensor_model_parallel_group())
    dp_axis = Axis(
        dp,
        mpu.get_data_parallel_rank(with_context_parallel=False),
        mpu.get_data_parallel_group(with_context_parallel=False),
    )
    pp_axis = Axis(
        int(mpu.get_pipeline_model_parallel_world_size()),
        int(mpu.get_pipeline_model_parallel_rank()),
        mpu.get_pipeline_model_parallel_group(),
    )
    placement = placement_from_spec(
        isoexec_placement_spec(tp=tp, ep=ep, dp=dp, **model_folder.placement_policy(self.isoexec_model, "trainer")),
        tp=tp_axis,
        ep=Axis(ep, ep_rank, ep_group),
        dp=dp_axis,
        pp=pp_axis,
        etp=tp_axis if ep == 1 else Axis(1, 0, None),
        cp=_context_parallel_axis(),
        host_groups=mpu_process_groups(),
        # Honor the explicit IsoExec SP request rather than SkyRL's provider-model defaults.
        sp=bool(mc.transformer_config_kwargs.get("sequence_parallel", False)),
    )
    pg_collection = placement.host_groups
    topo = HostTopology.from_placement(
        placement,
        expt_dp_rank=int(mpu.get_expert_data_parallel_rank())
        if ep > 1
        else mpu.get_data_parallel_rank(with_context_parallel=False),
    )
    recompute = bool(self.cfg.gradient_checkpointing)
    if recompute and (not rng_tracker_initialized()):
        raise RuntimeError(
            "enable_isoexec=true with gradient_checkpointing=true needs mcore's CUDA RNG tracker seeded (model_parallel_cuda_manual_seed) before the first recompute -- tensor_parallel.checkpoint snapshots its states. The Megatron strategy normally does this at setup_distributed; it did not here."
        )
    model = api.build(
        cfg_model,
        host="megatron",
        placement=placement,
        precision="bf16",
        checkpoint=model_path,
        device=torch.cuda.current_device(),
        topo=topo,
        recompute=recompute,
        recompute_span=mc.transformer_config_kwargs.get("recompute_num_layers", 1),
        # Packed THD uses one physical token row; SkyRL still owns sample
        # microbatches, accumulation, and loss scaling.
        micro_batch_size=1,
        pg_collection=pg_collection,
        precision_variant=_iso.precision,
        scoring=_iso.resolved_scoring(True),
        score_temperature=_iso.score_temperature,
        deterministic_mode=deterministic,
        component_model=component_model,
    )
    if not isinstance(model, IsoExecModel):
        raise TypeError("The Megatron model factory must return IsoExecModel")
    self._isoexec_cfg = cfg_model
    self._isoexec_placement = placement
    attested = model_folder.attested_ops(model.unified)
    self._isoexec_attested = dict(attested)
    if self._rank == 0 or int(mpu.get_pipeline_model_parallel_world_size()) > 1:
        # Every pipeline stage reports its own rows (the campaign checks that the stages tile the
        # decoder); at PP=1 only rank 0 speaks, as before.
        logger.info(
            f"[ISOEXEC-ISOEXEC] trainer host built: model={type(model.unified).__module__}"
            f" stage={model.stage} tp={tp} ep={ep} dp={dp} sp={placement.sp} pp_rank={int(mpu.get_pipeline_model_parallel_rank())} params={sum((p.numel() for p in model.parameters())):,} load={getattr(model, 'load_report', None)} recompute={recompute} installs={ {k: v for k, v in installs.items() if k != 'env'} }"
        )
        logger.info(f"[ISOEXEC-ISOEXEC] pg_collection {pg_collection_report(pg_collection)}")
        bound_count = sum(len(ops) for ops in attested.values())
        logger.info(f"[ISOEXEC-ISOEXEC] trainer bound {bound_count} operation sites in {len(attested)} components: {attested}")
        from isoexec import api as _api

        logger.info(f"[ISOEXEC-CHECKS] trainer handshake: {_api.handshake(model)['digests']}")
    self._isoexec_optimizer = None
    if not wrap_with_ddp:
        return [model]
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import init_megatron_optim_config

    ddp_cfg = default_ddp_config(ep_size=int(mc.expert_model_parallel_size))
    ddp_cfg.use_distributed_optimizer = True
    if ddp_config is not None:
        for k, v in get_config_as_dict(ddp_config).items():
            setattr(ddp_cfg, k, v)
    optim_config = init_megatron_optim_config(section.optimizer_config, mc.optimizer_config_kwargs)
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=ddp_cfg, optimizer_config=optim_config, pg_collection=pg_collection
    )
    self._isoexec_optimizer = optimizer
    return [ddp]


def init_model(worker, model_path, num_training_steps, *, section="policy"):
    from transformers import AutoConfig
    from skyrl.utils.tok import get_tokenizer
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import get_megatron_optimizer_param_scheduler
    from isoexec.integrations.skyrl.aux_loss import build_wrapper
    from skyrl.backends.skyrl_train.utils.profiler import build_profiler_from_policy_cfg

    worker._isoexec_section_name = section
    model_section = worker.cfg.policy if section == "policy" else worker.cfg.ref
    config_path = model_folder.configuration_path(model_path)
    worker.strategy.hf_config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
    worker.tokenizer = get_tokenizer(config_path, trust_remote_code=True)
    worker.megatron_config = model_section.megatron_config
    worker.bridge = None
    worker.provider = None
    worker.is_vlm = False
    worker.enable_router_replay = False
    worker.enable_sample_support_replay = worker.cfg.algorithm.enable_sample_support_replay
    worker._logical_model_path = model_path
    worker._deferred_fp8_param_weight_load = False
    worker._fp8_param_unquantized_state_dict = None
    training = section == "policy" and not model_section.inference_only_init
    worker.actor_module = build_module(
        worker,
        wrap_with_ddp=training,
        ddp_config=model_section.megatron_config.ddp_config if training else None,
        lora_config=None,
        bf16=worker.cfg.bf16,
    )
    worker.optimizer = worker._isoexec_optimizer
    worker.scheduler = None
    if training:
        worker.scheduler = get_megatron_optimizer_param_scheduler(
            optimizer=worker.optimizer,
            config=model_section.optimizer_config,
            num_training_steps=num_training_steps,
        )
    worker.model = build_wrapper(
        model_path=model_path,
        megatron_config=model_section.megatron_config,
        training=training,
        config=worker.cfg,
        isoexec_model=worker.isoexec_model,
        enable_isoexec=worker.enable_isoexec,
        actor_module=worker.actor_module,
        actor_optimizer=worker.optimizer,
        policy_loss_fn=worker.policy_loss_fn if section == "policy" else None,
        is_vlm=False,
    )
    worker.profiler = build_profiler_from_policy_cfg(worker.cfg)
    worker.empty_cuda_cache = model_section.megatron_config.empty_cuda_cache
    worker._set_expandable_segments(True)
    install_residency(worker)
    if section == "policy" and training:
        from isoexec.integrations.skyrl.online_prescore import install_worker
        from isoexec.integrations.skyrl.aux_batch import install_worker as install_aux_batches

        install_worker(worker)
        install_aux_batches(worker)


def finish_optimizer_step(worker):
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage
    from isoexec.runtimes.megatron.model import MegatronModel

    if isinstance(_find_isoexec_stage(worker.actor_module), MegatronModel):
        from isoexec.runtimes.megatron.optimizer_sync import finish_native_optimizer_step

        return finish_native_optimizer_step(worker.actor_module)
    from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step as finish

    finish(worker.optimizer, worker.actor_module)


def optimizer_step(worker):
    """Run the selected model's native optimizer completion path."""
    from isoexec.runtimes.megatron.optimizer_sync import optimizer_update

    with optimizer_update(worker.optimizer, worker.actor_module):
        result = worker.strategy.optimizer_step(worker.optimizer, worker.model, worker.scheduler, name="actor")
    finish_optimizer_step(worker)
    return result


def install_residency(worker: Any) -> None:
    """Wrap the strategy transfer seams for V1 stages that hold a ParameterSync."""
    from isoexec.runtimes.megatron.optimizer_sync import _v1_tied_stages, native_residency

    if (not _v1_tied_stages(worker.actor_module)
            or getattr(worker.strategy, "_isoexec_residency_installed", False)):
        return
    strategy = worker.strategy
    offload, onload = strategy.offload_to_cpu, strategy.backload_to_gpu

    @wraps(offload)
    def guarded_offload(modules: Any, optimizer: Any, offload_optimizer: bool = True,
                        offload_model: bool = True) -> Any:
        with native_residency(modules, optimizer, loading=False, move_model=offload_model,
                              move_optimizer=offload_optimizer):
            return offload(modules, optimizer, offload_optimizer=offload_optimizer, offload_model=offload_model)

    @wraps(onload)
    def guarded_onload(modules: Any, optimizer: Any, backload_optimizer: bool = True,
                       backload_model: bool = True) -> Any:
        with native_residency(modules, optimizer, loading=True, move_model=backload_model,
                              move_optimizer=backload_optimizer):
            return onload(modules, optimizer, backload_optimizer=backload_optimizer, backload_model=backload_model)

    strategy.offload_to_cpu, strategy.backload_to_gpu = guarded_offload, guarded_onload
    strategy._isoexec_residency_installed = True


def save_hf_model(worker, export_dir, tokenizer):
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage
    from isoexec.runtimes.megatron.hf_export import save_hf_weights
    from isoexec.runtimes.megatron.host import IsoExecModel

    stage = _find_isoexec_stage(worker.actor_module)
    if stage is None:
        raise RuntimeError("enable_isoexec=true has no exportable stage")
    if not isinstance(stage, IsoExecModel):
        raise NotImplementedError("V2 canonical weight transport is available; HF-format checkpoint export "
                                  "requires the authored weight adapter's export mapping")
    stage.require_weight_ready()
    # `stage.surface.cfg` and not `stage.unified.cfg`: the carrier ModelConfig is a stage-surface
    # fact, while `unified.cfg` is the model folder's own family config.
    save_hf_weights(stage.unified, export_dir, worker._logical_model_path, cfg=stage.surface.cfg)
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        worker.strategy.hf_config.save_pretrained(export_dir)
        tokenizer.save_pretrained(export_dir)


@torch.no_grad()
def load_optimizer_state(optimizer, state):
    """Restore MCore master views outside autograd, as a state mutation."""
    optimizer.load_state_dict(state)
