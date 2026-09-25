"""Megatron scheduling and optimizer, with the IsoExec stage and scoring boundary."""
from functools import partial

import torch
from megatron.core import parallel_state as mpu
from megatron.core.packed_seq_params import PackedSeqParams
from verl.utils.device import get_device_id
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead

from isoexec import api

from isoexec.runtimes.trainer_installs import PIK_LEAVES
from isoexec.runtimes.megatron.host import default_ddp_config, mpu_process_groups, wrap_ddp_and_optimizer
from isoexec.schema import Axis, Placement

from .config import IntegrationError
from .scoring import packed_batch, score_outputs


def placement_from_mpu():
    def axis(size, rank, group):
        n = size()
        return Axis(n, rank(), group() if n > 1 else None)
    tp = axis(mpu.get_tensor_model_parallel_world_size, mpu.get_tensor_model_parallel_rank,
              mpu.get_tensor_model_parallel_group)
    ep = axis(mpu.get_expert_model_parallel_world_size, mpu.get_expert_model_parallel_rank,
              mpu.get_expert_model_parallel_group)
    mcore_etp = mpu.get_expert_tensor_parallel_world_size()
    if mcore_etp != 1:
        raise IntegrationError(
            f"actor.megatron.expert_tensor_parallel_size={mcore_etp}: the IsoExec Megatron host requires 1")
    dp = axis(mpu.get_data_parallel_world_size, mpu.get_data_parallel_rank, mpu.get_data_parallel_group)
    one = Axis(1, 0, None)
    # Placement describes IsoExec's weight shards, not MCore's expert grid.
    # At EP1 shard() splits expert matrices over TP; HostTopology keeps MCore ETP1.
    etp = tp if ep.size == 1 else one
    return Placement(tp=tp, ep=ep, etp=etp, dp=dp, pp=one, cp=one, side="trainer",
                     leaves=PIK_LEAVES, leaf_dtype="bf16", host_groups=mpu_process_groups())


class IsoExecMegatronEngine(MegatronEngineWithLMHead):
    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config):
        if engine_config.pipeline_model_parallel_size != 1:
            raise IntegrationError("actor.megatron.pipeline_model_parallel_size: verl IsoExec PP export is not certified")
        if engine_config.context_parallel_size != 1 or engine_config.dynamic_context_parallel:
            raise IntegrationError("actor.megatron.context_parallel_size/dynamic_context_parallel: IsoExec supports CP1")
        if engine_config.virtual_pipeline_model_parallel_size is not None:
            raise IntegrationError("actor.megatron.virtual_pipeline_model_parallel_size: IsoExec does not support VPP")
        if engine_config.router_replay.mode != "disabled" or engine_config.qat.enable:
            raise IntegrationError("actor.megatron.router_replay.mode/qat.enable: unsupported by IsoExec")
        if engine_config.dtype != "bfloat16":
            raise IntegrationError("actor.megatron.dtype: IsoExec requires bfloat16")
        if engine_config.use_dist_checkpointing or engine_config.use_megatron_fsdp:
            raise IntegrationError("actor.megatron.use_dist_checkpointing/use_megatron_fsdp: unsupported by IsoExec")
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

    def initialize(self):
        api.register("megatron", model=self.model_config.local_path)
        from verl.utils.megatron.optimizer import init_megatron_optim_config
        placement = placement_from_mpu()
        requested_etp = self.engine_config.expert_tensor_parallel_size
        expected = {"tensor_model_parallel_size": (self.engine_config.tensor_model_parallel_size, placement.tp.size),
                    "expert_model_parallel_size": (self.engine_config.expert_model_parallel_size, placement.ep.size),
                    "expert_tensor_parallel_size": (self.engine_config.tensor_model_parallel_size if requested_etp is None
                                                    else requested_etp, mpu.get_expert_tensor_parallel_world_size())}
        for field, (requested, actual) in expected.items():
            if requested != actual:
                raise IntegrationError(f"actor.megatron.{field}={requested}: initialized MCore group has size {actual}")
        from .config import recompute_options
        recompute, span = recompute_options(self.engine_config)
        # The model, routed from this checkpoint and constructed AFTER `api.register` above: half of
        # what that install does is set the production flag set the fla shim and the GDN kernels read
        # at IMPORT time, and constructing a model folder's tree imports them.
        from isoexec.models import component_model_for
        model = api.build(self.model_config.local_path, host="megatron", placement=placement,
                          checkpoint=self.model_config.local_path,
                          component_model=component_model_for(self.model_config.local_path),
                          score_temperature=self.model_config.isoexec_score_temperature,
                          device=torch.device("cuda", torch.cuda.current_device()),
                          recompute=recompute, recompute_span=span)
        if self.engine_config.forward_only and self._is_offload_param:
            # Native ref offload replaces each Parameter's storage independently;
            # it cannot preserve aliases into an on-device projection/expert buffer.
            from isoexec.ops.mm.packed_proj import release_to_storage_owner as release_projections
            from isoexec.ops.moe import release_to_storage_owner as release_experts
            release_projections(model)
            release_experts(model)
        self.tf_config = model.config
        self.param_dtype = torch.bfloat16
        self.dtype = torch.bfloat16
        self.is_value_model = False
        self.share_embeddings_and_output_weights = self.model_config.share_embeddings_and_output_weights
        self.optimizer = None
        if self.engine_config.forward_only:
            self.module = [model]
        else:
            optimizer_config = init_megatron_optim_config(
                self.optimizer_config, use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
                fp16=False, bf16=True)
            ddp_config = self._isoexec_ddp_config(placement.ep.size)
            ddp, self.optimizer = wrap_ddp_and_optimizer(
                model, ddp_config=ddp_config, optimizer_config=optimizer_config, pg_collection=placement.host_groups)
            self.module = [ddp]
            import logging
            buffers = [*ddp.buffers, *ddp.expert_parallel_buffers]
            logging.getLogger(__name__).warning(
                "IsoExec native DDP grad buffers: %s; grad_bytes=%d param_bytes=%d",
                sorted({str(buffer.grad_data.dtype) for buffer in buffers}),
                sum(buffer.grad_data.numel() * buffer.grad_data.element_size() for buffer in buffers),
                sum(buffer.param_data.numel() * buffer.param_data.element_size() for buffer in buffers),
            )
        self.lr_scheduler = None if self.optimizer is None else self._build_lr_scheduler()
        self.to(device="cpu", model=self._is_offload_param, optimizer=self._is_offload_optimizer,
                grad=self._is_offload_param)

    def _isoexec_ddp_config(self, ep_size):
        # Use the native resolver: conventional Adam requires FP32 grad buffers.
        # BF16 buffers force MCore to allocate extra FP32 gradient copies at step.
        return default_ddp_config(ep_size=ep_size, **self._resolve_override_ddp_config())

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        batch = next(batch_iter).to(get_device_id())
        ids, offsets, targets, temperature = packed_batch(batch)
        cu = offsets.to(dtype=torch.int32, device=ids.device)
        lengths = offsets.diff()
        maximum = int(lengths.max().item())
        packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
                                 max_seqlen_q=maximum, max_seqlen_kv=maximum)
        logits = model(ids.unsqueeze(0), packed_seq_params=packed, fp32_output=False).squeeze(0)
        from verl.utils.megatron_utils import unwrap_model
        unwrapped = unwrap_model(model)
        output = score_outputs(unwrapped.unified, logits, targets, offsets, temperature, batch)
        return output, partial(postprocess_micro_batch_func, data=batch, local_cp_size=None)

    def postprocess_micro_batch_func(self, output, data, forward_only, loss_function, local_cp_size=None):
        result = super().postprocess_micro_batch_func(
            output, data, forward_only, loss_function, local_cp_size=local_cp_size)
        # MCore retains this reporting payload for the whole accumulation window.
        # Keep the native loss graph, but do not keep checkpoint closures (and
        # their router-score tensors) alive through already-consumed outputs.
        report = result[-1]
        if "model_output" in report:
            report["model_output"] = {key: value.detach() for key, value in report["model_output"].items()}
        return result

    def to(self, device, model=True, optimizer=True, grad=True):
        super().to(device, model=model, optimizer=optimizer, grad=grad)
        if model:
            from isoexec.ops.moe import bump_epoch, bump_sync_epoch
            if device == "cuda":
                bump_sync_epoch()
            else:
                bump_epoch()

    def optimizer_step(self):
        from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step
        norm = super().optimizer_step()
        finish_optimizer_step(self.optimizer, self.module)
        return norm

    def get_per_tensor_param(self, *, layered_summon=False, base_sync_done=False):
        from verl.utils.megatron_utils import unwrap_model
        from .weights import full_weights
        self.to("cuda", model=True, optimizer=False, grad=False)
        return full_weights(unwrap_model(self.module[0])), None

    def get_per_tensor_param_shard(self, **kwargs):
        raise IntegrationError("rollout.checkpoint_engine: sharded/delta transport is not certified for IsoExec")

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        from .checkpoint import save
        self.to("cuda", model=True, optimizer=True, grad=False)
        try:
            return save(self, local_path, hdfs_path, global_step, max_ckpt_to_keep)
        finally:
            self.to("cpu", model=self._is_offload_param, optimizer=self._is_offload_optimizer, grad=False)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True, **kwargs):
        from .checkpoint import load
        self.to("cuda", model=True, optimizer=True, grad=False)
        try:
            return load(self, local_path, hdfs_path, del_local_after_load)
        finally:
            self.to("cpu", model=self._is_offload_param, optimizer=self._is_offload_optimizer, grad=False)
