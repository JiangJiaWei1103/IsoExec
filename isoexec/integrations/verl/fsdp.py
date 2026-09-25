"""Native FSDP storage keeps verl batching and optimizer; IsoExec owns numerics."""
from contextlib import contextmanager, nullcontext

import torch
from torch.distributed.device_mesh import init_device_mesh
from verl.utils.device import get_device_id
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

from isoexec import api

from isoexec.runtimes.trainer_installs import PIK_LEAVES
from isoexec.runtimes.sharded import placement_from_mesh, sequence_context

from .config import IntegrationError
from .scoring import packed_batch, score_outputs


class IsoExecFSDPEngine(FSDPEngineWithLMHead):
    host = "fsdp"

    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config):
        for field in ("param_offload", "optimizer_offload", "offload_policy"):
            if getattr(engine_config, field):
                raise IntegrationError(f"actor.fsdp_config.{field}=True: IsoExec FSDP offload is not certified")
        if engine_config.ulysses_sequence_parallel_size != 1:
            raise IntegrationError("actor.fsdp_config.ulysses_sequence_parallel_size must be 1 for IsoExec")
        if engine_config.qat.enable:
            raise IntegrationError("actor.fsdp_config.qat.enable=True is unsupported by IsoExec")
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

    def _init_device_mesh(self):
        world = torch.distributed.get_world_size()
        if self.engine_config.fsdp_size not in (-1, world):
            raise IntegrationError("actor.fsdp_config.fsdp_size: hybrid sharding is not certified by IsoExec")
        self.device_mesh = init_device_mesh("cuda", (world,), mesh_dim_names=("dp",))
        self.ulysses_device_mesh = None
        self.ulysses_parallel_group = None
        self.ulysses_sequence_parallel_size = 1
        self.use_ulysses_sp = False

    def initialize(self):
        api.register(self.host, model=self.model_config.local_path)
        placement = placement_from_mesh(self.device_mesh, leaves=PIK_LEAVES)
        from verl.utils.torch_dtypes import PrecisionType
        precision = self.engine_config.mixed_precision or {}
        param_dtype = PrecisionType.to_dtype(precision.get("param_dtype", "bf16"))
        reduce_dtype = PrecisionType.to_dtype(precision.get("reduce_dtype", "fp32"))
        if param_dtype != torch.bfloat16:
            raise IntegrationError("actor.fsdp_config.mixed_precision.param_dtype: IsoExec requires bf16")
        if self.host == "fsdp2":
            from torch.distributed.fsdp import MixedPrecisionPolicy
            policy = MixedPrecisionPolicy(reduce_dtype=reduce_dtype, cast_forward_inputs=False)
        else:
            from torch.distributed.fsdp import MixedPrecision
            policy = MixedPrecision(param_dtype=None, reduce_dtype=reduce_dtype, buffer_dtype=None,
                                    cast_forward_inputs=False, cast_root_forward_inputs=False)
        from isoexec.models import component_model_for

        self.module = api.build(
            self.model_config.local_path,
            host=self.host,
            # The model is the folder's own ``isoexec.nn`` tree, routed off the checkpoint's own
            # architecture -- the same call the Megatron engine beside this one makes, so a
            # deployment cannot put the two storage hosts on two different models.
            component_model=component_model_for(self.model_config.local_path),
            device_mesh=self.device_mesh,
            placement=placement,
            checkpoint=self.model_config.local_path,
            score_temperature=self.model_config.isoexec_score_temperature,
            device=torch.device("cuda", torch.cuda.current_device()),
            recompute=self.model_config.enable_gradient_checkpointing,
            reshard_after_forward=self.engine_config.reshard_after_forward,
            mp_policy=policy,
        )
        from torch.distributed.fsdp import FSDPModule
        # Frozen MTP groups never enter forward and have no unsharded gradients.
        # Keep them out of native deferred-gradient accumulation altogether.
        self._gradient_sync_modules = tuple(
            module for module in self.module.modules()
            if isinstance(module, FSDPModule) and any(p.requires_grad for p in module.parameters())
        )
        if self.host == "fsdp":
            import logging
            logging.getLogger(__name__).info("IsoExec FSDP resolved storage: use_orig_params=True, reshard_after_forward=%s",
                                            self.engine_config.reshard_after_forward)
        self.optimizer = None if self.engine_config.forward_only else self._build_optimizer(self.module)
        self.lr_scheduler = None if self.optimizer is None else self._build_lr_scheduler(self.optimizer)

    def to(self, device, model=True, optimizer=True, grad=True):
        if device != "cuda" and (model or optimizer or grad):
            raise IntegrationError("IsoExec FSDP CPU offload is not certified")

    @contextmanager
    def _gradient_sync_context(self, *, is_last_micro_batch):
        # Native shards and ignored mixed-dtype parameters follow the same
        # accumulation window; the final backward averages each exactly once.
        defer = self.engine_config.use_no_sync_for_gradient_accumulation and not is_last_micro_batch
        if self.host == "fsdp":
            with self.module.no_sync() if defer else nullcontext():
                yield
            return
        previous = self.module.requires_replicated_gradient_sync
        self.module.set_requires_replicated_gradient_sync(not defer)
        for module in self._gradient_sync_modules:
            module.set_requires_gradient_sync(not defer, recurse=False)
        try:
            yield
        finally:
            self.module.set_requires_replicated_gradient_sync(previous)
            for module in self._gradient_sync_modules:
                module.set_requires_gradient_sync(True, recurse=False)

    def forward_step(self, micro_batch, loss_function, forward_only):
        micro_batch = micro_batch.to(get_device_id())
        ids, offsets, targets, temperature = packed_batch(micro_batch)
        seq = sequence_context(self.module, ids, offsets)
        raw = self.module(ids, seq, targets, temperature, grad=torch.is_grad_enabled())
        output = score_outputs(self.module.unified, raw.logits_fp32, targets, offsets, temperature, micro_batch,
                               log_probs=raw.token_logprobs)
        if loss_function is None:
            if not forward_only:
                raise IntegrationError("loss_function=None requires forward_only=True")
            loss = torch.ones((), dtype=torch.float32, device=ids.device)
            metrics = {}
        else:
            loss, metrics = loss_function(model_output=output, data=micro_batch, dp_group=self.get_data_parallel_group())
        return loss, {"model_output": {key: value.detach() for key, value in output.items()},
                      "loss": loss.detach().item(), "metrics": metrics}

    def optimizer_step(self):
        self.module.finalize_grads()
        norm = self.module.clip_grad_norm_(self.optimizer_config.clip_grad)
        if not torch.isfinite(norm):
            raise FloatingPointError(f"IsoExec FSDP gradient norm is not finite: {norm.item()}")
        self.optimizer.step()
        return norm.item()

    def get_per_tensor_param(self, *, layered_summon=False, base_sync_done=False):
        from .weights import full_weights
        return full_weights(self.module), None

    def get_per_tensor_param_shard(self, **kwargs):
        raise IntegrationError("rollout.checkpoint_engine: sharded/delta transport is not certified for IsoExec")

    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        from .checkpoint import save
        return save(self, local_path, hdfs_path, global_step, max_ckpt_to_keep)

    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True, **kwargs):
        from .checkpoint import load
        return load(self, local_path, hdfs_path, del_local_after_load)


class IsoExecFSDP2Engine(IsoExecFSDPEngine):
    host = "fsdp2"
