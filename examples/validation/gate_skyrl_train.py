"""One real SkyRL packed Megatron accumulation/optimizer step on a tiny fixture."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        parser.error("--out must be under /mnt/local_store")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank=0, world_size=1, store=dist.HashStore())
    import megatron.core.parallel_state as mpu
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from skyrl.backends.skyrl_train.workers.megatron.megatron_model_wrapper import MegatronModelWrapper
    from skyrl.train.config import SkyRLTrainConfig

    from isoexec.integrations.skyrl.config import resolve
    from isoexec.integrations.skyrl.megatron import build_module, finish_optimizer_step
    from isoexec.integrations.skyrl.scoring import _find_isoexec_stage

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(42)
    config = SkyRLTrainConfig()
    cfg = config.trainer
    cfg.enable_isoexec = True
    cfg.strategy = "megatron"
    cfg.policy.model.path = args.ckpt
    cfg.gradient_checkpointing = False
    cfg.policy.megatron_config.expert_tensor_parallel_size = 1
    cfg.algorithm.use_kl_loss = False
    cfg.algorithm.use_entropy_loss = False
    config.generator.inference_engine.enable_prefix_caching = False
    resolve(config)
    worker = SimpleNamespace(cfg=cfg, _isoexec_section_name="policy", _rank=0)
    modules = build_module(worker, wrap_with_ddp=True, ddp_config=None, lora_config=None, bf16=True)
    worker.actor_module, worker.optimizer = modules, worker._isoexec_optimizer
    wrapper = MegatronModelWrapper(cfg, modules, worker.optimizer, is_vlm=False)
    stage = _find_isoexec_stage(modules)
    ids = torch.tensor([[2, 5, 7, 11, 13, 17, 19, 23]], device="cuda")
    batch = {
        "sequences": ids,
        "attention_mask": torch.ones_like(ids),
        "position_ids": torch.arange(ids.shape[1], device="cuda").unsqueeze(0),
        "num_actions": ids.shape[1] - 1,
        "old_action_log_probs": None,
        "base_action_log_probs": None,
        "advantages": None,
        "loss_mask": torch.ones((1, ids.shape[1] - 1), device="cuda") / (ids.shape[1] - 1),
        "rollout_action_logprobs": None,
        "num_microbatches": 1,
        "rollout_expert_indices": None,
        "router_padding_mask": None,
    }
    with torch.no_grad():
        before = wrapper.forward([dict(batch)], seq_len=ids.shape[1], micro_batch_size=1).clone()
    head_before = stage.unified.get_parameter("lm.head.weight").detach().clone()
    metrics = []
    for _ in range(2):
        metrics += wrapper.forward_backward_mini_batch(
            [dict(batch)], seq_len=ids.shape[1], micro_batch_size=1, loss_fn="cross_entropy"
        )
    assert wrapper._pending_grad_sync is not None, "native accumulation did not defer gradient synchronization"
    wrapper.run_pending_grad_sync()
    assert wrapper._pending_grad_sync is None
    success, grad_norm, _ = worker.optimizer.step()
    assert success and torch.isfinite(torch.as_tensor(grad_norm)) and float(grad_norm) > 0
    finish_optimizer_step(worker)
    worker.optimizer.zero_grad()
    for module in modules:
        module.zero_grad_buffer()
    with torch.no_grad():
        after = wrapper.forward([dict(batch)], seq_len=ids.shape[1], micro_batch_size=1)
    assert torch.isfinite(after).all() and not torch.equal(before, after)
    assert not torch.equal(head_before, stage.unified.get_parameter("lm.head.weight"))
    report = {
        "GATE": "PASS",
        "grad_norm": float(grad_norm),
        "microbatches_accumulated": 2,
        "deferred_sync": True,
        "scores_changed": True,
        "head_changed": True,
        "losses": [float(row["loss"]) for row in metrics],
    }
    (args.out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    mpu.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
