#!/usr/bin/env python3
"""Controlled-gradient probe of the real TP4/DP2 Megatron CPU optimizer pipeline.

Run only through the coordinated external launcher. No Ray lifecycle operations.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--updates", type=int, default=128)
    p.add_argument("--model", default="/mnt/local_storage/isoexec-bringup/models/Qwen3.5-35B-A3B-Base")
    p.add_argument("--inject-update", type=int, default=-1)
    p.add_argument("--offload-every", type=int, default=4)
    return p.parse_args()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main():
    args = parse_args()
    if not args.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        raise ValueError("Output must be below /mnt/local_store")
    args.out.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from omegaconf import OmegaConf
    from skyrl.backends.skyrl_train.distributed.megatron.megatron_utils import (
        load_megatron_grads_to_gpu,
        load_megatron_model_to_gpu,
        load_megatron_optimizer,
        offload_megatron_grads_to_cpu,
        offload_megatron_model_to_cpu,
        offload_megatron_optimizer,
    )
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import (
        get_megatron_optimizer_param_scheduler,
        init_megatron_optim_config,
    )

    from isoexec.models import config_for
    from isoexec.runtimes.megatron.checkpoint import HostTopology
    from isoexec.runtimes.megatron.communicators import initialize_model_parallel, prepare_environment
    from isoexec.runtimes.megatron.host import (
        default_ddp_config,
        make_transformer_config,
        mpu_process_groups,
        wrap_ddp_and_optimizer,
    )
    from isoexec.runtimes.megatron.optimizer_sync import finish_optimizer_step

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    prepare_environment()
    dist.init_process_group("nccl")
    if dist.get_world_size() != 8:
        raise ValueError("The production topology needs exactly eight ranks")
    channel_plan = initialize_model_parallel(
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
    )
    control = dist.new_group(backend="gloo")
    tp, dp = mpu.get_tensor_model_parallel_rank(), mpu.get_data_parallel_rank()
    topo = HostTopology(
        tp_size=4, tp_rank=tp, dp_size=2, dp_rank=dp, ep_size=8, ep_rank=mpu.get_expert_model_parallel_rank()
    )
    cfg = make_transformer_config(config_for(args.model), topo)
    policy = json.loads(args.config.read_text())["trainer"]["policy"]
    optim_cfg = init_megatron_optim_config(
        OmegaConf.create(policy["optimizer_config"]), policy["megatron_config"]["optimizer_config_kwargs"]
    )
    ddp_cfg = default_ddp_config(ep_size=8, **policy["megatron_config"]["ddp_config"])

    class ProbeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config, self.topo = cfg, topo
            self.pg_collection = mpu_process_groups()
            self.mtp_embed_replica = None
            self.unified = SimpleNamespace(
                placement=SimpleNamespace(tp=SimpleNamespace(size=4, group=mpu.get_tensor_model_parallel_group()))
            )
            self.lm = torch.nn.Module()
            self.lm.layers = torch.nn.ModuleList()
            for _ in range(40):
                layer = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                layer.mlp.router = torch.nn.Linear(2048, 256, bias=False, dtype=torch.float32, device="cuda")
                self.lm.layers.append(layer)
            # Keep FP32 router geometry exact; small separate BF16 buffers exercise
            # native dense/expert chained optimizer and mixed-dtype clipping.
            self.dense_carrier = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16, device="cuda")
            self.expert_carrier = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16, device="cuda")
            with torch.no_grad():
                for i, (name, p) in enumerate(self.named_parameters()):
                    x = torch.arange(p.numel(), device="cuda", dtype=torch.int32)
                    p.copy_(((x % 251 - 125).float() * (2.0**-12)).reshape_as(p))
                    expert = name.startswith("expert_carrier.")
                    sharded = name.startswith("dense_carrier.")
                    p.tensor_model_parallel = sharded
                    p.partition_dim, p.partition_stride = (0 if sharded else -1), 1
                    p.allreduce, p.shared = not expert, False
                    p.reduce_grad_over_tp = False
                    p.isoexec_tp_replicated = not expert and not sharded

    model = ProbeModel()
    ddp, optimizer = wrap_ddp_and_optimizer(
        model, ddp_config=ddp_cfg, optimizer_config=optim_cfg, pg_collection=mpu_process_groups()
    )
    scheduler = get_megatron_optimizer_param_scheduler(
        optimizer, OmegaConf.create(policy["optimizer_config"]), num_training_steps=max(args.updates, 128)
    )
    opts = getattr(optimizer, "chained_optimizers", [optimizer])
    target_name = "lm.layers.1.mlp.router.weight"
    target = dict(model.named_parameters())[target_name]
    router_buffer = next(b for b in ddp.buffers if target in b.param_index_map)
    layout = router_buffer.param_index_map[target]
    expected_offset = 19_922_944
    assert layout[0] == expected_offset, layout
    assert router_buffer.param_data.numel() == 20_971_520
    assert len(router_buffer.buckets) == 1
    owner_opt = next((o for o in opts if target in o.model_param_gbuf_map), None)
    owned = None
    cpu_param = cpu_optimizer = None
    if owner_opt is not None:
        for model_group, shards in zip(owner_opt.model_fp32_groups, owner_opt.shard_fp32_groups):
            for mp, shard in zip(model_group, shards):
                if mp is target:
                    owned = shard
        assert owned is not None and owned.numel() == target.numel()
        inner = owner_opt.optimizer
        cpu_param = inner.gpu_params_map_cpu_copy[owned]
        cpu_optimizer = next(
            o for o in inner.cpu_optimizers if any(p is cpu_param for g in o.param_groups for p in g["params"])
        )
    assert (owned is not None) == (dp == 1)
    rank_dir = args.out / f"rank{rank}"
    rank_dir.mkdir(exist_ok=True)
    write_json(
        rank_dir / "setup.json",
        {
            "rank": rank,
            "tp_rank": tp,
            "dp_rank": dp,
            "tp_ranks": dist.get_process_group_ranks(mpu.get_tensor_model_parallel_group()),
            "dp_ranks": dist.get_process_group_ranks(mpu.get_data_parallel_group()),
            "target_owned": owned is not None,
            "target_numel": target.numel(),
            "target_buffer_interval": list(layout),
            "router_buffer_numel": router_buffer.param_data.numel(),
            "channel_plan": channel_plan,
            "optimizer_config": {k: str(v) for k, v in vars(optim_cfg).items()},
            "ddp_config": {k: str(v) for k, v in vars(ddp_cfg).items()},
            "native_optimizer_types": [type(o.optimizer).__name__ for o in opts],
        },
    )

    current = {"update": -1, "hashes": {}, "snapshots": {}}

    def capture(name, tensor):
        # These diagnostic copies wait on the current CUDA stream. They cannot
        # establish absence of a timing-sensitive race in an uninstrumented run.
        snap = tensor.detach().to("cpu").contiguous().clone()
        current["snapshots"][name] = snap
        current["hashes"][name] = hashlib.sha256(snap.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

    def cpu_state(prefix, opt):
        capture(prefix + ".grad", cpu_param.grad)
        capture(prefix + ".param", cpu_param)
        state = opt.state[cpu_param]
        for key in ("exp_avg", "exp_avg_sq", "step"):
            if key in state:
                capture(prefix + "." + key, state[key])
            else:
                current["hashes"][prefix + "." + key] = "uninitialized"

    if owned is not None:

        def hdo_pre(opt, a, kw):
            capture("gpu_after_clip", owned.decoupled_grad)

        def cpu_pre(opt, a, kw):
            if current["update"] == args.inject_update and rank == 6:
                cpu_param.grad.view(torch.int32).reshape(-1)[0].bitwise_xor_(1)
            cpu_state("cpu_before", opt)

        def cpu_post(opt, a, kw):
            cpu_state("cpu_after", opt)

        def hdo_post(opt, a, kw):
            capture("gpu_after_hdo", owned)

        owner_opt.optimizer.register_step_pre_hook(hdo_pre)
        cpu_optimizer.register_step_pre_hook(cpu_pre)
        cpu_optimizer.register_step_post_hook(cpu_post)
        owner_opt.optimizer.register_step_post_hook(hdo_post)

    router_names = [n for n, _ in model.named_parameters() if ".router.weight" in n]
    stage_order = [
        "gpu_after_dp",
        "gpu_after_clip",
        "cpu_before.grad",
        "cpu_before.param",
        "cpu_before.exp_avg",
        "cpu_before.exp_avg_sq",
        "cpu_before.step",
        "cpu_after.grad",
        "cpu_after.param",
        "cpu_after.exp_avg",
        "cpu_after.exp_avg_sq",
        "cpu_after.step",
        "gpu_after_hdo",
        "gpu_after_native_gather",
        "gpu_after_finish",
        "gpu_after_reload",
    ]
    capture("initial", target)
    previous_target_hash = current["hashes"]["initial"]
    changed_updates = 0
    clipped_updates = 0
    start = time.monotonic()
    outcome = None
    for update in range(args.updates):
        current.update(update=update, hashes={}, snapshots={})
        optimizer.zero_grad()
        ddp.zero_grad_buffer()
        # Powers of two and bounded integers keep construction identical within
        # each TP replica. Alternate nontrivial clipping and unclipped updates.
        scale = 2.0 ** (-12 if update % 2 else -23)
        with torch.no_grad():
            for j, (name, p) in enumerate(model.named_parameters()):
                x = torch.arange(p.numel(), device="cuda", dtype=torch.int32)
                g = ((x + 17 * update + j) % 127 - 63).float()
                g.mul_(scale * (dp + 1))
                p.main_grad.copy_(g.reshape_as(p))
        ddp.finish_grad_sync()
        if owned is not None:
            capture("gpu_after_dp", target.main_grad)
        success, grad_norm, _ = optimizer.step()
        if not success:
            raise RuntimeError("Native optimizer skipped the controlled update")
        capture("gpu_after_native_gather", target)
        scheduler.step(1)
        optimizer.zero_grad()
        finish_optimizer_step(optimizer, [ddp])
        capture("gpu_after_finish", target)
        changed_updates += current["hashes"]["gpu_after_finish"] != previous_target_hash
        previous_target_hash = current["hashes"]["gpu_after_finish"]
        clipped_updates += float(grad_norm) > 1.0
        if args.offload_every and (update + 1) % args.offload_every == 0:
            offload_megatron_model_to_cpu([ddp])
            offload_megatron_grads_to_cpu([ddp])
            offload_megatron_optimizer(optimizer)
            torch.cuda.synchronize()
            load_megatron_model_to_gpu([ddp])
            load_megatron_grads_to_gpu([ddp])
            load_megatron_optimizer(optimizer)
            torch.cuda.synchronize()
            capture("gpu_after_reload", target)
        # Detect other router drift while retaining only the focal tensor's
        # snapshots. On a failure, every full router is dumped once below.
        for name, p in model.named_parameters():
            if name in router_names:
                snap = p.detach().cpu().contiguous()
                current["hashes"]["final:" + name] = hashlib.sha256(
                    snap.reshape(-1).view(torch.uint8).numpy().tobytes()
                ).hexdigest()
        row = {
            "rank": rank,
            "update": update,
            "hashes": current["hashes"],
            "grad_norm": float(grad_norm),
            "seconds": time.monotonic() - start,
        }
        rows = [None] * 8
        dist.all_gather_object(rows, row, group=control)
        mismatches = []
        for phase in stage_order + ["final:" + n for n in router_names]:
            available = [(r["rank"], r["hashes"][phase]) for r in rows if phase in r["hashes"]]
            expected_ranks = (
                list(range(8))
                if phase.startswith(("gpu_after_native", "gpu_after_finish", "gpu_after_reload", "final:"))
                else [4, 5, 6, 7]
            )
            if phase == "gpu_after_reload" and not available:
                continue
            if [r for r, _ in available] != expected_ranks:
                raise RuntimeError(f"Incomplete phase {phase}: {available}")
            if len({h for _, h in available}) != 1:
                mismatches.append({"phase": phase, "ranks": dict(available)})
        with (rank_dir / "updates.jsonl").open("a") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        if mismatches:
            torch.save(
                current["snapshots"]
                | {"final:" + n: p.detach().cpu().clone() for n, p in model.named_parameters() if n in router_names},
                rank_dir / f"failure-update{update}.pt",
            )
            controlled = update == args.inject_update and mismatches[0]["phase"] == "cpu_before.grad"
            outcome = {
                "status": "CONTROL_CAUGHT" if controlled else "FAIL",
                "update": update,
                "first_mismatch": mismatches[0],
                "mismatches": mismatches,
                "updates_completed": update + 1,
                "seconds": time.monotonic() - start,
            }
            if rank == 0:
                write_json(args.out / "result.json", outcome)
                print(json.dumps(outcome), flush=True)
            break
        if rank == 0:
            print(
                json.dumps(
                    {
                        "update": update,
                        "verdict": "equal",
                        "grad_norm": float(grad_norm),
                        "elapsed_seconds": time.monotonic() - start,
                    }
                ),
                flush=True,
            )
    if outcome is None:
        if args.updates > 2 and (changed_updates == 0 or clipped_updates == 0 or clipped_updates == args.updates):
            raise RuntimeError("Probe did not exercise changed parameters plus clipped/unclipped updates")
        outcome = {
            "status": "PASS" if args.inject_update < 0 else "CONTROL_MISSED",
            "updates_completed": args.updates,
            "seconds": time.monotonic() - start,
            "target_changed_updates": changed_updates,
            "clipped_updates": clipped_updates,
            "boundary_coverage": stage_order,
            "router_count": len(router_names),
            "limitations": [
                "No model forward/backward or activation scratch pressure.",
                "BF16 dense/expert buffers are small carriers, not full35B geometry.",
                "Boundary hashing synchronizes streams and can mask races.",
                "All40 router finalweights checked; intermediate snapshots focus layer1.",
            ],
        }
        if rank == 0:
            write_json(args.out / "result.json", outcome)
            print(json.dumps(outcome), flush=True)
    dist.barrier(group=control)
    dist.destroy_process_group()
    if outcome["status"] not in ("PASS", "CONTROL_CAUGHT"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
