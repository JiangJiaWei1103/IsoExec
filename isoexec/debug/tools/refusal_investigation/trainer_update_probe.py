#!/usr/bin/env python3
"""Validate trainer update audit against the actual native TP4/DP2 optimizer."""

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
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--model", default="/mnt/local_storage/isoexec-bringup/models/Qwen3.5-35B-A3B-Base")
    p.add_argument("--cases", nargs="+", choices=["off", "clean", "gradient", "owned-gradient",
        "cpu-gradient", "moment", "model-copy", "bf16-cpu-gradient"], default=["off", "clean", "gradient", "owned-gradient",
        "cpu-gradient", "moment", "model-copy", "bf16-cpu-gradient"])
    return p.parse_args()


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main():
    args = parse_args()
    if args.updates < 2:
        raise ValueError("At least two updates are required for initialized-state controls")
    if not args.out.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        raise ValueError("Output must be below /mnt/local_store")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["ISOEXEC_REFUSAL_ROOT"] = str(args.out / "receipts")
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu
    from omegaconf import OmegaConf
    from skyrl.backends.skyrl_train.distributed.megatron.optimizer import (
        get_megatron_optimizer_param_scheduler,
        init_megatron_optim_config,
    )

    from isoexec.checks import Refusal
    from isoexec.debug.refusal.trainer_update import check_update, _owned_parameters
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
            self.norm_carrier = torch.nn.Parameter(torch.empty(2048, dtype=torch.bfloat16, device="cuda"))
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
                    p.reduce_grad_over_tp = name == "norm_carrier"
                    p.isoexec_tp_replicated = not expert and not sharded

    def run_case(mode):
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
        rank_dir = args.out / mode / f"rank{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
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

        model._isoexec_trainer_sync = {
            "weight_version": f"probe-{mode}:1",
            "artifact_dir": str(args.out / "receipts" / mode / f"rank{rank}" / "step1"),
        }
        timings, receipts = [], []
        planted, expected_key, refused_phase = None, None, None
        fault_phase = {
            "gradient": "before-finalize", "owned-gradient": "after-finalize",
            "cpu-gradient": "after-step", "moment": "after-step",
            "model-copy": "after-step", "bf16-cpu-gradient": "after-step",
        }.get(mode)
        current_update = 0

        def audit(phase):
            nonlocal planted, expected_key
            if current_update == args.updates - 1 and phase == fault_phase:
                tensor = None
                if mode == "gradient":
                    expected_key = f"{target_name}/gradient/tile0"
                    if rank == 2:
                        tensor = target.main_grad
                elif mode == "owned-gradient":
                    expected_key = f"{target_name}/owned-gradient/tile0"
                    if rank == 6:
                        tensor = target.main_grad
                elif mode == "model-copy":
                    expected_key = f"{target_name}/model/tile0"
                    if rank == 2:
                        tensor = target
                elif mode in ("cpu-gradient", "moment"):
                    suffix = "cpu-input-gradient" if mode == "cpu-gradient" else "state/exp_avg"
                    expected_key = f"{target_name}/{suffix}/tile0"
                    if rank == 6:
                        tensor = (owner_opt.optimizer.cpu_copy_map_grad[cpu_param]
                                  if mode == "cpu-gradient" else cpu_optimizer.state[cpu_param]["exp_avg"])
                elif mode == "bf16-cpu-gradient":
                    expected_key = "norm_carrier/cpu-input-gradient/tile0"
                    if rank == 6:
                        inner, shard, lo, hi = _owned_parameters(optimizer)[0][model.norm_carrier]
                        tensor = inner.cpu_copy_map_grad[inner.gpu_params_map_cpu_copy[shard]]
                if tensor is not None:
                    with torch.no_grad():
                        assert tensor.dtype == torch.float32
                        tensor.reshape(-1).view(torch.int32)[0].bitwise_xor_(1)
                    planted = tensor.detach().cpu().clone()
            if mode == "off":
                return
            started = time.perf_counter()
            try:
                receipt = check_update(model, optimizer, phase)
            finally:
                timings.append({"update": current_update + 1, "phase": phase,
                                "seconds": time.perf_counter() - started})
            assert receipt["verdict"] == "clean"
            assert receipt["layout"]["norm_carrier"]["partial_before_finalize"]
            if phase == "before-finalize":
                assert receipt["layout"]["norm_carrier"]["status"] == "partial-gradient-excluded"
                assert not any(k.startswith("norm_carrier/") for k in receipt["hashes"])
            elif model.norm_carrier in _owned_parameters(optimizer)[0]:
                assert receipt["layout"]["norm_carrier"]["status"] == "owned"
                if phase == "after-step":
                    assert receipt["hashes"]["norm_carrier/model/tile0"]["dtype"] == "torch.bfloat16"
                    assert receipt["hashes"]["norm_carrier/master/tile0"]["dtype"] == "torch.float32"
                    assert receipt["hashes"]["norm_carrier/cpu-input-gradient/tile0"]["dtype"] == "torch.float32"
            receipts.append({"update": current_update + 1, "phase": phase,
                             "hash_count": len(receipt["hashes"]), "layout_count": len(receipt["layout"])})

        torch.cuda.synchronize()
        started = time.perf_counter()
        for update in range(args.updates):
            current_update = update
            optimizer.zero_grad()
            ddp.zero_grad_buffer()
            scale = 2.0 ** (-12 if update % 2 else -23)
            with torch.no_grad():
                for j, (name, p) in enumerate(model.named_parameters()):
                    x = torch.arange(p.numel(), device="cuda", dtype=torch.int32)
                    g = ((x + 17 * update + j) % 127 - 63).float()
                    g.mul_(scale * (dp + 1) * ((tp + 1) if p.reduce_grad_over_tp else 1))
                    p.main_grad.copy_(g.reshape_as(p))
            try:
                audit("before-finalize")
                model.config.finalize_model_grads_func([ddp])
                audit("after-finalize")
                success, grad_norm, _ = optimizer.step()
                if not success:
                    raise RuntimeError("Native optimizer skipped controlled update")
                scheduler.step(1)
                finish_optimizer_step(optimizer, [ddp])
                audit("after-step")
            except Refusal as exc:
                refused_phase = model._isoexec_trainer_update["phase"]
                assert refused_phase == fault_phase, str(exc)
                receipt = model._isoexec_trainer_update
                assert not any(receipt.get("persistence_errors", [])), receipt
                assert any(f.get("tensor") == expected_key for f in receipt["failures"]), receipt
                if planted is not None:
                    entry = next(x for x in receipt["dumps"] if x["tensor"] == expected_key)
                    saved = torch.load(entry["tensor_file"], map_location="cpu", weights_only=True)["tensor"]
                    assert torch.equal(saved.reshape(-1).view(torch.uint8), planted.reshape(-1).view(torch.uint8))
                    assert entry["dump_matches_capture"]
                break
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        refusals = [None] * 8
        dist.all_gather_object(refusals, refused_phase, group=control)
        assert (all(p == fault_phase for p in refusals) if fault_phase else not any(refusals)), refusals

        snapshots = {}
        mapping = []
        if fault_phase is None:
            for name, p in model.named_parameters():
                snapshots[f"model/{name}"] = p.detach().cpu().clone()
            for p, (inner, shard, lo, hi) in _owned_parameters(optimizer)[0].items():
                name = next(n for n, candidate in model.named_parameters() if candidate is p)
                master = inner.gpu_params_map_cpu_copy[shard]
                native_cpu = next(o for o in inner.cpu_optimizers
                                  if any(candidate is master for g in o.param_groups for candidate in g["params"]))
                assert inner.state[shard] is native_cpu.state[master]
                snapshots[f"master/{name}"] = master.detach().cpu().clone()
                snapshots[f"retained-gradient/{name}"] = inner.cpu_copy_map_grad[master].clone()
                for key, value in inner.state[shard].items():
                    if isinstance(value, torch.Tensor):
                        snapshots[f"state/{name}/{key}"] = value.detach().cpu().clone()
                    else:
                        snapshots[f"state/{name}/{key}"] = value
                mapping.append({"name": name, "interval": [lo, hi], "shard_dtype": str(shard.dtype),
                                "master_dtype": str(master.dtype), "state_keys": sorted(inner.state[shard]),
                                "hdo_state_is_native_cpu_state": True})
        hashes = {n: hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
                  if isinstance(t, torch.Tensor) else str(t) for n, t in snapshots.items()}
        result = {"mode": mode, "rank": rank, "seconds": elapsed, "timings": timings,
                  "receipts": receipts, "refused_phase": refused_phase, "all_rank_refusals": refusals,
                  "planted_tensor_dump_verified": planted is not None, "native_mapping": mapping,
                  "final_hashes": hashes}
        write_json(rank_dir / "result.json", result)
        if rank == 0:
            print(json.dumps({"mode": mode, "seconds": elapsed, "refused_phase": refused_phase}), flush=True)
        return result, snapshots

    baseline = None
    results = []
    for mode in args.cases:
        result, values = run_case(mode)
        if mode == "off":
            baseline = values
        elif mode == "clean":
            assert baseline is not None, "Run off before clean for exact equivalence"
            assert baseline.keys() == values.keys()
            for name, value in values.items():
                if isinstance(value, torch.Tensor):
                    assert torch.equal(value.reshape(-1).view(torch.uint8), baseline[name].reshape(-1).view(torch.uint8)), name
                else:
                    assert value == baseline[name], name
            result["audit_on_off_exact"] = True
        results.append(result)
        del values
    write_json(args.out / f"rank{rank}-summary.json", {"rank": rank, "cases": results})
    dist.barrier(group=control)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
