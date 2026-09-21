"""Compare real GLM TP4/EP8 scoring with a qualified TP1 engine receipt.

Run with torchrun --nproc-per-node=8 under an exclusive eight-GPU lease.
Both identical and different DP batches are checked; failures retain actual scores.
This is a forward diagnostic, not a native training qualification.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--native-offload",
        action="store_true",
        help="Use the real Megatron carrier/DDP and compare before and after native offload",
    )
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
        parser.error("output must be under /mnt/local_store")
    reference = json.loads(Path(args.reference).read_text())
    if not reference.get("trainer_engine_exact") or len(reference["rows"]) < 2:
        parser.error("reference needs at least two independently qualified TP1 sequences")
    from isoexec.runtimes.eager.host import apply_trainer_env, install_trainer_kernels

    apply_trainer_env(args.model)
    import torch
    import torch.distributed as dist

    from isoexec import api
    from isoexec.ops.collectives.nccl_channels import declare_and_options
    from isoexec.schema import Axis, Placement, SequenceContext

    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != 8:
        parser.error("TP4/EP8/DP2 requires eight ranks")
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    device = torch.device("cuda", local)
    dist.init_process_group(
        "nccl", device_id=device, timeout=timedelta(seconds=300), pg_options=declare_and_options(tp=4, ep=8, dp=2)
    )
    try:
        install_trainer_kernels(args.model)
        # All ranks share CUDA ordinals, as in the corrected native worker environment.
        if args.native_offload:
            from megatron.core import parallel_state as mpu
            from megatron.core.distributed import DistributedDataParallel

            from isoexec.integrations.verl.megatron import placement_from_mpu
            from isoexec.runtimes.megatron.host import default_ddp_config

            mpu.initialize_model_parallel(
                tensor_model_parallel_size=4,
                expert_model_parallel_size=8,
                expert_tensor_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
            )
            placement = placement_from_mpu()
            dp_rank = placement.dp.rank
            carrier = api.build(args.model, host="megatron", placement=placement, device=device)
            model = DistributedDataParallel(
                carrier.config, default_ddp_config(ep_size=8), carrier, pg_collection=placement.host_groups
            )
            phases = ("native_before_offload", "native_after_offload")
        else:
            tp_groups = [dist.new_group(list(range(i * 4, (i + 1) * 4))) for i in range(2)]
            dp_rank, tp_rank = divmod(rank, 4)
            one = Axis(1, 0, None)
            placement = Placement(
                tp=Axis(4, tp_rank, tp_groups[dp_rank]),
                ep=Axis(8, rank, dist.group.WORLD),
                dp=Axis(2, dp_rank, None),
                etp=one,
                pp=one,
                cp=one,
                side="trainer",
                leaves=8,
                leaf_dtype="bf16",
            )
            model = api.build(args.model, host="eager", placement=placement, device=device)
            phases = ("eager",)
        print(f"rank{rank}: loaded full decoder TP4 EP8", flush=True)
        reports = []
        for phase in phases:
            if phase == "native_after_offload":
                from verl.utils.megatron_utils import load_megatron_model_to_gpu, offload_megatron_model_to_cpu

                from isoexec.ops.moe.moe_sm90.param_storage import bump_epoch, bump_sync_epoch

                offload_megatron_model_to_cpu([model])
                bump_epoch()
                torch.cuda.synchronize()
                print(f"rank{rank}: native offload complete, allocated={torch.cuda.memory_allocated()}", flush=True)
                load_megatron_model_to_gpu([model], load_grad=False)
                bump_sync_epoch()
                torch.cuda.synchronize()
            # Identical batches first; then different token sets and lengths across DP replicas.
            for distinct in (False, True):
                for index in range(len(reference["rows"])):
                    record = reference["rows"][(index + dp_rank * int(distinct)) % len(reference["rows"])]
                    temperature = float(record.get("temperature", 1.0))
                    full = record["prompt"] + record["generated"]
                    ids = torch.tensor(full[:-1], device=device)
                    context = SequenceContext(
                        torch.arange(len(ids), device=device),
                        torch.tensor([0, len(ids)], device=device, dtype=torch.int32),
                        len(ids),
                    )
                    with torch.no_grad():
                        targets = torch.tensor(full[1:], device=device)
                        if args.native_offload:
                            from megatron.core.packed_seq_params import PackedSeqParams

                            cu = context.cu_seqlens
                            packed = PackedSeqParams(
                                qkv_format="thd",
                                cu_seqlens_q=cu,
                                cu_seqlens_kv=cu,
                                max_seqlen_q=len(ids),
                                max_seqlen_kv=len(ids),
                            )
                            logits = model(ids.unsqueeze(0), packed_seq_params=packed).squeeze(0)
                            scores = carrier.unified.compute_logprobs(logits, targets, temperature)
                        else:
                            hidden = model(model.embed_input_ids(ids), context).hidden
                            scores = model.compute_logprobs(model.compute_logits(hidden), targets, temperature)
                    actual = scores[len(record["prompt"]) - 1 :].float().cpu()
                    expected = torch.tensor(record["logprobs"], dtype=torch.float32)
                    exact = torch.equal(actual.view(torch.int32), expected.view(torch.int32))
                    row = {
                        "phase": phase,
                        "temperature": temperature,
                        "distinct_dp": distinct,
                        "prompt": record["prompt"],
                        "generated": record["generated"],
                        "actual": actual.tolist(),
                        "expected": expected.tolist(),
                        "exact": exact,
                        "max_abs": (actual - expected).abs().max().item(),
                    }
                    reports.append(row)
                    print(
                        f"rank{rank}: distinct={distinct} index={index} exact={exact} max_abs={row['max_abs']}",
                        flush=True,
                    )
        report = {
            "rank": rank,
            "tp": 4,
            "ep": 8,
            "dp_rank": dp_rank,
            "native_offload": args.native_offload,
            "rows": reports,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        ranks = [None] * world
        dist.all_gather_object(ranks, report)
        passed = all(row["exact"] for result in ranks for row in result["rows"])
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(
                    {
                        "model": args.model,
                        "reference": args.reference,
                        "GATE": "PASS" if passed else "FAIL",
                        "ranks": ranks,
                    },
                    indent=2,
                )
                + "\n"
            )
        if not passed:
            raise RuntimeError("GLM TP4/EP8 scoring differs from qualified TP1 reference; see receipt")
    finally:
        if args.native_offload:
            from megatron.core import parallel_state as mpu

            mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
