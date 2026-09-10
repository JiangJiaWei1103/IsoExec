"""Real GLM MoE long-batch regression with independently computed TP1 scores.

Generate --tp 1 first, then use torchrun --nproc-per-node=2 with --tp 2.
The input engine receipt supplies token IDs only, never expected score values.
"""

import argparse
import itertools
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-gate", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tp", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    for path in (args.reference, args.output):
        if not path.resolve().is_relative_to(Path("/mnt/local_store").resolve()):
            parser.error("artifacts must be under /mnt/local_store")
    from isoexec.runtimes.eager.host import apply_trainer_env, install_trainer_kernels

    apply_trainer_env(args.model)
    import torch
    import torch.distributed as dist

    from isoexec import api
    from isoexec.schema import Axis, Placement, SequenceContext

    local = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(local)
    torch.set_num_threads(4)
    device = torch.device("cuda", local)
    if args.tp > 1:
        from isoexec.ops.collectives.nccl_channels import declare_and_options

        dist.init_process_group("nccl", device_id=device, pg_options=declare_and_options(tp=args.tp, ep=1, dp=1))
        assert dist.get_world_size() == args.tp
    try:
        install_trainer_kernels(args.model)
        one = Axis(1, 0, None)
        tp = Axis(args.tp, rank, dist.group.WORLD if args.tp > 1 else None)
        placement = Placement(
            tp=tp, etp=tp, ep=one, dp=one, pp=one, cp=one, side="trainer", leaves=8, leaf_dtype="bf16"
        )
        model = api.build(args.model, host="eager", placement=placement, device=device)
        source = json.loads(args.source_gate.read_text())
        rows = []
        for index, prompt in enumerate(source["input_provenance"]["prompts"]):
            generated = source["engine_runs"]["A_canonical_batched"][str(index)]["gen_ids"]
            rows.append({"prompt": prompt["input_ids"], "generated": generated})
        sequences = [row["prompt"] + row["generated"] for row in rows]

        def score(indices):
            values = [sequences[i][:-1] for i in indices]
            targets = torch.tensor([t for i in indices for t in sequences[i][1:]], device=device)
            ids = torch.tensor([t for row in values for t in row], device=device)
            offsets = [0]
            for row in values:
                offsets.append(offsets[-1] + len(row))
            positions = torch.tensor([j for row in values for j in range(len(row))], device=device)
            context = SequenceContext(
                positions, torch.tensor(offsets, device=device, dtype=torch.int32), max(map(len, values))
            )
            with torch.no_grad():
                hidden = model(model.embed_input_ids(ids), context).hidden
                scores = model.compute_logprobs(model.compute_logits(hidden), targets).float().cpu()
            return [scores[a:b] for a, b in itertools.pairwise(offsets)]

        batched = score(list(range(len(rows))))
        single = [score([i])[0] for i in range(len(rows))]
        if args.tp == 1:
            reference = {
                "reference_kind": "independent_tp1_trainer",
                "source_token_receipt": str(args.source_gate),
                "rows": [{**row, "logprobs": scores.tolist()} for row, scores in zip(rows, single)],
            }
        else:
            reference = json.loads(args.reference.read_text())
            assert reference["reference_kind"] == "independent_tp1_trainer"
        results = []
        for i, expected_row in enumerate(reference["rows"]):
            assert rows[i]["prompt"] == expected_row["prompt"] and rows[i]["generated"] == expected_row["generated"]
            expected = torch.tensor(expected_row["logprobs"], dtype=torch.float32)
            for phase, actual in [("batched", batched[i]), ("single", single[i])]:
                exact = torch.equal(actual.view(torch.int32), expected.view(torch.int32))
                results.append(
                    {
                        "sequence": i,
                        "phase": phase,
                        "tokens": len(actual),
                        "exact": exact,
                        "max_abs": float((actual - expected).abs().max()),
                        "actual": actual.tolist(),
                    }
                )
                print(f"rank{rank} {phase} seq{i} exact={exact} max_abs={results[-1]['max_abs']}", flush=True)
        passed = all(row["exact"] for row in results)
        report = {
            "GATE": "PASS" if passed else "FAIL",
            "tp": args.tp,
            "rank": rank,
            "reference_kind": reference["reference_kind"],
            "reference": str(args.reference),
            "results": results,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        path = args.output if rank == 0 else args.output.with_name(f"{args.output.stem}-rank{rank}.json")
        path.write_text(json.dumps(report, indent=2) + "\n")
        if args.tp == 1 and passed:
            args.reference.write_text(json.dumps(reference, indent=2) + "\n")
        if not passed:
            raise RuntimeError("GLM MoE long-batch regression failed exact TP1 reference")
    finally:
        if args.tp > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
