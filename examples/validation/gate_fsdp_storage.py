"""Classic FSDP storage proof: torchrun with one or two processes on an attention fixture."""

import argparse
import contextlib
import json
import os
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from isoexec import api
from isoexec.common import build_unified_model
from isoexec.models import config_for
from isoexec.runtimes.parallel import shard, trivial_placement
from isoexec.runtimes.sharded import placement_from_mesh, sharded_trainer_op_table, sequence_context
from isoexec.runtimes.fsdp.host import FSDPUnifiedModel, apply_fsdp
from isoexec.sync.weights import DECLARED_SYNCED_BUFFERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--ckpt", required=True)
    args = parser.parse_args()
    output = Path(args.out).resolve()
    if output.is_relative_to("/home/ray/default"):
        parser.error("--out must be outside /home/ray/default; use /mnt/local_store")
    output.parent.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    dev = torch.device("cuda", rank)
    api.register("fsdp", model=args.ckpt)
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))
    placement = placement_from_mesh(mesh, leaves=8)
    results = []
    for tied in (False, True):
        for recompute in (False, True):
            cfg = replace(config_for(args.ckpt), tied_head=tied)
            u = shard(build_unified_model(cfg, sharded_trainer_op_table(cfg)), placement, device=dev, weights=None)
            with torch.no_grad():
                for i, p in enumerate(u.parameters()):
                    p.fill_((i % 7 + 1) / 128)
            for name, p in u.named_parameters():
                if name.startswith("mtp."):
                    p.requires_grad_(False)
            model = FSDPUnifiedModel(u, recompute=recompute)
            ids = torch.tensor([2, 5, 7, 11, 13, 2, 17, 19, 23], dtype=torch.int64, device=dev)
            cu = torch.tensor([0, 5, 9], dtype=torch.int32, device=dev)
            seq = sequence_context(model, ids, cu)
            targets = ids.roll(-1)
            with torch.no_grad():
                reference = model(ids, seq, targets, temperature=0.7, grad=False).token_logprobs.clone()
            apply_fsdp(model, mesh)
            assert model._execution_root.check_is_root()
            assert all(not group.check_is_root() for group in model.storage_groups)
            with torch.no_grad():
                actual = model(ids, seq, targets, temperature=0.7, grad=False).token_logprobs
            assert torch.equal(actual, reference), (tied, recompute, "forward")
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for micro in range(2):
                with model.no_sync() if micro == 0 else contextlib.nullcontext():
                    out = model(ids, seq, targets, temperature=0.7, grad=True)
                    if dist.get_world_size() > 1:
                        # Diagnostic only: FULL_SHARD must release every child
                        # all-gather buffer before backward. Independent roots
                        # keep these allocations and made the real 9B run OOM.
                        retained = sum(
                            group._flat_param._full_param_padded.untyped_storage().nbytes()
                            for group in model.storage_groups
                            if group._flat_param is not None
                        )
                        assert retained == 0, (tied, recompute, "retained gathered bytes", retained)
                    (-out.token_logprobs.mean() / 2).backward()
            model.finalize_grads()
            norm = model.clip_grad_norm_(1.0)
            assert torch.isfinite(norm)
            optimizer.step()
            optimizer.zero_grad()
            if recompute:
                assert model.fingerprint_checks > 0
            seen = []
            for name, value in model.stream_weights(
                dst=trivial_placement(side="engine"), synced_buffers=DECLARED_SYNCED_BUFFERS
            ):
                assert tuple(value.shape) == u.shard_plan[name].full_shape
                assert torch.isfinite(value).all()
                seen.append(name)
            assert len(seen) == len(set(seen))
            if tied:
                assert "lm.head.weight" not in seen
            results.append(
                dict(
                    tied=tied,
                    recompute=recompute,
                    norm=float(norm),
                    tensors=len(seen),
                    groups=model.fsdp_report["n_groups"],
                    shared_execution_root=True,
                )
            )
    if rank == 0:
        result = dict(PASS=True, dp=dist.get_world_size(), cases=results)
        output.write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
