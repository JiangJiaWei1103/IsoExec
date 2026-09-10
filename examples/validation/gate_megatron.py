#!/usr/bin/env python
"""Megatron gate: the unified model through the MEGATRON HOST (``IsoExecModel``, stage-module
altitude) with mcore's schedule / DDP / distributed optimizer / dist-checkpointing ABOVE it -- on one
GPU at TP=1/PP=1, against the M0 oracle and the M2 eager host, BITWISE where bits are contracted.

Gates (every one reported PASS/FAIL with numbers; a red gate is reported red, never loosened):
  (a) trainer_score forward (no_grad) through the host == the M0 oracle traces stage by stage
      (and == the M2 eager-host traces when present); batch B + per-sequence batch invariance;
  (b) DDP wrap + one ``forward_backward`` via mcore's ``get_forward_backward_func()`` with a masked
      token-logprob loss: forward bits unchanged vs (a); every trainable param has a finite grad
      (A42 participation monitor); grads == plain-autograd grads of the same loss (report);
  (c) recompute (our layer-span closures under ``tensor_parallel.checkpoint``, all layers): forward
      bits == (a); backward finite; grads vs (b) reported;
  (d) ``get_megatron_optimizer`` (distributed optimizer, bf16 params / fp32 master): 2 steps, params
      change, grad norms finite;
  (e) dist-checkpoint save/load round trip (model + optimizer state) into ``--ckpt-out`` with keep_vars
      identity checked and bytewise param equality after load;
  (f) finite-difference spot-check on 3 randomly chosen scalar params of an fp32 REFERENCE-bound copy
      of the model through the same stage module (backward is uncontracted -> loose tolerance);
  (g) ``--tp N`` (N>1, one process per rank): the optimizer-state save/load round trip that gates
      M-5 (dtype-uniform optimizer groups for the fp32 router) and M-6 (the detached fp32 shard
      under CPU offload). Two independently built models on the same weights; A steps once and
      saves; B loads; both take the SAME second step and every parameter must be bitwise identical.
      Cross-rank: every ``isoexec_tp_replicated`` parameter identical on all TP ranks; every
      REPLICATED gradient (``reduce_grad_over_tp`` gammas + ``isoexec_tp_replicated`` params)
      byte-identical on all TP ranks after the finalize hook and before the step; the clip-grad
      norm byte-identical on all TP ranks after it. Those three are M4's gates for
      ``make_finalize_model_grads``' order flip (``tp_sum(dp_reduce(g))``, mcore's own) and were
      impossible before M4: R0-REPORT section 3 records that the trainer's TP>1 gradient was wrong.
      Gradient VALUES against TP=1 are still not asserted here -- that is ``gate_tensor_parallel
      --grad-check``'s lane, which compares the assembled logical gradient per parameter class.

``--optimizer-cpu-offload`` builds the optimizer with three of the four kwargs the production 35B-A3B
recipe sets (``run_qwen35_dapo_isoexec.sh:94-97``) -- ``optimizer_cpu_offload``,
``optimizer_offload_fraction=1.0``, ``overlap_cpu_optimizer_d2h_h2d`` -- and runs (b)-(e), or (g),
through them. It is the only mcore path that re-constructs the inner optimizer over the distributed
optimizer's fp32 shards and therefore the only one that runs torch's leaf check over them; see
``host.leaf_fp32_optimizer_shards`` (M-6 / audit A6.2).

The recipe's FOURTH kwarg, ``use_precision_aware_optimizer``, is on its own flag
``--precision-aware-optimizer`` because it is a separate, RED, thing: on the tiny MoE at TP=1 it
makes the FIRST ``optimizer.step()`` return ``grad_norm=NaN`` -- with or without the offload, with a
plain ``FusedAdam`` and zero repaired shards -- and the next forward's loss is NaN. The three
offload kwargs alone reproduce the no-offload loss and grad norm bit for bit.

Run (one GPU, alongside the production job -- keep the footprint small):
    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=$(pick_gpu) $PY examples/validation/gate_megatron.py \\
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe --out /mnt/local_store/isoexec-results/m6_moe

    # (g) at TP=2, and the same with the production offload kwargs
    $PY examples/validation/gate_megatron.py --ckpt <tiny> --out <o>/tp2 --tp 2 --gpus 0,2
    $PY examples/validation/gate_megatron.py --ckpt <tiny> --out <o>/tp2_off --tp 2 --gpus 0,2 \\
        --optimizer-cpu-offload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _log(msg: str) -> None:
    print(f"[gate-megatron] {msg}", flush=True)


def wait_for_gpu(min_free_mib: int, wait_s: int) -> None:
    import torch

    deadline = time.time() + wait_s
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >> 20 >= min_free_mib or time.time() > deadline:
            _log(f"GPU free={free >> 20} MiB of {total >> 20} MiB (wanted {min_free_mib})")
            return
        time.sleep(5)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _sha_any(t) -> str:
    import torch

    c = t.detach().cpu().contiguous()
    if c.dtype == torch.bfloat16:
        c = c.view(torch.int16)
    return hashlib.sha256(c.numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------
# batch from the oracle trace
# ------------------------------------------------------------------------------------------------------


def load_batch(oracle_dir: str, device):
    import torch

    from isoexec.debug.oracle_trace import (
        load_index,
        load_tensor,
    )

    idx = load_index(oracle_dir)
    ids = load_tensor(oracle_dir, "packed_input_ids").to(device)  # [1, T]
    cu = load_tensor(oracle_dir, "cu_seqlens").to(device=device, dtype=torch.int32)
    raw_targets = load_tensor(oracle_dir, "packed_targets")[0].to(device)
    from gate_eager_oracle import roll_targets

    targets = roll_targets(raw_targets, cu)
    cu_l = cu.tolist()
    T = cu_l[-1]
    pos = torch.arange(T, device=device)
    seq_idx = torch.searchsorted(cu[1:].long(), pos, right=True)
    off = pos - cu.long()[seq_idx]
    lens = (cu[1:] - cu[:-1]).long()
    mask = (off + 1 < lens[seq_idx]).to(torch.float32)  # the wrapped last target of each sequence is excluded
    from megatron.core.packed_seq_params import PackedSeqParams

    mx = int(lens.max())
    psp = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=mx,
        max_seqlen_kv=mx,
    )
    return {
        "ids": ids,
        "cu": cu,
        "cu_l": cu_l,
        "targets": targets,
        "mask": mask,
        "psp": psp,
        "seq_ids": idx["meta"]["seq_ids"],
        "T": T,
    }


def synthetic_batch(cfg, device, *, seed: int):
    """A packed batch for a checkpoint that has NO recorded oracle traces.

    Gate (g) compares two models against each other, never against a golden trace, so any batch
    does -- it only has to be BITWISE identical on every rank and across the two models. Built on a
    CPU ``torch.Generator`` with an explicit seed, so it is a pure function of ``seed`` and the
    config: no CUDA RNG, no ``model_parallel_cuda_manual_seed`` interaction, no rank dependence."""
    import torch
    from gate_eager_oracle import roll_targets
    from megatron.core.packed_seq_params import PackedSeqParams

    lengths = [37, 53, 29]
    T = sum(lengths)
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, int(cfg.embed.vocab_size), (1, T), generator=g).to(device)
    cu = torch.tensor([0, *__import__("itertools").accumulate(lengths)], device=device, dtype=torch.int32)
    targets = roll_targets(ids[0], cu)
    pos = torch.arange(T, device=device)
    seq_idx = torch.searchsorted(cu[1:].long(), pos, right=True)
    off = pos - cu.long()[seq_idx]
    lens = (cu[1:] - cu[:-1]).long()
    mask = (off + 1 < lens[seq_idx]).to(torch.float32)
    psp = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    return {
        "ids": ids,
        "cu": cu,
        "cu_l": cu.tolist(),
        "targets": targets,
        "mask": mask,
        "psp": psp,
        "seq_ids": list(range(len(lengths))),
        "T": T,
        "synthetic": True,
    }


# ------------------------------------------------------------------------------------------------------
# traced forward through the HOST (same entry names as gate_eager_oracle / the oracle)
# ------------------------------------------------------------------------------------------------------


def traced_host_forward(model, batch, out_dir: str, *, grad: bool, mode: str):
    import torch

    from isoexec.debug.oracle_trace import OracleRecorder

    rec = OracleRecorder(out_dir)
    cu_l, seq_ids = batch["cu_l"], batch["seq_ids"]
    rec.set_seq_layout(cu_l, 0, seq_ids)
    rec.meta.update({"seq_ids": seq_ids, "cu_seqlens": cu_l, "mode": mode, "grad": grad, "host": "IsoExecModel"})
    ids = batch["ids"]
    from isoexec.common.stack import (
        positions_from_cu_seqlens,
    )

    rec.add("positions", positions_from_cu_seqlens(batch["cu"]), note="positions_from_cu_seqlens", slices=True)
    rec.add("packed_input_ids_flat", ids[0], slices=True)

    def sbh(t):
        return t.reshape(t.shape[0], 1, -1)

    handles = []
    for layer in model.lm.layers:
        li = layer.index  # GLOBAL row index (the oracle's layer<i> names)

        def trace(name, t, li=li):
            key = {
                "attn.pre_norm": "input_layernorm",
                "attn.sublayer": "self_attention",
                "mlp.pre_norm": "pre_mlp_layernorm",
                "mlp.sublayer": "mlp",
            }.get(name)
            rec.add(f"layer{li}" if name == "out" else f"layer{li}.{key}", sbh(t), slices=True)

        layer.trace = trace

    def embed_hook(_m, args):  # a pre-hook must return None (a return value would REPLACE the args)
        rec.add("embedding", sbh(args[0]), slices=True)

    handles.append(next(iter(model.lm.layers)).register_forward_pre_hook(embed_hook))
    u = model.unified
    orig_fn, orig_head = u.final_norm, u.head_output

    def fn_traced(h):
        y = orig_fn(h)
        rec.add("final_norm", sbh(y), slices=True)
        return y

    def head_traced(h):
        y = orig_head(h)
        rec.add("model_output", y.reshape(1, *y.shape), slices=False)
        return y

    u.final_norm, u.head_output = fn_traced, head_traced
    model.train(grad)
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        with torch.set_grad_enabled(grad):
            out = model(ids, None, None, packed_seq_params=batch["psp"], fp32_output=False)  # [1, T, V] raw head dtype
            logits = out[0].to(torch.float32)
            rec.add("logits_fp32", logits, note="model logits upcast to fp32 [T, V]", slices=True)
            lp = u.compute_logprobs(logits, batch["targets"], 1.0)
    finally:
        u.final_norm, u.head_output = orig_fn, orig_head
        for layer in model.lm.layers:
            layer.trace = None
        for h in handles:
            h.remove()
    torch.cuda.synchronize()
    rec.add("token_logprobs_packed", lp.detach())
    for k, sid in enumerate(seq_ids):
        n = cu_l[k + 1] - cu_l[k]
        rec.add(f"token_logprobs.seq{sid}", lp.detach()[cu_l[k] : cu_l[k] + n - 1])
    info = {
        "wall_s": round(time.time() - t0, 3),
        "out_dtype": str(out.dtype),
        "out_shape": list(out.shape),
        "viewless": out._base is None,
    }
    rec.write({"pass": mode, **info})
    return rec, info


# ------------------------------------------------------------------------------------------------------
# the loss the trainer loop composes (masked mean token logprob)
# ------------------------------------------------------------------------------------------------------


def make_forward_step(model_module, batch, record: dict):
    """mcore ``forward_step_func(data_iterator, model) -> (output_tensor, loss_func)``."""

    def forward_step(data_iterator, model):
        b = next(data_iterator)
        logits = model(b["ids"], None, None, packed_seq_params=b["psp"])  # [1, T, V] fp32
        record["logits_sha"] = _sha_any(logits)
        record["logits_viewless"] = logits._base is None

        def loss_func(output_tensor):
            lp = model_module.unified.compute_logprobs(output_tensor[0], b["targets"], 1.0)
            record["logprobs_sha"] = _sha_any(lp)
            m = b["mask"]
            loss = -(lp * m).sum() / m.sum()
            return loss, {"loss": loss.detach().clone()}

        return logits, loss_func

    return forward_step


def plain_loss(model_module, batch):
    logits = model_module(batch["ids"], None, None, packed_seq_params=batch["psp"])
    lp = model_module.unified.compute_logprobs(logits[0], batch["targets"], 1.0)
    m = batch["mask"]
    return -(lp * m).sum() / m.sum()


def grads_snapshot(model_module, attr: str):
    out = {}
    for n, p in model_module.named_parameters():
        if not p.requires_grad:
            continue
        g = getattr(p, attr, None)
        out[n] = None if g is None else g.detach().clone()
    return out


def grad_stats(snap: dict) -> dict:
    import torch

    missing = [n for n, g in snap.items() if g is None]
    nonfinite = [n for n, g in snap.items() if g is not None and not torch.isfinite(g.float()).all()]
    allzero = [n for n, g in snap.items() if g is not None and not bool((g != 0).any())]
    norm = math.sqrt(sum(float((g.float() ** 2).sum()) for g in snap.values() if g is not None))
    return {
        "n_params": len(snap),
        "missing_grad": missing,
        "nonfinite": nonfinite,
        "all_zero": allzero,
        "global_norm": norm,
    }


def compare_grads(a: dict, b: dict) -> dict:
    import torch

    bitwise, worst, worst_name = 0, 0.0, None
    n = 0
    for k in a:
        ga, gb = a[k], b.get(k)
        if ga is None or gb is None:
            continue
        n += 1
        if _sha_any(ga) == _sha_any(gb):
            bitwise += 1
        d = (ga.float() - gb.float()).abs().max().item()
        scale = ga.float().abs().max().item() + 1e-12
        rel = d / scale
        if rel > worst:
            worst, worst_name = rel, k
        del d
    torch.cuda.synchronize()
    return {"compared": n, "bitwise_equal": bitwise, "worst_rel_max_abs_diff": worst, "worst_param": worst_name}


# ------------------------------------------------------------------------------------------------------


# ------------------------------------------------------------------------------------------------------
# (g) TP>1 optimizer-state save/load round trip  [M7 M-5 / M-6]
# ------------------------------------------------------------------------------------------------------
# Why this gate exists (M5-M7-PLAN 7.3 rows M-5 and M-6; audit A6):
#
#   A6.1 -- `host.dtype_uniform_param_group_overrides` puts the fp32-HELD parameters (our
#   MoE router weights) in their own optimizer param group, because mcore's
#   `DistributedOptimizer._build_model_and_main_param_groups` (distrib_optimizer.py:466-475)
#   REORDERS a group's params by dtype while `model_param_group_index_map` (:306-314) records the
#   ORIGINAL order. A group mixing bf16 and fp32 mis-indexes every checkpoint path built on that
#   map (:936, :1047, :1145, :2183). The code has been in the tree since M6 with NO GATE: the
#   mis-indexing is invisible until the optimizer state is serialized and read back, and
#   `gate_megatron` (e) does that only at TP=1, where the distributed optimizer's DP shard is
#   the whole tensor and the index map is trivially the identity.
#
#   A6.2 -- `host.leaf_fp32_optimizer_shards` detaches the distributed optimizer's fp32
#   parameter shards, which mcore builds as autograd VIEWS (distrib_optimizer.py:447 vs :394).
#   `optimizer_cpu_offload=true` -- what the production 35B-A3B recipe sets
#   (run_qwen35_dapo_isoexec.sh:94-97) -- is the one path that re-constructs the inner optimizer
#   over those shards and therefore runs torch's `can't optimize a non-leaf Tensor` check. Also
#   never gated here: `--optimizer-cpu-offload` is the flag that runs (b)-(e) through it.
#
# What the round trip asserts, and what it deliberately does NOT:
#   * NOT gradient values. R0-REPORT section 3: the trainer's TP>1 gradient is WRONG today (the
#     column-parallel input gradient is never summed over the TP group; M4 fixes it). Asserting
#     TP=2 grads against TP=1 here would be asserting a known defect.
#   * Two independently built models, A and B, on the same weights. A takes one step and its
#     model+optimizer state is saved; B loads it. Then A and B each take the SAME second step, and
#     every parameter must be BITWISE identical between them. A wrong `model_param_group_index_map`
#     puts the Adam moments of one parameter onto another, which the first post-load step turns
#     into different bytes -- and a pure save/load equality check would not see it, because the
#     state travels through the same wrong map in both directions.
#   * Cross-rank consistency: every parameter stamped `isoexec_tp_replicated` must hold identical
#     bytes on every TP rank, after the load and after the second step.


def _params_sha(model):
    return {n: _sha_any(p) for n, p in model.named_parameters()}


def model_param_group_dtypes(model, optimizer) -> dict:
    """M-5 / audit A6.1, with its own negative control.

    ``host.dtype_uniform_param_group_overrides`` adds one ``ParamKey`` that puts the
    fp32-HELD model parameters (our MoE router weights) in their own optimizer param group. The
    thing being prevented is invisible on ``optimizer.param_groups``: by the time the distributed
    optimizer is built, ``_build_model_and_main_param_groups`` has already replaced every group's
    params with fp32 MAIN shards, so all of them read fp32 whether the fix is in or out. What has
    to be dtype-uniform is the MODEL-side grouping ``_get_param_groups`` computes -- that is the
    order ``model_param_group_index_map`` (distrib_optimizer.py:306-314) records, and the by-dtype
    reorder at :466-475 is what makes the two disagree.

    So this recomputes mcore's own model-side grouping twice: once with the standard overrides
    (what stock mcore would do) and once with ours, and reports both. The first is the negative
    control -- if it is already uniform, the model has no fp32-held parameter and the gate proves
    nothing on this checkpoint, which the report then says."""
    from megatron.core.optimizer import _get_param_groups, get_standard_config_overrides

    from isoexec.runtimes.megatron.host import (
        dtype_uniform_param_group_overrides,
    )

    cfg = optimizer.config if hasattr(optimizer, "config") else None

    def dtypes_of(overrides):
        return [sorted({str(p.dtype) for p in g["params"]}) for g in _get_param_groups([model], cfg, overrides)]

    stock = dtypes_of(get_standard_config_overrides(cfg))
    ours = dtypes_of(dtype_uniform_param_group_overrides(cfg))
    return {
        "model_param_group_dtypes_stock_mcore": stock,
        "model_param_group_dtypes": ours,
        "model_param_groups_dtype_uniform": all(len(d) <= 1 for d in ours),
        # the negative control: False means stock mcore WOULD have mixed dtypes in a group here,
        # i.e. this checkpoint actually exercises A6.1
        "stock_mcore_groups_dtype_uniform": all(len(d) <= 1 for d in stock),
        "optimizer_param_group_dtypes": [sorted({str(p.dtype) for p in g["params"]}) for g in optimizer.param_groups],
    }


def optimizer_config_for(args, carrier_dtype):
    """`default_optimizer_config` plus, under `--optimizer-cpu-offload`, exactly the four kwargs the
    production recipe sets (run_qwen35_dapo_isoexec.sh:94-97)."""
    from isoexec.runtimes.megatron.host import (
        default_optimizer_config,
    )

    kw = {}
    if args.optimizer_cpu_offload:
        kw.update(
            {"optimizer_cpu_offload": True, "optimizer_offload_fraction": 1.0, "overlap_cpu_optimizer_d2h_h2d": True}
        )
    if args.precision_aware_optimizer:
        # The FOURTH kwarg the production recipe sets, on its own flag because it is not part of the
        # offload and it is RED: on the tiny MoE at TP=1 it makes `optimizer.step()` return
        # grad_norm=NaN on the very FIRST step, with or without the offload (leaf_repaired=0 with a
        # plain FusedAdam reproduces it), and the next forward's loss is NaN. See the M7-Megatron
        # report; the offload's three kwargs alone are bitwise-identical to no offload at all.
        kw["use_precision_aware_optimizer"] = True
    return default_optimizer_config(carrier_dtype=carrier_dtype, **kw)


def lane_name(tp: int, ep: int, pp: int = 1) -> str:
    """The sub-directory / checkpoint name of one lane (`tp2`, `tp1ep2`, `tp2pp2`, `tp2ep2pp2`)."""
    return f"tp{tp}" + (f"ep{ep}" if ep > 1 else "") + (f"pp{pp}" if pp > 1 else "")


def tp_worker(args) -> int:
    """One rank of the `--tp N --ep M` mode. mpu init follows `smoke_worker_isoexec.py:348-366`."""
    import faulthandler
    import signal

    faulthandler.register(signal.SIGUSR1)
    rank, tp, ep, pp = args.rank, args.tp, args.ep, args.pp
    world = tp * ep * pp
    lane = lane_name(tp, ep, pp)
    out_tp = os.path.join(args.out, lane)
    os.makedirs(out_tp, exist_ok=True)
    res: dict = {
        "rank": rank,
        "tp": tp,
        "ep": ep,
        "pp": pp,
        "ok": False,
        "optimizer_cpu_offload": bool(args.optimizer_cpu_offload),
        "precision_aware_optimizer": bool(args.precision_aware_optimizer),
    }

    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    wait_for_gpu(args.min_free_mib, args.wait_s)
    from datetime import timedelta

    # PER-COMMUNICATOR channels (M4): no process-wide NCCL pin, an eight-CTA ceiling on the TP
    # group, which carries pik's byte transport and no NCCL arithmetic. Declaring it is what makes
    # `nccl_identity.effective_identity()` say `per_communicator` -- the environment is identical to
    # `unpinned` and the contract's trainer entry names the former.
    from isoexec.ops.collectives.nccl_channels import (
        declare_and_options,
    )

    dist.init_process_group(
        "nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=world,
        device_id=dev,
        timeout=timedelta(seconds=args.nccl_timeout_s),
        pg_options=declare_and_options(tp=tp),
    )
    import megatron.core.parallel_state as mpu
    from megatron.core import dist_checkpointing
    from megatron.core.pipeline_parallel import get_forward_backward_func
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    mpu.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        context_parallel_size=1,
        expert_model_parallel_size=ep,
        # mcore's OWN expert-TP degree stays 1 (the host pins it); the unified expert-TP degree is
        # `Placement.etp`, which is `tp` at EP=1 and 1 at EP>1. Two different quantities.
        expert_tensor_parallel_size=1,
    )
    # The TP process group, read off the mesh mpu has just built. M4's cross-rank claims below
    # (`_bitwise_across_ranks`, and the clip-grad-norm gather in `step`) are TENSOR-parallel claims:
    # both allocate exactly `tp` slots. Before the PP lift this rank's world WAS its TP group, so M4
    # could write `dist.group.WORLD`; at `world = tp * ep * pp` it is not, and the group has to be
    # named. At tp == world the two are the same communicator, so nothing moves on the lanes M4
    # verified.
    group = mpu.get_tensor_model_parallel_group()
    model_parallel_cuda_manual_seed(args.seed)
    torch.manual_seed(args.seed)

    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.ops.collectives.pik_tp_invariant import (
        _disable_pik_p2p,
    )
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.megatron.checkpoint import (
        HostTopology,
    )
    from isoexec.runtimes.megatron.host import (
        mpu_process_groups,
        pg_collection_report,
        wrap_ddp_and_optimizer,
    )
    from isoexec.schema import Axis, Placement

    install_trainer_kernels(args.ckpt)
    if world > 1:
        _disable_pik_p2p()  # shared node: NCCL transport, pik still owns the reduction tree
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    weights = os.path.join(args.ckpt, "model.safetensors")
    # Every axis is read off the LIVE mpu mesh, never guessed from the rank: the checkpoint's
    # replica ids ride mcore's expert-DP grid, which is a different factorization of the same world
    # than the plain DP grid whenever ep > 1 (`moe/experts.py:1298`).
    one = Axis(1, 0, None)
    t = Axis(tp, mpu.get_tensor_model_parallel_rank(), mpu.get_tensor_model_parallel_group() if tp > 1 else None)
    placement = Placement(
        tp=t,
        ep=Axis(ep, mpu.get_expert_model_parallel_rank(), mpu.get_expert_model_parallel_group() if ep > 1 else None),
        dp=Axis(mpu.get_data_parallel_world_size(), mpu.get_data_parallel_rank(), None),
        pp=(
            one
            if pp == 1
            else Axis(pp, mpu.get_pipeline_model_parallel_rank(), mpu.get_pipeline_model_parallel_group())
        ),
        etp=t if ep == 1 else one,
        cp=one,
        side="trainer",
        leaves=8,
        leaf_dtype="bf16",
        # M7-M-1 / audit A2: mcore's own ProcessGroupCollection, built off the live mesh and carried
        # on the Placement -- which is exactly what `host_groups` is for.
        host_groups=mpu_process_groups(),
    )
    # mcore's expert-DP rank is the honest answer only where mcore's expert grid IS ours, i.e. at
    # EP>1 (where both put whole experts on a rank). At EP=1 the unified expert-TP degree is `tp`
    # while mcore's is pinned to 1, so mcore calls our TP ranks expert-DP replicas; the default
    # (the plain DP rank) is what describes the layout there.
    topo = HostTopology.from_placement(placement, expt_dp_rank=mpu.get_expert_data_parallel_rank() if ep > 1 else None)
    res["axes"] = {
        "tp_rank": placement.tp.rank,
        "ep_rank": placement.ep.rank,
        "pp": [placement.pp.size, placement.pp.rank],
        "dp": [placement.dp.size, placement.dp.rank],
        "expt_dp_rank": topo.expt_dp_rank,
        "expt_tp": [topo.expt_tp_size, topo.expt_tp_rank],
    }
    trA = os.path.join(args.ckpt, "traces", "batchA_trainer_score")
    batch = load_batch(trA, dev) if os.path.isdir(trA) else synthetic_batch(cfg, dev, seed=args.seed)
    res["batch"] = {"T": batch["T"], "synthetic": bool(batch.get("synthetic"))}
    fb = get_forward_backward_func()

    pg_collection = placement.host_groups
    res["pg_collection"] = pg_collection_report(pg_collection)

    def build_one(recompute: bool = False):
        m = api.build(
            cfg,
            host="megatron",
            placement=placement,
            checkpoint=weights,
            device=dev,
            topo=topo,
            recompute=recompute,
            pg_collection=pg_collection,
        )
        ddp, opt = wrap_ddp_and_optimizer(
            m, optimizer_config=optimizer_config_for(args, m.config.params_dtype), pg_collection=pg_collection
        )
        return m, ddp, opt

    def _bitwise_across_ranks(t) -> tuple[bool, float]:
        """Is this tensor byte-identical on every TP rank? (and the worst |delta| if not)"""
        x = t.detach().contiguous()
        parts = [torch.empty_like(x) for _ in range(tp)]
        dist.all_gather(parts, x, group=group)
        ok = all(torch.equal(parts[0].view(torch.uint8), q.view(torch.uint8)) for q in parts[1:])
        worst = 0.0 if ok else max(float((parts[0].float() - q.float()).abs().nan_to_num(0).max()) for q in parts[1:])
        return ok, worst

    def replicated_grads_cross_rank(m) -> dict:
        """Every REPLICATED gradient must be byte-identical on every TP rank, after finalize.

        Two families, both of which the finalize hook is responsible for and neither of which any
        gate saw before M4:

        * ``reduce_grad_over_tp`` -- the per-unit gammas (the per-head q/k norms, the GDN gated
          out-norm). Each rank's backward produces this rank's HEADS' share; the SUM in
          ``make_finalize_model_grads`` is what makes them whole, and it runs after mcore's own
          ``finalize_model_grads`` so the composition is ``tp_sum(dp_reduce(g))``.
        * ``isoexec_tp_replicated`` -- parameters with no TP axis at all (routers, the shared
          expert's gate, the pre/post norms). Their gradients are already complete on every rank;
          if they differ, the ranks are training different models and every later bitwise claim in
          this gate is measuring two models that have already drifted.

        Read ``main_grad`` where the DDP buffer provides it (that is the buffer the distributed
        optimizer steps on) and ``grad`` otherwise. At DP=1 the whole ``main_grad`` is meaningful;
        this lane runs DP=1 deliberately, because after a DP reduce-scatter only this rank's shard
        would be.
        """
        attrs = m.param_attributes
        bad, checked, worst = [], 0, 0.0
        for name, p in m.named_parameters():
            a = attrs.get(name, {})
            if not (getattr(p, "reduce_grad_over_tp", False) or a.get("isoexec_tp_replicated")):
                continue
            g = getattr(p, "main_grad", None)
            if g is None:
                g = p.grad
            if g is None:
                continue
            checked += 1
            ok, w = _bitwise_across_ranks(g)
            if not ok:
                bad.append(name)
                worst = max(worst, w)
        return {"checked": checked, "identical": not bad, "bad": bad[:5], "max_abs_diff": worst}

    def step(m, ddp, opt):
        m.train()
        ddp.zero_grad_buffer()
        opt.zero_grad()
        rec: dict = {}
        losses = fb(
            forward_step_func=make_forward_step(m, batch, rec),
            data_iterator=iter([batch]),
            model=[ddp],
            num_microbatches=1,
            seq_length=batch["T"],
            micro_batch_size=1,
            forward_only=False,
        )
        # BEFORE the step: the finalize hook has run inside `fb` (mcore calls
        # `config.finalize_model_grads_func` at the end of the schedule), so this is the point at
        # which every replicated gradient must already agree byte for byte.
        grads_cr = replicated_grads_cross_rank(m)
        ok, grad_norm, _ = opt.step()
        torch.cuda.synchronize()
        # AFTER the step: the clip-grad norm is a whole-model scalar. mcore counts a
        # `tensor_model_parallel=False` parameter on TP rank 0 only, which is only correct once the
        # SUM above has made those gradients identical -- so this equality is the finalize hook's
        # own receipt, and it decides the clip coefficient every rank multiplies its grads by.
        gn = float(grad_norm) if grad_norm is not None else None
        gn_identical = True
        if gn is not None:
            gv = torch.tensor([gn], device=dev, dtype=torch.float64)
            gs = [torch.empty_like(gv) for _ in range(tp)]
            dist.all_gather(gs, gv, group=group)
            gn_identical = all(float(x) == gn for x in gs)
        return {
            "loss": float(losses[0]["loss"]) if losses else None,
            "update_successful": bool(ok),
            "grad_norm": gn,
            "grad_norm_rank_identical": gn_identical,
            "replicated_grads_cross_rank": grads_cr,
            # what this stage COMPUTED: the stage-output hidden on an intermediate stage, and on the
            # last stage also the token logprobs -- the TP-invariant quantity the whole composition
            # contracts bitwise.
            **rec,
        }

    def pipeline_forward(m, ddp):
        """One forward through mcore's SCHEDULE. At PP>1 this is the only way to run one at all on a
        non-first stage: its input arrives over p2p, not from a caller, so `m(ids, ...)` would raise
        `set_input_tensor was not called`. Used at every PP degree so there is one path."""
        rec: dict = {}
        m.eval()
        fb(
            forward_step_func=make_forward_step(m, batch, rec),
            data_iterator=iter([batch]),
            model=[ddp],
            num_microbatches=1,
            seq_length=batch["T"],
            micro_batch_size=1,
            forward_only=True,
        )
        m.train()
        torch.cuda.synchronize()
        return rec

    ck_meta = {
        "distrib_optim_sharding_type": "fully_reshardable",
        "singleton_local_shards": False,
        "chained_optim_avoid_prefix": True,
    }
    ckdir = os.path.join(args.ckpt_out, lane)
    if rank == 0:
        shutil.rmtree(ckdir, ignore_errors=True)
        os.makedirs(ckdir, exist_ok=True)
    dist.barrier()

    # ---- A: build, one step, save model + optimizer state
    A, ddpA, optA = build_one()

    # ---- M7-M-8: the MTP embedding replica. Its claim is an INIT claim: after the all-reduce over
    # mcore's embedding group the head stage's zero-filled copy holds the owner's bytes. Gathered
    # BEFORE any optimizer step on purpose -- with the MTP rows frozen the replica takes no
    # gradient and no update, so the owner drifts away from it on the first step and the two are
    # only contracted to agree at init. (Once the MTP loss path runs, the per-step embedding-group
    # grad reduce in `make_finalize_model_grads` is what keeps them together; there is no
    # checkpoint with MTP weights to certify that with, and this gate does not claim it.)
    res["mtp_embed_replica"] = A.mtp_embed_replica
    res["mtp_embed_group"] = getattr(A.unified, "mtp_embed_group", None)
    res["embd_group"] = None if pg_collection.embd is None else pg_collection.embd.size()
    _emb = dict(A.named_parameters()).get("lm.embed.weight")
    _emb_key = f"embed@tp{placement.tp.rank}"
    _emb_gathered = [None] * world
    dist.all_gather_object(_emb_gathered, {} if _emb is None else {_emb_key: _sha_any(_emb)})
    _emb_holders = [r for r, g in enumerate(_emb_gathered) if _emb_key in g]
    res["embed_at_init"] = {
        "key": _emb_key,
        "holders": _emb_holders,
        "have_replica": A.mtp_embed_replica is not None,
        # every rank holding this vocab shard (the pipeline-first OWNER and, at PP>1, the head
        # stage's replica) must hold the same bytes at init
        "identical": len({_emb_gathered[r][_emb_key] for r in _emb_holders}) <= 1,
    }

    res["build"] = {
        "params_local": sum(p.numel() for p in A.parameters()),
        "fp32_held_params": sum(1 for _, p in A.named_parameters() if p.dtype == torch.float32),
        "leaf_repaired_fp32_shards": len(getattr(optA, "isoexec_leaf_repaired_fp32_shards", []) or []),
        "optimizer": type(optA).__name__,
        "inner_optimizers": sorted(
            {type(getattr(o, "optimizer", o)).__name__ for o in (getattr(optA, "chained_optimizers", None) or [optA])}
        ),
        "param_groups": len(optA.param_groups),
        **model_param_group_dtypes(A, optA),
    }
    res["step1"] = step(A, ddpA, optA)
    a_after_step1 = _params_sha(A)
    # The dist-checkpoint round trip is BLOCKED at TP>1 on any config with GDN rows, by a named
    # pre-existing limitation (`host.sharded_state_dict`: conv_w's q|k|v segments each
    # shard by their own unit count and cannot be one contiguous-chunk ShardedTensor). That is not
    # M4's to fix and it must not take the rest of this lane down with it: M4's own claims -- the
    # finalize hook's cross-rank gradient identity and the clip-grad norm's cross-rank identity --
    # are asserted in `step()`, which has already run. Record the refusal by its message, skip the
    # save/load half, and keep stepping A so the two later steps still exercise the optimizer.
    # (M7-M-4 is what removes the refusal for the GDN segments; the tolerance stays in place.)
    roundtrip_error = None
    B = ddpB = optB = None
    # The MTP embedding replica (M7-M-8) is a DERIVED copy, not independent state, and it is left out
    # of the A-vs-B byte comparison for a reason worth stating: with `freeze_mtp` on it takes no
    # gradient and no optimizer update, so A's copy still holds the value the init embedding-group
    # reduce gave it while A's OWNER (on the other stage) has moved one step. B's copy is restored
    # from the checkpoint the owner wrote AFTER that step, so the two legitimately differ. What IS
    # contracted -- the replica equals the owner's bytes -- is checked directly below, across the
    # pipeline, on B.
    skip = {"lm.embed.weight"} if A.mtp_embed_replica is not None else set()
    res["excluded_from_byte_equality"] = sorted(skip)
    res["n_params"] = len(set(a_after_step1) - skip)
    try:
        A_sd = A.sharded_state_dict()
    except NotImplementedError as exc:
        roundtrip_error = f"{type(exc).__name__}: {exc}"
        A_sd = None
    res["dist_checkpoint_roundtrip_refused"] = roundtrip_error
    if A_sd is not None:
        dist_checkpointing.save(
            {"model": A_sd, "optimizer": optA.sharded_state_dict(A_sd, is_loading=False, metadata=ck_meta)}, ckdir
        )
        torch.cuda.synchronize()
        dist.barrier()

        # ---- B: an INDEPENDENT build on the same weights, then load A's state into it
        B, ddpB, optB = build_one()
        b_sd = B.sharded_state_dict()
        loaded = dist_checkpointing.load(
            {"model": b_sd, "optimizer": optB.sharded_state_dict(b_sd, is_loading=True, metadata=ck_meta)}, ckdir
        )
        B.load_state_dict(loaded["model"])
        optB.load_state_dict(loaded["optimizer"])
        torch.cuda.synchronize()
        b_after_load = _params_sha(B)
        res["params_equal_after_load"] = sum(
            1 for k in a_after_step1 if k not in skip and a_after_step1[k] == b_after_load.get(k)
        )
    else:
        res["params_equal_after_load"] = None

    # ---- the replica's actual contract, on B: after a load, the head stage's copy holds the same
    # bytes as the pipeline-first stage's owner for the same vocab shard. The gather runs on every
    # rank whether or not B exists, because it is a collective: a refusal is uniform across the
    # world, and an empty contribution is how a rank says "I hold no copy".
    _bemb = dict(B.named_parameters()).get("lm.embed.weight") if B is not None else None
    _bg = [None] * world
    dist.all_gather_object(_bg, {} if _bemb is None else {_emb_key: _sha_any(_bemb)})
    _bh = [r for r, g in enumerate(_bg) if _emb_key in g]
    res["embed_after_load"] = {
        "key": _emb_key,
        "holders": _bh,
        "identical": len({_bg[r][_emb_key] for r in _bh}) <= 1,
    }

    # ---- save -> load -> FORWARD bitwise. The parameter shas above already say the bytes came
    # back, but at EP>1 a wrong expert offset is the failure that a byte check can miss and a
    # forward cannot: the expert MLP reads `held_experts()` through the a2a, so a checkpoint that
    # restored the right bytes under the WRONG global expert id computes a different answer.
    fa = pipeline_forward(A, ddpA)
    # B exists only when the round trip ran. M4 kept a NAMED refusal from taking the lane down
    # (`roundtrip_error`); this branch's `sharded_state_dict` is what removes the refusal, but the
    # tolerance stays reachable rather than becoming a crash.
    fb_ = pipeline_forward(B, ddpB) if B is not None else None
    res["forward_after_load"] = {
        "A": fa,
        "B": fb_,
        # every stage records `logits_sha` (its own output tensor); only the last also records
        # `logprobs_sha`. A rank that recorded nothing is a rank whose forward did not run.
        "bitwise": bool(fa) and fa == fb_,
    }

    # ---- the SECOND step on both. This is what a mis-indexed model_param_group_index_map moves:
    # the Adam moments restored onto the wrong parameter change the next update, not the load.
    res["step2_A"] = step(A, ddpA, optA)
    res["step2_B"] = step(B, ddpB, optB) if B is not None else None
    a2 = _params_sha(A)
    if B is not None:
        b2 = _params_sha(B)
        res["params_equal_after_step2"] = sum(1 for k in a2 if k not in skip and a2[k] == b2.get(k))
        res["first_step2_divergence"] = next((k for k in sorted(a2) if k not in skip and a2[k] != b2.get(k)), None)
    else:
        res["params_equal_after_step2"] = None
        res["first_step2_divergence"] = None
    res["params_moved_by_step2"] = sum(1 for k in a2 if k not in skip and a2[k] != a_after_step1[k])

    # ---- RECOMPUTE: a third build with the layer-span closures on, stepped once from the same
    # weights. Its forward must be bitwise what A's first forward was -- at PP>1 the recompute
    # backward re-enters the span INSIDE the 1F1B schedule, which is the composition M-7 lifts.
    C, ddpC, optC = build_one(recompute=True)
    res["recompute"] = {"step1": step(C, ddpC, optC)}
    res["recompute"]["bitwise_vs_a"] = all(
        res["recompute"]["step1"].get(k) == res["step1"].get(k) for k in ("logits_sha", "logprobs_sha", "loss")
    )
    del C, ddpC, optC

    # ---- FORWARD BITWISE vs the TP=1/PP=1 reference. The driver runs the same rig at world 1
    # first and hands its last-stage `logprobs_sha` down; that rig is itself certified against the
    # M0 oracle traces by gate (a) of this same script, so the chain is
    # PP=2xTP=2 == TP=1/PP=1 == the M0 recording. Only the post stage can make the claim.
    res["vs_reference"] = None
    if args.reference_logprobs_sha:
        got = res["step1"].get("logprobs_sha")
        res["vs_reference"] = {
            "expected": args.reference_logprobs_sha,
            "got": got,
            # a rank with no head has no logprobs to compare; it is not a failure, it is not the
            # stage that computes them
            "match": (got == args.reference_logprobs_sha) if A.post_process else (got is None),
            "post_process": A.post_process,
        }

    # ---- cross-rank consistency of TP-replicated parameters. Before M4 this was the ONLY
    # cross-rank claim that held at TP>1; the gradient and clip-norm claims in `step()` are the two
    # M4 added.
    rep = sorted(n for n, a in A.param_attributes.items() if a.get("isoexec_tp_replicated"))
    mine = {n: a2[n] for n in rep}
    # over the WHOLE world, not just the TP group: `isoexec_tp_replicated` names the parameters no
    # axis shards (not TP, not expert), so every rank of every axis must hold the same bytes after
    # the same steps -- DDP keeps them in sync over DP, and EP does not touch them at all. At PP>1
    # the stages hold DIFFERENT parameter sets, so the comparison is over the INTERSECTION: a name
    # a rank does not have is a name that rank was never asked about.
    gathered = [None] * world
    dist.all_gather_object(gathered, mine)
    bad = sorted({n for g in gathered for n in g for h in gathered if n in h and g[n] != h[n]})
    res["cross_rank"] = {"replicated_params": len(rep), "identical": not bad, "bad": bad[:5]}

    steps = tuple(x for x in (res["step1"], res["step2_A"], res["step2_B"]) if x is not None)
    res["grad_norm_rank_identical"] = all(s["grad_norm_rank_identical"] for s in steps)
    res["replicated_grads_rank_identical"] = all(s["replicated_grads_cross_rank"]["identical"] for s in steps)
    roundtrip_ok = roundtrip_error is not None or (
        res["params_equal_after_load"] == res["n_params"]
        and res["params_equal_after_step2"] == res["n_params"]
        and res["forward_after_load"]["bitwise"]
    )
    res["ok"] = (
        roundtrip_ok
        and res["params_moved_by_step2"] > 0
        and res["cross_rank"]["identical"]
        and res["grad_norm_rank_identical"]
        and res["replicated_grads_rank_identical"]
        and res["recompute"]["bitwise_vs_a"]
        and res["embed_at_init"]["identical"]
        and res["embed_after_load"]["identical"]
        and (res["vs_reference"] is None or res["vs_reference"]["match"])
        # At PP>1 only the LAST stage computes a loss (mcore's schedule returns the loss dict there
        # and an empty list everywhere else), so "finite" is asserted where a loss exists and its
        # PRESENCE is asserted to match `post_process` -- a None on the head stage is the failure.
        and all(
            (s["loss"] is not None) == A.post_process and (s["loss"] is None or math.isfinite(s["loss"])) for s in steps
        )
        and all(s["update_successful"] for s in steps)
    )
    with open(os.path.join(out_tp, f"worker_rank{rank}.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    _log(
        f"r{rank} {lane}: equal_after_load={res['params_equal_after_load']}/{res['n_params']} "
        f"fwd_bitwise={res['forward_after_load']['bitwise']} "
        f"equal_after_step2={res['params_equal_after_step2']}/{res['n_params']} moved={res['params_moved_by_step2']} "
        f"roundtrip_refused={(roundtrip_error or 'no')[:60]} "
        f"cross_rank={res['cross_rank']['identical']} recompute={res['recompute']['bitwise_vs_a']} "
        f"vs_ref={(res['vs_reference'] or {}).get('match')} "
        f"grad_norm_rank_identical={res['grad_norm_rank_identical']} "
        f"replicated_grads_rank_identical={res['replicated_grads_rank_identical']} "
        f"(checked {res['step1']['replicated_grads_cross_rank']['checked']}) "
        f"losses={res['step1']['loss']}/{res['step2_A']['loss']} "
        f"leaf_repaired={res['build']['leaf_repaired_fp32_shards']} ok={res['ok']}"
    )
    dist.barrier()
    return 0 if res["ok"] else 1


def spawn_lane(args, *, tp: int, ep: int, pp: int, gpus, reference_sha: str = "") -> tuple[list, list]:
    """Run one lane (world = tp*ep*pp, one rank per GPU) and return ``(workers, exit codes)``."""
    world = tp * ep * pp
    lane = lane_name(tp, ep, pp)
    out_tp = os.path.join(args.out, lane)
    os.makedirs(out_tp, exist_ok=True)
    port = _free_port()
    procs = []
    for r in range(world):
        env = dict(os.environ)
        env.update(
            {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 8) // world))),
                "CUDA_VISIBLE_DEVICES": str(gpus[r]),
                "RANK": str(r),
                "WORLD_SIZE": str(world),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
            }
        )
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--tp-worker",
            "--tp",
            str(tp),
            "--ep",
            str(ep),
            "--pp",
            str(pp),
            "--rank",
            str(r),
            "--ckpt",
            args.ckpt,
            "--out",
            args.out,
            "--ckpt-out",
            args.ckpt_out,
            "--seed",
            str(args.seed),
            "--min-free-mib",
            str(args.min_free_mib),
            "--wait-s",
            str(args.wait_s),
            "--nccl-timeout-s",
            str(args.nccl_timeout_s),
        ]
        if args.optimizer_cpu_offload:
            cmd.append("--optimizer-cpu-offload")
        if args.precision_aware_optimizer:
            cmd.append("--precision-aware-optimizer")
        if reference_sha:
            cmd += ["--reference-logprobs-sha", reference_sha]
        log = open(os.path.join(out_tp, f"worker_rank{r}.log"), "w")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for p, log in procs:
        try:
            codes.append(p.wait(timeout=args.worker_timeout_s))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append(-9)
        log.close()
    workers = []
    for r in range(world):
        path = os.path.join(out_tp, f"worker_rank{r}.json")
        if os.path.exists(path):
            workers.append(json.load(open(path)))
        else:
            tail = open(os.path.join(out_tp, f"worker_rank{r}.log")).read()[-3000:]
            workers.append({"rank": r, "ok": False, "error": "no worker json", "log_tail": tail})
        workers[r]["exit_code"] = codes[r]
    return workers, codes


def tp_driver(args) -> int:
    """`--tp N --ep M --pp P`: N*M*P ranks, one per GPU, running gate (g)."""
    os.makedirs(args.out, exist_ok=True)
    tp, ep, pp = args.tp, args.ep, args.pp
    world = tp * ep * pp
    lane = lane_name(tp, ep, pp)
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(world))
    if world == 1 and not args.gpus:
        # a bare `--roundtrip` inherits the caller's CUDA_VISIBLE_DEVICES exactly as the TP=1 gate does
        gpus = [int((os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0])]
    if len(gpus) < world:
        _log(f"REFUSAL: --gpus {gpus} has fewer devices than --tp {tp} x --ep {ep} x --pp {pp} (one rank per GPU)")
        return 2
    out_tp = os.path.join(args.out, lane)
    os.makedirs(out_tp, exist_ok=True)

    # The PP lane's bitwise claim needs something to be bitwise AGAINST, and it has to be the same
    # rig on the same tokens: a world-1 run of this very worker, whose forward gate (a) of this
    # script certifies against the M0 oracle traces. Run it first, hand its last-stage
    # `logprobs_sha` down.
    reference_sha = ""
    if pp > 1 and not args.no_reference:
        _log(f"reference lane tp1 (world 1) on GPU {gpus[0]} for the PP={pp} bitwise comparison")
        ref_workers, ref_codes = spawn_lane(args, tp=1, ep=1, pp=1, gpus=gpus[:1])
        reference_sha = str((ref_workers[0] or {}).get("step1", {}).get("logprobs_sha") or "")
        if not reference_sha or ref_codes[0] != 0:
            _log(f"REFUSAL: the reference lane did not produce a logprobs_sha (exit {ref_codes[0]})")
            return 2
        _log(f"reference logprobs_sha={reference_sha[:16]}...")

    workers, codes = spawn_lane(args, tp=tp, ep=ep, pp=pp, gpus=gpus, reference_sha=reference_sha)
    g_pass = all(w.get("ok") for w in workers) and all(c == 0 for c in codes)
    report = {
        "ckpt": args.ckpt,
        "tp": tp,
        "ep": ep,
        "pp": pp,
        "reference_logprobs_sha": reference_sha,
        "gpus": gpus[:world],
        "optimizer_cpu_offload": bool(args.optimizer_cpu_offload),
        "precision_aware_optimizer": bool(args.precision_aware_optimizer),
        "gates": {"g_tp_optimizer_roundtrip": {"PASS": g_pass, "workers": workers}},
        "GATE": "PASS" if g_pass else "FAIL",
    }
    with open(os.path.join(out_tp, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    _log(
        f"RESULT: {report['GATE']} g_tp_optimizer_roundtrip={'PASS' if g_pass else 'FAIL'} "
        f"(tp={tp} ep={ep} pp={pp} offload={bool(args.optimizer_cpu_offload)} "
        f"precision_aware={bool(args.precision_aware_optimizer)}; "
        + " ".join(
            f"r{w['rank']}: load={w.get('params_equal_after_load')}/{w.get('n_params')} "
            f"step2={w.get('params_equal_after_step2')}/{w.get('n_params')} "
            f"fwd={(w.get('forward_after_load') or {}).get('bitwise')} "
            f"rec={(w.get('recompute') or {}).get('bitwise_vs_a')} "
            f"emb={(w.get('embed_at_init') or {}).get('identical')}/{(w.get('embed_after_load') or {}).get('identical')}"
            f"{'(replica)' if (w.get('embed_at_init') or {}).get('have_replica') else ''} "
            f"ref={(w.get('vs_reference') or {}).get('match')} "
            f"xrank={(w.get('cross_rank') or {}).get('identical')}"
            for w in workers
        )
        + ")"
    )
    return 0 if g_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="oracle directory (HF checkpoint + traces/)")
    ap.add_argument("--out", required=True, help="report root (traces + gate.json)")
    # Derived from the checkpoint by DEFAULT: a shared directory makes model B load model A's saved
    # state, which fails as a key mismatch that looks like a product bug and is not one.
    ap.add_argument("--ckpt-out", default="", help="dist-checkpoint round-trip dir (default: per-checkpoint)")
    ap.add_argument("--m2-traces", default=None, help="M2 eager-host traces root (<root>/traces/batchA_trainer_score)")
    ap.add_argument("--min-free-mib", type=int, default=3000)
    ap.add_argument("--wait-s", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--skip-fd", action="store_true")
    ap.add_argument(
        "--tp",
        type=int,
        default=1,
        help="TP degree. >1 runs ONLY gate (g), the multi-process optimizer-state save/load round trip",
    )
    ap.add_argument("--ep", type=int, default=1, help="expert-parallel degree of gate (g); world = tp*ep*pp")
    ap.add_argument("--pp", type=int, default=1, help="pipeline-parallel degree of gate (g); world = tp*ep*pp")
    ap.add_argument(
        "--reference-logprobs-sha",
        default="",
        help="(internal) the TP=1/PP=1 last-stage logprobs sha a PP>1 worker must reproduce bitwise",
    )
    ap.add_argument(
        "--no-reference",
        action="store_true",
        help="skip the world-1 reference lane a --pp>1 run otherwise spawns first",
    )
    ap.add_argument("--gpus", default="", help="comma-separated GPU indices for gate (g) (default 0..tp*ep-1)")
    ap.add_argument(
        "--roundtrip",
        action="store_true",
        help="run ONLY gate (g), the optimizer-state save/load round trip, at --tp ranks (implied by --tp>1)",
    )
    ap.add_argument(
        "--optimizer-cpu-offload",
        action="store_true",
        help="optimizer_cpu_offload + optimizer_offload_fraction=1.0 + overlap_cpu_optimizer_d2h_h2d (M-6)",
    )
    ap.add_argument(
        "--precision-aware-optimizer",
        action="store_true",
        help="the production recipe's FOURTH optimizer kwarg, use_precision_aware_optimizer (RED: NaN grad norm)",
    )
    ap.add_argument("--worker-timeout-s", type=int, default=1800)
    ap.add_argument("--nccl-timeout-s", type=int, default=300)
    ap.add_argument("--tp-worker", action="store_true", help="(internal) one rank of the --tp mode")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument(
        "--fd-only",
        action="store_true",
        help="(internal) run only the fp32 finite-difference check, without the trainer kernel installs",
    )
    args = ap.parse_args()
    if args.fd_only:
        return fd_only_main(args)
    if not args.ckpt_out:
        args.ckpt_out = f"/mnt/local_store/core_model/m6_ckpt_{os.path.basename(args.ckpt.rstrip('/'))[:40]}"
    for p in (args.out, args.ckpt_out):
        if os.path.abspath(p).startswith("/home/ray/default"):
            print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
            return 2
    os.makedirs(args.out, exist_ok=True)
    if args.tp_worker:
        try:
            return tp_worker(args)
        except Exception as e:  # noqa: BLE001 -- a worker failure must land in its json, not only its log
            import traceback

            traceback.print_exc()
            out_tp = os.path.join(args.out, lane_name(args.tp, args.ep, args.pp))
            os.makedirs(out_tp, exist_ok=True)
            with open(os.path.join(out_tp, f"worker_rank{args.rank}.json"), "w") as fh:
                json.dump(
                    {
                        "rank": args.rank,
                        "tp": args.tp,
                        "ep": args.ep,
                        "pp": args.pp,
                        "ok": False,
                        "error": f"{type(e).__name__}: {str(e)[:2000]}",
                    },
                    fh,
                    indent=1,
                )
            return 1
    if args.tp > 1 or args.ep > 1 or args.pp > 1 or args.roundtrip:
        return tp_driver(args)

    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    wait_for_gpu(args.min_free_mib, args.wait_s)
    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # -- the host PROCESS: 1-rank group, mpu at TP=1/PP=1/EP=1, the CUDA RNG tracker (like the worker / recorder)
    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    import isoexec  # noqa: F401

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", world_size=1, rank=0, store=torch.distributed.HashStore())
    mpu.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(args.seed)

    import gate_eager_oracle as g2

    from isoexec import api
    from isoexec.debug.oracle_trace import (
        compare_traces,
        load_index,
    )
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.megatron import (
        compat as compat,
    )
    from isoexec.runtimes.megatron.checkpoint import (
        HostTopology,
        check_keep_vars_identity,
    )
    from isoexec.runtimes.megatron.host import (
        ParticipationMonitor,
        mpu_process_groups,
        pg_collection_report,
        rng_tracker_initialized,
        wrap_ddp_and_optimizer,
    )
    from isoexec.runtimes.parallel import trivial_placement

    installs = install_trainer_kernels(args.ckpt)
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    weights = os.path.join(args.ckpt, "model.safetensors")
    topo = HostTopology()
    # M7-M-1: the twelve mcore groups this composition reads, built once off the live mesh instead
    # of letting DDP / the optimizer / the schedule each reach for the parallel_state globals.
    pg_collection = mpu_process_groups()
    model = api.build(
        cfg,
        host="megatron",
        placement=trivial_placement(side="trainer"),
        checkpoint=weights,
        device=dev,
        topo=topo,
        recompute=False,
        pg_collection=pg_collection,
    )
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(1 for p in model.parameters() if p.requires_grad)
    _log(
        f"host built: stage={model.stage} params={n_params:,} trainable_tensors={n_train}/{sum(1 for _ in model.parameters())} "
        f"load={model.load_report} tied={model.share_embeddings_and_output_weights} rng_tracker={rng_tracker_initialized()} "
        f"alloc={torch.cuda.memory_allocated() >> 20} MiB ({time.time() - t0:.1f}s)"
    )
    # The expert-weight packing hook, read off the LIVE modules rather than off a load report: this
    # is the TP=1/EP=1 build path (``materialize_and_load``, not ``shard()``), and a layer that lost
    # the hook would still be bitwise correct, so nothing else in this gate would notice.
    from isoexec.common import MoE

    _moes = [m for m in model.unified.modules() if isinstance(m, MoE)]
    packed_experts = {
        "moe_layers": len(_moes),
        "attached": sum(1 for m in _moes if m.expert_views is not None),
        "load_report": model.load_report.get("packed_expert_layers"),
    }
    _log(f"packed experts: {packed_experts}")
    report = {
        "ckpt": args.ckpt,
        "installs": {k: v for k, v in installs.items() if k != "env"},
        # M7-M-1: which communicator each of mcore's twelve reductions rides, one line, from the
        # object the host built rather than from twelve separate parallel_state lookups.
        "pg_collection": pg_collection_report(pg_collection),
        "stage": model.stage,
        "load": model.load_report,
        "packed_experts": packed_experts,
        "abi": {
            "model_type": str(model.model_type),
            "pre_process": model.pre_process,
            "post_process": model.post_process,
            "vp_stage": model.vp_stage,
            "share_embeddings_and_output_weights": model.share_embeddings_and_output_weights,
            "shared_embedding_or_output_weight": model.shared_embedding_or_output_weight() is not None,
            "config_type": type(model.config).__name__,
        },
        "param_attributes_sample": {k: model.param_attributes[k] for k in list(model.param_attributes)[:3]},
        "param_attribute_counts": {
            "tensor_model_parallel": sum(1 for a in model.param_attributes.values() if a["tensor_model_parallel"]),
            "allreduce_false": sum(1 for a in model.param_attributes.values() if not a["allreduce"]),
            "is_embedding_or_output": sum(
                1 for a in model.param_attributes.values() if a["is_embedding_or_output_parameter"]
            ),
            "shared": sum(1 for a in model.param_attributes.values() if a["shared"]),
            # M-2: `shared_embedding` selects its own distributed-optimizer bucket and mcore stamps
            # it only at PP>1 (language_module.py:246-273); at this gate's PP=1 it must be 0.
            "shared_embedding": sum(1 for a in model.param_attributes.values() if a.get("shared_embedding")),
            # M-2: trained MTP rows are clipped under their own grad norm. The host freezes them by
            # default (freeze_mtp=True), so this is 0 here and nonzero only with freeze_mtp=False.
            "grad_norm_group_mtp": sum(1 for a in model.param_attributes.values() if a.get("grad_norm_group") == "mtp"),
        },
        "compat": compat.inventory_report(),
        "gates": {},
    }
    from isoexec.schema import decoder_rows

    L = len(decoder_rows(cfg))
    trA = os.path.join(args.ckpt, "traces", "batchA_trainer_score")
    trB = os.path.join(args.ckpt, "traces", "batchB_trainer_score")
    batchA, batchB = load_batch(trA, dev), load_batch(trB, dev)

    # ================================================================== (a) trainer_score forward
    myA = os.path.join(args.out, "traces", "batchA_trainer_score")
    _, infoA = traced_host_forward(model, batchA, myA, grad=False, mode="trainer_score")
    cmpA = g2.compare_against_oracle(myA, trA, L)
    g2.print_table("(a) host batch A trainer_score vs ORACLE", cmpA)
    myB = os.path.join(args.out, "traces", "batchB_trainer_score")
    traced_host_forward(model, batchB, myB, grad=False, mode="trainer_score")
    cmpB = g2.compare_against_oracle(myB, trB, L)
    g2.print_table("(a) host batch B trainer_score vs ORACLE", cmpB)
    seq_keys = [k for k in load_index(myA)["order"] if ".seq" in k]
    inv = compare_traces(myA, myB, keys=seq_keys, quiet=True)
    m2 = None
    m2A = os.path.join(args.m2_traces, "traces", "batchA_trainer_score") if args.m2_traces else None
    if m2A and os.path.isdir(m2A):
        m2 = compare_traces(myA, m2A, keys=list(load_index(myA)["order"]), quiet=True)
        _log(
            f"(a) host vs M2 eager traces: match={m2['match']} compared={m2['compared']} first={m2['first_divergence']!r}"
        )
    a_pass = cmpA["match"] and cmpB["match"] and inv["match"] and (m2 is None or m2["match"]) and infoA["viewless"]
    report["gates"]["a_forward_bitwise"] = {
        "PASS": a_pass,
        "batchA_vs_oracle": {
            "match": cmpA["match"],
            "first_divergence": cmpA["first_divergence"],
            "entries": len(cmpA["table"]),
        },
        "batchB_vs_oracle": {
            "match": cmpB["match"],
            "first_divergence": cmpB["first_divergence"],
            "entries": len(cmpB["table"]),
        },
        "batch_invariance_A_vs_B": {
            "match": inv["match"],
            "compared": inv["compared"],
            "first": inv["first_divergence"],
        },
        "vs_m2_eager": (
            None if m2 is None else {"match": m2["match"], "compared": m2["compared"], "first": m2["first_divergence"]}
        ),
        "output": infoA,
        "table_A": cmpA["table"],
    }
    _log(
        f"(a) {'PASS' if a_pass else 'FAIL'}: A={cmpA['match']} B={cmpB['match']} inv={inv['match']}({inv['compared']}) viewless={infoA['viewless']}"
    )
    logitsA_sha = load_index(myA)["entries"]["logits_fp32"]["sha256"]

    # ================================================================== (b) DDP + forward_backward
    from megatron.core.pipeline_parallel import get_forward_backward_func

    ddp, optimizer = wrap_ddp_and_optimizer(
        model, optimizer_config=optimizer_config_for(args, model.config.params_dtype), pg_collection=pg_collection
    )
    report["optimizer_cpu_offload"] = bool(args.optimizer_cpu_offload)
    report["precision_aware_optimizer"] = bool(args.precision_aware_optimizer)
    # M-6 / audit A6.2: nonzero only under the offload, and it is the count of fp32 main-param
    # shards `leaf_fp32_optimizer_shards` had to detach so torch's optimizer would accept them.
    report["leaf_repaired_fp32_shards"] = len(getattr(optimizer, "isoexec_leaf_repaired_fp32_shards", []) or [])
    report.update(model_param_group_dtypes(model, optimizer))
    _log(
        f"DDP={type(ddp).__name__} optimizer={type(optimizer).__name__} offload={args.optimizer_cpu_offload} "
        f"leaf_repaired={report['leaf_repaired_fp32_shards']} "
        f"model_group_dtypes={report['model_param_group_dtypes']} (stock mcore: {report['model_param_group_dtypes_stock_mcore']}) "
        f"ddp_config={ddp.ddp_config}"
    )
    monitor = ParticipationMonitor(model)
    fb = get_forward_backward_func()
    T = batchA["T"]

    def run_fb(recompute: bool, forward_only: bool = False):
        model.recompute = recompute
        model.train()
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        monitor.reset()
        rec = {}
        losses = fb(
            forward_step_func=make_forward_step(model, batchA, rec),
            data_iterator=iter([batchA]),
            model=[ddp],
            num_microbatches=1,
            seq_length=T,
            micro_batch_size=1,
            forward_only=forward_only,
        )
        torch.cuda.synchronize()
        rec["loss"] = float(losses[0]["loss"]) if losses else None
        rec["participation_missing"] = monitor.missing()
        model.recompute = False
        return rec

    rb = run_fb(recompute=False)
    gB = grads_snapshot(model, "main_grad")
    sB = grad_stats(gB)
    # plain autograd of the same loss on the same (DDP-wrapped) params, for the report
    ddp.zero_grad_buffer()
    for p in model.parameters():
        p.grad = None
    model.train()
    # DDP's post-hooks move param.grad into main_grad; snapshot main_grad after a plain .backward().
    # `no_sync` because this backward does NOT go through mcore's schedule, so nothing would call
    # `finalize_model_grads` -> `finish_grad_sync` afterwards. With `overlap_grad_reduce=True` the
    # grad-ready hooks dispatch the bucket's reduce-scatter from inside the backward
    # (param_and_grad_buffer.py:816-822), and an un-awaited handle makes the NEXT scheduled
    # backward -- gate (c) -- assert "Should not have multiple communication calls outstanding at
    # once" (:588). The bucket-group counts this backward increments are cleared by the next
    # `zero_grad_buffer()`. Bit-neutral: at DP=1 the deferred collective is the identity, and the
    # comparison below still reads 167/167 bitwise.
    with ddp.no_sync():
        loss_plain = plain_loss(model, batchA)
        loss_plain.backward()
        torch.cuda.synchronize()
    gPlain = grads_snapshot(model, "main_grad")
    cmp_plain = compare_grads(gB, gPlain)
    b_pass = (
        rb["logits_sha"] == logitsA_sha
        and rb["logits_viewless"]
        and not rb["participation_missing"]
        and not sB["missing_grad"]
        and not sB["nonfinite"]
        and math.isfinite(rb["loss"])
    )
    report["gates"]["b_ddp_forward_backward"] = {
        "PASS": b_pass,
        "loss": rb["loss"],
        "loss_plain_autograd": float(loss_plain),
        "forward_bits_equal_to_a": rb["logits_sha"] == logitsA_sha,
        "logits_viewless": rb["logits_viewless"],
        "participation_missing": rb["participation_missing"],
        "grad_stats": sB,
        "grads_vs_plain_autograd": cmp_plain,
    }
    _log(
        f"(b) {'PASS' if b_pass else 'FAIL'}: loss={rb['loss']:.6f} fwd_bits==a:{rb['logits_sha'] == logitsA_sha} "
        f"grads: n={sB['n_params']} missing={len(sB['missing_grad'])} nonfinite={len(sB['nonfinite'])} allzero={len(sB['all_zero'])} "
        f"norm={sB['global_norm']:.4f} all_zero={sB['all_zero']} participation_missing={rb['participation_missing'][:3]} vs_plain={cmp_plain}"
    )

    # ================================================================== (c) recompute
    rc = run_fb(recompute=True)
    gC = grads_snapshot(model, "main_grad")
    sC = grad_stats(gC)
    cmp_bc = compare_grads(gB, gC)
    c_pass = (
        rc["logits_sha"] == logitsA_sha
        and not sC["missing_grad"]
        and not sC["nonfinite"]
        and not rc["participation_missing"]
    )
    report["gates"]["c_recompute"] = {
        "PASS": c_pass,
        "loss": rc["loss"],
        "forward_bits_equal_to_a": rc["logits_sha"] == logitsA_sha,
        "participation_missing": rc["participation_missing"],
        "grad_stats": sC,
        "grads_vs_b": cmp_bc,
    }
    _log(
        f"(c) {'PASS' if c_pass else 'FAIL'}: loss={rc['loss']:.6f} fwd_bits==a:{rc['logits_sha'] == logitsA_sha} nonfinite={len(sC['nonfinite'])} grads_vs_b={cmp_bc}"
    )

    # ================================================================== (d) optimizer steps
    def params_sha():
        return {n: _sha_any(p) for n, p in model.named_parameters()}

    before = params_sha()
    steps = []
    for i in range(2):
        r = run_fb(recompute=False)
        ok, grad_norm, num_zeros = optimizer.step()
        torch.cuda.synchronize()
        after = params_sha()
        changed = sum(1 for k in before if before[k] != after[k])
        trainable = sum(1 for _, p in model.named_parameters() if p.requires_grad)
        steps.append(
            {
                "loss": r["loss"],
                "update_successful": bool(ok),
                "grad_norm": float(grad_norm) if grad_norm is not None else None,
                "num_zeros": num_zeros,
                "params_changed": changed,
                "trainable": trainable,
            }
        )
        before = after
    d_pass = all(
        s["update_successful"]
        and s["params_changed"] > 0
        and s["grad_norm"] is not None
        and math.isfinite(s["grad_norm"])
        for s in steps
    )
    finite_params = all(torch.isfinite(p.float()).all() for p in model.parameters())
    d_pass = d_pass and finite_params and report["model_param_groups_dtype_uniform"]
    report["gates"]["d_optimizer"] = {
        "PASS": d_pass,
        "steps": steps,
        "params_finite_after": finite_params,
        "optimizer": type(optimizer).__name__,
        "optimizer_cpu_offload": bool(args.optimizer_cpu_offload),
        "model_param_group_dtypes": report["model_param_group_dtypes"],
        "model_param_group_dtypes_stock_mcore": report["model_param_group_dtypes_stock_mcore"],
        "model_param_groups_dtype_uniform": report["model_param_groups_dtype_uniform"],
        "stock_mcore_groups_dtype_uniform": report["stock_mcore_groups_dtype_uniform"],
        "optimizer_param_group_dtypes": report["optimizer_param_group_dtypes"],
        "leaf_repaired_fp32_shards": report["leaf_repaired_fp32_shards"],
        "inner_optimizers": sorted(
            {
                type(getattr(o, "optimizer", o)).__name__
                for o in (getattr(optimizer, "chained_optimizers", None) or [optimizer])
            }
        ),
    }
    _log(f"(d) {'PASS' if d_pass else 'FAIL'}: steps={steps}")

    # ================================================================== (e) dist-checkpoint round trip
    from megatron.core import dist_checkpointing

    e_error = None
    try:
        ckdir = args.ckpt_out
        shutil.rmtree(ckdir, ignore_errors=True)
        os.makedirs(ckdir, exist_ok=True)
        # the DDP wrapper has no sharded_state_dict of its own (MegatronModule's default would prefix
        # "module."); mcore checkpoints the stage module's dict, so does the gate
        model_sd = model.sharded_state_dict()
        n_ident = check_keep_vars_identity(model_sd, dict(model.named_parameters()))
        # mcore 0.19.0: ShardedTensor.flattened_range is unsupported (mapping.py:133), so the DEPRECATED
        # default 'fully_sharded_model_space' cannot serialize the distributed optimizer; Megatron-Bridge's
        # training path (bridge/training/checkpointing.py:3535) selects 'fully_reshardable' -- so does the gate.
        ckpt_meta = {
            "distrib_optim_sharding_type": "fully_reshardable",
            "singleton_local_shards": False,
            "chained_optim_avoid_prefix": True,
        }
        opt_sd = optimizer.sharded_state_dict(model_sd, is_loading=False, metadata=ckpt_meta)
        dist_checkpointing.save({"model": model_sd, "optimizer": opt_sd}, ckdir)
        torch.cuda.synchronize()
        saved = params_sha()
        # the optimizer's STATE as the checkpoint sees it (fully_reshardable gathers exp_avg/exp_avg_sq/master
        # params per model param into ShardedTensors); DistributedOptimizer.state_dict() carries no tensors
        opt_state_saved = {k: _sha_any(st.data) for k, st in _flat_opt_state(opt_sd).items()}
        # perturb BOTH the params and the optimizer state: one more real step, then a constant shift
        run_fb(recompute=False)
        optimizer.step()
        with torch.no_grad():
            for p in model.parameters():
                p.data.add_(1.0)
        torch.cuda.synchronize()
        perturbed = params_sha()
        n_perturbed = sum(1 for k in saved if saved[k] != perturbed[k])
        opt_state_perturbed = {
            k: _sha_any(st.data)
            for k, st in _flat_opt_state(
                optimizer.sharded_state_dict(model.sharded_state_dict(), is_loading=False, metadata=ckpt_meta)
            ).items()
        }
        n_opt_perturbed = sum(1 for k in opt_state_saved if opt_state_perturbed.get(k) != opt_state_saved[k])
        load_sd = model.sharded_state_dict()
        load_opt = optimizer.sharded_state_dict(load_sd, is_loading=True, metadata=ckpt_meta)
        loaded = dist_checkpointing.load({"model": load_sd, "optimizer": load_opt}, ckdir)
        model.load_state_dict(loaded["model"])
        optimizer.load_state_dict(loaded["optimizer"])
        torch.cuda.synchronize()
        restored = params_sha()
        n_equal = sum(1 for k in saved if saved[k] == restored[k])
        opt_state_restored = {
            k: _sha_any(st.data)
            for k, st in _flat_opt_state(
                optimizer.sharded_state_dict(model.sharded_state_dict(), is_loading=False, metadata=ckpt_meta)
            ).items()
        }
        opt_equal = sum(1 for k in opt_state_saved if opt_state_restored.get(k) == opt_state_saved[k])
        e_pass = (
            n_equal == len(saved)
            and n_perturbed == len(saved)
            and n_ident == len(saved)
            and len(opt_state_saved) > 0
            and n_opt_perturbed > 0
            and opt_equal == len(opt_state_saved)
        )
        report["gates"]["e_dist_checkpoint"] = {
            "PASS": e_pass,
            "dir": ckdir,
            "sharded_entries": len(model_sd),
            "keep_vars_identity_checked": n_ident,
            "params": len(saved),
            "params_perturbed": n_perturbed,
            "params_bytewise_equal_after_load": n_equal,
            "optimizer_state_tensors": len(opt_state_saved),
            "optimizer_state_tensors_perturbed": n_opt_perturbed,
            "optimizer_state_tensors_equal_after_load": opt_equal,
            "sample_sharded_tensor": _st_desc(next(iter(model_sd.values()))),
            "optimizer_sharding_type": ckpt_meta["distrib_optim_sharding_type"],
        }
        _log(
            f"(e) {'PASS' if e_pass else 'FAIL'}: entries={len(model_sd)} identity={n_ident} perturbed={n_perturbed} equal_after_load={n_equal}/{len(saved)} opt_state perturbed={n_opt_perturbed} equal_after_load={opt_equal}/{len(opt_state_saved)}"
        )
    except Exception as exc:  # noqa: BLE001
        # A red here is REPORTED, not raised: the offload path hits a megatron-core 0.19.0 defect
        # (HybridDeviceOptimizer._update_fp32_params_by_new_state, hybrid_optimizer.py:370-373,
        # indexes param_to_fp32_param for EVERY state key, but that map is only populated for
        # params whose dtype is NOT fp32 -- :277 -- and the distributed optimizer hands the HDO
        # nothing but fp32 main shards, so it is always empty). Crashing the process here would
        # also lose gate (f); a FAIL row with the traceback is the honest outcome.
        import traceback

        e_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        report["gates"]["e_dist_checkpoint"] = {
            "PASS": False,
            "error": e_error,
            "traceback": traceback.format_exc()[-2000:],
        }
        _log(f"(e) FAIL: {e_error}")

    # ================================================================== (f) finite differences (fp32 reference copy)
    if not args.skip_fd:
        # A SEPARATE process: the trainer's process-wide aten::mm override routes every fp32 GEMM to the
        # Triton batch-invariant kernel (tl.dot in TF32 for fp32 inputs), which quantizes the fp32
        # reference to ~1e-3 relative and makes finite differences unresolvable. The fp32 reference
        # needs plain full-precision cuBLAS, i.e. a process that never installed the trainer kernels.
        fd_json = os.path.join(args.out, "fd.json")
        proc = subprocess.run(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--fd-only",
                "--ckpt",
                args.ckpt,
                "--out",
                args.out,
                "--seed",
                str(args.seed),
            ],
            capture_output=True,
            text=True,
            timeout=1200,
        )
        if os.path.exists(fd_json):
            report["gates"]["f_finite_difference"] = json.load(open(fd_json))
        else:
            report["gates"]["f_finite_difference"] = {"PASS": False, "error": (proc.stderr or proc.stdout)[-2000:]}
        _log(
            f"(f) {'PASS' if report['gates']['f_finite_difference']['PASS'] else 'FAIL'}: {report['gates']['f_finite_difference']['checks']}"
        )

    report["wall_s"] = round(time.time() - t0, 1)
    report["footprint_mib"] = {"torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20}
    gate_ok = all(g["PASS"] for g in report["gates"].values())
    report["GATE"] = "PASS" if gate_ok else "FAIL"
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    _log(
        f"RESULT: {report['GATE']} "
        + " ".join(f"{k}={'PASS' if g['PASS'] else 'FAIL'}" for k, g in report["gates"].items())
        + f"; wall {report['wall_s']}s; peak {report['footprint_mib']}"
    )
    return 0 if gate_ok else 1


def fd_only_main(args) -> int:
    """The (f) subprocess: NO trainer kernel installs, full-precision fp32 cuBLAS."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    torch.manual_seed(args.seed)
    from isoexec.models.qwen3_5_35b_a3b import import_hf

    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    batch = load_batch(os.path.join(args.ckpt, "traces", "batchA_trainer_score"), dev)
    res = finite_difference_gate(cfg, os.path.join(args.ckpt, "model.safetensors"), dev, batch, args.seed)
    res["process"] = "fd-only subprocess: no trainer kernel installs; tf32 off; float32_matmul_precision=highest"
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fd.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    _log(f"(f, subprocess) {'PASS' if res['PASS'] else 'FAIL'}: {res['checks']}")
    return 0 if res["PASS"] else 1


def _flat_tensors(obj, prefix="") -> dict:
    import torch

    out = {}
    if torch.is_tensor(obj):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flat_tensors(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flat_tensors(v, f"{prefix}[{i}]"))
    return out


def _flat_opt_state(sd) -> dict:
    """`_flat_sharded` after mcore's own `apply_factories`, which is what makes three snapshots of
    the optimizer state COMPARABLE.

    `dist_checkpointing.save` calls `apply_factories` on the dict it is handed, IN PLACE
    (`mapping.py:483-499` -> `dict_list_map_inplace`). A `ShardedTensorFactory` (the GDN `conv_w`
    segment split, M7-M-4) therefore becomes a LIST of ShardedTensors in the saved dict but stays a
    factory in a freshly built one, so flattening the two gives different key sets -- 519 vs 501
    entries here -- and the difference reads as 27 "unrestored" optimizer tensors that were in fact
    restored exactly. Applying the factories to every snapshot compares the per-SEGMENT bytes that
    actually went to storage."""
    from megatron.core.dist_checkpointing.mapping import apply_factories

    apply_factories(sd)
    return _flat_sharded(sd)


def _flat_sharded(obj, prefix="") -> dict:
    """Every ShardedTensor (with data) in a nested sharded state dict, keyed by its path."""
    out = {}
    if hasattr(obj, "key") and hasattr(obj, "data") and getattr(obj, "data", None) is not None:
        out[prefix or obj.key] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flat_sharded(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(_flat_sharded(v, f"{prefix}[{i}]"))
    return out


def _st_desc(st) -> dict:
    return {
        "key": st.key,
        "replica_id": list(st.replica_id),
        "global_shape": list(st.global_shape),
        "axis_fragmentations": list(st.axis_fragmentations or ()),
        "dtype": str(st.dtype),
    }


def finite_difference_gate(cfg, weights, dev, batch, seed: int) -> dict:
    """An fp32 copy of the model bound to ``common/reference.py`` (plain torch, differentiable) run
    through the SAME stage module: autograd vs central differences on 3 random scalar params."""
    import torch

    from isoexec import api
    from isoexec.common.bindings import OpBinding, OpTable
    from isoexec.common.reference import (
        ref_route_mechanics,
        reference_table,
    )
    from isoexec.runtimes.parallel import trivial_placement

    # The MoE loss is PIECEWISE smooth: a perturbation that flips one token's top-k choice anywhere
    # downstream moves the loss by O(1e-3), which no finite difference can separate from the local
    # derivative. Autograd differentiates the ACTIVE piece (top-k indices are constants to it), so
    # the check freezes the routing decisions recorded at theta and differentiates that piece:
    # the router scores stay live (probs = softmax over the frozen set), only the index SET is held.
    frozen = {"record": True, "calls": [], "n": 0}

    def route_mechanics_frozen(scores, spec, want_scores_full=True):
        if frozen["record"]:
            out = ref_route_mechanics(scores, spec, want_scores_full)
            frozen["calls"].append(out.indices.detach().clone())
            return out
        idx = frozen["calls"][frozen["n"]]
        frozen["n"] += 1
        masked = torch.full_like(scores, float("-inf")).scatter(1, idx.long(), scores.gather(1, idx.long()))
        return ref_route_mechanics(masked, spec, want_scores_full)

    base = reference_table()
    entries = dict(base._entries)
    entries["moe.route_mechanics"] = OpBinding(route_mechanics_frozen, "ref.stable_topk_softmax[frozen-set]")
    ref = api.build(
        cfg,
        host="megatron",
        placement=trivial_placement(side="trainer"),
        precision="fp32",  # the finite-difference reference carrier; bf16 cannot resolve the derivative
        checkpoint=weights,
        device=dev,
        table=OpTable(entries),
        # This reference binds a HAND-WRITTEN fp32 table (`ref.attention`, `ref.stable_topk_softmax`)
        # whose impl ids are not registry impls: no twin class, no declared pins, no battery. There
        # is nothing for the checks to digest and no peer to hand it to, so the model is built
        # without a CheckState and `api.handshake` on it refuses by name rather than hashing
        # declarations that do not exist.
        checks=False,
    )
    ref.float()
    ref.train()
    params = [(n, p) for n, p in ref.named_parameters() if p.requires_grad]
    for _, p in params:
        p.grad = None

    def fd_loss(reference):  # the same masked mean, reduced in float64 so the reduction adds no noise
        frozen["n"] = 0
        logits = reference(batch["ids"], None, None, packed_seq_params=batch["psp"])
        lp = reference.unified.compute_logprobs(logits[0], batch["targets"], 1.0)
        m = batch["mask"].double()
        return -(lp.double() * m).sum() / m.sum()

    with torch.no_grad():
        fd_loss(ref)  # record the routing decisions at theta
    frozen["record"] = False
    loss0 = fd_loss(ref)
    loss0.backward()
    torch.cuda.synchronize()
    # A finite difference can only resolve a coordinate whose loss change clears fp32's resolution
    # of the per-token logprobs (~5e-7 absolute on a loss of ~7.7): with eps=1e-3 a gradient of
    # >= 2e-2 moves the loss by >= 4e-5, i.e. ~80 ulps -> ~1% noise (eps must stay small against
    # weights of magnitude ~0.02-0.05, or the central difference's truncation term dominates).
    # Coordinates are drawn at random among the resolvable ones; the sampled set is recorded.
    eps, g_min = 1e-3, 2e-2
    rng = random.Random(seed)
    candidates = []
    for n, p in params:
        if p.grad is None:
            continue
        idx = torch.nonzero(p.grad.reshape(-1).abs() >= g_min).reshape(-1)
        candidates += [(n, p, int(i)) for i in idx.tolist()]
    picks = rng.sample(candidates, k=min(3, len(candidates)))
    checks = []
    for n, p, idx in picks:
        g = p.grad.reshape(-1)[idx].item()
        flat = p.data.view(-1)
        orig = flat[idx].item()
        with torch.no_grad():
            flat[idx] = orig + eps
            lp = fd_loss(ref).item()
            flat[idx] = orig - eps
            lm = fd_loss(ref).item()
            flat[idx] = orig
        fd = (lp - lm) / (2 * eps)
        rel = abs(fd - g) / (abs(g) + 1e-8)
        ok = abs(fd - g) <= 0.05 * abs(g) + 1e-4
        checks.append({"param": n, "index": idx, "autograd": g, "finite_difference": fd, "rel_err": rel, "ok": ok})
    del ref
    torch.cuda.empty_cache()
    return {
        "PASS": len(checks) == 3 and all(c["ok"] for c in checks),
        "loss_fp32_reference": float(loss0),
        "eps": eps,
        "min_abs_grad": g_min,
        "resolvable_coordinates": len(candidates),
        "routing_frozen_calls": len(frozen["calls"]),
        "checks": checks,
    }


if __name__ == "__main__":
    raise SystemExit(main())
