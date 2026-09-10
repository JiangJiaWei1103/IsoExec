#!/usr/bin/env python
"""FSDP2 gate: the FSDP2 host (``runtimes/fsdp2``) on the tiny MoE oracle checkpoint -- bitwise, multi-process.

Gates (every one reported PASS/FAIL with max|delta| and the first diverging stage; nothing is loosened):
  (a) forward ``trainer_score`` (no_grad) at DP=1 and DP=2, every rank running the SAME batch A:
      bitwise == the M0 Megatron oracle (per stage, ``compare_against_oracle``) and == the M2 eager host
      traces; every recorded stage bitwise identical across the DP ranks; ``trainer_fwd`` (grad) == score;
  (b) recompute on: the forward bits unchanged (every stage), the ``trainer_recompute`` case asserted on
      re-entry (the host's ``recompute_log`` + fingerprint checks), grads vs the non-recompute backward
      recorded (bitwise expected, informational);
  (c) 3 AdamW steps at DP=2 with a masked token-logprob loss (rank-specific masks = real DP): no error,
      loss finite, params change, EVERY trainable parameter has a gradient EVERY step (A42) -- step 2
      is an adversarial batch that routes to a STRICT SUBSET of the experts in at least one MoE layer --
      and every parameter's FULL value is bitwise identical across the DP ranks after each step;
  (d) explicit unshard -> ``sync/weights.extract_weights`` (TP=1 destination) bytewise == a direct
      load on every rank; the model is resharded afterwards and its next forward is still bitwise (a);
  (e) registered buffers (which FSDP2 neither shards nor reduces) are bitwise identical across the DP
      ranks after build and after (d)'s sync round trip, and the host's ``broadcast_buffers`` is shown
      to have teeth on a deliberately rank-dependent probe buffer.

  (f) ``--tp-lane`` (a ``("dp", "tp")`` mesh, ``--dp M --tps N,...``): commit 3's finalize-side
      protocol -- ``finalize_grads()`` then ``clip_grad_norm_(1.0)``. The token logprobs identical on
      every rank; after ``finalize_grads`` every ``sum_over_tp`` and every TP-replicated gradient
      byte-identical across the TP ranks; the returned norm byte-identical on all ``dp*tp`` ranks;
      after one AdamW step every replicated parameter byte-identical across the TP ranks; and the
      loss byte-identical between the TP points, because the forward is TP-invariant.

Driver mode spawns one process per DP rank (``torch.distributed`` over a TCP store on localhost, one GPU
per rank); worker mode is one rank.

    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=0,1 $PY examples/validation/gate_fsdp2.py \\
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe --out /mnt/local_store/isoexec-results/m8_moe \\
        --m2-traces /mnt/local_store/isoexec-results/m2_moe

``--reduce-dtype fp32`` runs the same gate with ``MixedPrecisionPolicy(reduce_dtype=torch.float32)``:
the FSDP2 gradient reduce-scatter accumulates in fp32 while nothing in the forward changes, so (a)
must stay bitwise (gradients are NOT asserted bitwise -- the backward tier is uncontracted) and (c)'s
cross-rank parameter equality must still hold.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (REPO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

PIK_LEAVES = 8
LEAF_DTYPE = "bf16"
STAGE_KEY = {
    "attn.pre_norm": "input_layernorm",
    "attn.sublayer": "self_attention",
    "mlp.pre_norm": "pre_mlp_layernorm",
    "mlp.sublayer": "mlp",
}


def _log(msg: str, rank: int | None = None) -> None:
    tag = "[gate-fsdp2]" if rank is None else f"[gate-fsdp2 r{rank}]"
    print(f"{tag} {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------
# driver
# ------------------------------------------------------------------------------------------------------


def _visible_gpus() -> list[int]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [int(x) for x in env.split(",") if x.strip() != ""]
    q = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = sorted((int(u), int(i)) for i, u in (line.split(",") for line in q.strip().splitlines()))
    return [i for _, i in rows]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_workers(args, dp: int, gpus: list[int]) -> list[dict]:
    port = _free_port()
    procs = []
    out_dp = os.path.join(args.out, f"dp{dp}")
    os.makedirs(out_dp, exist_ok=True)
    for r in range(dp):
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(gpus[r]),
                "RANK": str(r),
                "WORLD_SIZE": str(dp),
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
            }
        )
        log = open(os.path.join(out_dp, f"worker_rank{r}.log"), "w")
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            "--dp",
            str(dp),
            "--rank",
            str(r),
            "--ckpt",
            args.ckpt,
            "--out",
            args.out,
            "--nccl-timeout-s",
            str(args.nccl_timeout_s),
            "--steps",
            str(args.steps),
            "--lr",
            str(args.lr),
            "--seed",
            str(args.seed),
            "--reduce-dtype",
            args.reduce_dtype,
        ]
        procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    codes = []
    for p, log in procs:
        try:
            codes.append(p.wait(timeout=args.worker_timeout_s))
        except subprocess.TimeoutExpired:
            p.kill()
            codes.append(-9)
        log.close()
    results = []
    for r in range(dp):
        path = os.path.join(out_dp, f"worker_rank{r}.json")
        if os.path.exists(path):
            results.append(json.load(open(path)))
        else:
            tail = open(os.path.join(out_dp, f"worker_rank{r}.log")).read()[-3000:]
            results.append({"rank": r, "ok": False, "exit_code": codes[r], "error": "no worker json", "log_tail": tail})
    for r, c in enumerate(codes):
        results[r]["exit_code"] = c
    return results


def driver(args) -> int:
    from gate_eager_oracle import compare_against_oracle, print_table
    from gate_tensor_parallel import compare_stage_traces

    os.makedirs(args.out, exist_ok=True)
    dps = tuple(int(x) for x in args.dps.split(","))
    gpus = _visible_gpus()
    if len(gpus) < max(dps):
        _log(f"REFUSAL: need {max(dps)} GPUs, have {gpus}")
        return 2
    report: dict = {
        "ckpt": args.ckpt,
        "dps": list(dps),
        "pik_leaves": PIK_LEAVES,
        "reduce_dtype": args.reduce_dtype,
        "workers": {},
        "results": {},
    }
    t0 = time.time()
    for dp in dps:
        _log(f"== DP={dp} on GPUs {gpus[:dp]}")
        res = run_workers(args, dp, gpus[:dp])
        report["workers"][f"dp{dp}"] = res
        _log(
            f"DP={dp} workers ok={all(r.get('ok') for r in res)} "
            + "; ".join(f"r{r.get('rank')}: exit={r.get('exit_code')} {r.get('error', '')}" for r in res)
        )
    try:
        L = int(json.load(open(os.path.join(args.ckpt, "config.json")))["text_config"]["num_hidden_layers"])
    except Exception:  # noqa: BLE001
        L = 4
    oracleA = os.path.join(args.ckpt, "traces", "batchA_trainer_score")
    m2A = os.path.join(args.m2_traces, "traces", "batchA_trainer_score") if args.m2_traces else None
    results, verdict = report["results"], {}
    for dp in dps:
        tr = os.path.join(args.out, f"dp{dp}", "traces", "batchA_trainer_score")
        ws = report["workers"][f"dp{dp}"]
        r0 = next((w for w in ws if w.get("rank") == 0), None) or {}
        workers_ok = all(w.get("ok") for w in ws)
        verdict[f"dp{dp}_workers_ok"] = workers_ok
        # (a)
        if os.path.isdir(tr):
            c = compare_against_oracle(tr, oracleA, L)
            print_table(f"(a) DP={dp} FSDP2 host vs M0 oracle, batch A trainer_score", c)
            results[f"a_dp{dp}_vs_oracle"] = c
            verdict[f"a_dp{dp}_vs_oracle"] = bool(c["match"])
            if m2A and os.path.isdir(m2A):
                c2 = compare_stage_traces(tr, m2A)
                print_table(f"(a) DP={dp} FSDP2 host vs M2 eager host (every recorded key)", c2)
                results[f"a_dp{dp}_vs_m2"] = {k: v for k, v in c2.items() if k != "table"} | {
                    "red": [r for r in c2["table"] if r["status"] != "PASS"][:5]
                }
                verdict[f"a_dp{dp}_vs_m2"] = bool(c2["match"])
        else:
            verdict[f"a_dp{dp}_vs_oracle"] = False
        cr = r0.get("a", {}).get("cross_rank") or {}
        verdict[f"a_dp{dp}_cross_rank_identical"] = bool(cr.get("match")) if dp > 1 else True
        verdict[f"a_dp{dp}_fwd_eq_score"] = bool(r0.get("a", {}).get("fwd_eq_score", {}).get("match"))
        for key in ("b", "c", "d", "e"):
            g = r0.get(key) or {}
            verdict[f"{key}_dp{dp}"] = bool(g.get("PASS")) and all(bool((w.get(key) or {}).get("PASS")) for w in ws)
            results[f"{key}_dp{dp}"] = {w.get("rank"): w.get(key) for w in ws}
    report["verdict"] = verdict
    report["GATE"] = "PASS" if all(verdict.values()) else "FAIL"
    report["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    lines = [
        f"# M8 FSDP2 gate: {report['GATE']}",
        "",
        f"ckpt `{args.ckpt}`; DPs {list(dps)}; wall {report['wall_s']}s",
        "",
    ]
    for k, v in verdict.items():
        lines.append(f"- {k}: **{'PASS' if v else 'FAIL'}**")
    for dp in dps:
        for w in report["workers"][f"dp{dp}"]:
            for key in ("a", "b", "c", "d", "e"):
                if w.get(key) is not None:
                    lines.append(f"- dp{dp} r{w.get('rank')} ({key}): {json.dumps(w[key], default=str)[:1500]}")
    with open(os.path.join(args.out, "gate.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    _log(f"RESULT: {report['GATE']} {verdict}; wall {report['wall_s']}s; report {os.path.join(args.out, 'gate.json')}")
    return 0 if report["GATE"] == "PASS" else 1


# ------------------------------------------------------------------------------------------------------
# worker helpers
# ------------------------------------------------------------------------------------------------------


def _all_equal(t, group) -> tuple[bool, float]:
    import torch
    import torch.distributed as dist

    world = dist.get_world_size(group) if group is not None else 1
    if world == 1:
        return True, 0.0
    t = t.contiguous()
    parts = [torch.empty_like(t) for _ in range(world)]
    dist.all_gather(parts, t, group=group)
    ok = all(torch.equal(parts[0].view(torch.uint8), p.view(torch.uint8)) for p in parts[1:])
    mx = max(float((parts[0].float() - p.float()).abs().nan_to_num(0).max()) for p in parts[1:]) if not ok else 0.0
    return ok, mx


def _all_true(flag: bool, group) -> bool:
    import torch
    import torch.distributed as dist

    if group is None:
        return flag
    t = torch.tensor([int(flag)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _sha(t) -> str:
    from isoexec.debug.oracle_trace import tensor_sha256

    return tensor_sha256(t.detach())


def _local(p):
    from torch.distributed.tensor import DTensor

    return p.to_local() if isinstance(p, DTensor) else p


def load_batch(oracle_dir: str, device):
    import torch
    from gate_eager_oracle import roll_targets

    from isoexec.debug.oracle_trace import (
        load_index,
        load_tensor,
    )

    idx = load_index(oracle_dir)
    ids = load_tensor(oracle_dir, "packed_input_ids_flat").to(device)
    cu = load_tensor(oracle_dir, "cu_seqlens").to(device=device, dtype=torch.int32)
    targets = roll_targets(load_tensor(oracle_dir, "packed_targets")[0].to(device), cu)
    cu_l = cu.tolist()
    T = cu_l[-1]
    pos = torch.arange(T, device=device)
    seq_idx = torch.searchsorted(cu[1:].long(), pos, right=True)
    off = pos - cu.long()[seq_idx]
    lens = (cu[1:] - cu[:-1]).long()
    mask = (off + 1 < lens[seq_idx]).to(torch.float32)  # the wrapped last target of each sequence is excluded
    return {
        "ids": ids,
        "cu": cu,
        "cu_l": cu_l,
        "targets": targets,
        "mask": mask,
        "seq_ids": idx["meta"]["seq_ids"],
        "T": T,
    }


def traced_forward(model, batch, *, grad: bool, group):
    """One host forward on batch A with every oracle stage staged; returns (staged, output, info)."""
    import torch

    from isoexec.runtimes.fsdp2 import sequence_context

    staged: list[tuple[str, torch.Tensor, bool]] = []

    def sbh(t):
        return t.reshape(t.shape[0], 1, -1)

    for li, layer in enumerate(model.layers):

        def trace(name, t, li=li):
            staged.append((f"layer{li}" if name == "out" else f"layer{li}.{STAGE_KEY[name]}", sbh(t.detach()), True))

        layer.trace = trace
    ids, cu = batch["ids"], batch["cu"]
    seq = sequence_context(model, ids, cu)
    staged.append(("positions", seq.positions, True))
    staged.append(("packed_input_ids_flat", ids, True))
    torch.cuda.synchronize()
    t0 = time.time()
    try:
        with torch.set_grad_enabled(grad):
            out = model(ids, seq, batch["targets"], 1.0, grad=grad)
    finally:
        for layer in model.layers:
            layer.trace = None
    torch.cuda.synchronize()
    wall = time.time() - t0
    staged.insert(2, ("embedding", sbh(out.embeds.detach()), True))
    staged.append(("final_norm", sbh(out.hidden.detach()), True))
    head = out.head_raw.detach()
    staged.append(("model_output", head.reshape(1, *head.shape), False))
    staged.append(("logits_fp32", out.logits_fp32.detach(), True))
    lp = out.token_logprobs.detach()
    staged.append(("token_logprobs_packed", lp, False))
    cu_l = batch["cu_l"]
    for k, sid in enumerate(batch["seq_ids"]):
        n = cu_l[k + 1] - cu_l[k]
        staged.append((f"token_logprobs.seq{sid}", lp[cu_l[k] : cu_l[k] + n - 1], False))
    cross = {"match": True, "checked": 0, "bad": []}
    for key, t, _ in staged:
        ok, mx = _all_equal(t, group)
        cross["checked"] += 1
        if not ok:
            cross["match"] = False
            cross["bad"].append({"stage": key, "max_abs_diff_across_ranks": mx})
    return staged, out, {"wall_s": round(wall, 3), "cross_rank": cross, "aux_keys": sorted(out.aux)}


def write_trace(staged, batch, out_dir: str, mode: str, info: dict) -> None:
    from isoexec.debug.oracle_trace import OracleRecorder

    rec = OracleRecorder(out_dir)
    rec.set_seq_layout(batch["cu_l"], 0, batch["seq_ids"])
    rec.meta.update({"seq_ids": batch["seq_ids"], "cu_seqlens": batch["cu_l"], "mode": mode, "host": "fsdp2"})
    for key, t, slices in staged:
        rec.add(key, t, slices=slices)
    rec.write({"pass": mode, **info})


def compare_staged(a, b) -> dict:
    """Every key of ``a`` against ``b`` (same worker, same batch): sha equality, first divergence, max|delta|."""

    db = {k: t for k, t, _ in b}
    first, n, bad = None, 0, []
    for k, t, _ in a:
        u = db.get(k)
        if u is None:
            bad.append({"stage": k, "status": "MISSING"})
            continue
        n += 1
        if t.shape != u.shape or t.dtype != u.dtype or _sha(t) != _sha(u):
            d = float((t.float() - u.float()).abs().nan_to_num(0).max()) if t.shape == u.shape else None
            bad.append({"stage": k, "max_abs_diff": d})
            first = first or k
    return {"match": first is None and not bad, "compared": n, "first_divergence": first, "bad": bad[:6]}


def observed_table(table):
    """The host OpTable with ``moe.route_mechanics`` OBSERVED (indices recorded per call); same impl id,
    same pins, same numerics -- the wrapper only records."""
    from isoexec.common import OpBinding, OpTable

    b = table["moe.route_mechanics"]
    log: list = []

    def fn(*a, **k):
        r = b.fn(*a, **k)
        log.append(r.indices.detach())
        return r

    fn.__name__ = fn.__qualname__ = getattr(b.fn, "__name__", "route_mechanics")
    entries = dict(table._entries)
    entries["moe.route_mechanics"] = OpBinding(fn, b.impl_id, subsumes=b.subsumes, pins=dict(b.pins))
    return OpTable(entries), log


def find_adversarial_batch(model, cfg, routing_log: list, device, seed: int, tries: int = 200):
    """A tiny batch that routes to a STRICT subset of the experts in at least one MoE layer (generated on
    the CPU from ``seed`` so every rank builds the same batch)."""
    import torch

    from isoexec.runtimes.fsdp2 import sequence_context
    from isoexec.schema import decoder_rows

    moe_rows = [(i, mlp.num_experts) for i, (_, mlp) in enumerate(decoder_rows(cfg)) if mlp.is_moe]
    if not moe_rows:
        return None
    g = torch.Generator().manual_seed(seed)
    V = cfg.vocab
    for attempt in range(tries):
        lens = [int(x) for x in torch.randint(1, 4, (2,), generator=g)]
        ids = torch.randint(0, V, (sum(lens),), generator=g).to(device)
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device=device)
        routing_log.clear()
        with torch.no_grad():
            model(ids, sequence_context(model, ids, cu), None, grad=False)
        used = {}
        for (row, E), idx in zip(moe_rows, routing_log):
            used[row] = (sorted(set(idx.flatten().tolist())), E)
        idle = {row: sorted(set(range(E)) - set(u)) for row, (u, E) in used.items()}
        if any(idle.values()):
            routing_log.clear()
            T = int(cu[-1])
            pos = torch.arange(T, device=device)
            seq_idx = torch.searchsorted(cu[1:].long(), pos, right=True)
            off = pos - cu.long()[seq_idx]
            lens_t = (cu[1:] - cu[:-1]).long()
            targets = torch.roll(ids, -1)  # any target: the loss only has to be finite
            mask = (off + 1 < lens_t[seq_idx]).to(torch.float32)
            if float(mask.sum()) == 0:
                mask = torch.ones_like(mask)
            return {
                "ids": ids,
                "cu": cu,
                "cu_l": cu.tolist(),
                "targets": targets,
                "mask": mask,
                "T": T,
                "attempt": attempt,
                "used": {str(k): v[0] for k, v in used.items()},
                "idle_experts": {str(k): v for k, v in idle.items() if v},
            }
    routing_log.clear()
    return None


def trainable(model):
    return [(n, p) for n, p in model.unified.named_parameters() if p.requires_grad]


def grad_check(model) -> dict:
    import torch

    missing, nonfinite, allzero = [], [], []
    for n, p in trainable(model):
        g = p.grad
        if g is None:
            missing.append(n)
            continue
        gl = _local(g).float()
        if not torch.isfinite(gl).all():
            nonfinite.append(n)
        if gl.numel() and not bool((gl != 0).any()):
            allzero.append(n)
    return {
        "n_trainable": len(trainable(model)),
        "missing_grad": missing,
        "nonfinite": nonfinite,
        "all_zero_local": allzero,
    }


def param_shas(model) -> dict:
    return {n: _sha(_local(p).contiguous()) for n, p in model.unified.named_parameters()}


def buffers_cross_rank(model, group) -> dict:
    """Every registered buffer compared bitwise across the DP ranks, in sorted-name order."""
    bad, checked = [], 0
    for n, b in sorted(model.unified.named_buffers()):
        ok, mx = _all_equal(b.detach().contiguous(), group)
        checked += 1
        if not ok:
            bad.append({"buffer": n, "max_abs_diff_across_ranks": mx})
    return {"match": not bad, "checked": checked, "bad": bad[:6]}


def buffer_broadcast_teeth(model, group, rank: int, dev) -> dict:
    """Negative control for (e): a rank-dependent probe buffer must be equalized to rank 0's value.

    Registers `_gate_probe` on the first transformer layer with a per-rank value, runs the HOST's
    `broadcast_buffers` (the same call `api.build(host="fsdp2")` makes), and checks the probe is now
    identical across ranks AND equal to rank 0's value. Removed again before the gate continues, so
    later cases see the model's own buffer set. Without this the (e) assertions would be vacuous on a
    model that registers no buffers.
    """
    import torch

    from isoexec.runtimes.fsdp2 import broadcast_buffers

    holder = list(model.layers)[0]
    name = "_gate_probe"
    holder.register_buffer(name, torch.full((3,), float(rank + 1), dtype=torch.float32, device=dev))
    try:
        before_ok, _ = _all_equal(holder._gate_probe, group)
        report = broadcast_buffers(model)
        after_ok, mx = _all_equal(holder._gate_probe, group)
        value = float(holder._gate_probe[0])
    finally:
        del holder._buffers[name]
    return {
        "PASS": after_ok and value == 1.0 and (before_ok == (group is None)),
        "differed_before_broadcast": not before_ok,
        "identical_after_broadcast": after_ok,
        "max_abs_diff_after": mx,
        "value_after": value,
        "expected_value": 1.0,
        "broadcast_report": report,
    }


def params_cross_rank(model, group) -> dict:
    """Every parameter's FULL (unsharded) value compared bitwise across the DP ranks.

    Honest reading of what this proves. For an FSDP2-managed parameter each rank owns a DISJOINT
    dim-0 shard, so `full_tensor()` is an all-gather of those shards and cross-rank equality of the
    result is structural -- it cannot fail. The teeth are on the REPLICATED (`ignored_params`)
    parameters, which every rank holds in full and steps independently off a host-averaged gradient:
    those diverge the moment the DP reduce is wrong. Both classes are reported together so a step
    that silently stops converging identically across ranks shows up in one key.
    """
    from torch.distributed.tensor import DTensor

    bad, checked = [], 0
    for n, p in model.unified.named_parameters():
        t = p.detach()
        full = t.full_tensor() if isinstance(t, DTensor) else t
        ok, mx = _all_equal(full.contiguous(), group)
        checked += 1
        if not ok:
            bad.append({"param": n, "max_abs_diff_across_ranks": mx})
    return {"match": not bad, "checked": checked, "bad": bad[:6]}


# ------------------------------------------------------------------------------------------------------
# worker (one DP rank)
# ------------------------------------------------------------------------------------------------------


def worker(args) -> int:
    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    rank, dp = args.rank, args.dp
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    # PER-COMMUNICATOR channels (M4): no process-wide NCCL pin, an eight-CTA ceiling on the TP
    # group, which carries pik's byte transport and no NCCL arithmetic. Declaring it is what makes
    # `nccl_identity.effective_identity()` say `per_communicator` -- the environment is identical to
    # `unpinned` and the contract's trainer entry names the former.
    from isoexec.ops.collectives.nccl_channels import (
        declare_and_options,
    )

    declare_and_options(tp=1, dp=dp)  # DP-only lane: nothing to widen, but the identity is declared
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=dp,
        device_id=dev,
        timeout=timedelta(seconds=args.nccl_timeout_s),
    )
    group = dist.group.WORLD if dp > 1 else None
    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh("cuda", (dp,), mesh_dim_names=("dp",))
    t0 = time.time()
    from isoexec import api
    from isoexec.common import build_unified_model
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.fsdp2 import (
        fsdp2_trainer_op_table,
        placement_from_mesh,
        sequence_context,
        sync_weights,
    )
    from isoexec.runtimes.parallel import (
        shard,
        trivial_placement,
    )
    from isoexec.schema import PlacementSpec

    installs = install_trainer_kernels(args.ckpt)
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    weights = os.path.join(args.ckpt, "model.safetensors")
    out_dp = os.path.join(args.out, f"dp{dp}")
    res: dict = {"rank": rank, "dp": dp, "ok": False, "installs": {k: v for k, v in installs.items() if k != "env"}}
    table, routing_log = observed_table(fsdp2_trainer_op_table(cfg))
    mp_policy = None
    if args.reduce_dtype != "none":
        # backward-only: reduce_dtype types the FSDP2 gradient reduce-scatter buffer, nothing in the
        # forward (host `_check_mp_policy`). The forward must stay bitwise identical to reduce_dtype=none.
        from torch.distributed.fsdp import MixedPrecisionPolicy

        mp_policy = MixedPrecisionPolicy(
            reduce_dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[args.reduce_dtype]
        )
    model = api.build(
        cfg,
        host="fsdp2",
        # The mesh is the ground truth for both axes; `placement_from_mesh` is the host's own
        # derivation and carries the mesh on `host_groups`, so the two cannot disagree.
        placement=placement_from_mesh(mesh, leaves=PIK_LEAVES, leaf_dtype=LEAF_DTYPE),
        checkpoint=weights,
        device=dev,
        table=table,
        recompute=False,
        mp_policy=mp_policy,
    )
    res["fsdp_report"] = {k: v for k, v in model.fsdp_report.items() if k != "groups"}
    res["shard_report"] = {k: v for k, v in model.unified.shard_report.items() if k != "ignored_hf_keys"}
    res["fingerprint"] = model.fingerprint
    n_params = sum(1 for _ in model.unified.parameters())
    res["params"] = {
        "tensors": n_params,
        "trainable": len(trainable(model)),
        "local_numel": sum(_local(p).numel() for p in model.unified.parameters()),
    }
    build_buffer_report = model.buffer_report  # broadcast_buffers() rebinds this; keep the build one
    res["buffer_report"] = build_buffer_report
    e_after_build = buffers_cross_rank(model, group)
    _log(f"built: fsdp={res['fsdp_report']} params={res['params']} ({time.time() - t0:.1f}s)", rank)

    trA = os.path.join(args.ckpt, "traces", "batchA_trainer_score")
    batch = load_batch(trA, dev)

    # ---- (a) trainer_score bitwise + cross-rank; trainer_fwd == score
    stagedA, outA, infoA = traced_forward(model, batch, grad=False, group=group)
    routing_log.clear()
    if rank == 0:
        write_trace(stagedA, batch, os.path.join(out_dp, "traces", "batchA_trainer_score"), "trainer_score", infoA)
    stagedF, outF, infoF = traced_forward(model, batch, grad=True, group=group)
    routing_log.clear()
    fwd_eq = compare_staged(stagedF, stagedA)
    if rank == 0:
        write_trace(stagedF, batch, os.path.join(out_dp, "traces", "batchA_trainer_fwd"), "trainer_fwd", infoF)
    # a backward on the plain (non-recompute) forward: the grad reference for (b)
    lossF = -(outF.token_logprobs * batch["mask"]).sum() / batch["mask"].sum()
    lossF.backward()
    torch.cuda.synchronize()
    grads_plain = {n: _local(p.grad).detach().clone() for n, p in trainable(model) if p.grad is not None}
    gcF = grad_check(model)
    for _, p in model.unified.named_parameters():
        p.grad = None
    res["a"] = {
        "PASS": infoA["cross_rank"]["match"] and fwd_eq["match"],
        "cross_rank": infoA["cross_rank"],
        "fwd_eq_score": fwd_eq,
        "wall_s": infoA["wall_s"],
        "aux_keys": infoA["aux_keys"],
        "plain_backward": {
            "loss": float(lossF.detach()),
            "grad_check": {k: (v if isinstance(v, int) else len(v)) for k, v in gcF.items()},
        },
    }
    _log(
        f"(a) cross-rank={infoA['cross_rank']['match']} fwd==score={fwd_eq['match']} first={fwd_eq['first_divergence']!r} loss={float(lossF.detach()):.6f} grads missing={len(gcF['missing_grad'])}",
        rank,
    )

    # ---- (d) explicit unshard -> sync -> bytewise == direct load; reshard; forward still bitwise
    direct = shard(
        build_unified_model(cfg, fsdp2_trainer_op_table(cfg)),
        trivial_placement(side="trainer", leaves=PIK_LEAVES, leaf_dtype=LEAF_DTYPE),
        device=dev,
        weights=weights,
    )
    direct_params = dict(direct.named_parameters())
    synced = sync_weights(
        model, dst_placement_spec=PlacementSpec(1, 1, 1, PIK_LEAVES, LEAF_DTYPE, side="engine", etp=1), dst_rank=0
    )
    names = [n for n, _ in synced]
    bad = [
        n
        for n, t in synced
        if n not in direct_params
        or t.dtype != direct_params[n].dtype
        or tuple(t.shape) != tuple(direct_params[n].shape)
        or not torch.equal(t.contiguous().view(torch.uint8), direct_params[n].detach().contiguous().view(torch.uint8))
    ]
    missing = sorted(set(direct_params) - set(names))
    from torch.distributed.tensor import DTensor

    resharded = all(
        isinstance(p, DTensor) for n, p in model.unified.named_parameters() if n not in model.replicated_params
    )
    stagedD, _, infoD = traced_forward(model, batch, grad=False, group=group)
    routing_log.clear()
    post = compare_staged(stagedD, stagedA)
    d_local = not bad and not missing and len(names) == len(direct_params) and resharded and post["match"]
    res["d"] = {
        "PASS": _all_true(d_local, group),
        "local_match": d_local,
        "synced_tensors": len(names),
        "direct_tensors": len(direct_params),
        "mismatch": bad[:8],
        "missing": missing[:8],
        "resharded_to_dtensor": resharded,
        "forward_after_reshard_eq_a": post,
    }
    _log(
        f"(d) sync {len(names)}/{len(direct_params)} tensors bytewise; mismatch={bad[:3]} missing={missing[:3]} resharded={resharded} post-forward=={post['match']}",
        rank,
    )
    del direct, direct_params, synced

    # ---- (e) buffers: FSDP2 neither shards nor reduces them, so the host broadcasts them from rank 0
    e_after_sync = buffers_cross_rank(model, group)
    e_teeth = buffer_broadcast_teeth(model, group, rank, dev)
    e_local = e_after_build["match"] and e_after_sync["match"] and e_teeth["PASS"]
    res["e"] = {
        "PASS": _all_true(e_local, group),
        "local": e_local,
        "buffer_report_at_build": build_buffer_report,
        "after_build": e_after_build,
        "after_sync_round_trip": e_after_sync,
        "broadcast_teeth": e_teeth,
    }
    _log(
        f"(e) buffers: model has {build_buffer_report['n_buffers']} registered buffer(s); "
        f"after build={e_after_build['match']} after sync={e_after_sync['match']} "
        f"probe teeth={e_teeth['PASS']} (differed before broadcast={e_teeth['differed_before_broadcast']}, "
        f"value after={e_teeth['value_after']})",
        rank,
    )

    # ---- (b) recompute: forward bits unchanged, trainer_recompute on re-entry, grads vs plain
    model.recompute = True
    model.recompute_span = args.recompute_span
    stagedR, outR, infoR = traced_forward(model, batch, grad=True, group=group)
    routing_log.clear()
    fwd_log = list(model.recompute_log)
    lossR = -(outR.token_logprobs * batch["mask"]).sum() / batch["mask"].sum()
    lossR.backward()
    torch.cuda.synchronize()
    full_log = list(model.recompute_log)
    n_spans = math.ceil(len(list(model.layers)) / model.recompute_span)
    gcR = grad_check(model)
    grads_rec = {n: _local(p.grad).detach() for n, p in trainable(model) if p.grad is not None}
    g_bitwise = sum(1 for n in grads_plain if n in grads_rec and torch.equal(grads_plain[n], grads_rec[n]))
    worst = 0.0
    for n in grads_plain:
        if n in grads_rec:
            # FSDP2 shards unevenly, so a rank's LOCAL shard of a small parameter can be empty;
            # `.max()` on an empty tensor raises. An empty shard carries no disagreement.
            if grads_plain[n].numel() == 0 or grads_rec[n].numel() == 0:
                continue
            d = float((grads_plain[n].float() - grads_rec[n].float()).abs().max())
            s = float(grads_plain[n].float().abs().max()) + 1e-12
            worst = max(worst, d / s)
    for _, p in model.unified.named_parameters():
        p.grad = None
    fwdR_eq = compare_staged(stagedR, stagedA)
    reentry_ok = (
        fwd_log == ["trainer_fwd"] * n_spans
        and full_log == ["trainer_fwd"] * n_spans + ["trainer_recompute"] * n_spans
        and model.fingerprint_checks == n_spans
    )
    b_local = (
        fwdR_eq["match"]
        and reentry_ok
        and infoR["cross_rank"]["match"]
        and not gcR["missing_grad"]
        and not gcR["nonfinite"]
        and float(lossR.detach()) == float(lossF.detach())
    )
    res["b"] = {
        "PASS": _all_true(b_local, group),
        "local": b_local,
        "forward_eq_a": fwdR_eq,
        "cross_rank": infoR["cross_rank"],
        "recompute_log_forward": fwd_log,
        "recompute_log_after_backward": full_log,
        "n_spans": n_spans,
        "fingerprint_checks": model.fingerprint_checks,
        "loss_recompute": float(lossR.detach()),
        "loss_plain": float(lossF.detach()),
        "grads_vs_plain": {"compared": len(grads_plain), "bitwise_equal": g_bitwise, "worst_rel_max_abs_diff": worst},
        "grad_check": {k: (v if isinstance(v, int) else len(v)) for k, v in gcR.items()},
    }
    _log(
        f"(b) forward==a: {fwdR_eq['match']} reentry_ok={reentry_ok} log={full_log} fp_checks={model.fingerprint_checks} grads bitwise {g_bitwise}/{len(grads_plain)} worst_rel={worst:.3g}",
        rank,
    )
    model.recompute = False
    del grads_plain, grads_rec

    # ---- (c) 3 AdamW steps at DP with rank-specific masks; step 2 adversarial (strict expert subset)
    adv = find_adversarial_batch(model, cfg, routing_log, dev, args.seed)
    if adv is None:
        _log("(c) no adversarial batch found (every tiny batch used every expert) -- refusing to claim A42", rank)
    opt = torch.optim.AdamW([p for _, p in trainable(model)], lr=args.lr, weight_decay=0.0)
    steps = []
    c_ok = adv is not None
    for step in range(args.steps):
        use_adv = adv is not None and step == 1
        b = adv if use_adv else batch
        mask = b["mask"].clone()
        if not use_adv and dp > 1:
            keep = (torch.arange(mask.numel(), device=dev) % dp) == rank
            mask = mask * keep.to(mask.dtype)
        before = param_shas(model)
        opt.zero_grad(set_to_none=True)
        routing_log.clear()
        seq = sequence_context(model, b["ids"], b["cu"])
        out = model(b["ids"], seq, b["targets"], 1.0, grad=True)
        loss = -(out.token_logprobs * mask).sum() / mask.sum().clamp(min=1.0)
        loss.backward()
        torch.cuda.synchronize()
        gc = grad_check(model)
        idle_grads = {}
        if use_adv:
            for row, idle in adv["idle_experts"].items():
                for e in idle:
                    for role in ("gate", "up", "down"):
                        n = f"lm.layers.{row}.mlp.experts.{e}.{role}"
                        g = dict(trainable(model))[n].grad
                        idle_grads[n] = (
                            None if g is None else ("zero" if not bool((_local(g) != 0).any()) else "nonzero")
                        )
        opt.step()
        torch.cuda.synchronize()
        after = param_shas(model)
        changed = sum(1 for n in before if before[n] != after[n])
        # replicated (host-averaged) params must agree across ranks after the step
        rep_ok = all(_all_equal(p.detach(), group)[0] for p in model.replicated_params.values())
        # ... and so must EVERY parameter's full (unsharded) value: the step must converge identically
        # on every DP rank whatever `reduce_dtype` the gradient reduce-scatter ran in.
        params_xr = params_cross_rank(model, group)
        loss_finite = bool(torch.isfinite(loss).item())
        ok = (
            loss_finite
            and not gc["missing_grad"]
            and not gc["nonfinite"]
            and changed > 0
            and rep_ok
            and params_xr["match"]
        )
        if use_adv:
            ok = ok and all(v is not None for v in idle_grads.values())
        c_ok = c_ok and ok
        steps.append(
            {
                "step": step,
                "batch": "adversarial" if use_adv else "A",
                "T": int(b["T"]),
                "mask_tokens": int(mask.sum()),
                "loss": float(loss.detach()),
                "loss_finite": loss_finite,
                "grad_check": {k: (v if isinstance(v, int) else v[:6]) for k, v in gc.items()},
                "params_changed": changed,
                "params_total": len(before),
                "replicated_identical_across_ranks": rep_ok,
                "params_identical_across_ranks": params_xr,
                "idle_expert_grads": idle_grads,
                "ok": ok,
            }
        )
        _log(
            f"(c) step {step} [{steps[-1]['batch']}] loss={float(loss.detach()):.6f} missing={len(gc['missing_grad'])} nonfinite={len(gc['nonfinite'])} allzero_local={len(gc['all_zero_local'])} changed={changed}/{len(before)} idle={idle_grads if use_adv else '-'}",
            rank,
        )
    res["c"] = {
        "PASS": _all_true(c_ok, group),
        "local": c_ok,
        "reduce_dtype": args.reduce_dtype,
        "adversarial": None if adv is None else {k: adv[k] for k in ("attempt", "cu_l", "used", "idle_experts")},
        "steps": steps,
        "lr": args.lr,
    }
    res["footprint_mib"] = {
        "torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20,
        "torch_peak_reserved": torch.cuda.max_memory_reserved() >> 20,
    }
    res["wall_s"] = round(time.time() - t0, 1)
    res["ok"] = True
    json.dump(res, open(os.path.join(out_dp, f"worker_rank{rank}.json"), "w"), indent=1, default=str)
    if group is not None:
        dist.barrier(group=group)
    dist.destroy_process_group()
    _log(f"done: peak {res['footprint_mib']} wall {res['wall_s']}s", rank)
    return 0


# ------------------------------------------------------------------------------------------------------
# (f) the 2-D mesh lane: DP x TP, the finalize/clip protocol commit 3 added
# ------------------------------------------------------------------------------------------------------
#
# WHY IT IS ITS OWN LANE. Everything above runs on a ("dp",) mesh, where `shard()` plans at TP=1 and
# the host's finalize-side protocol is the identity. `--tp N` builds the ("dp", "tp") mesh instead
# and exercises the two methods that only exist at TP>1:
#
#   `finalize_grads()`  -- the SUM over the TP group of the per-unit replicated gammas' gradients.
#                          Each rank's backward produced its OWN HEADS' share; without this they are
#                          partials, and the ranks step apart.
#   `clip_grad_norm_()` -- the host's own, because torch's counts the FSDP2-ignored dense parameters
#                          `dp*tp` times and a TP-replicated DTensor `tp` times, and both inflate the
#                          norm, which scales every gradient down by a factor nothing reports.
#
# What it asserts, all bitwise, none of it a tolerance:
#   * the token logprobs are identical on EVERY rank (the forward is replicated across TP and this
#     lane gives every DP rank the same batch);
#   * after `finalize_grads()`, every `sum_over_tp` gradient and every `dim is None` (TP-replicated)
#     gradient is byte-identical across the TP ranks -- the SUM's own receipt;
#   * the norm `clip_grad_norm_` returns is byte-identical on all `dp*tp` ranks, so the clip
#     coefficient, and therefore the step, is the same number everywhere;
#   * after one AdamW step, every replicated parameter is byte-identical across the TP ranks.
# The driver additionally compares the LOSS across the `--tps` points: the forward is bitwise
# invariant to TP by M4's claim, so tp=1 and tp=2 must return the same float64 bits.


def tp_worker(args) -> int:
    """One rank of the ``--tp N`` mode: global rank r on the ``(dp, tp)`` mesh."""
    from isoexec.runtimes.eager.host import apply_trainer_env

    apply_trainer_env(args.ckpt)
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    rank, dp, tp = args.rank, args.dp, args.tp
    world = dp * tp
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank,
        world_size=world,
        device_id=dev,
        timeout=timedelta(seconds=args.nccl_timeout_s),
    )
    from torch.distributed.device_mesh import init_device_mesh

    from isoexec.ops.collectives.nccl_channels import (
        declare_and_options,
    )

    # The TP dim of the mesh takes the eight-CTA ceiling through `backend_override`; the DP dim keeps
    # torch's default, because FSDP2's reduce-scatter on it is not ours to choose channels for.
    opts = declare_and_options(tp=tp, dp=dp)
    mesh = init_device_mesh(
        "cuda",
        (dp, tp),
        mesh_dim_names=("dp", "tp"),
        **({"backend_override": {"tp": opts}} if opts is not None else {}),
    )
    tp_group = mesh["tp"].get_group() if tp > 1 else None
    out_tp = os.path.join(args.out, f"dp{dp}tp{tp}")
    os.makedirs(out_tp, exist_ok=True)
    res: dict = {"rank": rank, "dp": dp, "tp": tp, "ok": False}

    from isoexec import api
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.ops.collectives.pik_tp_invariant import (
        _disable_pik_p2p,
    )
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.fsdp2 import (
        fsdp2_trainer_op_table,
        placement_from_mesh,
        sequence_context,
    )

    install_trainer_kernels(args.ckpt)
    if tp > 1:
        _disable_pik_p2p()  # shared node: NCCL transport, pik still owns the reduction tree
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    weights = os.path.join(args.ckpt, "model.safetensors")
    t0 = time.time()
    model = api.build(
        cfg,
        host="fsdp2",
        placement=placement_from_mesh(mesh, leaves=PIK_LEAVES, leaf_dtype=LEAF_DTYPE),
        checkpoint=weights,
        device=dev,
        table=fsdp2_trainer_op_table(cfg),
        recompute=False,
    )
    res["shard_report"] = {k: v for k, v in model.unified.shard_report.items() if k != "ignored_hf_keys"}
    res["fsdp_report"] = {k: v for k, v in model.fsdp_report.items() if k != "groups"}
    _log(f"built dp={dp} tp={tp}: {res['fsdp_report']} ({time.time() - t0:.1f}s)", rank)

    batch = load_batch(os.path.join(args.ckpt, "traces", "batchA_trainer_score"), dev)
    seq = sequence_context(model, batch["ids"], batch["cu"])
    with torch.set_grad_enabled(True):
        out = model(batch["ids"], seq, batch["targets"], 1.0, grad=True)
        loss = -(out.token_logprobs * batch["mask"]).sum() / batch["mask"].sum()
    lp_ok, lp_max = _all_equal(out.token_logprobs.detach().contiguous(), dist.group.WORLD if world > 1 else None)
    res["loss"] = float(loss.detach())
    res["logprobs_rank_bitwise"] = {"identical": lp_ok, "max_abs_diff": lp_max}
    loss.backward()
    torch.cuda.synchronize()

    res["grad_check"] = grad_check(model)
    res["finalize"] = model.finalize_grads()

    # every REPLICATED gradient must now be byte-identical across the TP ranks
    plan = model.unified.shard_plan
    bad, checked, worst = [], 0, 0.0
    n_sum = 0
    for name, p in model.unified.named_parameters():
        if p.grad is None:
            continue
        spec = plan[name]
        if spec.dim is not None:
            continue  # a genuinely sharded parameter holds different bytes per rank by design
        if spec.axis.reduce == "sum_over_tp":
            n_sum += 1
        checked += 1
        ok, mx = _all_equal(_local(p.grad).detach().contiguous(), tp_group)
        if not ok:
            bad.append({"param": name, "reduce": spec.axis.reduce, "max_abs_diff": mx})
            worst = max(worst, mx)
    res["replicated_grads_cross_tp"] = {
        "identical": not bad,
        "checked": checked,
        "sum_over_tp": n_sum,
        "bad": bad[:6],
        "max_abs_diff": worst,
    }

    total = model.clip_grad_norm_(1.0)
    res["clip"] = dict(model.clip_report)
    nv = torch.tensor([float(total)], device=dev, dtype=torch.float64)
    parts = [torch.empty_like(nv) for _ in range(world)]
    dist.all_gather(parts, nv)
    res["clip_norm_rank_identical"] = all(float(x) == float(total) for x in parts)
    res["clip_norm"] = float(total)

    opt = torch.optim.AdamW([p for _, p in trainable(model)], lr=args.lr)
    opt.step()
    for _, p in model.unified.named_parameters():
        p.grad = None
    torch.cuda.synchronize()

    rep_bad = []
    for name, p in model.unified.named_parameters():
        if plan[name].dim is not None:
            continue
        ok, mx = _all_equal(_local(p).detach().contiguous(), tp_group)
        if not ok:
            rep_bad.append({"param": name, "max_abs_diff": mx})
    res["post_step_replicated_params_cross_tp"] = {"identical": not rep_bad, "bad": rep_bad[:6]}

    res["ok"] = (
        res["logprobs_rank_bitwise"]["identical"]
        and not res["grad_check"]["missing_grad"]
        and not res["grad_check"]["nonfinite"]
        and res["replicated_grads_cross_tp"]["identical"]
        and res["clip_norm_rank_identical"]
        and res["post_step_replicated_params_cross_tp"]["identical"]
        and math.isfinite(res["loss"])
    )
    with open(os.path.join(out_tp, f"worker_rank{rank}.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    _log(
        f"r{rank} dp{dp}tp{tp}: loss={res['loss']:.6f} lp_bitwise={lp_ok} "
        f"sum_over_tp={res['finalize']['sum_over_tp_params']} "
        f"replicated_grads_cross_tp={res['replicated_grads_cross_tp']['identical']} "
        f"(checked {checked}) clip_norm={res['clip_norm']:.9g} "
        f"norm_rank_identical={res['clip_norm_rank_identical']} ok={res['ok']}",
        rank,
    )
    dist.barrier()
    dist.destroy_process_group()
    return 0 if res["ok"] else 1


def tp_driver(args) -> int:
    """``--tp``: one process per (dp, tp) rank; ranks are ordered dp-major, matching the mesh."""
    os.makedirs(args.out, exist_ok=True)
    gpus = _visible_gpus()
    report: dict = {"ckpt": args.ckpt, "lanes": {}, "verdict": {}}
    t0 = time.time()
    losses: dict[str, float] = {}
    for tp in (int(x) for x in args.tps.split(",")):
        world = args.dp * tp
        if len(gpus) < world:
            _log(f"REFUSAL: dp={args.dp} x tp={tp} needs {world} GPUs, {len(gpus)} visible")
            return 2
        port = _free_port()
        out_tp = os.path.join(args.out, f"dp{args.dp}tp{tp}")
        os.makedirs(out_tp, exist_ok=True)
        procs = []
        for r in range(world):
            env = dict(os.environ)
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": str(gpus[r]),
                    "RANK": str(r),
                    "WORLD_SIZE": str(world),
                    "MASTER_ADDR": "127.0.0.1",
                    "MASTER_PORT": str(port),
                }
            )
            log = open(os.path.join(out_tp, f"worker_rank{r}.log"), "w")
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--tp-worker",
                "--dp",
                str(args.dp),
                "--tp",
                str(tp),
                "--rank",
                str(r),
                "--ckpt",
                args.ckpt,
                "--out",
                args.out,
                "--nccl-timeout-s",
                str(args.nccl_timeout_s),
                "--lr",
                str(args.lr),
                "--seed",
                str(args.seed),
            ]
            procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        codes = []
        for p, log in procs:
            try:
                codes.append(p.wait(timeout=args.worker_timeout_s))
            except subprocess.TimeoutExpired:
                p.kill()
                codes.append(-9)
            log.close()
        rows = []
        for r in range(world):
            path = os.path.join(out_tp, f"worker_rank{r}.json")
            rows.append(
                json.load(open(path))
                if os.path.exists(path)
                else {
                    "rank": r,
                    "ok": False,
                    "error": "no worker json",
                    "log_tail": open(os.path.join(out_tp, f"worker_rank{r}.log")).read()[-2500:],
                }
            )
        tag = f"dp{args.dp}tp{tp}"
        report["lanes"][tag] = rows
        ok = all(r.get("ok") for r in rows)
        report["verdict"][f"f_{tag}_workers_ok"] = ok
        if rows and rows[0].get("loss") is not None:
            losses[tag] = rows[0]["loss"]
        _log(f"(f) {tag}: workers ok={ok} codes={codes} loss={rows[0].get('loss')}")
    if len(losses) > 1:
        vals = set(losses.values())
        report["losses"] = losses
        report["verdict"]["f_loss_bitwise_across_tp"] = len(vals) == 1
        _log(f"(f) loss across TP points: {losses} -> bitwise equal={len(vals) == 1}")
    report["GATE"] = "PASS" if all(report["verdict"].values()) else "FAIL"
    report["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "gate_tp.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    _log(f"RESULT: {report['GATE']} {report['verdict']}; wall {report['wall_s']}s")
    return 0 if report["GATE"] == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dps", default="1,2")
    ap.add_argument("--m2-traces", default="/mnt/local_store/isoexec-results/m2_moe")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20260903)
    ap.add_argument("--recompute-span", type=int, default=1)
    ap.add_argument(
        "--reduce-dtype",
        default="none",
        choices=("none", "fp32", "bf16"),
        help="MixedPrecisionPolicy.reduce_dtype for the FSDP2 gradient reduce-scatter (backward only)",
    )
    ap.add_argument("--worker-timeout-s", type=int, default=1500)
    ap.add_argument("--nccl-timeout-s", type=int, default=180)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--dp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="(f) tensor-parallel degree of the (dp, tp) mesh lane")
    ap.add_argument("--tps", default="1,2", help="(f) the TP points the --tp driver runs, dp fixed by --dp")
    ap.add_argument("--tp-lane", action="store_true", help="run ONLY (f), the (dp, tp) mesh lane")
    ap.add_argument("--tp-worker", action="store_true", help="(internal) one rank of the (f) lane")
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    if args.tp_worker:
        try:
            return tp_worker(args)
        except Exception as e:  # noqa: BLE001 -- a worker failure must be visible in its json
            import traceback

            traceback.print_exc()
            out_tp = os.path.join(args.out, f"dp{args.dp}tp{args.tp}")
            os.makedirs(out_tp, exist_ok=True)
            json.dump(
                {
                    "rank": args.rank,
                    "dp": args.dp,
                    "tp": args.tp,
                    "ok": False,
                    "error": f"{type(e).__name__}: {str(e)[:2000]}",
                },
                open(os.path.join(out_tp, f"worker_rank{args.rank}.json"), "w"),
                indent=1,
            )
            return 1
    if args.tp_lane:
        return tp_driver(args)
    if args.worker:
        try:
            return worker(args)
        except Exception as e:  # noqa: BLE001 -- a worker failure must be visible in its json, not only its log
            import traceback

            traceback.print_exc()
            out_dp = os.path.join(args.out, f"dp{args.dp}")
            os.makedirs(out_dp, exist_ok=True)
            json.dump(
                {"rank": args.rank, "dp": args.dp, "ok": False, "error": f"{type(e).__name__}: {str(e)[:2000]}"},
                open(os.path.join(out_dp, f"worker_rank{args.rank}.json"), "w"),
                indent=1,
            )
            return 1
    return driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
