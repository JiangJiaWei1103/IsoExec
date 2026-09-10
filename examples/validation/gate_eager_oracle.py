#!/usr/bin/env python
"""Eager oracle gate: the unified model (eager host, trainer kernels) vs the M0 Megatron oracle, BITWISE.

Builds the unified model from the tiny checkpoint's ``model.safetensors`` through the eager host
(TP=1, the production trainer flag set, the trainer's kernels bound explicitly), replays the oracle's
batch A / batch B inputs, records the same stage entry names with the same ``oracle_trace`` helpers,
and compares sha256 stage by stage:

    embedding -> layer<i>.input_layernorm -> layer<i>.self_attention -> layer<i>.pre_mlp_layernorm
    -> layer<i>.mlp -> layer<i> -> ... -> final_norm -> model_output -> logits_fp32 -> token_logprobs

Then: batch B (and the core_model's own batch invariance A vs B), trainer_fwd mode (grad enabled) vs
trainer_score bitwise, the loaded weights bytewise against ``megatron_state_dict.pt`` through the
mcore name map, and two binding diagnostics (explicit ``bi.matmul_persistent`` vs the global aten
override; fused vs per-logical-tensor projection GEMMs). Nothing here loosens a comparison: a red
stage is reported with its max|delta| and the run exits non-zero.

Run (one GPU, alongside the production job -- keep the footprint small):
    source /mnt/local_store/isoexec-bringup/env.sh
    CUDA_VISIBLE_DEVICES=$(pick_gpu) $PY examples/validation/gate_eager_oracle.py \\
        --ckpt /mnt/local_store/isoexec-fixtures/tiny_qwen35_moe --out /mnt/local_store/isoexec-results/m2_moe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from isoexec.common.stack import positions_for_packed

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _log(msg: str) -> None:
    print(f"[gate-eager-oracle] {msg}", flush=True)


def wait_for_gpu(min_free_mib: int, wait_s: int) -> None:
    import torch

    deadline = time.time() + wait_s
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >> 20 >= min_free_mib or time.time() > deadline:
            _log(f"GPU free={free >> 20} MiB of {total >> 20} MiB (wanted {min_free_mib})")
            return
        time.sleep(5)


# ------------------------------------------------------------------------------------------------------
# mcore name map for the weight cross-check (the bridge's packing, inverted onto logical tensors)
# ------------------------------------------------------------------------------------------------------


def mcore_state_from_logical(model, cfg) -> dict:
    """Rebuild the Megatron GPTModel state_dict tensors (bf16 storage) from the logical parameters."""
    import torch

    from isoexec.schema import GDN, Attn, decoder_rows

    P = {n: p.detach() for n, p in model.named_parameters()}
    out = {
        "embedding.word_embeddings.weight": P["lm.embed.weight"],
        "decoder.final_layernorm.weight": P["lm.final_norm.weight"],
    }
    if "lm.head.weight" in P:
        out["output_layer.weight"] = P["lm.head.weight"]
    for i, (m, ml) in enumerate(decoder_rows(cfg)):
        ns, mc = f"lm.layers.{i}", f"decoder.layers.{i}"
        out[f"{mc}.input_layernorm.weight"] = P[f"{ns}.pre_attn_norm.weight"]
        out[f"{mc}.pre_mlp_layernorm.weight"] = P[f"{ns}.pre_mlp_norm.weight"]
        if isinstance(m, GDN):
            g = f"{ns}.mixer."
            out[f"{mc}.self_attention.in_proj.weight"] = torch.cat(
                [P[g + "q"], P[g + "k"], P[g + "v"], P[g + "z"], P[g + "beta"], P[g + "alpha"]], 0
            )
            out[f"{mc}.self_attention.conv1d.weight"] = P[g + "conv_w"]
            out[f"{mc}.self_attention.A_log"] = P[g + "A_log"]
            out[f"{mc}.self_attention.dt_bias"] = P[g + "dt_bias"]
            out[f"{mc}.self_attention.out_norm.weight"] = P[g + "out_norm"]
            out[f"{mc}.self_attention.out_proj.weight"] = P[g + "o"]
        elif isinstance(m, Attn):
            g = f"{ns}.mixer."
            ng, npg, hd = m.num_kv_heads, m.num_q_heads // m.num_kv_heads, m.head_dim
            H = cfg.hidden
            q = P[g + "q"].view(ng, npg * hd, H)
            gate = P[g + "gate"].view(ng, npg * hd, H)
            k = P[g + "k"].view(ng, hd, H)
            v = P[g + "v"].view(ng, hd, H)
            out[f"{mc}.self_attention.linear_qkv.weight"] = torch.cat([q, gate, k, v], dim=1).reshape(-1, H)
            out[f"{mc}.self_attention.linear_proj.weight"] = P[g + "o"]
            out[f"{mc}.self_attention.q_layernorm.weight"] = P[g + "q_norm"]
            out[f"{mc}.self_attention.k_layernorm.weight"] = P[g + "k_norm"]
        if ml.is_moe:
            out[f"{mc}.mlp.router.weight"] = P[f"{ns}.mlp.router.weight"].to(torch.bfloat16)
            for e in range(ml.num_experts):
                ex = f"{ns}.mlp.experts.{e}."
                out[f"{mc}.mlp.experts.local_experts.{e}.linear_fc1.weight"] = torch.cat(
                    [P[ex + "gate"], P[ex + "up"]], 0
                )
                out[f"{mc}.mlp.experts.local_experts.{e}.linear_fc2.weight"] = P[ex + "down"]
            if ml.shared_intermediate:
                s = f"{ns}.mlp.shared."
                out[f"{mc}.mlp.shared_experts.linear_fc1.weight"] = torch.cat([P[s + "gate"], P[s + "up"]], 0)
                out[f"{mc}.mlp.shared_experts.linear_fc2.weight"] = P[s + "down"]
                out[f"{mc}.mlp.shared_experts.gate_weight"] = P[s + "expert_gate"]
        else:
            d = f"{ns}.mlp."
            out[f"{mc}.mlp.linear_fc1.weight"] = torch.cat([P[d + "gate"], P[d + "up"]], 0)
            out[f"{mc}.mlp.linear_fc2.weight"] = P[d + "down"]
    return out


def weight_crosscheck(model, cfg, mcore_sd_path: str) -> dict:
    import torch

    from isoexec.debug.oracle_trace import tensor_sha256

    ref = torch.load(mcore_sd_path, map_location="cpu")
    mine = mcore_state_from_logical(model, cfg)
    res = {
        "compared": 0,
        "equal": 0,
        "differ": [],
        "missing_in_mine": sorted(set(ref) - set(mine)),
        "extra_in_mine": sorted(set(mine) - set(ref)),
    }
    for k in sorted(set(ref) & set(mine)):
        a, b = ref[k].contiguous(), mine[k].detach().cpu().contiguous()
        res["compared"] += 1
        if a.shape == b.shape and a.dtype == b.dtype and tensor_sha256(a) == tensor_sha256(b):
            res["equal"] += 1
        else:
            d = (a.float() - b.float()).abs().max().item() if a.shape == b.shape else None
            res["differ"].append(
                {
                    "name": k,
                    "ref": [list(a.shape), str(a.dtype)],
                    "mine": [list(b.shape), str(b.dtype)],
                    "max_abs_diff": d,
                }
            )
    res["match"] = not res["differ"] and not res["missing_in_mine"]
    return res


# ------------------------------------------------------------------------------------------------------
# one traced forward
# ------------------------------------------------------------------------------------------------------


def roll_targets(target, cu_seqlens):
    """``rolled[t] = target[cu[s] + (off + 1) % len_s]`` for token t at offset ``off`` of sequence s."""
    import torch

    cu = cu_seqlens.to(torch.long)
    T = int(cu[-1])
    pos = torch.arange(T, device=target.device)
    seq_idx = torch.searchsorted(cu[1:], pos, right=True)
    off = pos - cu[seq_idx]
    lens = cu[1:] - cu[:-1]
    nxt = torch.remainder(off + 1, lens[seq_idx])
    return target[cu[seq_idx] + nxt]


def traced_forward(model, oracle_dir: str, out_dir: str, *, grad: bool, mode: str):
    """Replay the oracle batch in ``oracle_dir``; write my trace to ``out_dir`` with the same names."""
    import torch

    from isoexec.common import make_sequence_context
    from isoexec.debug.oracle_trace import (
        OracleRecorder,
        load_index,
        load_tensor,
    )

    idx = load_index(oracle_dir)
    dev = next(model.parameters()).device
    ids = load_tensor(oracle_dir, "packed_input_ids_flat").to(dev)
    positions = load_tensor(oracle_dir, "positions").to(dev)
    cu = load_tensor(oracle_dir, "cu_seqlens").to(dev)
    # the trainer's chain rolls the packed target ids within each sequence (next token, wrapping at
    # the sequence end -- model_utils.from_parallel_logits_to_logprobs_packed_sequences):
    raw_targets = load_tensor(oracle_dir, "packed_targets")[0].to(dev)
    targets = roll_targets(raw_targets, cu)
    seq_ids = idx["meta"]["seq_ids"]
    cu_l = cu.tolist()
    rec = OracleRecorder(out_dir)
    rec.set_seq_layout(cu_l, 0, seq_ids)
    rec.meta.update(
        {"seq_ids": seq_ids, "lengths": idx["meta"]["lengths"], "cu_seqlens": cu_l, "mode": mode, "grad": grad}
    )
    seq = make_sequence_context(positions, cu, max_q=int((cu[1:] - cu[:-1]).max()))
    # my positions_fn must reproduce the oracle's per-sequence positions
    my_pos = positions_for_packed(model.positions_fn, ids, cu)
    rec.add("positions", my_pos, note="positions_fn(packed token IDs)", slices=True)
    rec.add("packed_input_ids_flat", ids, slices=True)

    def sbh(t):  # mcore [s, b, h] layout for the per-stage entries (b == 1)
        return t.reshape(t.shape[0], 1, -1)

    layer_names = {}
    for li, layer in enumerate(model.lm.layers):

        def trace(name, t, li=li):
            key = {
                "attn.pre_norm": "input_layernorm",
                "attn.sublayer": "self_attention",
                "mlp.pre_norm": "pre_mlp_layernorm",
                "mlp.sublayer": "mlp",
            }.get(name)
            full = f"layer{li}" if name == "out" else f"layer{li}.{key}"
            rec.add(full, sbh(t), slices=True)

        layer.trace = trace
        layer_names[li] = layer.ns
    model.train(grad)
    for p in model.parameters():
        p.requires_grad_(grad)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.set_grad_enabled(grad):
        h = model.embed_input_ids(ids)
        rec.add("embedding", sbh(h), slices=True)
        out = model.forward(h, seq, aux={})
        rec.add("final_norm", sbh(out.hidden), slices=True)
        head = model.head_output(out.hidden)
        rec.add("model_output", head.reshape(1, *head.shape), slices=False)
        logits = head.to(torch.float32)
        rec.add("logits_fp32", logits, note="model logits upcast to fp32 [T, V]", slices=True)
        lp = model.compute_logprobs(logits, targets, 1.0)
    torch.cuda.synchronize()
    wall = time.time() - t0
    for layer in model.lm.layers:
        layer.trace = None
    rec.add("token_logprobs_packed", lp.detach(), note="rowinv chain on the packed batch [T]")
    for k, sid in enumerate(seq_ids):
        n = cu_l[k + 1] - cu_l[k]
        rec.add(
            f"token_logprobs.seq{sid}", lp.detach()[cu_l[k] : cu_l[k] + n - 1], note="logprob of token t+1 given <=t"
        )
    info = {"wall_s": round(wall, 3), "aux_keys": sorted(out.aux)}
    if grad:
        try:
            lp.sum().backward()
            torch.cuda.synchronize()
            grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
            info["backward"] = {
                "ok": True,
                "params_with_grad": len(grads),
                "params_total": sum(1 for _ in model.parameters()),
            }
        except Exception as e:  # noqa: BLE001 -- smoke test, recorded not hidden
            info["backward"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        for p in model.parameters():
            p.grad = None
            p.requires_grad_(False)
    rec.write({"pass": mode, **info})
    return rec, info


STAGE_KEYS = ("embedding",) + tuple(
    f"layer{i}.{s}" for i in range(64) for s in ("input_layernorm", "self_attention", "pre_mlp_layernorm", "mlp", "")
)


def compare_against_oracle(mine_dir: str, oracle_dir: str, num_layers: int) -> dict:
    """Stage-by-stage sha256 comparison + max|delta| for every red stage (never a tolerance)."""
    import torch

    from isoexec.debug.oracle_trace import load_index

    ia, ib = load_index(mine_dir), load_index(oracle_dir)
    keys = ["positions", "packed_input_ids_flat", "embedding"]
    for i in range(num_layers):
        keys += [
            f"layer{i}.input_layernorm",
            f"layer{i}.self_attention",
            f"layer{i}.pre_mlp_layernorm",
            f"layer{i}.mlp",
            f"layer{i}",
        ]
    keys += ["final_norm", "model_output", "logits_fp32"]
    keys += [k for k in ib["order"] if k.startswith("token_logprobs.seq")]
    table = []
    first = None
    for k in keys:
        ea, eb = ia["entries"].get(k), ib["entries"].get(k)
        if ea is None or eb is None:
            table.append({"stage": k, "status": "MISSING", "mine": ea is not None, "oracle": eb is not None})
            continue
        ok = ea["sha256"] == eb["sha256"] and ea["shape"] == eb["shape"] and ea["dtype"] == eb["dtype"]
        row = {"stage": k, "status": "PASS" if ok else "FAIL", "shape": ea["shape"], "dtype": ea["dtype"]}
        if not ok:
            a = torch.load(os.path.join(mine_dir, ea["file"]), map_location="cpu")
            b = torch.load(os.path.join(oracle_dir, eb["file"]), map_location="cpu")
            if a.shape == b.shape:
                af, bf = a.float(), b.float()
                d = (af - bf).abs()
                neq = (af != bf) | (torch.isnan(af) ^ torch.isnan(bf))
                row.update(
                    {
                        "max_abs_diff": float(d.nan_to_num(0).max()),
                        "n_diff": int(neq.sum()),
                        "numel": a.numel(),
                        "oracle_shape_dtype": [eb["shape"], eb["dtype"]],
                        "max_ulp_bf16": _max_ulp(a, b) if a.dtype == torch.bfloat16 else None,
                    }
                )
            else:
                row.update({"oracle_shape_dtype": [eb["shape"], eb["dtype"]]})
            if first is None:
                first = k
        table.append(row)
    return {
        "match": first is None and all(r["status"] == "PASS" for r in table),
        "first_divergence": first,
        "table": table,
    }


def _max_ulp(a, b) -> int:
    import torch

    ai = a.contiguous().view(torch.int16).to(torch.int32)
    bi = b.contiguous().view(torch.int16).to(torch.int32)
    return int((ai - bi).abs().max())


def print_table(name: str, cmp: dict) -> None:
    print(f"\n== {name}: {'PASS' if cmp['match'] else 'FAIL'} (first divergence: {cmp['first_divergence']!r})")
    for r in cmp["table"]:
        extra = ""
        if r["status"] == "FAIL":
            extra = f"  max|d|={r.get('max_abs_diff')} n_diff={r.get('n_diff')}/{r.get('numel')}"
            if r.get("max_ulp_bf16") is not None:
                extra += f" max_ulp(bf16)={r['max_ulp_bf16']}"
            if r.get("oracle_shape_dtype"):
                extra += f" oracle={r['oracle_shape_dtype']}"
        elif r["status"] == "MISSING":
            extra = f"  mine={r['mine']} oracle={r['oracle']}"
        print(f"  {r['status']:<7} {r['stage']:<28} {r.get('shape')} {r.get('dtype')}{extra}")


# ------------------------------------------------------------------------------------------------------
# binding diagnostics
# ------------------------------------------------------------------------------------------------------


def mm_diagnostics(model, oracle_dir: str) -> dict:
    """(1) explicit bi.matmul_persistent == global aten override (torch.mm) bits; (2) fused-projection
    GEMM == per-logical-tensor GEMMs (N-split invariance of the bound mm) on the real layer-0 inputs."""
    import torch

    from isoexec.debug.oracle_trace import (
        load_tensor,
        tensor_sha256,
    )
    from isoexec.runtimes.eager.host import mm_trainer

    dev = next(model.parameters()).device
    x = load_tensor(oracle_dir, "layer0.input_layernorm").to(dev)[:, 0, :].contiguous()  # [T, H] bf16
    layer0 = model.lm.layers[0]
    mx = layer0.mixer
    res = {}
    with torch.no_grad():
        names = ["q", "k", "v", "z", "beta", "alpha"] if hasattr(mx, "conv_w") else ["q", "k", "v"]
        ws = [getattr(mx, n).detach() for n in names]
        fused_w = torch.cat(ws, 0)
        y_fused = mm_trainer(x, fused_w)
        y_split = torch.cat([mm_trainer(x, w) for w in ws], dim=-1)
        res["fused_vs_split_projection_bitwise"] = tensor_sha256(y_fused) == tensor_sha256(y_split)
        res["fused_vs_split_max_abs_diff"] = float((y_fused.float() - y_split.float()).abs().max())
        res["fused_shape"] = list(fused_w.shape)
        y_aten = torch.mm(x, fused_w.t())
        res["explicit_vs_aten_override_bitwise"] = tensor_sha256(y_fused) == tensor_sha256(y_aten)
        for n, w in zip(names, ws):
            res[f"explicit_vs_aten_override_bitwise[{n}]"] = tensor_sha256(mm_trainer(x, w)) == tensor_sha256(
                torch.mm(x, w.t())
            )
    return res


# ------------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="oracle directory (HF checkpoint + traces/)")
    ap.add_argument("--out", required=True, help="report root (my traces + gate.json + gate.md)")
    ap.add_argument("--min-free-mib", type=int, default=2500)
    ap.add_argument("--wait-s", type=int, default=600)
    ap.add_argument("--no-fwd", action="store_true", help="skip the grad-enabled trainer_fwd pass")
    args = ap.parse_args()
    if os.path.abspath(args.out).startswith("/home/ray/default"):
        print("REFUSAL: artifacts must not be written under /home/ray/default", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)

    # the eager host applies the production flag set BEFORE the isoexec package import
    from isoexec.runtimes.eager.host import apply_trainer_env

    applied = apply_trainer_env(args.ckpt)
    oracle_env = json.load(open(os.path.join(args.ckpt, "env.json")))["isoexec_env"]
    env_diff = {
        k: (oracle_env.get(k), os.environ.get(k))
        for k in set(oracle_env) | set(applied)
        if oracle_env.get(k) != os.environ.get(k) and k != "NCCL_SOCKET_IFNAME"
    }

    import torch

    if not torch.cuda.is_available():
        print("REFUSAL: needs a GPU", file=sys.stderr)
        return 2
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    wait_for_gpu(args.min_free_mib, args.wait_s)
    t0 = time.time()

    from isoexec import api
    from isoexec.debug.oracle_trace import (
        compare_traces,
        load_index,
    )
    from isoexec.models.qwen3_5_35b_a3b import import_hf
    from isoexec.runtimes.eager.host import (
        install_trainer_kernels,
    )
    from isoexec.runtimes.parallel import trivial_placement

    installs = install_trainer_kernels(args.ckpt)
    _log(f"installs: { {k: v for k, v in installs.items() if k != 'env'} } ({time.time() - t0:.1f}s)")
    cfg = import_hf(json.load(open(os.path.join(args.ckpt, "config.json"))))
    weights_path = os.path.join(args.ckpt, "model.safetensors")
    if not os.path.exists(weights_path):
        weights_path = args.ckpt  # sharded checkpoint: the host loads every shard in the directory
    model = api.build(
        cfg, host="eager", placement=trivial_placement(side="trainer"), checkpoint=weights_path, device=dev
    )
    _log(
        f"model built+loaded: {model.load_report}; params={sum(p.numel() for p in model.parameters()):,}; alloc={torch.cuda.memory_allocated() >> 20} MiB"
    )
    bindings = model.ops.describe()
    report = {
        "ckpt": args.ckpt,
        "installs": {k: v for k, v in installs.items() if k != "env"},
        "env_diff_vs_oracle": env_diff,
        "load": model.load_report,
        "bindings": bindings,
        "describe": model.describe(),
    }

    # -- weights bytewise vs megatron_state_dict.pt
    wc = weight_crosscheck(model, cfg, os.path.join(args.ckpt, "megatron_state_dict.pt"))
    report["weights_vs_megatron_state_dict"] = wc
    _log(
        f"weights vs megatron_state_dict: {'MATCH' if wc['match'] else 'DIFFER'} ({wc['equal']}/{wc['compared']} equal; differ={[d['name'] for d in wc['differ']][:6]}; missing={wc['missing_in_mine'][:4]})"
    )

    # -- binding diagnostics
    trA = os.path.join(args.ckpt, "traces", "batchA_trainer_score")
    try:
        report["mm_diagnostics"] = mm_diagnostics(model, trA)
        _log(f"mm diagnostics: {report['mm_diagnostics']}")
    except Exception as e:  # noqa: BLE001
        report["mm_diagnostics"] = {"error": f"{type(e).__name__}: {e}"}
        _log(f"mm diagnostics failed: {e}")

    from isoexec.schema import decoder_rows

    L = len(decoder_rows(cfg))
    results = {}
    # -- batch A, trainer_score
    myA = os.path.join(args.out, "traces", "batchA_trainer_score")
    _, infoA = traced_forward(model, trA, myA, grad=False, mode="trainer_score")
    cmpA = compare_against_oracle(myA, trA, L)
    print_table("batch A trainer_score vs oracle", cmpA)
    results["batchA_trainer_score"] = cmpA
    # -- batch B, trainer_score
    trB = os.path.join(args.ckpt, "traces", "batchB_trainer_score")
    myB = os.path.join(args.out, "traces", "batchB_trainer_score")
    traced_forward(model, trB, myB, grad=False, mode="trainer_score")
    cmpB = compare_against_oracle(myB, trB, L)
    print_table("batch B trainer_score vs oracle", cmpB)
    results["batchB_trainer_score"] = cmpB
    # -- core_model batch invariance: my A vs my B per-sequence keys
    ia = load_index(myA)
    seq_keys = [k for k in ia["order"] if ".seq" in k]
    inv = compare_traces(myA, myB, keys=seq_keys, quiet=True)
    results["isoexec_batch_invariance_A_vs_B"] = inv
    _log(
        f"core_model batch invariance (A vs B per-sequence): {inv['match']} compared={inv['compared']} first={inv['first_divergence']!r} {inv.get('first_divergence_detail', '')}"
    )
    # -- trainer_fwd (grad enabled) vs my trainer_score
    if not args.no_fwd:
        myF = os.path.join(args.out, "traces", "batchA_trainer_fwd")
        _, infoF = traced_forward(model, trA, myF, grad=True, mode="trainer_fwd")
        fwd = compare_traces(myF, myA, keys=[k for k in load_index(myF)["order"]], quiet=True)
        fwd["backward_smoke"] = infoF.get("backward")
        results["trainer_fwd_vs_trainer_score"] = fwd
        _log(
            f"trainer_fwd == trainer_score (core_model): {fwd['match']} compared={fwd['compared']} first={fwd['first_divergence']!r}; backward smoke: {infoF.get('backward')}"
        )
        oracleF = os.path.join(args.ckpt, "traces", "batchA_trainer_fwd")
        if os.path.isdir(oracleF):
            cmpF = compare_against_oracle(myF, oracleF, L)
            results["batchA_trainer_fwd_vs_oracle"] = {
                "match": cmpF["match"],
                "first_divergence": cmpF["first_divergence"],
            }
            _log(f"trainer_fwd vs oracle trainer_fwd: {cmpF['match']} first={cmpF['first_divergence']!r}")

    report["results"] = results
    report["wall_s"] = round(time.time() - t0, 1)
    report["footprint_mib"] = {"torch_peak_allocated": torch.cuda.max_memory_allocated() >> 20}
    gate_ok = (
        cmpA["match"]
        and cmpB["match"]
        and inv["match"]
        and (args.no_fwd or results["trainer_fwd_vs_trainer_score"]["match"])
        and wc["match"]
    )
    report["GATE"] = "PASS" if gate_ok else "FAIL"
    with open(os.path.join(args.out, "gate.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    _log(
        f"RESULT: {report['GATE']} (A={cmpA['match']} B={cmpB['match']} inv={inv['match']} fwd={results.get('trainer_fwd_vs_trainer_score', {}).get('match')} weights={wc['match']}); wall {report['wall_s']}s; peak {report['footprint_mib']}"
    )
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
