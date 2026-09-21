#!/usr/bin/env python
"""M5 GDN-seam gate: the cpr state machine (engine prefill + token-by-token decode, self-resynced)
vs the trainer's conv+core (``conv_short_native`` -> ``gdn_core_native_cpr``) over ONE sequence, for a
sweep of prompt lengths straddling the CPR chunk boundaries (C=64): reports the first diverging token per
length. Layer 0 of the tiny checkpoint's weights, random inputs. No vLLM engine, no driver.

Recorded outcome (2026-09-03): bitwise (max|delta| = 0) for every length in the default sweep, so any
engine red past a chunk boundary is vLLM-side plumbing, not the state machine.

Run:  source /mnt/local_store/isoexec-bringup/env.sh; CUDA_VISIBLE_DEVICES=<lane> $PY examples/validation/gate_vllm_gdn.py [lengths]
"""
"""Probe: cpr state machine (engine prefill + decode) vs the trainer's gdn conv+core over one sequence,
for a sweep of prompt lengths; reports the first diverging token per length. No vLLM engine."""
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from isoexec.runtimes.eager.host import apply_trainer_env

CKPT = os.environ.get("ISOEXEC_CHECKPOINT", "/mnt/local_store/isoexec-fixtures/tiny_qwen35_moe")
apply_trainer_env(CKPT)
import torch

from isoexec import api
from isoexec.models.qwen3_5_35b_a3b import import_hf
from isoexec.runtimes.eager.host import (
    conv_short_native,
    gdn_core_native_cpr,
    install_trainer_kernels,
    mm_trainer,
)
from isoexec.runtimes.parallel import trivial_placement

install_trainer_kernels(CKPT)
cfg = import_hf(json.load(open(os.path.join(CKPT, "config.json"))))
dev = torch.device("cuda", 0)
model = api.build(
    cfg,
    host="eager",
    placement=trivial_placement(side="trainer"),
    checkpoint=os.path.join(CKPT, "model.safetensors"),
    device=dev,
)
mixer = model.lm.layers[0].mixer
from isoexec.ops.gdn.gdn_sm90 import gdn_cpr_state
from isoexec.ops.gdn.gdn_sm90.gdn_cpr_state import build_cpr_gdn
from isoexec.ops._dispatch import selected
from isoexec.ops.gdn.gdn_sm90.gdn_sm90_state import build_sm90_gdn

# The arch seam puts the SM90 token-recurrence state machine on the engine side of this comparison,
# against the trainer binding it selects on the same row. The gate itself is unchanged: both arms still
# run the REAL conv (varlen for prefill, the single-token update for decode), so a bitwise result here
# covers the conv handoff as well as the core.
build_engine_pool = build_sm90_gdn if selected("gdn") else build_cpr_gdn
print(f"[gate-vllm-gdn] engine pool = {build_engine_pool.__name__} (gdn -> {selected('gdn') or 'legacy'})", flush=True)

torch.manual_seed(1)
H = cfg.hidden
lens = [
    int(x)
    for x in (sys.argv[1] if len(sys.argv) > 1 else "37,56,63,64,65,100,120,127,128,129,130,191,192,193").split(",")
]
NDEC = 16
out = {}
for n in lens:
    T = n + NDEC
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        q = mm_trainer(x, mixer.q)
        k = mm_trainer(x, mixer.k)
        v = mm_trainer(x, mixer.v)
        alpha = mm_trainer(x, mixer.alpha)
        beta = mm_trainer(x, mixer.beta)
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        # trainer: conv -> core over the whole sequence
        qkv = torch.cat([q, k, v], -1)
        y = conv_short_native(qkv, mixer.conv_w, cu)
        kd, vd = mixer.key_dim, mixer.value_dim
        tq = y[:, :kd].reshape(T, mixer.hk, mixer.dk)
        tk = y[:, kd : 2 * kd].reshape(T, mixer.hk, mixer.dk)
        tv = y[:, 2 * kd :].reshape(T, mixer.hv, mixer.dv)
        o_tr = gdn_core_native_cpr(tq, tk, tv, alpha, beta, mixer.A_log, mixer.dt_bias, cu, mixer.chunk_size)
        # engine: cpr pool prefill(n) + NDEC decodes
        cc = build_engine_pool(
            max_num_seqs=4,
            slot_map_hint=64,
            chunk_size=mixer.chunk_size,
            conv_weight=mixer.conv_w.squeeze(1),
            conv_bias=None,
            A_log=mixer.A_log,
            dt_bias=mixer.dt_bias,
            num_k_heads=mixer.hk,
            head_k_dim=mixer.dk,
            num_v_heads=mixer.hv,
            head_v_dim=mixer.dv,
            activation="silu",
            dtype=torch.bfloat16,
            device=dev,
        )
        slots = torch.tensor([3], dtype=torch.int64, device=dev)
        o_pre = cc.prefill(
            slots,
            [3],
            qkv[:n].contiguous(),
            alpha[:n].contiguous(),
            beta[:n].contiguous(),
            [0, n],
            has_initial_state=None,
        )
        cc.flush_slot_map()
        outs = [o_pre]
        for j in range(NDEC):
            t = n + j
            od = cc.decode(slots, qkv[t : t + 1].clone(), alpha[t : t + 1].contiguous(), beta[t : t + 1].contiguous())
            outs.append(od)
        o_en = torch.cat(outs, 0)
        gdn_cpr_state.CPR_LAYERS.clear()
    eq = (o_en.float() == o_tr.float()).reshape(T, -1).all(-1)
    first = None if bool(eq.all()) else int((~eq).nonzero()[0])
    d = (o_en.float() - o_tr.float()).abs().reshape(T, -1).max(-1).values
    out[n] = {
        "first_diverging_token": first,
        "max_abs_diff": float(d.max()),
        "n_diff_tokens": int((~eq).sum()),
        "prefill_ok": bool(eq[:n].all()),
        "decode_first_bad": None if first is None or first < n else first - n,
    }
    print(n, out[n], flush=True)
print(json.dumps(out, indent=1))
raise SystemExit(0 if all(v["first_diverging_token"] is None for v in out.values()) else 1)
