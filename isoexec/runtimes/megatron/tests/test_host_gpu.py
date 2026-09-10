"""L1 (GPU): the M6 Megatron-host gate on the tiny MoE and dense oracle checkpoints -- the unified
model through ``IsoExecModel`` with mcore's schedule / DDP / distributed optimizer /
dist-checkpointing above it must reproduce the M0 oracle BITWISE (a), keep its forward bits under DDP
(b) and recompute (c), step the distributed optimizer (d) and round-trip a dist-checkpoint (e).
Skips without CUDA or the oracle artifacts. Runs the gate in a subprocess (process-wide kernel
installs, a 1-rank process group and mcore's mpu never leak into the test session)."""

import json
import os
import subprocess

import pytest

ORACLE_ROOT = os.environ.get("ISOEXEC_ORACLE_ROOT", "/mnt/local_store/isoexec-fixtures")
OUT_ROOT = os.environ.get("ISOEXEC_GATE_OUT", "/mnt/local_store/isoexec-results/pytest_gate_megatron")
GATE = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4), "examples", "core_model", "gate_megatron.py"))


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.parametrize("name", ["tiny_qwen35_moe", "tiny_qwen35_dense"])
def test_gate_megatron_host(name):
    if not _cuda():
        pytest.skip("needs a CUDA device")
    ckpt = os.path.join(ORACLE_ROOT, name)
    if not os.path.isdir(os.path.join(ckpt, "traces", "batchA_trainer_score")):
        pytest.skip(f"oracle traces not found under {ckpt}")
    # The gate must run under the PINNED kernel venv (pik / FA3 / cuBLASLt provider / the mcore this
    # host's compat inventory pins). `uv run --isolated` builds a different environment, where the gate
    # fails for environment reasons that say nothing about the host -- so require the interpreter
    # explicitly rather than silently testing the wrong stack.
    py = os.environ.get("ISOEXEC_PY")
    if not py:
        pytest.skip("set ISOEXEC_PY to the pinned venv python (see /mnt/local_store/isoexec-bringup/env.sh)")
    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # the gate needs the pinned kernel venv (pik, FA3, cuBLASLt provider); ISOEXEC_PY points at its python
    proc = subprocess.run(
        [
            py,
            GATE,
            "--ckpt",
            ckpt,
            "--out",
            out,
            "--ckpt-out",
            os.path.join(out, "dist_ckpt"),
            "--min-free-mib",
            "3000",
            "--wait-s",
            "600",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    tail = "\n".join(proc.stdout.splitlines()[-30:]) + "\n" + "\n".join(proc.stderr.splitlines()[-30:])
    report_path = os.path.join(out, "gate.json")
    assert os.path.exists(report_path), f"gate wrote no report (rc={proc.returncode}):\n{tail}"
    rep = json.load(open(report_path))
    gates = rep["gates"]
    for key in ("a_forward_bitwise", "b_ddp_forward_backward", "c_recompute", "d_optimizer", "e_dist_checkpoint"):
        assert gates[key]["PASS"], (key, {k: v for k, v in gates[key].items() if k != "table_A"})
    assert rep["compat"]["counted_symbols"] <= rep["compat"]["a26_ceiling"]
    assert proc.returncode == 0, tail
