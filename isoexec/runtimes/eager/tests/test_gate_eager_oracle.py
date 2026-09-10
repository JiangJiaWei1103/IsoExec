"""L1 (GPU): the M2 oracle gate on the tiny MoE (and dense) checkpoints -- the unified model through the
eager host must reproduce the M0 Megatron oracle traces BITWISE, stage by stage. Skips without CUDA or
without the oracle artifacts. Runs the gate script in a subprocess so its process-wide kernel installs
(aten overrides, cuBLASLt provider, pik) never leak into the test session."""

import json
import os
import subprocess
import sys

import pytest

ORACLE_ROOT = os.environ.get("ISOEXEC_ORACLE_ROOT", "/mnt/local_store/isoexec-fixtures")
OUT_ROOT = os.environ.get("ISOEXEC_GATE_OUT", "/mnt/local_store/isoexec-results/pytest_gate_eager_oracle")
GATE = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 4), "examples", "core_model", "gate_eager_oracle.py"))


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.parametrize("name", ["tiny_qwen35_moe", "tiny_qwen35_dense"])
def test_gate_eager_oracle_bitwise(name):
    if not _cuda():
        pytest.skip("needs a CUDA device")
    ckpt = os.path.join(ORACLE_ROOT, name)
    if not os.path.isdir(os.path.join(ckpt, "traces", "batchA_trainer_score")):
        pytest.skip(f"oracle traces not found under {ckpt}")
    out = os.path.join(OUT_ROOT, name)
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ)
    if "CUDA_VISIBLE_DEVICES" not in env:  # a production job shares the GPUs: take the freest one
        try:
            q = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            env["CUDA_VISIBLE_DEVICES"] = min(
                (line.split(",") for line in q.strip().splitlines()), key=lambda r: int(r[1])
            )[0].strip()
        except Exception:  # noqa: BLE001
            env["CUDA_VISIBLE_DEVICES"] = "0"
    proc = subprocess.run(
        [
            os.environ.get("ISOEXEC_PY", sys.executable),
            os.path.abspath(GATE),
            "--ckpt",
            ckpt,
            "--out",
            out,
            "--min-free-mib",
            "1500",
            "--wait-s",
            "300",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    tail = "\n".join(proc.stdout.splitlines()[-40:]) + "\n" + "\n".join(proc.stderr.splitlines()[-20:])
    report_path = os.path.join(out, "gate.json")
    assert os.path.exists(report_path), f"gate wrote no report (rc={proc.returncode}):\n{tail}"
    rep = json.load(open(report_path))
    res = rep["results"]
    assert rep["weights_vs_megatron_state_dict"]["match"], rep["weights_vs_megatron_state_dict"]["differ"][:5]
    for key in ("batchA_trainer_score", "batchB_trainer_score"):
        assert res[key]["match"], (
            key,
            res[key]["first_divergence"],
            [r for r in res[key]["table"] if r["status"] != "PASS"][:3],
        )
    assert res["isoexec_batch_invariance_A_vs_B"]["match"], res["isoexec_batch_invariance_A_vs_B"]
    assert res["trainer_fwd_vs_trainer_score"]["match"], res["trainer_fwd_vs_trainer_score"]
    assert proc.returncode == 0, tail
