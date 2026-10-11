"""Index isolated GPU batteries and check manifest completeness in the CPU lane."""

from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]

REQUIRE_ENV = "ISOEXEC_GPU_BATTERIES"


@dataclass(frozen=True)
class Battery:
    """One battery, the way its own docstring says to run it."""

    path: str
    claim: str
    mode: str = "script"
    argv: tuple[str, ...] = ()
    timeout_s: int = 900
    extra_env: dict = field(default_factory=dict)

    def command(self) -> list[str]:
        target = str(_REPO_ROOT / self.path)
        if self.mode == "pytest":
            return [sys.executable, "-m", "pytest", target, "-q"] + list(self.argv)
        return [sys.executable, target] + list(self.argv)


BATTERIES: tuple[Battery, ...] = (
    Battery(
        "isoexec/ops/moe/moe_sm100/tests/moe_relations_gpu.py",
        "SM100 router selection, canonical combine order, expert segment-tree invariance, and float64 accuracy.",
    ),
    Battery(
        "isoexec/ops/mm/mm_sm100/tests/mm_sm100_battery_gpu.py",
        "SM100 fixed-segment GEMM accuracy and bitwise invariance across execution plans and batch composition.",
    ),
    Battery(
        "isoexec/ops/attention/tests/varlen_paged_seam_biteq_gpu.py",
        "THE SEAM: the trainer's attention.core.gqa:varlen_custom is bitwise-equal to the engines' "
        "torch_varlen_fa3_ns1_paged over a paged KV cache. Every rollout bit-equality claim rests "
        "on this one.",
        argv=("--negative-controls",),
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/attention/tests/varlen_vllm_flash_ns1_gpu.py",
        "attention.core.gqa:vllm_flash_ns1 == varlen_custom at num_splits=1/FA3 (the same twin "
        "class, a member no binder currently resolves).",
    ),
    Battery(
        "isoexec/ops/attention/tests/sgl_fa3_kvcache_seam_biteq_gpu.py",
        "the twin class's fourth member: sgl-kernel's FA3 vs varlen_custom, reproducing the "
        "archived SGLang gate's head_dim-64 divergence past 128 keys as its own calibration.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/attention/tests/attention_gate_biteq_gpu.py",
        "attention.gate:compiled_sigmoid_gate_fp32 is bitwise-equal to the megatron method it "
        "vendors, on both models' real per-rank widths.",
        argv=("--negative-controls",),
    ),
    Battery(
        "isoexec/ops/attention/tests/eager_no_runtime_gpu.py",
        "the eager host's ops run with no runtime package importable (needs a fresh interpreter: "
        "it installs a meta-path finder).",
    ),
    Battery(
        "isoexec/ops/attention/rope_sm90/tests/rope_vendor_biteq_gpu.py",
        "the vendored rope kernel is bitwise-equal to the upstream it was copied from.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_cublaslt_battery_gpu.py",
        "mm:cublaslt_pinned -- the provider production actually installs -- is M-invariant, "
        "cross-bucket stable, deterministic, graph-safe, and routes declined shapes to Triton.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_cublaslt_legacy_biteq_gpu.py",
        "the five grandfathered mm shapes -- admitted WITHOUT _biteq_vs_triton, and most of what "
        "the 35B multiplies -- still divide between cublaslt_pinned and Triton exactly as recorded.",
        argv=("--negative-controls",),
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_vendor_biteq_gpu.py",
        "the vendored batch-invariant mm is bitwise-equal to the upstream it was copied from.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_softmax_vendor_biteq_gpu.py",
        "the vendored batch-invariant softmax is bitwise-equal to its upstream.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_tiles_plumbing_gpu.py",
        "the mm_tiles extension is reached by the installed provider rather than merely built.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_fwd_only_bmm_gpu.py",
        "the forward-scoped bmm replacement is active in forward and absent in backward.",
    ),
    Battery(
        "isoexec/ops/mm/tests/mm_column_slice_gpu.py",
        "a column slice of the head GEMM is exact, and the provider that actually served is the "
        "one reported.",
        mode="pytest",
    ),
    Battery(
        "isoexec/ops/moe/tests/shared_expert_biteq_gpu.py",
        "moe.shared_expert:eager is row/batch invariant -- a token's output is bit-identical alone, "
        "in a batch of 8 and at position 5000 of 8192 -- and the two mm providers give it the same "
        "bits. That invariance IS the trainer-long-batch vs engine-decode-row claim.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/moe/moe_sm90/tests/moe_router_fused_o2_gpu.py",
        "TWIN_PROOFS['moe.route.sorted_topk'] in full: the fused O2 router makes the same selection "
        "and the same probs as the dense reference, under the (score desc, index asc) tie rule.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/logprobs/tests/logprobs_head_biteq_gpu.py",
        "logprobs.head:eager is ROW-INVARIANT -- a row's logits are the same bits scored alone as "
        "inside a batch of 8192 -- which is the half of TWIN_PROOFS['logprobs.row_select'] a CPU "
        "cannot decide. Composed with tests/test_row_select_biteq_cpu.py it is the engine-vs-trainer "
        "shared-row claim end to end.",
        argv=("--negative-controls", "--vendor"),
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_native_kernel_parity_test_gpu.py",
        "half of TWIN_PROOFS['gdn.cpr']: the fused GDN core matches the unfused chain.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_vendor_biteq_gpu.py",
        "the vendored GDN kernel is bitwise-equal to the upstream it was copied from.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/gdn/shared/tests/gdn_conv_vjp_biteq_gpu.py",
        "the GDN conv VJP is bitwise-equal to the reference backward.",
        timeout_s=1800,
    ),
    Battery(
        "isoexec/ops/collectives/tests/pik_narrow_leaf_battery_gpu.py",
        "the fixed-tree reduction holds at narrow leaf counts, including the shared expert's fc2.",
    ),
    Battery(
        "isoexec/ops/collectives/tests/pik_autotune_reuse_gpu.py",
        "autotuning does not change the reduction the fixed tree performs.",
        argv=("--out", os.path.join(tempfile.gettempdir(), "isoexec_pik_autotune_reuse.json")),
        timeout_s=1800,
    ),
    Battery(
        "isoexec/checks/tests/resolver_biteq_gpu.py",
        "what the component tier RESOLVES is bit-identical to what the incumbent table BINDS "
        "(installs process-wide trainer kernels; must be its own process).",
        timeout_s=2400,
    ),
)

NOT_RUN_HERE: dict[str, str] = {
    "isoexec/ops/moe/moe_sm90/tests/owner_graph_tp8_gpu.py": (
        "8-rank NCCL owner-combine graph and saved-reference check; needs torchrun"
    ),
    "isoexec/ops/collectives/tests/pik_capture_pool_lifetime_gpu.py": (
        "2-rank torch.distributed.run; a single-process pytest worker cannot launch it"
    ),
    "isoexec/ops/collectives/tests/rs_bf16_wire_gpu.py": (
        "multi-GPU NCCL/P2P wire test; needs a reserved multi-device allocation"
    ),
    "isoexec/ops/collectives/tests/seq_p2p_gather_gpu.py": (
        "8-rank torchrun, and its body runs at import -- it asserts world_size == 8 before any "
        "function is called, so it can never be collected, only launched"
    ),
    "isoexec/ops/collectives/tests/pik_workspace_lifetime_gpu.py": (
        "requires --out for its workspace ownership, stream-lifetime and graph-replay receipt"
    ),
    "isoexec/runtimes/megatron/tests/grad_kernels_gpu.py": (
        "needs a live megatron.core plus a built model; belongs to the trainer gate, not a unit run"
    ),
    "isoexec/runtimes/vllm/tests/gdn_slot_map_gpu.py": (
        "needs a built vLLM engine and its cumem allocator; belongs to the engine gate"
    ),
}


def _uncollected_battery_files() -> list[str]:
    """Every ``*_gpu.py`` a default ``pytest`` would NOT collect, repo-relative and sorted."""
    found = []
    for path in sorted((_REPO_ROOT / "isoexec").rglob("*_gpu.py")):
        if "__pycache__" in path.parts or path.name.startswith("test_"):
            continue
        found.append(path.relative_to(_REPO_ROOT).as_posix())
    return found


def test_manifest_covers_every_battery_file():
    """CPU, always runs: no battery file is invisible to both pytest and this manifest."""
    on_disk = _uncollected_battery_files()
    assert len(on_disk) >= 20, f"only {len(on_disk)} battery files found; the scan is probably wrong"
    known = {b.path for b in BATTERIES} | set(NOT_RUN_HERE)
    missing = [p for p in on_disk if p not in known]
    assert not missing, (
        "battery files that a default pytest does not collect and this manifest does not name "
        f"either -- they are evidence nothing runs: {missing}. Add a Battery(...) for each, or an "
        "entry in NOT_RUN_HERE saying why it cannot be driven from here."
    )
    stale = sorted(known - set(on_disk))
    assert not stale, f"manifest names battery files that no longer exist: {stale}"


def test_manifest_entries_are_distinct_and_present():
    paths = [b.path for b in BATTERIES]
    assert len(paths) == len(set(paths)), "a battery is listed twice"
    assert not (set(paths) & set(NOT_RUN_HERE)), "a battery is both run and excluded"
    for battery in BATTERIES:
        assert (_REPO_ROOT / battery.path).is_file(), battery.path
        assert battery.claim.strip(), f"{battery.path} names no claim"
