"""L0 (CPU) -- check 3: the toolchain fingerprint and the switch list.

The switch list is ``core/flags.NUMERICS_SWITCHES``, which is derived from the READS (see
``test_numerics_switches_cpu.py``). What this module still pins is the relationship to the older,
hand-maintained ``core/flags.FLAGS`` table: every flag ``FLAGS`` classifies FUNCTION and two-sided
must be a compared switch, so the two tables cannot say different things about the same name.
"""

from __future__ import annotations

import pytest

from isoexec.checks import Refusal
from isoexec.checks.toolchain import (
    NCCL_ENV,
    PROCESS_SWITCHES,
    SIDE_LOCAL_SWITCHES,
    check_toolchain,
    toolchain_fingerprint,
)
from isoexec.core import flags


def _two_sided_function_flags() -> set:
    return {f.name for f in flags.FLAGS if f.disposition == flags.FUNCTION and f.sides == ("both",)} - set(NCCL_ENV)


def test_every_two_sided_function_flag_is_a_process_switch():
    # `A - B == set()` holds when A is empty, so the subject is asserted to exist first: a FLAGS
    # re-spelling that stops matching FUNCTION/both would otherwise leave this green forever.
    assert _two_sided_function_flags(), "no flag classifies as FUNCTION/both; this proof has no subject"
    missing = sorted(_two_sided_function_flags() - set(PROCESS_SWITCHES))
    assert not missing, f"flags.py classifies these FUNCTION/both and toolchain.py never reports them: {missing}"


def test_every_two_sided_function_flag_is_either_compared_or_exempt_with_a_reason():
    """The other direction: `FLAGS` may not classify a name FUNCTION/both and have it silently
    excluded from the message. Exemption is allowed, but only with a written reason."""
    assert _two_sided_function_flags(), "no flag classifies as FUNCTION/both; this proof has no subject"
    for name in sorted(_two_sided_function_flags()):
        assert name in PROCESS_SWITCHES or name in SIDE_LOCAL_SWITCHES, name


def test_the_switch_list_is_sorted_and_unique():
    assert list(PROCESS_SWITCHES) == sorted(set(PROCESS_SWITCHES))


def test_the_gdn_autotune_pin_is_carried():
    """The one fact `install_attestation_digest` existed for: which FLA autotune config is pinned."""
    assert "ISOEXEC_GDN_CONFIG_INDEX" in PROCESS_SWITCHES
    assert "ISOEXEC_GDN_PIN_CONFIGS" in PROCESS_SWITCHES


def test_the_fingerprint_reports_every_declared_field(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    fp = toolchain_fingerprint(host="megatron")
    assert set(fp) == {
        "torch",
        "triton",
        "cuda",
        "nccl",
        "wheels",
        "arch",
        "native_overrides",
        "engine_switches",
    }
    assert set(fp["native_overrides"]) == {"ops", "dsls"}
    switches = fp["engine_switches"]
    assert switches["VLLM_BATCH_INVARIANT"] == "1"
    assert set(NCCL_ENV) <= set(switches["nccl"])
    assert switches["nccl"]["per_communicator"] == {}
    assert switches["aten_overrides"] in (
        "none",
        "vllm_batch_invariant",
        "sglang_deterministic",
        "vllm_batch_invariant+sglang_deterministic",
    )
    assert "sglang" not in switches


def test_the_sglang_submap_appears_only_for_the_sglang_host():
    class _ServerArgs:
        enable_deterministic_inference = True
        rl_on_policy_target = "flashinfer"
        sampling_backend = "pytorch"
        moe_runner_backend = "triton"
        bf16_gemm_backend = "torch"

    fp = toolchain_fingerprint(host="sglang", server_args=_ServerArgs())
    assert fp["engine_switches"]["sglang"]["sampling_backend"] == "pytorch"


def test_aten_overrides_reports_the_live_library_not_the_deployment_flag(monkeypatch):
    """M7-S4. ``enable_deterministic_inference`` says what the deployment ASKED for; the field says
    which library owns ``aten::mm`` in THIS process. They differ on the one host that sets the flag:
    the SGLang host runs deterministic mode and REFUSES SGLang's aten library so the pinned trainer
    kernels keep the op. The declaration is used only where there is no library to ask."""
    import sys
    from types import SimpleNamespace

    from isoexec.runtimes.sglang.install import (
        _SGLANG_BI_MODULE,
    )

    # A COMPLETE stub: `_sglang_switches` reads every ServerArgs field by name (no defaulted
    # getattr, so a rename raises instead of silently reporting None), and the fingerprint builds
    # the sglang sub-map on this host.
    sa = SimpleNamespace(
        enable_deterministic_inference=True,
        rl_on_policy_target="fsdp",
        sampling_backend="pytorch",
        moe_runner_backend="triton",
        bf16_gemm_backend="auto",
    )
    monkeypatch.setattr(
        "isoexec.ops.mm.mm_runtime_seam.runtime_batch_invariant_mode_on",
        lambda: False,
    )
    # sglang not loaded: no evidence, so the deployment's own statement stands.
    monkeypatch.delitem(sys.modules, _SGLANG_BI_MODULE, raising=False)
    assert toolchain_fingerprint(host="sglang", server_args=sa)["engine_switches"]["aten_overrides"] == (
        "sglang_deterministic"
    )
    # sglang loaded with the library refused: the honest answer is that nobody owns it.
    monkeypatch.setitem(sys.modules, _SGLANG_BI_MODULE, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: False))
    assert toolchain_fingerprint(host="sglang", server_args=sa)["engine_switches"]["aten_overrides"] == "none"
    # sglang loaded with the library live: the evidence overrides everything.
    monkeypatch.setitem(sys.modules, _SGLANG_BI_MODULE, SimpleNamespace(is_batch_invariant_mode_enabled=lambda: True))
    assert toolchain_fingerprint(host="sglang", server_args=sa)["engine_switches"]["aten_overrides"] == (
        "sglang_deterministic"
    )


def test_a_version_mismatch_refuses_naming_the_component():
    local = toolchain_fingerprint(host="megatron")
    peer = dict(local, torch="1.2.3+fake")
    with pytest.raises(Refusal, match=r"toolchain\.torch"):
        check_toolchain(local, peer)


def test_a_one_sided_switch_refuses_naming_the_switch(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    local = toolchain_fingerprint(host="megatron")
    monkeypatch.delenv("VLLM_BATCH_INVARIANT")
    peer = toolchain_fingerprint(host="vllm")
    with pytest.raises(Refusal, match=r"toolchain\.engine_switches\.VLLM_BATCH_INVARIANT"):
        check_toolchain(local, peer)


def test_a_switch_only_one_side_reports_is_not_compared():
    """Host-only switches are asserted locally at install; refusing here refuses every real pair."""
    local = toolchain_fingerprint(host="megatron")
    peer = dict(local)
    peer["engine_switches"] = dict(local["engine_switches"], sglang={"sampling_backend": "pytorch"})
    check_toolchain(local, peer)


def test_the_per_communicator_channel_map_rides_the_switches():
    fp = toolchain_fingerprint(host="megatron", nccl_channels={"tp": 8, "ep": 16})
    assert fp["engine_switches"]["nccl"]["per_communicator"] == {"ep": 16, "tp": 8}


@pytest.mark.parametrize("missing_from", ["local", "peer"])
def test_omitting_a_required_switch_refuses(missing_from):
    local = toolchain_fingerprint(host="megatron")
    peer = {**local, "engine_switches": dict(local["engine_switches"])}
    target = local if missing_from == "local" else peer
    del target["engine_switches"]["ISOEXEC_GDN_CONFIG_INDEX"]
    with pytest.raises(Refusal, match="toolchain.engine_switches.ISOEXEC_GDN_CONFIG_INDEX"):
        check_toolchain(local, peer)


def test_a_gpu_host_cannot_certify_missing_wheel_provenance(monkeypatch):
    from isoexec.checks import toolchain

    monkeypatch.setattr(toolchain, "detect_arch", lambda: "sm90")
    monkeypatch.setattr(toolchain, "_pinned_wheels_manifest_sha", lambda: toolchain.UNAVAILABLE)
    with pytest.raises(Refusal, match="toolchain.wheels.*pinned-wheels/wheels.txt"):
        toolchain.toolchain_fingerprint(host="vllm")
