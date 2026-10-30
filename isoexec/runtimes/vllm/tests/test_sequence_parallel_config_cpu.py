"""Resolved engine SP must select a real host layout, not just a compiler banner."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from isoexec import api
from isoexec.checks.topology import check_topology, resolved_topology
from isoexec.config import IsoExecConfig
from isoexec.runtimes.vllm.sequence_parallel import configure, install_refusals, requested
from isoexec.runtimes.vllm.tests.test_refusals_cpu import CFG_ATTENTION_ONLY, CFG_HYBRID_MOE, _vc


def _args():
    return {"tensor_parallel_size": 2, "compilation_config": {"mode": 0, "cudagraph_mode": "NONE"}}


def _resolved():
    vc = _vc(**{"parallel_config.tensor_parallel_size": 2, "parallel_config.world_size": 2})
    vc.additional_config = {"isoexec": {"engine_sp": True}}
    vc.compilation_config.mode = 0
    vc.compilation_config.pass_config = NS(enable_sp=True, sp_min_token_num=1, fuse_gemm_comms=False)
    return vc


def test_enabled_sp_preserves_other_passes_and_pins_real_layout_and_runner_padding():
    original_passes = {"fuse_norm_quant": False, "enable_sp": True}
    args = _args()
    args["compilation_config"]["pass_config"] = original_passes
    configure(args, CFG_ATTENTION_ONLY, enabled=True)
    assert original_passes == {"fuse_norm_quant": False, "enable_sp": True}
    assert args["additional_config"]["isoexec"]["engine_sp"] is True
    assert args["compilation_config"]["mode"] == 0
    assert args["compilation_config"]["pass_config"] == {
        "enable_sp": True,
        "sp_min_token_num": 1,
        "fuse_gemm_comms": False,
        "fuse_norm_quant": False,
    }


def test_disabled_sp_cannot_be_enabled_by_native_heuristics():
    args = _args()
    configure(args, CFG_HYBRID_MOE, enabled=False)
    assert requested(NS(additional_config=args.get("additional_config", {}))) is False
    assert args["compilation_config"]["pass_config"]["enable_sp"] is False


def test_native_flag_without_the_host_opt_in_refuses():
    args = _args()
    args["compilation_config"]["pass_config"] = {"enable_sp": True}
    with pytest.raises(ValueError, match="native enable_sp alone"):
        configure(args, CFG_ATTENTION_ONLY, enabled=False)
    vc = _resolved()
    vc.additional_config = {}
    assert "without the IsoExec engine SP layout" in " ".join(install_refusals(vc, CFG_ATTENTION_ONLY))


@pytest.mark.parametrize(
    "key,value",
    [
        ("tensor_parallel_size", 1),
        ("tensor_parallel_size", 4),
        ("tensor_parallel_size", 2.0),
        ("pipeline_parallel_size", 2),
        ("data_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("decode_context_parallel_size", 2),
    ],
)
def test_unqualified_parallel_combinations_refuse_before_launch(key, value):
    args = _args()
    args[key] = value
    with pytest.raises(ValueError, match="initially requires TP2"):
        configure(args, CFG_ATTENTION_ONLY, enabled=True)


@pytest.mark.parametrize("value", [1, "true", None])
def test_non_boolean_host_opt_in_refuses(value):
    with pytest.raises(ValueError, match="must be a bool"):
        configure(_args(), CFG_ATTENTION_ONLY, enabled=value)


def test_hybrid_and_moe_are_not_silently_qualified():
    with pytest.raises(ValueError, match="dense attention-only"):
        configure(_args(), CFG_HYBRID_MOE, enabled=True)
    assert install_refusals(_resolved(), CFG_HYBRID_MOE)


@pytest.mark.parametrize("passes", [{"fuse_gemm_comms": True}, {"sp_min_token_num": 2}, {"sp_min_token_num": True}])
def test_no_implicit_async_tp_or_batch_threshold(passes):
    args = _args()
    args["compilation_config"]["pass_config"] = passes
    with pytest.raises(ValueError):
        configure(args, CFG_ATTENTION_ONLY, enabled=True)


def test_resolved_config_and_topology_record_the_real_sp_layout():
    vc = _resolved()
    assert requested(vc)
    assert install_refusals(vc, CFG_ATTENTION_ONLY) == []
    topology = resolved_topology("vllm", arch="sm90", vllm_config=vc)
    assert topology.sp
    # The O-ISP2 campaign promoted TP2/SP from qualification into ADMITTED_SP.
    assert check_topology(topology) is topology
    assert check_topology(topology, qualifying=True) is topology
    vc.compilation_config.pass_config.enable_sp = False
    assert "runner SP padding" in " ".join(install_refusals(vc, CFG_ATTENTION_ONLY))


def test_actual_api_register_wires_the_config_without_mutating_caller(monkeypatch):
    from isoexec.runtimes.vllm import registration

    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    source = _args()
    before = deepcopy(source)
    actual = api.register(
        "vllm",
        cfg=CFG_ATTENTION_ONLY,
        engine_kwargs=source,
        isoexec_config=IsoExecConfig(engine_sp=True, cudagraph_mode="NONE"),
    )
    assert source == before
    assert actual["additional_config"]["isoexec"]["engine_sp"]
    assert actual["compilation_config"]["pass_config"]["enable_sp"]


def test_skyrl_existing_pass_setting_reaches_the_package_configuration(monkeypatch):
    cfgmod = pytest.importorskip("skyrl.train.config")
    from isoexec.integrations.skyrl.config import resolve

    monkeypatch.setattr("isoexec.checks.dependencies.check", lambda **_: [])
    monkeypatch.setattr("isoexec.models.config_for", lambda *_, **__: CFG_ATTENTION_ONLY)
    monkeypatch.setattr("isoexec.integrations.skyrl.model_folder.execution_profile", lambda *_: None)

    cfg = cfgmod.SkyRLTrainConfig.from_cli_overrides(
        [
            "enable_isoexec=true",
            "trainer.strategy=megatron",
            "generator.inference_engine.tensor_parallel_size=2",
            'generator.inference_engine.engine_init_kwargs={"compilation_config":{"pass_config":{"enable_sp":true}}}',
        ]
    )
    assert resolve(cfg).engine_sp is True


def test_pinned_native_compilation_fields_accept_the_padding_only_configuration():
    native = pytest.importorskip("vllm.config")
    passes = native.PassConfig(enable_sp=True, sp_min_token_num=1, fuse_gemm_comms=False)
    compilation = native.CompilationConfig(mode=0, cudagraph_mode="NONE", pass_config=passes)
    assert int(compilation.mode) == 0
    assert compilation.cudagraph_mode.name == "NONE"
    assert compilation.pass_config.enable_sp is True
    assert compilation.pass_config.sp_min_token_num == 1
    assert compilation.pass_config.fuse_gemm_comms is False
