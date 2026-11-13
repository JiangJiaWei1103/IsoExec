"""A valid run is insufficient unless both requested models actually reach 0.9."""

import copy
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).with_name("check_sglang_throughput_target.py")
spec = importlib.util.spec_from_file_location("throughput_target", path)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
SHA = "a" * 64


def result(model, rate=900.0):
    arm = {"ready": True, "resolved_problems": [], "argv_problems": [],
           "capacity": {"resolved_max_running_requests": 220, "log_max_running_requests": 220,
                        "resolved_cuda_graph_max_bs_decode": 220, "decode_cuda_graph_bs": [1, 220]},
           "points": {"512": {"client_concurrency": 512, "num_prompts": 2560, "warmup_requests": 512,
                "measured": {"accepted": True, "returncode": 0, "serving_time_compiles": 0,
                             "compiler_cache_changes": 0, "retractions": 0,
                             "decode": {"decode_batches": 40, "graph_fraction": 1.0},
                             "requests_sha256": "request-words", "duration": 10,
                             "output_throughput": 1000.0, "total_output_tokens": 10000}}}}
    native, isoexec = copy.deepcopy(arm), copy.deepcopy(arm)
    native["kind"], isoexec["kind"] = "native", "isoexec"
    isoexec["points"]["512"]["measured"].update(output_throughput=rate, total_output_tokens=int(10*rate))
    return {"stage": "run", "complete": True, "config_sha256": "config-words",
            "manifest": {"model": {"repo": model}, "isoexec_src": {"sha256": SHA},
                         "prepare": {"complete": True, "config_sha256": "config-words",
                                     "isoexec_src": {"sha256": SHA}},
                         "gpus": [{"name": "NVIDIA H200", "uuid": str(i)} for i in range(4)]},
            "arm_native_graph_r": native, "arm_isoexec_graph_r": isoexec}


def pair():
    return [result(model) for model in sorted(checker.MODELS)]


def test_both_models_exactly_at_target_keep_correctness_unclaimed():
    checked = checker.check_results(pair(), SHA)
    assert checked["throughput_target_verified"]
    assert not checked["bitwise_parity_verified_by_this_check"]


@pytest.mark.parametrize("count", [0, 1, 3])
def test_missing_and_duplicate_models_cannot_pass(count):
    rows = pair()
    assert not checker.check_results((rows+rows)[:count], SHA)["throughput_target_verified"]
    assert not checker.check_results([rows[0], rows[0]], SHA)["throughput_target_verified"]


def test_old_gate_and_precomputed_ratio_cannot_override_actual_throughput():
    rows = pair()
    rows[0] = result(rows[0]["manifest"]["model"]["repo"], 875)
    rows[0]["comparison"] = {"isoexec_over_native": 1.0, "complete": True}
    checked = checker.check_results(rows, SHA)
    assert not checked["throughput_target_verified"]
    assert checked["models"][0]["ratio"] == .875


@pytest.mark.parametrize("field,value", [("accepted", False), ("duration", 0), ("output_throughput", float("nan")),
    ("output_throughput", float("inf")), ("output_throughput", True), ("total_output_tokens", 1)])
def test_invalid_measured_window_is_rejected(field,value):
    rows = pair()
    rows[0]["arm_isoexec_graph_r"]["points"]["512"]["measured"][field] = value
    assert not checker.check_results(rows, SHA)["throughput_target_verified"]


def test_compilation_and_retraction_costs_are_reported_without_rewriting_runner_acceptance():
    rows = pair()
    rows[0]["arm_isoexec_graph_r"]["points"]["512"]["measured"].update(
        serving_time_compiles=1, compiler_cache_changes=2, retractions=3)
    checked = checker.check_results(rows, SHA)
    assert checked["throughput_target_verified"]
    assert checked["models"][0]["windows"]["isoexec"] == {
        "serving_time_compiles": 1, "compiler_cache_changes": 2, "retractions": 3}


def test_finite_window_metrics_cannot_overflow_the_ratio_into_a_pass():
    rows = pair()
    for arm, duration, rate in (("native", 1e308, 1e-308), ("isoexec", 1e-308, 1e308)):
        rows[0][f"arm_{arm}_graph_r"]["points"]["512"]["measured"].update(
            duration=duration, output_throughput=rate, total_output_tokens=1)
    checked = checker.check_results(rows, SHA)
    assert not checked["throughput_target_verified"]
    assert checked["models"][0]["ratio"] is None


def test_stale_source_request_mismatch_and_incomplete_graph_are_rejected():
    rows = pair()
    rows[0]["manifest"]["isoexec_src"]["sha256"] = "b"*64
    assert not checker.check_results(rows, SHA)["throughput_target_verified"]
    rows = pair()
    rows[0]["arm_isoexec_graph_r"]["points"]["512"]["measured"]["requests_sha256"] = "other"
    assert not checker.check_results(rows, SHA)["throughput_target_verified"]
    rows = pair()
    rows[0]["arm_isoexec_graph_r"]["capacity"]["decode_cuda_graph_bs"] = [1, 200]
    assert not checker.check_results(rows, SHA)["throughput_target_verified"]


def test_component_records_and_unknown_source_cannot_pass():
    record = {"C512_measured": False, "target_verified": False}
    assert not checker.check_results([record, record], SHA)["throughput_target_verified"]
    with pytest.raises(ValueError, match="full SHA256"):
        checker.check_results(pair(), "96134312")
