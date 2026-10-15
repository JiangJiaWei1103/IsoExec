"""Real V2 prepared storage remains gated through the native worker RPC seam."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from isoexec import api
from isoexec.checks import Refusal
from isoexec.checks.handshake import CheckState, attach, state_of
from isoexec.checks.toolchain import toolchain_fingerprint
from isoexec.checks.topology import Topology
from isoexec.checks.weights import SENTINEL_HANDSHAKE, digest_of, encode_json, sentinels
from isoexec.integrations.skyrl.receiver import AppliedWeightReceiver
from isoexec.model.v2.sync_state import StageSynchronization, SyncPhase
from isoexec.runtimes.vllm.engagement import after_stage_forward
from isoexec.runtimes.vllm.rpc_v028 import RPC_REPLY_FLAG
from isoexec.runtimes.vllm.tests.test_v2_cpu import _native, _prepare, IntermediateTensors
from isoexec.runtimes.vllm.v2 import V2VLLMWrapper
from isoexec.schema import ShardError
from isoexec.runtimes.vllm.weight_session_v028 import VLLM028WeightSession


def test_v2_native_rpc_completes_locally_after_post_wake_and_blocks_failed_updates(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ISOEXEC", "1")
    def native_session(worker, host):
        worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16, quantization=None),
                                             speculative_config=None, lora_config=None)
        worker.weight_transfer_engine = SimpleNamespace(reset_weight_update_target=lambda: None)
        worker._weight_update_active = False
        def start():
            worker.weight_transfer_engine.start_weight_update()
            worker._weight_update_active, worker._weight_update_is_draft = True, False
        def finish():
            worker.weight_transfer_engine.finish_weight_update()
            worker.weight_transfer_engine.reset_weight_update_target()
            worker._weight_update_active = False
        worker.start_weight_update, worker.finish_weight_update = start, finish
        return VLLM028WeightSession(worker, host, backend="nccl", version="0.28.0")
    monkeypatch.setattr("isoexec.integrations.skyrl.receiver.native_weight_session", native_session)
    def physical_identity(worker, placement):
        numerical = {axis: [int(getattr(placement, axis).rank), int(getattr(placement, axis).size)]
                     for axis in ("tp", "pp", "ep", "dp", "etp", "cp")}
        return {"process_id": f"fixture-process-{placement.pp.rank}", "slot_id": str(placement.pp.rank),
                "participant": dict(numerical, instance=[1, 2])}
    monkeypatch.setattr("isoexec.integrations.skyrl.receiver.worker_identity", physical_identity)
    _, checkpoint, runtimes = _prepare(tmp_path)
    _native(monkeypatch, None)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}),
                             cache_config=SimpleNamespace(), model_config=SimpleNamespace(enable_sleep_mode=False))
    hosts = tuple(V2VLLMWrapper(vllm_config=config, runtime=runtime) for runtime in runtimes)
    workers = []
    controllers = []
    for rank, host in enumerate(hosts):
        # This test isolates the production receiver/controller seam. The
        # separate identity tests derive the source/graph fingerprint itself.
        attach(host, CheckState(host="vllm", config="authored", execution="execution",
                                toolchain=toolchain_fingerprint(host="vllm"),
                                topology=Topology("vllm", "cpu", 1, 1, 1, 2, 1, 1), scoring="contracted",
                                coverage={"complete": True, "stages": len(hosts)}))
        controller = StageSynchronization(host.runtime, "authored-source-and-graph")
        host.runtime.install_synchronization(controller)
        controllers.append(controller)
        worker = AppliedWeightReceiver()
        vars(worker)["vllm_config"] = SimpleNamespace(parallel_config=SimpleNamespace(world_size=len(hosts), data_parallel_size=1))
        worker.model_runner = SimpleNamespace(model=object(), get_model=lambda host=host: host)
        worker.skyrl_get_gpu_uuid = lambda rank=rank: f"cpu-fixture-{rank}"
        destination = worker.isoexec_weight_sync_destination()
        assert destination["model_api_version"] == 2 and destination["source_identity"] == controller.identity
        assert destination["participant"]["pp"] == [rank, 2]
        workers.append(worker)
    payload = [(name, value + 0.125) for name, value in load_file(str(checkpoint)).items()]
    version = "v2:1"
    native_calls = []
    replay = after_stage_forward(lambda runner: native_calls.append("replay"), IntermediateTensors)
    completed = []

    def unexpected_digest(*_args: object, **_kwargs: object) -> bytes:
        pytest.fail("Post-wake verification must not hash weight tensor bytes")

    try:
        for rank, (worker, host, controller) in enumerate(zip(workers, hosts, controllers, strict=True)):
            runner = SimpleNamespace(get_model=lambda host=host: host)
            pending = worker.isoexec_prepare_weight_update()
            assert pending["phase"] == "UPDATING" and pending["status"] == "ok"
            with pytest.raises(Refusal, match="UPDATING"):
                replay(runner)
            worker.skyrl_start_weight_update(False)
            with pytest.raises(Refusal, match="UPDATING"):
                replay(runner)
            assert native_calls == ["replay"] * rank
            message = {"handshake": api.handshake(host), "weight_version": version, "layout": "full",
                       "source_identity": controller.identity}
            worker._skyrl_load_kernel_weights([(SENTINEL_HANDSHAKE, encode_json(message))])
            worker._skyrl_load_kernel_weights(payload[:2])
            with pytest.raises((Refusal, ShardError), match="UPDATING|not been admitted"):
                host.runtime.require_admission()
            worker._skyrl_load_kernel_weights(payload[2:] + list(sentinels(version, digest_of(payload), device="cpu")))
            applied = worker.skyrl_finish_weight_update()
            assert applied["phase"] == "APPLIED" and controller.phase is SyncPhase.APPLIED
            assert state_of(host).weight_version == "0"
            with pytest.raises(Refusal, match="APPLIED"):
                replay(runner)
            # Even a controller audit scope cannot authorize an external replay.
            with controller.audit_scope(), pytest.raises(Refusal, match="APPLIED"):
                replay(runner)
            with pytest.raises(Refusal, match="paused framework operation"):
                worker.isoexec_verify_after_wake()
            assert controller.phase is SyncPhase.APPLIED
            with monkeypatch.context() as post_wake:
                # The post-wake seam verifies and publishes local readiness without reading weight bytes.
                post_wake.setattr("isoexec.checks.weights.tensor_digest", unexpected_digest)
                completed.append(worker.isoexec_verify_after_wake(complete=True, **{RPC_REPLY_FLAG: True}))
            assert (completed[-1]["phase"] == "READY" and completed[-1]["status"] == "ok"
                    and completed[-1]["model_api_version"] == 2
                    and completed[-1]["applied_sha256"] == applied["applied_sha256"])
            assert controller.phase is SyncPhase.READY and state_of(host).weight_version == version
            replay(runner)
            with monkeypatch.context() as post_wake:
                post_wake.setattr("isoexec.checks.weights.tensor_digest", unexpected_digest)
                assert worker.isoexec_verify_after_wake()["phase"] == "READY"
        assert native_calls == ["replay", "replay"]

        worker, host, controller = workers[1], hosts[1], controllers[1]
        assert worker.isoexec_abort_weight_update("framework operation failed after local completion")["phase"] == "FAILED"
        assert controller.phase is SyncPhase.FAILED and state_of(host).weight_version == version
        with pytest.raises(Refusal, match="FAILED"):
            replay(SimpleNamespace(get_model=lambda: host))

        worker, host, controller = workers[0], hosts[0], controllers[0]
        worker.skyrl_start_weight_update(False)
        message = {"handshake": api.handshake(host), "weight_version": "v2:2", "layout": "full",
                   "source_identity": controller.identity}
        worker._skyrl_load_kernel_weights([(SENTINEL_HANDSHAKE, encode_json(message))])
        worker._skyrl_load_kernel_weights(payload + list(sentinels("v2:2", "00" * 32, device="cpu")))
        with pytest.raises(Refusal, match="final digest"):
            worker.skyrl_finish_weight_update()
        assert controller.phase is SyncPhase.FAILED and state_of(host).weight_version == version
        with pytest.raises(Refusal, match="FAILED"):
            replay(SimpleNamespace(get_model=lambda: host))
        parameter = host.runtime.prepared.module.get_parameter("lexicon.weight")
        parameter.data = parameter.data.clone()
        # Refuse before automatic checkpoint recovery or any new payload copy.
        worker.isoexec_abort_weight_update("fleet update failed")
        with pytest.raises(Refusal, match="retire its native CUDA graphs"):
            worker.skyrl_start_weight_update(False)
        assert state_of(host).weight_version == version
    finally:
        for host in hosts:
            host.close()
