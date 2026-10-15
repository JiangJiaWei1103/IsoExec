"""Raw-session ownership and native ABI delegation, without CUDA execution."""

from types import MethodType, SimpleNamespace as NS

import pytest
import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.runtimes.vllm.rpc_v028 import RPC_REPLY_FLAG
from isoexec.runtimes.vllm.weight_session_v028 import VLLM028WeightSession
from isoexec.runtimes.vllm.residency_v028 import owner_collective_rpc


def owner():
    events = []
    model = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    engine = NS(model=model, model_config=object(),
                reset_weight_update_target=lambda: events.append("reset_target"),
                start_weight_update=lambda: pytest.fail("checkpoint reload must not replace raw storage"),
                finish_weight_update=lambda: pytest.fail("checkpoint finalize must not repack raw storage"))
    worker = NS(weight_transfer_engine=engine, _weight_update_active=False, _weight_update_is_draft=False,
                vllm_config=NS(model_config=NS(dtype=torch.bfloat16, quantization=None),
                               speculative_config=None, lora_config=None),
                model_runner=NS(reset_lora_state=lambda: events.append("reset_lora")))

    def start():
        assert not worker._weight_update_active
        worker.weight_transfer_engine.start_weight_update()
        worker._weight_update_active, worker._weight_update_is_draft = True, False
        events.append("native_start")

    def finish():
        assert worker._weight_update_active
        worker.weight_transfer_engine.finish_weight_update()
        worker.weight_transfer_engine.reset_weight_update_target()
        worker._weight_update_active = False
        worker.model_runner.reset_lora_state()
        events.append("native_finish")

    worker.start_weight_update, worker.finish_weight_update = start, finish
    return worker, model, events


def test_raw_adapter_delegates_native_owner_and_aborts_partial_start_without_pointer_change():
    worker, model, events = owner()
    session = VLLM028WeightSession(worker, model, backend="nccl", version="0.28.0")
    parameter, pointer = model.weight, model.weight.data_ptr()
    with pytest.raises(Refusal, match="checkpoint-format"):
        session.start(is_checkpoint_format=True)
    assert not worker._weight_update_active and worker.weight_transfer_engine is session.engine
    session.start(is_checkpoint_format=False)
    assert worker._weight_update_active
    session.finish()
    assert not worker._weight_update_active and events == ["native_start", "reset_target", "reset_lora", "native_finish"]
    assert model.weight is parameter and model.weight.data_ptr() == pointer
    start = worker.start_weight_update

    def fail_after_native_flag():
        start()
        raise RuntimeError("partial native start")

    worker.start_weight_update = fail_after_native_flag
    with pytest.raises(RuntimeError, match="partial"):
        session.start(is_checkpoint_format=False)
    session.abort()
    assert not worker._weight_update_active and not session.active
    foreign = object()
    worker.weight_transfer_engine, worker._weight_update_active = foreign, True
    session.abort()
    assert worker.weight_transfer_engine is foreign and worker._weight_update_active


def test_actual_vllm028_worker_start_finish_abi_preserves_raw_parameter_owner():
    # Runs against the actual pinned SDK in the CPU image; absent local SDK is
    # a skip, never replaced by a fake framework module or copied method body.
    native = pytest.importorskip("vllm.v1.worker.gpu_worker").Worker
    version = pytest.importorskip("vllm").__version__
    worker, model, events = owner()
    _pack_projection(model)
    for name in ("start_weight_update", "_start_weight_update", "_check_weight_transfer_engine", "finish_weight_update"):
        setattr(worker, name, MethodType(getattr(native, name), worker))
    session = VLLM028WeightSession(worker, model, backend="nccl", version=version)
    parameter, pointer = model.weight, model.weight.data_ptr()
    session.start(is_checkpoint_format=False)
    assert worker._weight_update_active
    session.finish()
    assert not worker._weight_update_active and events == ["reset_target", "reset_lora"]
    assert model.weight is parameter and model.weight.data_ptr() == pointer


@pytest.mark.parametrize("feature", ["quantization", "speculative", "lora", "dtype"])
def test_unsupported_native_profiles_refuse_before_any_flag_or_pointer_write(feature):
    worker, model, _events = owner()
    engine, pointer = worker.weight_transfer_engine, model.weight.data_ptr()
    if feature == "quantization":
        worker.vllm_config.model_config.quantization = "fp8"
    elif feature == "dtype":
        worker.vllm_config.model_config.dtype = torch.float16
    else:
        setattr(worker.vllm_config, feature + "_config", object())
    session = VLLM028WeightSession(worker, model, backend="nccl", version="0.28.0")
    with pytest.raises(Refusal, match="BF16 unquantized main-model"):
        session.start(is_checkpoint_format=False)
    assert worker.weight_transfer_engine is engine and not worker._weight_update_active
    assert model.weight.data_ptr() == pointer
    with pytest.raises(Refusal, match="only IPC/NCCL"):
        VLLM028WeightSession(worker, model, backend="sharded_rdt", version="0.28.0")


@pytest.mark.parametrize('dp,index', [(1, 0), (2, 1)])
def test_post_wake_completion_records_core_version_after_all_workers_are_ready(dp: int, index: int):
    prefix = '' if dp == 1 else f'dp:{index}/rpc:'
    rows = [dict(slot_id=f'{prefix}{rank}', gpu_uuid=f"gpu{rank}", model_api_version=2, status="ok", phase="READY",
                 source_identity="source", weight_version="producer:1") for rank in range(2)]
    core = NS(vllm_config=NS(additional_config={"isoexec": {"model_source": {"api_version": 2}}},
                            parallel_config=NS(world_size=2, data_parallel_size=dp, data_parallel_index=index)),
              is_scheduler_paused=lambda: True,
              model_executor=NS(collective_rpc=lambda *_args, **_kwargs: rows), version="0")
    core.set_weight_version = lambda version: setattr(core, "version", version)
    core.get_weight_version = lambda: core.version
    rpc = owner_collective_rpc(lambda *_args, **_kwargs: rows, version="0.28.0")
    result = rpc(core, "isoexec_verify_after_wake", kwargs={"complete": True})
    assert result == rows and core.version == "producer:1"
    core.get_weight_version = lambda: "stale"
    with pytest.raises(Refusal, match="readback"):
        rpc(core, "isoexec_verify_after_wake", kwargs={"complete": True})
    rows.pop()
    with pytest.raises(Refusal, match="every native worker READY"):
        rpc(core, "isoexec_verify_after_wake", kwargs={"complete": True})


def test_completion_requires_paused_core_before_worker_dispatch():
    calls = []
    core = NS(
        vllm_config=NS(
            additional_config={"isoexec": {"model_source": {"api_version": 2}}},
            parallel_config=NS(world_size=1, data_parallel_size=1),
        ),
        is_scheduler_paused=lambda: False,
        model_executor=NS(),
    )

    def original(*_args, **_kwargs):
        calls.append("worker")
        return []

    rpc = owner_collective_rpc(original, version="0.28.0")
    with pytest.raises(Refusal, match="paused scheduler"):
        rpc(core, "isoexec_verify_after_wake", kwargs={"complete": True})
    assert calls == []


def test_completion_rejects_positional_flag_before_worker_dispatch():
    calls = []
    core = NS(
        vllm_config=NS(
            additional_config={"isoexec": {"model_source": {"api_version": 2}}},
            parallel_config=NS(world_size=1, data_parallel_size=1),
        ),
        is_scheduler_paused=lambda: True,
        model_executor=NS(),
    )

    def original(*_args, **_kwargs):
        calls.append("worker")
        return []

    rpc = owner_collective_rpc(original, version="0.28.0")
    with pytest.raises(Refusal, match="named arguments only"):
        rpc(core, "isoexec_verify_after_wake", args=(True,))
    assert calls == []


def test_v1_and_noncompletion_verify_calls_never_record_a_core_version():
    calls = []

    def original(_core, method, **kwargs):
        calls.append((method, kwargs["kwargs"]))
        return [{"phase": "VERIFIED"}]

    v1 = NS(
        vllm_config=NS(
            additional_config={"isoexec": {"model_source": {"api_version": 1}}},
            parallel_config=NS(world_size=1, data_parallel_size=1),
        )
    )
    rpc = owner_collective_rpc(original, version="0.28.0")
    assert rpc(v1, "isoexec_verify_after_wake", kwargs={"complete": True}) == [{"phase": "VERIFIED"}]
    assert calls.pop() == ("isoexec_verify_after_wake", {"complete": True})

    v2 = NS(
        vllm_config=NS(
            additional_config={"isoexec": {"model_source": {"api_version": 2}}},
            parallel_config=NS(world_size=1, data_parallel_size=1),
        )
    )
    assert rpc(v2, "isoexec_verify_after_wake") == [{"phase": "VERIFIED"}]
    method, kwargs = calls.pop()
    assert method == "isoexec_verify_after_wake" and kwargs == {RPC_REPLY_FLAG: True}


def test_raw_storage_refusal_identifies_parameter_metadata_before_native_mutation():
    worker, model, _events = owner()
    engine = worker.weight_transfer_engine
    model.weight = nn.Parameter(model.weight.to(torch.float16))
    session = VLLM028WeightSession(worker, model, backend="nccl", version="0.28.0")
    with pytest.raises(Refusal) as caught:
        session.start(is_checkpoint_format=False)
    assert "weight: type=torch.nn.parameter.Parameter, dtype=torch.float16, device=cpu" in str(caught.value)
    assert worker.weight_transfer_engine is engine and not worker._weight_update_active and not session.active


def _pack_projection(model):
    from isoexec.nn import Attention, place
    from isoexec.ops.mm.packed_proj import pack_site
    from isoexec.ops.table import OpTable
    from isoexec.runtimes.parallel import trivial_placement

    projection = Attention(hidden=4, heads=1, kv_heads=1, head_dim=4, rope_theta=10000.0, device="cpu")
    place(projection, trivial_placement(), prefix="projection", op_table=OpTable(mode="reference"))
    model.add_module("projection", projection)
    packed = pack_site(projection)
    assert packed is not None and type(projection.q) is not nn.Parameter
    return projection, packed


def test_provider_watched_projection_parameters_keep_raw_copy_aliases_and_reject_foreign_types():
    from isoexec.ops.moe.moe_sm90 import param_storage
    from isoexec.runtimes.megatron.optimizer_copy import copy_policy_errors
    from isoexec.storage.parameter import supports_inplace_parameter_copy

    worker, model, _events = owner()
    projection, packed = _pack_projection(model)
    parameters = tuple(model.named_parameters())
    pointers = tuple((id(parameter), parameter.data_ptr()) for _, parameter in parameters)
    assert all(supports_inplace_parameter_copy(parameter) for _, parameter in parameters)
    assert not copy_policy_errors(NS(), model.parameters())
    session = VLLM028WeightSession(worker, model, backend="nccl", version="0.28.0")
    session.start(is_checkpoint_format=False)
    with torch.no_grad():
        projection.q.copy_(torch.full_like(projection.q, 3.0))
    assert torch.equal(packed[:projection.q.shape[0]], projection.q)
    session.finish()
    assert tuple((id(parameter), parameter.data_ptr()) for _, parameter in model.named_parameters()) == pointers

    class ForeignParameter(nn.Parameter):
        _ix_unwatched = nn.Parameter  # An attribute is not a provider receipt.

    foreign = ForeignParameter(torch.ones(1, dtype=torch.bfloat16))
    assert not supports_inplace_parameter_copy(foreign)
    foreign.__class__ = param_storage.watched_class(type(foreign))
    assert not supports_inplace_parameter_copy(foreign)
    model.register_parameter("foreign", foreign)
    with pytest.raises(Refusal, match="foreign: type="):
        session.start(is_checkpoint_format=False)
    assert not worker._weight_update_active and not session.active
