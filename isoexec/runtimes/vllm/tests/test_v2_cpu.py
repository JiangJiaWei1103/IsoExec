"""Native-free V2 adapter checks exercise generated programs and real metadata."""

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.prepare import ModelPreparation, materialize_stage
from isoexec.model.v2.sharding import tensor_plan_facts
from isoexec.model.v2.tests.test_capture_cpu import Model
from isoexec.model.v2.text import text_inputs, text_roots
from isoexec.model.v2.weights import CheckpointMapping
from isoexec.nn import Attention, GDN, place
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.runtimes.vllm import engagement, v2
from isoexec.schema import Axis, ShardError


def _raw_config(**fields):
    return {"model_type": "llama", "architectures": ["Model"], **fields}


@pytest.fixture
def cached_author(tmp_path: Path, monkeypatch):
    import importlib
    import sys
    from isoexec.model.v2.source import ModelSource
    from isoexec.runtimes.vllm import preinstance

    package = tmp_path / "cached_v2_test_author"
    package.mkdir()
    (package / "model.py").write_text(
        "from isoexec.model.v2.tests.test_capture_cpu import Model as FixtureModel\n"
        "from isoexec.nn import GDN, MoE\n"
        "BUILDS = 0\n"
        "class Model(FixtureModel):\n"
        "    def __init__(self, config):\n"
        "        global BUILDS\n"
        "        BUILDS += 1\n"
        "        super().__init__()\n"
        "        self.units[0].mix = GDN(hidden=16, key_heads=2, value_heads=4,\n"
        "                                 key_head_dim=4, value_head_dim=4, conv_kernel=int(getattr(config, 'conv', 4)))\n"
        "        if getattr(config, 'experts', 0):\n"
        "            self.units[0].ffn = MoE(hidden=16, num_experts=config.experts, top_k=2, intermediate=32)\n"
    )
    (package / "weight.py").write_text("raise RuntimeError('metadata queries must not load weights')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    preinstance._clear_cache()
    try:
        yield ModelSource(package.name)
    finally:
        preinstance._clear_cache()
        for name in tuple(sys.modules):
            if name == package.name or name.startswith(package.name + "."):
                sys.modules.pop(name)


def test_cli_compilation_dataclass_survives_v2_registration_without_mutation(cached_author, monkeypatch):
    from isoexec.runtimes.vllm import registration
    @dataclass
    class Passes:
        enable_sp: bool = True
        optional_native_flag: bool | None = None
    @dataclass
    class Compilation:
        mode: int = 3
        pass_config: Passes = field(default_factory=Passes)
        cudagraph_num_of_warmups: int = 0
    original = Compilation()
    monkeypatch.setattr(registration, 'register_plugin', lambda: None)
    kwargs = {'tensor_parallel_size': 2, 'compilation_config': original}
    result = v2.register_v2(cached_author, _raw_config(), checkpoint='unopened/checkpoint', engine_kwargs=kwargs,
                           engine_sp=True, cudagraph_mode='NONE')
    actual = result['compilation_config']
    assert actual['mode'] == 0 and actual['cudagraph_num_of_warmups'] == 1
    assert actual['pass_config']['enable_sp'] and actual['pass_config']['fuse_gemm_comms'] is False
    assert 'optional_native_flag' not in actual['pass_config']
    assert original.mode == 3 and original.cudagraph_num_of_warmups == 0
    assert original.pass_config == Passes()


def test_skyrl_native_receive_backends_register_v2(cached_author, monkeypatch):
    from isoexec.runtimes.vllm import registration

    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    for backend in ("skyrl_ipc", "skyrl_nccl"):
        result = v2.register_v2(
            cached_author,
            _raw_config(),
            checkpoint="unopened/checkpoint",
            engine_kwargs={"weight_transfer_config": {"backend": backend}},
            cudagraph_mode="NONE",
        )
        assert result["weight_transfer_config"] == {"backend": backend}


def test_preinstance_cache_shares_registration_queries_and_preserves_capture_identity(cached_author, monkeypatch):
    import os
    from isoexec.runtimes.vllm import preinstance, registration
    from isoexec.runtimes.trainer_installs import TRAINER_ENV

    captures = []
    original_capture = preinstance.capture

    def counted(*args, **kwargs):
        captures.append(1)
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(preinstance, "capture", counted)
    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    monkeypatch.setattr(v2, "_conv_layout", lambda: "DS")
    monkeypatch.setattr(v2, "_min_pages", lambda: False)
    for name in (*TRAINER_ENV, "VLLM_USE_V2_MODEL_RUNNER"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
        monkeypatch.delenv(name)
    raw = _raw_config(conv=4, tag=True)
    with pytest.raises(ValueError, match="require an IPC or NCCL receive engine"):
        v2.register_v2(cached_author, raw, checkpoint="unopened/checkpoint",
                       engine_kwargs={"weight_transfer_config": {"backend": "sharded_rdt"}})
    assert not captures
    result = v2.register_v2(cached_author, raw, checkpoint="unopened/checkpoint",
                            engine_kwargs={"max_num_batched_tokens": 32}, cudagraph_mode="NONE")
    config = SimpleNamespace(additional_config=result["additional_config"],
                             scheduler_config=SimpleNamespace(max_num_batched_tokens=32),
                             parallel_config=SimpleNamespace(tensor_parallel_size=1))
    assert result["hf_overrides"]["architectures"] == [v2.ARCH_HYBRID]
    assert v2.V2VLLMHybridWrapper.get_mamba_state_shape_from_config(config) == ((32, 3), (4, 4, 4))
    assert v2.V2VLLMHybridWrapper.get_mamba_state_dtype_from_config(config) == (torch.bfloat16, torch.float32)
    facts = v2.metadata_for_config(config)
    assert facts.has_gdn and facts.layer_count == 2 and facts.capture_profile.max_tokens == 32
    assert len(captures) == 1
    assert not hasattr(facts, "inventory") and not hasattr(facts, "program")
    with pytest.raises(TypeError):
        cast(dict[str, object], facts.contract.op_facts)["units.0.mix"] = None
    config.parallel_config.tensor_parallel_size = 2
    assert v2.V2VLLMHybridWrapper.get_mamba_state_shape_from_config(config) == ((16, 3), (2, 4, 4))
    monkeypatch.setattr(v2, "_conv_layout", lambda: "SD")
    assert v2.V2VLLMHybridWrapper.get_mamba_state_shape_from_config(config) == ((3, 16), (2, 4, 4))
    assert len(captures) == 1  # Projection policy never changes global capture.
    config.additional_config["isoexec"]["raw_model_config"] = _raw_config(conv=8, tag=True)
    assert v2.V2VLLMHybridWrapper.get_mamba_state_shape_from_config(config) == ((7, 16), (2, 4, 4))
    assert len(captures) == 2
    changes: tuple[tuple[dict[str, Any], Literal["trainer", "engine"], int], ...] = (
        (_raw_config(tag=True, conv=4), "engine", 32), (_raw_config(conv=4, tag=1), "engine", 32),
        (raw, "trainer", 32), (raw, "engine", 48),
    )
    for changed, profile, bound in changes:
        preinstance.preinstance_facts(cached_author, changed, max_tokens=bound, input_profile=profile)
    assert len(captures) == 6  # Mapping order, scalar type, input profile and bound are distinct.
    with torch.no_grad():
        assert not preinstance.preinstance_facts(cached_author, raw, max_tokens=32).capture_profile.grad_enabled
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert preinstance.preinstance_facts(cached_author, raw, max_tokens=32).capture_profile.default_dtype == "torch.float32"
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(previous_dtype)
    preinstance.preinstance_facts(cached_author, _raw_config(conv=4, tag=2), max_tokens=32)
    assert len(captures) == 8 and len(preinstance._CACHE) == 8
    preinstance.preinstance_facts(cached_author, raw, max_tokens=32)
    assert len(captures) == 8  # Ambient float64 reuses the effective FP32 profile.
    preinstance.preinstance_facts(cached_author, _raw_config(conv=4, tag=3), max_tokens=32)
    preinstance.preinstance_facts(cached_author, _raw_config(conv=8, tag=True), max_tokens=32)
    assert len(captures) == 10  # The actual least-recently-used conv8 entry was evicted.
    assert raw == _raw_config(conv=4, tag=True) and not torch.cuda.is_initialized()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: pytest.fail("cache key must not initialize CUDA"))
    with torch.device("cuda"):
        assert preinstance._profile(32, "engine").default_device == "cuda"


def test_owned_ep_rejects_graph_capture_before_build_and_retains_explicit_eager_axes(cached_author, monkeypatch):
    from isoexec.runtimes.vllm import preinstance, registration

    monkeypatch.setattr(registration, "register_plugin", lambda: None)
    kwargs = {"tensor_parallel_size": 2, "pipeline_parallel_size": 2, "data_parallel_size": 2,
              "max_num_batched_tokens": 32, "additional_config": {"isoexec": {"engine_ep": 4}}}
    raw = _raw_config(experts=8)
    for mode in (None, "FULL", "FULL_DECODE_ONLY"):
        with pytest.raises(ValueError, match="explicit cudagraph_mode='NONE'"):
            v2.register_v2(cached_author, raw, checkpoint="unopened/checkpoint", engine_kwargs=kwargs,
                           cudagraph_mode=mode)
    assert not preinstance._CACHE
    result = v2.register_v2(cached_author, raw, checkpoint="unopened/checkpoint", engine_kwargs=kwargs,
                            cudagraph_mode="NONE")
    assert [result[name] for name in ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size")] == [2, 2, 2]
    assert result["additional_config"]["isoexec"]["engine_ep"] == 4
    assert result["enforce_eager"] and result["compilation_config"]["cudagraph_mode"] == "NONE"
    assert kwargs["additional_config"] == {"isoexec": {"engine_ep": 4}}
    model = cached_author.build_meta(raw)
    inputs = text_inputs(model, device="cpu")
    metadata = prepare_metadata(model, capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes))
    config = SimpleNamespace(
        additional_config=result["additional_config"], use_v2_model_runner=False,
        model_config=SimpleNamespace(logprobs_mode="raw_logprobs", disable_cascade_attn=True,
                                     dtype=torch.bfloat16, quantization=None, is_moe=True),
        parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2, data_parallel_size=2,
                                        world_size=4, decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                        enable_expert_parallel=False, enable_eplb=False, enable_dbo=False),
        cache_config=SimpleNamespace(cache_dtype="auto", enable_prefix_caching=False),
        compilation_config=SimpleNamespace(mode=0, cudagraph_mode=SimpleNamespace(name="NONE"),
                                           pass_config=SimpleNamespace(enable_sp=False)),
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        structured_outputs_config=SimpleNamespace(backend="auto"), lora_config=None,
        kv_transfer_config=None, speculative_config=None,
    )
    v2.validate_native_config(config, metadata)
    config.compilation_config.cudagraph_mode.name = "FULL_DECODE_ONLY"
    with pytest.raises(v2.BindingError, match="explicit cudagraph_mode='NONE'"):
        v2.validate_native_config(config, metadata)
    config.compilation_config.cudagraph_mode.name = "NONE"
    config.model_config.is_moe = False
    with pytest.raises(v2.BindingError, match="native MoE classification"):
        v2.validate_native_config(config, metadata)


def test_sleep_capability_is_derived_from_registered_state_providers():
    from isoexec.nn.mla import LatentAttention as MLA
    from isoexec.runtimes.vllm.state_providers import sleep_levels

    model = Model()
    model.units[0].mix = Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000.0)
    inputs = text_inputs(model, device="cpu")
    metadata = prepare_metadata(model, capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes))
    assert sleep_levels(metadata.contract) == (1, 2)
    model.units[1].mix = MLA(hidden=16, heads=2, q_lora_rank=4, kv_lora_rank=4,
                             qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4, rope_theta=10000.0)
    metadata = prepare_metadata(model, capture(model, inputs.args, inputs.kwargs, dynamic_shapes=inputs.dynamic_shapes))
    assert sleep_levels(metadata.contract) == (1,)


def test_preinstance_cache_failure_concurrency_and_process_reset(cached_author, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from isoexec.runtimes.vllm import preinstance

    entered, release, second_started = Event(), Event(), Event()
    original_capture = preinstance.capture
    attempts = []

    def controlled(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("metadata capture failed")
        entered.set()
        assert release.wait(10)
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(preinstance, "capture", controlled)
    raw = _raw_config(conv=4)
    with pytest.raises(RuntimeError, match="metadata capture failed"):
        preinstance.preinstance_facts(cached_author, raw, max_tokens=32)
    assert not preinstance._CACHE

    def another_query():
        second_started.set()
        return preinstance.preinstance_facts(cached_author, raw, max_tokens=32)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(preinstance.preinstance_facts, cached_author, raw, max_tokens=32)
        assert entered.wait(10)
        second = pool.submit(another_query)
        assert second_started.wait(10)
        release.set()
        assert first.result(timeout=15) is second.result(timeout=15)
    assert len(attempts) == 2  # Failure was not cached; concurrent retry captured once.
    previous_lock = preinstance._LOCK
    preinstance._after_fork()
    assert not preinstance._CACHE and preinstance._LOCK is not previous_lock


class CarryModel(Model):
    def forward(self, input_ids, seq, *, factor=1.0):
        original = self.lexicon(input_ids)
        hidden = original
        for unit in self.units:
            hidden = unit(hidden, seq)
        return self.readout(self.finish(hidden + original) * factor)


class IntermediateTensors:
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.tensors[name]


def _native(monkeypatch, sequence: Any):
    native = v2._native

    def get_module(name: str):
        if name == "vllm.sequence":
            return SimpleNamespace(IntermediateTensors=IntermediateTensors)
        if name == "vllm.forward_context":
            return SimpleNamespace(get_forward_context=lambda: SimpleNamespace(attn_metadata=sequence))
        return native(name)

    monkeypatch.setattr(v2, "_native", get_module)


def _prepare(tmp_path: Path, mixer: nn.Module | None = None):
    from isoexec.model.v2.runtime import RuntimeStage

    model = CarryModel()
    if mixer is not None:
        model.units[0].mix = mixer
    model.eval()
    examples = text_inputs(model, device="cpu", profile="engine")
    graph = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    metadata = prepare_metadata(model, graph)
    preparation = ModelPreparation(metadata, tensor_plan_facts(model, metadata.inventory),
                                   CheckpointMapping((), metadata.inventory))
    checkpoint = tmp_path / "model.safetensors"
    rng = torch.Generator().manual_seed(28)
    save_file({name: (torch.randn(item.shape, generator=rng) * 0.02).bfloat16()
               for name, item in metadata.inventory.items()}, str(checkpoint))
    stages = partition(graph, ((0, 1), (1, 2)))
    prepared = tuple(materialize_stage(stage, preparation,
                                      replace(trivial_placement(side="engine"), pp=Axis(2, rank)),
                                      device="cpu", checkpoint=checkpoint, op_table=OpTable(mode="reference"))
                     for rank, stage in enumerate(stages))
    return model, checkpoint, tuple(RuntimeStage(stage) for stage in prepared)


def test_v2_pp_payload_and_sampled_head_run_original_program_once(tmp_path: Path, monkeypatch):
    source, checkpoint, runtimes = _prepare(tmp_path)
    ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int32)
    positions = torch.tensor([0, 1, 0, 1, 2, 3], dtype=torch.int64)
    sequence = SimpleNamespace(query_start_loc=torch.tensor([0, 2, 6], dtype=torch.int32),
                               max_query_len=4, max_seq_len=7, num_actual_tokens=6)
    _native(monkeypatch, sequence)
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}),
                             cache_config=SimpleNamespace(), model_config=SimpleNamespace(enable_sleep_mode=False))
    wrappers = tuple(v2.V2VLLMWrapper(vllm_config=config, runtime=runtime) for runtime in runtimes)
    assert wrappers[0].embed_input_ids(ids).shape == (6, 16)
    with pytest.raises(v2.BindingError, match="first V2 stage"):
        wrappers[-1].embed_input_ids(ids)
    assert all(parameter.is_meta for parameter in source.parameters())
    # Native _dummy_run profiles with attn_metadata=None before building the
    # cache. Exercise both real authored PP programs and the strict root guard.
    contexts = []
    original_context = v2._text_sequence_context

    def profile_context(*args, **kwargs):
        seq = original_context(*args, **kwargs)
        contexts.append(seq)
        return seq

    monkeypatch.setattr(v2, "_text_sequence_context", profile_context)
    _native(monkeypatch, None)
    profile_positions = torch.arange(ids.numel(), dtype=torch.int64)
    profile_payload = wrappers[0](input_ids=ids, positions=profile_positions)
    profile_hidden = wrappers[-1](input_ids=None, positions=profile_positions, intermediate_tensors=profile_payload)
    assert profile_hidden.shape == (ids.numel(), 16)
    assert [(seq.max_q, seq.max_kv) for seq in contexts] == [(ids.numel(), ids.numel())] * 2
    assert all(seq.cu_seqlens.tolist() == [0, ids.numel()] for seq in contexts)
    monkeypatch.setattr(v2, "_text_sequence_context", original_context)
    _native(monkeypatch, sequence)
    counts = [0, 0, 0]
    handles = []
    for index, wrapper in enumerate(wrappers):
        held = wrapper.logical_model.get_submodule(f"units.{index}.ffn")
        handles.append(held.register_forward_hook(lambda *args, index=index: counts.__setitem__(index, counts[index] + 1)))
    handles.append(wrappers[-1].logical_model.get_submodule("readout").register_forward_hook(
        lambda *args: counts.__setitem__(2, counts[2] + 1)))
    try:
        payload = wrappers[0](input_ids=ids, positions=positions)
        assert isinstance(payload, IntermediateTensors)
        assert len(runtimes[0].activation_outputs) == 2
        assert payload.tensors[v2.TOKEN_IDS_KEY].dtype == torch.int64
        receive = wrappers[-1].make_empty_intermediate_tensors(6, torch.bfloat16, torch.device("cpu"))
        assert receive.tensors.keys() == payload.tensors.keys()
        for name, value in payload.tensors.items():
            assert receive.tensors[name].shape == value.shape and receive.tensors[name].dtype == value.dtype
            receive.tensors[name].copy_(value)
        hidden = wrappers[-1](input_ids=None, positions=positions, intermediate_tensors=receive)
        assert counts == [1, 1, 0]
        rows = torch.tensor([1, 4], dtype=torch.int64)
        logits = wrappers[-1].compute_logits(hidden[rows])
        assert logits.shape == (2, 32) and logits.dtype == torch.float32
        assert counts == [1, 1, 1]
        from isoexec.runtimes.vllm.bindings import engine_sequence_context

        reference = CarryModel("cpu").eval()
        with torch.no_grad():
            for name, parameter in reference.named_parameters():
                parameter.copy_(load_file(str(checkpoint))[name])
        place(reference, trivial_placement(), op_table=OpTable(mode="reference"))
        seq = engine_sequence_context(ids.to(torch.int64), positions, query_start_loc=sequence.query_start_loc,
                                      max_query_len=4, max_seq_len=7, num_tokens=6)
        assert torch.equal(logits, reference(ids.to(torch.int64), seq)[rows])
        with pytest.raises(v2.BindingError, match="terminal LMHead"):
            wrappers[0].compute_logits(hidden)
        names = dict(wrappers[-1].named_parameters(remove_duplicate=False))
        assert all(name.startswith("stage.") for name in names)
        runtimes[-1].prepared.load(checkpoint)
        with pytest.raises(ShardError, match="stale"):
            wrappers[-1].compute_logits(hidden[rows])
        with pytest.raises(ShardError, match="Phase 6 cross-stage replica synchronization"):
            runtimes[-1].revalidate()
        wrappers[-1].close()
        with pytest.raises(v2.BindingError, match="closed"):
            wrappers[-1].compute_logits(hidden[rows])
    finally:
        for handle in handles:
            handle.remove()
        for wrapper in wrappers:
            wrapper.close()


def test_execute_model_scope_covers_replay_eager_and_exception_lifecycle(tmp_path: Path):
    from isoexec.runtimes.vllm.bindings import engine_sequence_context

    _source, _checkpoint, runtimes = _prepare(tmp_path)
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    seq = engine_sequence_context(ids, positions, query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
                                  max_query_len=4, max_seq_len=4, num_tokens=4)
    roots = text_roots(ids, seq)
    first, last = runtimes
    first.admit()
    payload = first.run(roots)
    activations = {value.name: tensor for value, tensor in zip(first.activation_outputs, payload, strict=True)}
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        cache_config=SimpleNamespace(),
        model_config=SimpleNamespace(enable_sleep_mode=False),
        parallel_config=SimpleNamespace(use_ubatching=False, distributed_executor_backend="uni"),
    )
    v2.attach_engine_head(last.prepared)
    host = v2.V2VLLMWrapper(vllm_config=config, runtime=last, resources=v2.VLLMResources(config))
    runner = SimpleNamespace(get_model=lambda: host)
    replay_calls = []
    replay = engagement.after_stage_forward(lambda _runner: replay_calls.append("replay"), IntermediateTensors)

    try:
        host.runtime.invalidate()
        with pytest.raises(ShardError, match="not been admitted"):
            replay(runner)
        assert replay_calls == []

        host.runtime.revalidate()
        replay(runner)
        assert replay_calls == ["replay"]

        eager_calls = []

        def eager(_runner):
            eager_calls.append("eager")
            hidden = host.runtime.forward_body(roots, activations)
            return host.runtime.compute_logits(*hidden)

        execute = engagement.after_stage_forward(eager, IntermediateTensors)
        with (
            patch.object(host.runtime, "require_full_admission",
                         wraps=host.runtime.require_full_admission) as full_admission,
            patch.object(host.runtime, "require_admission",
                         wraps=host.runtime.require_admission) as admission,
        ):
            expected = execute(runner)
            assert isinstance(expected, torch.Tensor)
            assert full_admission.call_count == 1
            assert admission.call_count == 4
            actual = execute(runner)
            assert isinstance(actual, torch.Tensor)
            assert torch.equal(actual, expected)
            assert full_admission.call_count == 2
            assert admission.call_count == 8

            def fail(current):
                eager(current)
                raise RuntimeError("runner failed")

            with pytest.raises(RuntimeError, match="runner failed"):
                engagement.after_stage_forward(fail, IntermediateTensors)(runner)
            actual = execute(runner)
            assert isinstance(actual, torch.Tensor)
            assert torch.equal(actual, expected)

            before_full, before_admission = full_admission.call_count, admission.call_count
            config.parallel_config.use_ubatching = True
            actual = execute(runner)
            assert isinstance(actual, torch.Tensor)
            assert torch.equal(actual, expected)
            assert full_admission.call_count - before_full == 5
            assert admission.call_count - before_admission == 4
        assert eager_calls == ["eager"] * 5
    finally:
        host.close()


def test_global_cache_queries_use_state_refs_with_arbitrary_component_paths():
    model = Model()
    model.units[0].mix = GDN(hidden=16, key_heads=2, value_heads=4, key_head_dim=4,
                            value_head_dim=4, conv_kernel=4)
    examples = text_inputs(model, device="cpu", profile="engine")
    graph = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    metadata = prepare_metadata(model, graph)
    assert metadata.contract.state_refs[0].module_path == "units.0.mix"
    assert v2.mamba_state_shapes(metadata, tp=2) == ((16, 3), (2, 4, 4))
    assert v2.mamba_state_dtypes(metadata) == (torch.bfloat16, torch.float32)
    model.units[1].mix = GDN(hidden=16, key_heads=2, value_heads=4, key_head_dim=4,
                            value_head_dim=4, conv_kernel=8)
    graph = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    with pytest.raises(v2.BindingError, match="different cache shapes"):
        v2.mamba_state_shapes(prepare_metadata(model, graph), tp=2)


@pytest.mark.parametrize("mrope", [False, True])
def test_v2_native_positions_match_declared_root_rank_and_dynamic_capture_layout(mrope):
    model = Model()
    if mrope:
        model.units[0].mix = Attention(hidden=16, heads=4, kv_heads=2, head_dim=4,
                                      rope_theta=10000, mrope_section=(1, 1, 0))
    examples = text_inputs(model, device="cpu", profile="engine")
    graph = capture(model, examples.args, examples.kwargs, dynamic_shapes=examples.dynamic_shapes)
    metadata = prepare_metadata(model, graph)
    ids, captured_seq = examples.args
    native_buffer = torch.arange(12, dtype=torch.int64).repeat(3, 1)
    positions = native_buffer[:, :ids.numel()]
    assert not positions.is_contiguous()
    seq = v2._text_sequence_context(metadata, ids, positions, query_start_loc=captured_seq.cu_seqlens,
                                    max_query_len=captured_seq.max_q, max_seq_len=captured_seq.max_kv,
                                    num_tokens=ids.numel())
    assert seq.positions.shape == ((3, ids.numel()) if mrope else (ids.numel(),))
    assert seq.positions.is_contiguous() and seq.positions.storage_offset() == 0
    assert torch.equal(seq.positions, positions if mrope else positions[0])
    roots = text_roots(ids, seq)
    graph.program.get_submodule("_isoexec_export_input_guard")((roots["input_ids"], roots["seq"], 1.0))
    changed_rows = positions.clone()
    changed_rows[1, 0] += 1
    with pytest.raises(v2.BindingError, match="MRoPE sections differ"):
        v2._text_sequence_context(metadata, ids, changed_rows, query_start_loc=captured_seq.cu_seqlens,
                                  max_query_len=captured_seq.max_q, num_tokens=ids.numel())


def test_native_resource_cleanup_preserves_other_model_registration(tmp_path: Path, monkeypatch):
    mixer = Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000.0)
    _source, _checkpoint, runtimes = _prepare(tmp_path, mixer)
    other = nn.Module()
    context = {"other.cache": other}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context),
                             cache_config=SimpleNamespace())
    native = v2._native

    class FailedAttention(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            assert kwargs["num_heads"] == 4 and kwargs["num_kv_heads"] == 2
            context[kwargs["prefix"]] = self
            raise RuntimeError("native setup failed after registering its cache")

    monkeypatch.setattr(v2, "_native", lambda name: SimpleNamespace(Attention=FailedAttention)
                        if name == "vllm.model_executor.layers.attention" else native(name))
    resources = v2.VLLMResources(config)
    with pytest.raises(RuntimeError, match="native setup failed"):
        resources.bind(runtimes[0].prepared, prefix="owner")
    assert context == {"other.cache": other}
    with pytest.raises(v2.BindingError, match="closed"):
        resources.metadata()


def test_registered_state_provider_is_used_and_unknown_ops_refuse_before_allocation(tmp_path: Path, monkeypatch):
    from isoexec.core.bindings import BoundOp
    from isoexec.model.contract import ModelContract
    from isoexec.runtimes.vllm import state_providers
    from isoexec.state.contract import StateRef

    # This CPU resource exercises the extension seam, not a new native model or
    # backend qualification. Real resource ownership and binding remain in V2.
    _source, _checkpoint, runtimes = _prepare(tmp_path)
    prepared = runtimes[0].prepared
    ref = StateRef("units.0.cache", "testing.state", "testing.cache")
    creations = []

    class Consumer(nn.Module):
        stateful_op_id = ref.op_id
        binding: BoundOp | None = None

        def bind_stateful_op(self, op_id: str, binding: BoundOp) -> None:
            assert op_id == self.stateful_op_id and binding.op == op_id
            self.binding = binding

    consumer = Consumer()
    prepared.module.get_submodule("units.0").add_module("cache", consumer)
    other = nn.Module()
    context = {"other.cache": other}
    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))

    def realize(request: state_providers.StateResourceContext):
        assert request.ref == ref and request.module is consumer and request.tp == 1
        creations.append(request.name)
        resource = nn.Module()
        resource.register_buffer("value", torch.tensor(2.0))
        context[request.name] = resource
        return resource, BoundOp(ref.op_id, "cpu_test", None, "test.provider", fn=lambda x: x + resource.value)

    monkeypatch.setattr(state_providers, "_PROVIDERS", dict(state_providers._PROVIDERS))
    provider = state_providers.NativeStateProvider(ref.op_id, "resource", realize)
    state_providers.register_state_provider(provider)
    with pytest.raises(ValueError, match="already registered"):
        state_providers.register_state_provider(provider)
    unknown = replace(ref, op_id="testing.unsupported")
    prepared.module.plan = replace(prepared.module.plan, contract=ModelContract((), (ref, unknown)))
    failed = v2.VLLMResources(config)
    with pytest.raises(v2.BindingError, match="no native resource provider"):
        failed.bind(prepared, prefix="owner")
    assert not creations and context == {"other.cache": other} and failed.closed
    prepared.module.plan = replace(prepared.module.plan, contract=ModelContract((), (ref,)))
    resources = v2.VLLMResources(config)
    resources.bind(prepared, prefix="owner")
    name = "owner.units.0.cache.resource"
    assert creations == [name] and resources.layers[0] is context[name]
    assert resources.names == {ref.module_path: name} and consumer.binding is not None
    assert torch.equal(consumer.binding.fn(torch.ones(2)), torch.full((2,), 3.0))
    resources.close()
    assert context == {"other.cache": other}


def test_v2_registration_transports_json_source_and_keeps_native_parallelism(tmp_path: Path, monkeypatch):
    import json
    import os
    import sys
    from isoexec.model.v2.source import ModelSource
    from isoexec.runtimes.vllm import registration
    from isoexec.runtimes.vllm import loader, vllm_patches
    from isoexec.ops import attention
    from isoexec.runtimes.trainer_installs import TRAINER_ENV
    from types import ModuleType

    for name in (*TRAINER_ENV, "VLLM_USE_V2_MODEL_RUNNER"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
        monkeypatch.delenv(name)

    package = tmp_path / "native_v2_test_author"
    package.mkdir()
    (package / "model.py").write_text(
        "from isoexec.model.v2.tests.test_capture_cpu import Model as FixtureModel\n"
        "class Model(FixtureModel):\n    def __init__(self, config): super().__init__()\n"
    )
    (package / "weight.py").write_text("def checkpoint_conversion_mapping(config):\n    raise RuntimeError('registration must not load weights')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    registered = {}
    class_calls = []
    configs = SimpleNamespace(MODELS_CONFIG_MAP={}, HybridAttentionMambaModelConfig=object)
    tp_group = SimpleNamespace(world_size=2, rank_in_group=1, device_group=object())
    dp_group = SimpleNamespace(world_size=2, rank_in_group=1, device_group=object())
    pp_group = SimpleNamespace(world_size=2, rank_in_group=0, device_group=object())
    distributed = SimpleNamespace(get_tp_group=lambda: tp_group, get_dp_group=lambda: dp_group,
                                  get_pp_group=lambda: pp_group)
    native = v2._native
    def install_class(name, cls):
        class_calls.append(name)
        registered[name] = cls

    registry = SimpleNamespace(ModelRegistry=SimpleNamespace(register_model=install_class))
    monkeypatch.setattr(v2, "_native", lambda name: registry if name == "vllm.model_executor.models.registry"
                        else configs if name == "vllm.model_executor.models.config"
                        else distributed if name == "vllm.distributed" else native(name))
    importer = registration.import_module
    monkeypatch.setattr(registration, "import_module",
                        lambda name: registry if name == "vllm.model_executor.models.registry"
                        else configs if name == "vllm.model_executor.models.config" else importer(name))
    # Exercise the real plugin owner and class installer. Native backend/sampler
    # hooks are outside this class-registration CPU test, so only those are stubs.
    monkeypatch.setattr(registration, "_PLUGIN_INSTALLED", False)
    attempts = []

    def install_legacy_classes():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("native class installation failed")
        return ()

    monkeypatch.setattr(registration, "_register_model_to_vllm", install_legacy_classes)
    monkeypatch.setenv("ISOEXEC_GDN", "0")
    backend = ModuleType("isoexec.ops.attention.varlen_backend")
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setattr(attention, "varlen_backend", backend, raising=False)
    installations = []
    monkeypatch.setattr(loader, "install_loader", lambda: installations.append("loader"))
    for patch_name in ("patch_vllm_sampler_logprobs_rowinv", "patch_vllm_sampler_temperature", "patch_vllm_cumem_sleep"):
        monkeypatch.setattr(vllm_patches, patch_name, lambda name=patch_name: installations.append(name))
    plugin = registration.register_plugin
    plugin_calls = []

    def install_plugin():
        plugin_calls.append(1)
        plugin()

    monkeypatch.setattr(registration, "register_plugin", install_plugin)
    source = ModelSource(package.name)
    raw = _raw_config(author_fact="source-selected architecture")
    kwargs = {"tensor_parallel_size": 2, "pipeline_parallel_size": 2,
              "data_parallel_size": 2, "compilation_config": {"pass_config": {"enable_sp": True}}}
    try:
        with pytest.raises(RuntimeError, match="native class installation failed"):
            v2.register_v2(source, raw, checkpoint="unopened/checkpoint", engine_kwargs=kwargs,
                           engine_sp=True, cudagraph_mode="NONE")
        assert not registration._PLUGIN_INSTALLED and not registered and not installations
        assert plugin_calls == [1]
        result = v2.register_v2(source, raw, checkpoint="unopened/checkpoint", engine_kwargs=kwargs,
                                engine_sp=True, cudagraph_mode="NONE")
        assert (result["tensor_parallel_size"], result["pipeline_parallel_size"], result["data_parallel_size"]) == (2, 2, 2)
        settings = json.loads(json.dumps(result["additional_config"]))["isoexec"]
        assert settings["model_source"] == source.to_dict() and settings["raw_model_config"] == raw
        expected = [v2.ARCH_DENSE, v2.ARCH_HYBRID, registration.NATIVE_ARCH, registration.NATIVE_DENSE_ARCH]
        assert set(registered) == set(expected)
        assert plugin_calls == [1, 1] and class_calls == expected
        assert registered[v2.ARCH_DENSE] is v2.V2VLLMWrapper
        assert registered[v2.ARCH_HYBRID] is v2.V2VLLMHybridWrapper
        assert registered[registration.NATIVE_ARCH] == "isoexec.runtimes.vllm.factory:VllmModel"
        assert registered[registration.NATIVE_DENSE_ARCH] == "isoexec.runtimes.vllm.factory:DenseVllmModel"
        assert configs.MODELS_CONFIG_MAP[v2.ARCH_HYBRID] is configs.HybridAttentionMambaModelConfig
        installed = tuple(installations)
        # Same-process repeated calls are idempotent; a fresh worker owns its
        # own installation state rather than sharing a process-lifetime count.
        plugin()
        plugin()
        assert tuple(installations) == installed and class_calls == expected
        assert result["hf_overrides"]["architectures"] == [v2.ARCH_DENSE]
        assert result["load_format"] == "isoexec" and result["compilation_config"]["pass_config"]["enable_sp"]
        assert raw == _raw_config(author_fact="source-selected architecture")
        assert "model" not in kwargs and kwargs["compilation_config"] == {"pass_config": {"enable_sp": True}}
        assert not torch.cuda.is_initialized()
        assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"
        live = SimpleNamespace(additional_config=result["additional_config"],
                               parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2,
                                                               data_parallel_size=2),
                               compilation_config=SimpleNamespace(cudagraph_mode=SimpleNamespace(name="NONE")))
        placement = v2.native_placement(live)
        assert (placement.tp.size, placement.pp.size, placement.dp.size) == (2, 2, 2)
        assert placement.dp.rank == 1 and placement.dp.group is dp_group.device_group and placement.sp
    finally:
        for name in tuple(sys.modules):
            if name == package.name or name.startswith(package.name + "."):
                sys.modules.pop(name)
