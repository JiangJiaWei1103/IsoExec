import json
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest


from isoexec.debug.refusal import runtime_inventory as module


class Tensor:
    shape = (4, 8)
    dtype = "torch.float32"
    device = "cuda:0"

    def __init__(self, pointer):
        self.pointer = pointer

    def data_ptr(self):
        return self.pointer

    def stride(self):
        return (8, 1)

    def storage_offset(self):
        return 0

    def __getattr__(self, name):
        raise AssertionError(f"unexpected tensor operation/property: {name}")


@dataclass(frozen=True)
class Batch:
    num_tokens: int = 16
    num_reqs: int = 16
    uniform: bool = True
    has_lora: bool = False
    num_active_loras: int = 0


class Graph:
    def __getattr__(self, name):
        raise AssertionError(f"unexpected CUDA graph operation/property: {name}")


@pytest.fixture(autouse=True)
def unloaded_provider(monkeypatch):
    monkeypatch.delitem(sys.modules, "isoexec.ops.mm.mm_cublaslt", raising=False)


def test_graph_buffers_zeroer_use_only_host_metadata():
    tensor = Tensor(4096)
    graph = Graph()
    wrapped = SimpleNamespace(
        concrete_cudagraph_entries={Batch(): SimpleNamespace(
            cudagraph=graph, output=tensor, input_addresses=[4096],
        )}, runtime_mode="FULL_DECODE_ONLY", graph_pool=(3, 5), first_run_finished=True,
        runnable=SimpleNamespace(),
    )
    buffer = SimpleNamespace(gpu=tensor, cpu=Tensor(8192))
    table = SimpleNamespace(block_size=16, blocks_per_kv_block=1, block_table=buffer, slot_mapping=buffer)
    runner = SimpleNamespace(model=wrapped, input_ids=buffer, kv_caches=[tensor],
        input_batch=SimpleNamespace(req_id_to_index={"b": 1, "a": 0},
                                    block_table=SimpleNamespace(block_tables=[table])),
        _kv_block_zeroer=SimpleNamespace(_meta=(tensor, 1024, 256, 2), _id_cap=8192,
                                       _ids_gpu=tensor, _ids_pinned=Tensor(12288)))
    result = module.worker_inventory(runner)
    assert result["graphs"][0]["entries"][0]["captured_input_addresses"] == [4096]
    assert result["graphs"][0]["entries"][0]["graph_object_id"] == id(graph)
    assert result["static_buffers"]["input_ids"]["gpu"]["data_ptr"] == 4096
    assert result["kv_zeroer"]["page_size_el_block_size_segments"] == [1024, 256, 2]
    assert result["kv_zeroer"]["metadata_layout"] == "legacy"
    assert result["kv_zeroer"]["id_capacity"] == 8192
    assert result["kv_zeroer"]["unavailable"] == []
    assert result["worker_request_count"] == 2
    assert result["worker_request_indices"] == {"a": 0, "b": 1}
    encoded = json.dumps(result, sort_keys=True)
    assert json.loads(encoded)["graphs"][0]["graph_pool"] == [3, 5]
    entry = next(iter(wrapped.concrete_cudagraph_entries.values()))
    entry.input_addresses[0] = 16384
    runner.input_batch.req_id_to_index.clear()
    assert result["worker_request_indices"] == {"a": 0, "b": 1}
    assert json.dumps(result, sort_keys=True) == encoded
    assert result["graphs"][0]["entries"][0]["captured_input_addresses"] == [4096]


def test_segmented_zeroer_inventory_without_legacy_id_buffers():
    addresses, strides, sizes = Tensor(4096), Tensor(8192), Tensor(12288)
    zeroer = SimpleNamespace(_meta=(addresses, strides, sizes, 3, 1024, 16))
    result = module.worker_inventory(SimpleNamespace(_kv_block_zeroer=zeroer))["kv_zeroer"]
    assert result["metadata_layout"] == "segmented"
    assert result["segment_address_table"]["data_ptr"] == 4096
    assert result["segment_block_strides"]["data_ptr"] == 8192
    assert result["segment_page_sizes"]["data_ptr"] == 12288
    assert (result["max_chunks"], result["block_size"], result["num_segments"]) == (3, 1024, 16)
    assert result["id_capacity"] is None
    assert result["ids_gpu"] is None
    assert result["ids_pinned"] is None
    assert result["unavailable"] == ["_id_cap", "_ids_gpu", "_ids_pinned"]
    encoded = json.dumps(result, sort_keys=True)
    addresses.pointer = 16384
    assert json.dumps(result, sort_keys=True) == encoded


@pytest.mark.parametrize("zeroer, layout", [
    (SimpleNamespace(), "missing"),
    (SimpleNamespace(_meta=(1, 2)), "unsupported"),
])
def test_zeroer_missing_or_unknown_metadata_is_explicit(zeroer, layout):
    result = module.worker_inventory(SimpleNamespace(_kv_block_zeroer=zeroer))["kv_zeroer"]
    assert result["metadata_layout"] == layout
    assert result["segment_address_table"] is None
    assert result["id_capacity"] is None
    assert "_id_cap" in result["unavailable"]
    if layout == "unsupported":
        assert "unrecognized _meta layout" in result["unavailable"]


def test_missing_owner_is_explicit_and_does_not_import_provider():
    result = module.worker_inventory(SimpleNamespace())
    assert "isoexec.ops.mm.mm_cublaslt" not in sys.modules
    assert result["provider"]["status"].startswith("not-loaded")
    assert any("free-queue" in text and "not captured" in text for text in result["unavailable"])
    assert result["graphs"] == []
    assert any("Private IsoExec GDN/conv arena identities" in text for text in result["unavailable"])


def test_no_lazy_wrapper_property_evaluation():
    class LazyModel:
        @property
        def concrete_cudagraph_entries(self):
            raise AssertionError("observer triggered lazy graph property")

    assert module.worker_inventory(SimpleNamespace(model=LazyModel()))["graphs"] == []


def test_snapshot_retains_old_metadata_after_pointer_change():
    tensor = Tensor(4096)
    runner = SimpleNamespace(positions=tensor)
    before = module.worker_inventory(runner)
    tensor.pointer = 8192
    after = module.worker_inventory(runner)
    assert before["static_buffers"]["positions"]["data_ptr"] == 4096
    assert after["static_buffers"]["positions"]["data_ptr"] == 8192


def test_hybrid_kv_groups_preserve_nested_metadata_without_device_reads():
    attention, conv, recurrent = Tensor(4096), Tensor(8192), Tensor(12288)
    states = [conv, recurrent]
    runner = SimpleNamespace(kv_caches=[attention, states, (attention, (recurrent,))])
    result = module.worker_inventory(runner)
    flat = module.worker_inventory(SimpleNamespace(kv_caches=[attention]))
    assert result["kv_buffers"][0] == flat["kv_buffers"][0]
    assert [row["data_ptr"] for row in result["kv_buffers"][1]] == [8192, 12288]
    assert result["kv_buffers"][2][1][0]["data_ptr"] == 12288
    encoded = json.dumps(result, sort_keys=True)
    states.clear()
    recurrent.pointer = 16384
    assert json.dumps(result, sort_keys=True) == encoded


def test_loaded_provider_uses_only_existing_count_getter(monkeypatch):
    calls = []
    provider = ModuleType("isoexec.ops.mm.mm_cublaslt")
    provider._EXT = SimpleNamespace(__file__="/private/already-loaded.so",
                                    pinned_count=lambda: calls.append("count") or 19)
    provider._DISABLED = False
    provider._WRAPPER = object()
    provider._ADMITTED = {(2048, 128), (2048, 256)}
    provider._CENSUS_SITES = {(2048, 128): "shared"}
    provider._DROPPED = []
    provider._STATS = {"served": 13, "declined": 7}
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    result = module.worker_inventory(SimpleNamespace())["provider"]
    assert calls == ["count"]
    assert result["pinned_algorithm_count"] == 19
    assert result["admitted"] == [[2048, 128], [2048, 256]]
    provider._STATS["served"] += 1
    assert result["call_counters"]["served"] == 13
    assert "no exported getter" in result["unavailable"]


def test_cyclic_wrapper_fails_closed():
    wrapper = SimpleNamespace(concrete_cudagraph_entries={}, runtime_mode="FULL", graph_pool=None,
                              first_run_finished=False)
    wrapper.runnable = wrapper
    with pytest.raises(ValueError, match="cycle"):
        module.worker_inventory(SimpleNamespace(model=wrapper))
