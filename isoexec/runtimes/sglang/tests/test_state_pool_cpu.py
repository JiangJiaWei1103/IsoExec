"""Keep SGLang's slot lifecycle and charge only CPR bytes for IsoExec GDN state."""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.sglang._binding import SlotState
from isoexec.runtimes.sglang._state_pool import configure_state_pool, finish_state_pool


def _runner(**args):
    params = SimpleNamespace(mamba_cache_per_req=120, layers=[0, 1],
                             shape=SimpleNamespace(conv=[(4, 3)], temporal=(2, 3, 4)),
                             dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32), is_kda=False)
    native = SimpleNamespace(mamba2_cache_params=params)
    config = SimpleNamespace(mambaish_config=native, extra_mamba_cache_bytes_per_req=99,
                             _get_mamba_layer_ids_for_req_pool=lambda: [0, 1])
    return SimpleNamespace(server_args=SimpleNamespace(disable_radix_cache=False,
                           mamba_radix_cache_strategy="extra_buffer", **args), kv_cache_configurator=config), native


def test_sizing_uses_only_cpr_bytes_without_changing_native_config():
    runner, native = _runner()
    configure_state_pool(runner, 400)
    config = runner.kv_cache_configurator
    assert native.mamba2_cache_params.mamba_cache_per_req == 120
    assert config.mambaish_config.mamba2_cache_params.mamba_cache_per_req == 400
    assert config.mambaish_config.mamba2_cache_params.layers == [0, 1]
    assert config.mambaish_config.mamba2_cache_params.shape is native.mamba2_cache_params.shape
    assert config.extra_mamba_cache_bytes_per_req == 0
    assert config._get_mamba_layer_ids_for_req_pool() == []
    runner, native = _runner()
    configure_state_pool(runner, 0)
    assert runner.kv_cache_configurator.mambaish_config is native
    assert runner.kv_cache_configurator._get_mamba_layer_ids_for_req_pool() == [0, 1]


@pytest.mark.parametrize("options", [{"enable_int8_mamba_checkpoint": True},
                                   {"enable_linear_replayssm": True}, {"speculative_algorithm": "EAGLE"}])
def test_unsupported_native_state_consumers_are_refused_before_allocation(options):
    runner, _ = _runner(**options)
    with pytest.raises(BindingError, match="does not serve"):
        configure_state_pool(runner, 400)


def test_empty_sglang_native_buffers_keep_slot_copy_clear_and_host_roundtrip(monkeypatch):
    pytest.importorskip("sglang")
    from sglang.srt.mem_cache import memory_pool

    monkeypatch.setattr(memory_pool, "_is_cpu", False)
    monkeypatch.setattr(memory_pool, "current_platform", SimpleNamespace(synchronize=lambda: None))
    runner, native = _runner()
    configure_state_pool(runner, 400)
    config = runner.kv_cache_configurator
    pool = memory_pool.MambaPool(size=3, spec_state_size=3, device="cpu",
        cache_params=config.mambaish_config.mamba2_cache_params,
        mamba_layer_ids=config._get_mamba_layer_ids_for_req_pool())
    assert pool.mamba_cache.mem_usage_bytes() == 0
    assert pool.mamba_cache.conv[0].shape == (0, 4, 4, 3)
    assert pool.mamba_cache.temporal.dtype == torch.float32
    request_pool = SimpleNamespace(mamba_pool=pool, mamba_map={})
    runner.req_to_token_pool = request_pool
    finish_state_pool(runner)
    assert request_pool.mamba_map == {0: 0, 1: 1}
    with pytest.raises(BindingError, match="not allocated"):
        pool.mamba2_layer_cache(0)
    conv, records = torch.arange(8.0).reshape(4, 2), torch.arange(12.0).reshape(4, 3)
    pool.register_slot_state(SlotState([SimpleNamespace(rows=lambda: (conv, records))]))
    pool.copy_from(torch.tensor([1]), torch.tensor([2]))
    assert torch.equal(conv[2], conv[1]) and torch.equal(records[2], records[1])
    saved = pool.get_cpu_copy(torch.tensor([2]))
    pool.clear_slots(torch.tensor([2]))
    assert not conv[2].any() and not records[2].any()
    pool.load_cpu_copy(saved, torch.tensor([3]))
    assert torch.equal(conv[3], conv[1]) and torch.equal(records[3], records[1])
    # A separate Native pool still allocates its original state tensors.
    native_pool = memory_pool.MambaPool(size=3, spec_state_size=3, device="cpu",
                                      cache_params=native.mamba2_cache_params, mamba_layer_ids=[0, 1])
    assert native_pool.mamba_cache.mem_usage_bytes() > 0
