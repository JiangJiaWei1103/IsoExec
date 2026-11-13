"""Request capacity may consume spare KV bytes, while every state byte stays charged."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from isoexec.runtimes.sglang._state_pool import _request_capacity


@pytest.mark.parametrize('hv,hk,layers,native_requests,kv_bytes', [(12,4,48,220,16384),(8,4,30,505,10240)])
def test_native_request_capacity_fits_within_the_same_total_memory(monkeypatch, hv, hk, layers, native_requests, kv_bytes):
    ratio=5
    conv=(2*hk+hv)*128*3*2
    native=(hv*128*128*4+conv)*layers
    slot=(hv*67840+conv)*layers
    work=hv*70144*layers
    # Keep a half-slot margin so the native solver's integer result is exact.
    total=(native*(native_requests*ratio+1.5))*(1+.9)/.9/(1<<30)
    priced=slot+((work//layers+ratio-1)//ratio)*layers
    old_slots=int((total*(1<<30)*.9/(1+.9)-priced)//priced)
    state=lambda n:slot*(n+1)+work*(n//ratio+1)
    remaining=total-state(old_slots)/(1<<30)
    schedule=SimpleNamespace(mamba_full_memory_ratio=.9,max_mamba_cache_size=old_slots,
                             max_running_requests=None,max_prefill_tokens=32768)
    context=SimpleNamespace(override=lambda reason,**kw:[setattr(schedule,k,v) for k,v in kw.items()])
    module=ModuleType('sglang.srt.mem_cache.kv_cache_configurator');module.get_context=lambda:context
    monkeypatch.setitem(sys.modules,module.__name__,module)
    config=SimpleNamespace(pp_size=1,attn_dp_size=1,model_config=SimpleNamespace(context_len=262144),
          mambaish_config=SimpleNamespace(isoexec_native_slot_bytes=native),
          config_from_budget=lambda b:SimpleNamespace(max_total_num_tokens=b//kv_bytes))
    after=_request_capacity(config,schedule,total,remaining,old_slots,ratio,state)
    assert schedule.max_mamba_cache_size//ratio==native_requests
    assert schedule.max_mamba_cache_size>old_slots
    assert after<remaining
    assert after+state(schedule.max_mamba_cache_size)/(1<<30)==pytest.approx(total)
    assert int(after*(1<<30))//kv_bytes>=262144


def test_kv_limit_and_failed_validation_restore_the_original_slots(monkeypatch):
    schedule=SimpleNamespace(mamba_full_memory_ratio=.9,max_mamba_cache_size=200,
                             max_running_requests=None,max_prefill_tokens=100)
    module=ModuleType('sglang.srt.mem_cache.kv_cache_configurator')
    module.get_context=lambda:SimpleNamespace(override=lambda reason,**kw:[setattr(schedule,k,v) for k,v in kw.items()])
    monkeypatch.setitem(sys.modules,module.__name__,module)
    config=SimpleNamespace(pp_size=1,attn_dp_size=1,model_config=SimpleNamespace(context_len=1000),
          mambaish_config=SimpleNamespace(isoexec_native_slot_bytes=1000000),
          config_from_budget=lambda b:SimpleNamespace(max_total_num_tokens=999))
    state=lambda n:1200000*(n+1)
    total=1.;remaining=total-state(200)/(1<<30)
    assert _request_capacity(config,schedule,total,remaining,200,5,state)==remaining
    assert schedule.max_mamba_cache_size==200
    config.config_from_budget=lambda b:(_ for _ in ()).throw(ValueError('unsupported budget'))
    assert _request_capacity(config,schedule,total,remaining,200,5,state)==remaining
    assert schedule.max_mamba_cache_size==200
    monkeypatch.setenv('ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY','0')
    assert _request_capacity(config,schedule,total,remaining,200,5,state)==remaining
    monkeypatch.setenv('ISOEXEC_SGLANG_GDN_REQUEST_CAPACITY','1')
    schedule.max_running_requests=16
    calls=[]
    config.config_from_budget=lambda b:calls.append(b) or SimpleNamespace(max_total_num_tokens=10000)
    assert _request_capacity(config,schedule,total,remaining,200,5,state)==remaining
    assert not calls, 'do not consume KV memory when the requested concurrency already fits'


@pytest.mark.parametrize('hv,hk,layers,native_requests,kv_bytes', [(12,4,48,220,16384),(8,4,30,505,10240)])
def test_real_sglang_mamba_solver_retains_native_request_count(monkeypatch, hv, hk, layers, native_requests, kv_bytes):
    pytest.importorskip('sglang')
    from sglang.srt.mem_cache import kv_cache_configurator as module

    from isoexec.runtimes.sglang._state_pool import configure_state_pool
    from isoexec.runtimes.sglang.tests.test_state_pool_cpu import _runner
    cls=module.KVCacheConfigurator
    holder=SimpleNamespace(schedule=None)
    monkeypatch.setattr(module,'get_schedule',lambda:holder.schedule)
    monkeypatch.setattr(module,'get_exec',lambda:SimpleNamespace(mamba=SimpleNamespace(
        enable_mamba_extra_buffer=True,enable_mamba_extra_buffer_lazy=False,enable_linear_replayssm_spec=False)))
    monkeypatch.setattr(module,'get_memory',lambda:SimpleNamespace(disable_radix_cache=False))
    monkeypatch.setattr(module,'get_context',lambda:SimpleNamespace(
        override=lambda reason,**kw:[setattr(holder.schedule,k,v) for k,v in kw.items()]))
    monkeypatch.setattr(cls,'fused_entry_bytes',lambda *args:None)
    monkeypatch.setattr(cls,'config_from_budget',lambda self,b:SimpleNamespace(max_total_num_tokens=b//kv_bytes))
    conv=(2*hk+hv)*128*3*2
    native_bytes=(hv*65536+conv)*layers
    slot_bytes=(hv*67840+conv)*layers
    work_bytes=hv*70144*layers
    total=native_bytes*(native_requests*5+1.5)*(1+.9)/.9/(1<<30)
    capacities=[]
    for iso in (False,True):
        holder.schedule=SimpleNamespace(max_mamba_cache_size=None,max_running_requests=None,
            mamba_full_memory_ratio=.9,disable_overlap_schedule=False,max_prefill_tokens=32768)
        runner,native=_runner()
        native.mamba2_cache_params.mamba_cache_per_req=native_bytes
        native.mamba2_cache_params.layers=list(range(layers))
        config=object.__new__(cls)
        config.mambaish_config=native;config.extra_mamba_cache_bytes_per_req=0
        config.layer_info=SimpleNamespace(start_layer=0,end_layer=layers)
        config.model_config=SimpleNamespace(context_len=262144,num_hidden_layers=layers)
        config.pp_size=config.attn_dp_size=1
        config.spec_algorithm=SimpleNamespace(is_none=lambda:True)
        config.hybrid_gdn_config=native;config.hybrid_kda_config=None
        runner.kv_cache_configurator=config
        if iso:
            configure_state_pool(runner,slot_bytes,work_bytes)
        remaining=runner.kv_cache_configurator._handle_max_mamba_cache(total)
        slots=holder.schedule.max_mamba_cache_size
        capacities.append(slots//5)
        actual=(slot_bytes*(slots+1)+work_bytes*(slots//5+1)) if iso else native_bytes*(slots+1)
        assert remaining+actual/(1<<30)==pytest.approx(total)
        assert int(remaining*(1<<30))//kv_bytes>=262144
    assert capacities==[native_requests,native_requests]

