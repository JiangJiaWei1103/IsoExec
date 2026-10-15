"""Executor ownership is distinct from worker and scheduler ownership."""

from types import SimpleNamespace

import pytest

from isoexec.checks import Refusal
from isoexec.runtimes.residency import ResidencyStatus, update_residency
from isoexec.runtimes.vllm.lifecycle import owner_collective_rpc
from isoexec.runtimes.vllm import residency_v028


def test_quiescent_residency_uses_native_executor_for_two_cycles_and_preserves_hooks():
    events = []

    class Executor:
        is_sleeping = False
        sleeping_tags = set()
        saved_constant = None
        constant = 7

        def collective_rpc(self, method, **kwargs):
            assert method == 'isoexec_native_residency_status'
            return [{'model_api_version': 2, 'gpu_uuid': 'fixture', 'status': 'ok'}]

        def sleep(self, *, level):
            assert level == 2
            assert not self.is_sleeping
            events.append('native_executor_sleep')
            self.saved_constant, self.constant = self.constant, 0
            self.is_sleeping, self.sleeping_tags = True, {'weights', 'kv_cache'}

        def wake_up(self, *, tags):
            tags = list(self.sleeping_tags) if tags is None else tags
            events.append(('native_executor_wake', tuple(tags)))
            if 'weights' in tags:
                self.constant = self.saved_constant
            self.sleeping_tags.difference_update(tags)
            self.is_sleeping = bool(self.sleeping_tags)

    executor = Executor()
    core = SimpleNamespace(model_executor=executor, is_scheduler_paused=lambda: True,
                           vllm_config=SimpleNamespace(additional_config={
                               'isoexec': {'model_source': {'api_version': 2}}}))
    controlled = owner_collective_rpc(lambda *args, **kwargs: events.append('original'))
    for _ in range(2):
        asleep = controlled(core, 'isoexec_native_sleep', kwargs={'level': 2})
        assert asleep[0]['executor_sleeping'] and asleep[0]['sleeping_tags'] == ['kv_cache', 'weights']
        weights = controlled(core, 'isoexec_native_wake', kwargs={'tags': ['weights']})
        assert executor.constant == 7 and weights[0]['sleeping_tags'] == ['kv_cache']
        awake = controlled(core, 'isoexec_native_wake', kwargs={'tags': ['kv_cache']})
        assert not awake[0]['executor_sleeping'] and awake[0]['sleeping_tags'] == []
    assert events.count('native_executor_sleep') == 2
    controlled(core, 'isoexec_native_sleep', kwargs={'level': 2})
    controlled(core, 'isoexec_native_wake', kwargs={'tags': ['weights']})
    # A failed transfer retains partial sleep. A complete new attempt must
    # regain native ownership and free both pools before trainer onload.
    recovered = controlled(core, 'isoexec_native_sleep', kwargs={'level': 2})
    assert recovered[0]['sleeping_tags'] == ['kv_cache', 'weights']
    assert events.count('native_executor_sleep') == 4
    assert 'original' not in events  # Core's ordinary wake would resume scheduling.
    controlled(core, 'ordinary_worker_rpc')
    assert events[-1] == 'original'
    core.is_scheduler_paused = lambda: False
    with pytest.raises(Refusal, match='paused scheduler'):
        controlled(core, 'isoexec_native_sleep', kwargs={'level': 2})
    core.is_scheduler_paused = lambda: True
    core.vllm_config.additional_config['isoexec']['model_source']['api_version'] = 1
    with pytest.raises(Refusal, match='explicitly selected'):
        controlled(core, 'isoexec_native_wake', kwargs={'tags': ['weights']})


def test_generic_policy_uses_only_the_residency_owner_contract():
    class Owner:
        managed_resources = frozenset(("parameters", "state"))

        def __init__(self):
            self.resources = frozenset(("state",))
            self.events = []

        def require_paused(self):
            self.events.append("paused")

        def residency(self):
            return ResidencyStatus(bool(self.resources), self.resources)

        def sleep(self, request):
            self.events.append(("sleep", request))
            self.resources = self.managed_resources

        def wake(self, resources):
            self.events.append(("wake", resources))
            self.resources = frozenset() if resources is None else self.resources.difference(resources)

        def status(self, *, timeout):
            self.events.append(("status", timeout))
            return [{"status": "native owner"}]

    owner = Owner()
    assert update_residency(owner, "sleep", "release", timeout=4.0) == [{"status": "native owner"}]
    assert owner.events == ["paused", ("wake", None), ("sleep", "release"), "paused", ("status", 4.0)]
    update_residency(owner, "wake", ("parameters", "state"))
    assert not owner.residency().sleeping
    with pytest.raises(Refusal, match="declared managed resources"):
        update_residency(owner, "wake", ["weights"])


def test_version_adapter_preserves_v1_and_requires_explicit_native_contract(monkeypatch):
    calls = []

    class Core:
        def collective_rpc(self, method, **kwargs):
            calls.append(method)
            return "original"

    native = SimpleNamespace(__version__="0.22.1")
    monkeypatch.setattr(residency_v028, "import_module",
                        lambda name: native if name == "vllm" else SimpleNamespace(EngineCore=Core))
    residency_v028.install()
    assert Core().collective_rpc("ordinary_worker_rpc") == "original"
    with pytest.raises(Refusal, match="0.28.0 contract"):
        Core().collective_rpc("isoexec_native_sleep", kwargs={"level": 2})
    assert calls == ["ordinary_worker_rpc"]
    residency_v028.require_version("0.28.0")
    residency_v028.require_version("0.28.0+cu130")
    for unknown in (None, "0.28.0.dev1", "0.28.1", "0.29.0"):
        with pytest.raises(Refusal, match="0.28.0 contract"):
            residency_v028.require_version(unknown)


def test_native_manifest_declares_rpc_slots_before_discovery_results():
    methods = []

    def discovery(method, *, timeout):
        methods.append((method, timeout))
        return []  # A failed/empty census must not shrink the expected roster.

    core = SimpleNamespace(model_executor=SimpleNamespace(collective_rpc=discovery),
                           vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(world_size=4, data_parallel_size=1)))
    controlled = residency_v028.owner_collective_rpc(lambda *args, **kwargs: pytest.fail("legacy dispatch"),
                                                    version="0.28.0")
    manifest = controlled(core, "isoexec_participant_manifest", timeout=3.0)
    assert manifest == [{"runtime": "vllm-0.28", "expected_rpc_ranks": [0, 1, 2, 3],
                         "expected_rpc_slots": ["0", "1", "2", "3"], "rpc_core": "0", "workers": []}]
    assert methods == [("isoexec_weight_sync_destination", 3.0)]


def test_actual_vllm028_http_rpc_preserves_authoritative_core_records():
    import asyncio
    import json
    from types import MethodType
    import torch
    from isoexec.integrations.skyrl.fleet import _core_results

    route = pytest.importorskip("vllm.entrypoints.serve.dev.rpc.api_router")
    native_core = pytest.importorskip("vllm.v1.engine.core").EngineCore
    version = pytest.importorskip("vllm").__version__
    ready = [dict(slot_id=str(rank), gpu_uuid=f"gpu{rank}", model_api_version=2, status="ok", phase="READY",
                  source_identity="source", weight_version="producer:1") for rank in range(2)]
    core = SimpleNamespace(vllm_config=SimpleNamespace(
        additional_config={"isoexec": {"model_source": {"api_version": 2}}},
        parallel_config=SimpleNamespace(world_size=2, data_parallel_size=1)), is_scheduler_paused=lambda: True,
        model_executor=SimpleNamespace(collective_rpc=lambda method, **_kwargs:
            [] if method == "isoexec_weight_sync_destination" else ready), _weight_version="0")
    core.set_weight_version = MethodType(native_core.set_weight_version, core)
    core.get_weight_version = MethodType(native_core.get_weight_version, core)
    def native_call(_core, method, **_kwargs):
        if method == "isoexec_verify_after_wake":
            return ready
        pytest.fail("reserved RPC must retain Core owner")

    controlled = residency_v028.owner_collective_rpc(native_call, version=version)

    async def rpc(method, timeout=None, args=(), kwargs=None):
        return controlled(core, method, timeout=timeout, args=args, kwargs=kwargs)

    async def request(method, kwargs=None):
        async def receive():
            return {"type": "http.request", "body": json.dumps({"method": method, "kwargs": kwargs or {}}).encode()}
        app = SimpleNamespace(state=SimpleNamespace(engine_client=SimpleNamespace(collective_rpc=rpc)))
        raw = route.Request({"type": "http", "method": "POST", "path": "/collective_rpc", "headers": [], "app": app}, receive)
        response = await route.collective_rpc(raw)
        assert response.status_code == 200
        body = json.loads(response.body)
        if method == "isoexec_participant_manifest":
            return _core_results({"engine": {"status": response.status_code, "body": body}})["engine"]
        return body["results"]

    manifest = asyncio.run(request("isoexec_participant_manifest"))
    assert manifest == {"runtime": "vllm-0.28", "expected_rpc_ranks": [0, 1],
                        "expected_rpc_slots": ["0", "1"], "rpc_core": "0", "workers": []}
    completed = asyncio.run(request("isoexec_verify_after_wake", {"complete": True}))
    assert completed == ready and core.get_weight_version() == "producer:1"
    assert not torch.cuda.is_initialized()


def test_actual_vllm028_cache_route_requires_query_and_success_receipt():
    """Run the actual ASGI route; a JSON-body flag must not substitute for Query."""
    import asyncio
    route = pytest.importorskip("vllm.entrypoints.serve.dev.cache.api_router")
    FastAPI = pytest.importorskip("fastapi").FastAPI
    httpx = pytest.importorskip("httpx")
    from isoexec.integrations.skyrl.inference import reset_prefix_cache_for_weight_update

    calls = []
    success = True

    async def reset(reset_running_requests, reset_external):
        calls.append((reset_running_requests, reset_external))
        return success

    app = FastAPI()
    app.state.engine_client = SimpleNamespace(reset_prefix_cache=reset)
    app.include_router(route.router)

    async def run():
        nonlocal success
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://engine") as http:
            async def fan_out(endpoint, *, params):
                response = await http.post(endpoint, params=params)
                return {"engine": {"status": response.status_code, "body": response.json()}}

            client = SimpleNamespace(_call_all_servers=fan_out)
            await reset_prefix_cache_for_weight_update(client, ("engine",))
            assert calls == [(True, False)]
            success = False
            with pytest.raises(Refusal, match="native prefix-cache reset did not succeed"):
                await reset_prefix_cache_for_weight_update(client, ("engine",))
            # The older convenience API's JSON flag does not reach this route's
            # query argument, even though the endpoint returns HTTP 200.
            response = await http.post("/reset_prefix_cache", json={"reset_running_requests": True})
            assert response.status_code == 200 and response.json() == {"success": False}
            assert calls[-1] == (False, False)

    asyncio.run(run())
