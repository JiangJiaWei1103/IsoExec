"""Package-owned RPC names, wake timing and destination response contracts."""

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from isoexec.integrations.skyrl.inference import verify_after_wake, weight_sync_destinations


@pytest.mark.parametrize("tags", [None, [], ["weights"], ["kv_cache"], ["weights", "kv_cache"]])
def test_wake_checks_only_after_usable_resources_return(tags):
    client = NS(collective_rpc=AsyncMock())
    asyncio.run(verify_after_wake(client, tags))
    if tags == ["weights"]:
        client.collective_rpc.assert_not_awaited()
    else:
        client.collective_rpc.assert_awaited_once_with("isoexec_verify_after_wake")


def test_wake_propagates_worker_refusal():
    client = NS(collective_rpc=AsyncMock(side_effect=RuntimeError("stale applied weights")))
    with pytest.raises(RuntimeError, match="stale applied weights"):
        asyncio.run(verify_after_wake(client, ["kv_cache"]))


def test_destination_reports_preserve_server_and_worker_identity():
    workers = {"server-b": [{"uuid": "gpu-b", "tp_rank": 1}], "server-a": [{"uuid": "gpu-a", "tp_rank": 0}]}
    client = NS(
        server_urls=list(workers),
        collective_rpc=AsyncMock(return_value={url: {"body": {"results": rows}} for url, rows in workers.items()}),
    )
    actual = asyncio.run(weight_sync_destinations(client))
    client.collective_rpc.assert_awaited_once_with("isoexec_weight_sync_destination")
    assert list(actual) == list(workers)
    for url, rows in workers.items():
        assert actual[url] is rows


@pytest.mark.parametrize(
    "response", [None, {}, {"body": None}, {"body": {}}, {"body": {"results": []}}, {"body": {"results": {}}}]
)
def test_missing_worker_reports_refuse_even_when_another_server_succeeds(response):
    result = {"good": {"body": {"results": [{"uuid": "gpu-a"}]}}}
    if response is not None:
        result["bad"] = response
    client = NS(server_urls=["good", "bad"], collective_rpc=AsyncMock(return_value=result))
    with pytest.raises(RuntimeError, match="missing worker reports from bad"):
        asyncio.run(weight_sync_destinations(client))


def test_destination_rpc_failure_is_not_replaced_by_partial_success():
    client = NS(server_urls=["good", "bad"], collective_rpc=AsyncMock(side_effect=RuntimeError("worker failed")))
    with pytest.raises(RuntimeError, match="worker failed"):
        asyncio.run(weight_sync_destinations(client))
