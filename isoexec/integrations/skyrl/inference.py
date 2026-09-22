"""IsoExec-specific control-plane checks over SkyRL's generic worker RPC."""


async def verify_after_wake(client, tags):
    """Wait for an applied-weight check once both weights and usable KV are awake."""
    # A weights-only wake recreates discarded storage before the new payload arrives.
    # Check after KV restoration (or an ordinary full wake), never against that stale receipt.
    if tags != ["weights"]:
        await client.collective_rpc("isoexec_verify_after_wake")


async def weight_sync_destinations(client):
    """Return live destination reports grouped by their native server URL."""
    results = await client.collective_rpc("isoexec_weight_sync_destination")
    reports = {}
    for server_url in client.server_urls:
        response = results.get(server_url) or {}
        workers = (response.get("body") or {}).get("results")
        if not isinstance(workers, list) or not workers:
            raise RuntimeError(f"weight_sync.destination: missing worker reports from {server_url}")
        reports[server_url] = workers
    return reports
