"""Verified bucket updates over verl's existing SGLang IPC/HTTP transport."""
from .config import IntegrationError
from .weights import LogicalWeightStream, StreamHeader
from .weight_buckets import BorrowedWeightBuffer, WeightUpdateStatus, status_device


def sampling_parameters(params: dict, request_id: str, seed: int) -> dict:
    """Give each trajectory its own deterministic stream, preserving explicit seeds.

    SGLang deterministic inference otherwise defaults every request to seed 42,
    collapsing repeated GRPO prompts into identical responses. Request identity
    keeps retries reproducible independently of batching and replica assignment.
    """
    if params.get("sampling_seed") is not None:
        return params
    import hashlib
    payload = f"{seed}:{request_id}".encode("utf-8")
    request_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)
    return {**params, "sampling_seed": request_seed}


async def update_weights(rollout, weights, global_steps, wire_format):
    from sglang.srt.weight_sync.utils import update_weights as dispatch
    from isoexec.runtimes.sglang.weights import STREAMING_FULL_LOADER_PATH, stamp_update_chunk
    from verl.workers.rollout.sglang_rollout.utils import get_named_tensor_buckets
    if wire_format != "named_tensors":
        raise IntegrationError(f"weight_sync.wire_format={wire_format!r}: IsoExec requires named_tensors")
    header = StreamHeader()
    begun = False
    acknowledgments = 0
    leader = rollout._engine is not None and rollout._is_server_tp_leader()
    if leader:
        await rollout.server_actor.abort_all_requests.remote()

    async def send(payload, phase):
        nonlocal acknowledgments
        options = {"expected_digest": header.digest} if phase == "end" else {}
        envelope = stamp_update_chunk(payload, header.version, phase=phase, handshake=header.handshake,
                                      device=status_device(rollout.device_mesh["infer_tp"]), **options)
        try:
            result = await dispatch(engine=rollout._engine, params_batch=envelope, device_mesh_key="infer_tp",
                                    device_mesh=rollout.device_mesh, load_format=STREAMING_FULL_LOADER_PATH)
        except Exception as error:
            result = {"success": False, "message": str(error)}
        # Non-leaders must not overwrite their IPC packing buffer while the
        # leader's HTTP request is still reading it. Propagate failure as well as
        # completion so every source rank either advances or refuses together.
        import torch.distributed as dist
        mesh = rollout.device_mesh["infer_tp"]
        if mesh.size() == 1:
            require_update_success(result, phase)
            return result
        if not hasattr(rollout, "_isoexec_update_status"):
            rollout._isoexec_update_status = WeightUpdateStatus(status_device(mesh))
        local_success = (result is None and not leader) or (isinstance(result, dict) and result.get("success") is True)
        acknowledgments += 1
        if not rollout._isoexec_update_status.all_succeeded(local_success, mesh.get_group()):
            # One int32 MIN is the whole successful path. Object diagnostics are
            # collected only after a failure, and every source rank refuses.
            outcomes = [None] * mesh.size()
            dist.all_gather_object(outcomes, (leader, result), group=mesh.get_group())
            return require_rank_outcomes(outcomes, phase)
        return result if leader else {"success": True}

    budget = int(rollout.config.checkpoint_engine.update_weights_bucket_megabytes) << 20
    borrowed = isinstance(weights, LogicalWeightStream) and weights.borrowed_storage
    if borrowed:
        if not hasattr(rollout, "_isoexec_weight_buffer"):
            rollout._isoexec_weight_buffer = BorrowedWeightBuffer(budget)
        buckets = rollout._isoexec_weight_buffer.buckets(weights)
    else:
        buckets = get_named_tensor_buckets(weights, budget)
    try:
        async for bucket in buckets:
            payload = header.unpack(bucket)
            if not begun and header.handshake is not None and header.version is not None:
                await send([], "begin")
                begun = True
            if payload:
                await send(payload, "chunk")
    finally:
        await buckets.aclose()
        if isinstance(weights, LogicalWeightStream):
            weights.close()
    if borrowed:
        import logging
        logging.getLogger(__name__).info("IsoExec FSDP SGLang source pack: copied_bytes=%d buffer_bytes=%d",
                                       rollout._isoexec_weight_buffer.copied_bytes, budget)
    header.finish()
    receipt = await send([], "end")
    receipt = {**receipt, "source_copied_bytes": rollout._isoexec_weight_buffer.copied_bytes if borrowed else 0,
               "source_buffer_bytes": budget if borrowed else 0, "source_acknowledgments": acknowledgments}
    import os
    directory = os.environ.get("ISOEXEC_SCORE_FAILURE_DIR")
    if directory:
        import json
        from pathlib import Path
        import torch.distributed as dist
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        audit = {"global_rank": dist.get_rank(), "training_step": global_steps,
                 "version": header.version, "source_digest": header.digest,
                 "source_handshake": header.handshake, "receiver_result": receipt}
        (root / f"weight-update-step{global_steps}-rank{dist.get_rank()}.json").write_text(
            json.dumps(audit, indent=2, default=str) + "\n")
    if leader:
        await rollout._engine.flush_cache()
        if global_steps is not None:
            await rollout.server_actor.set_global_steps.remote(global_steps)
        await rollout.server_actor.resume_generation.remote()
    return receipt


def require_update_success(result, phase):
    if not isinstance(result, dict) or result.get("success") is not True:
        raise IntegrationError(f"weight_sync.{phase}: SGLang rejected update: {result!r}")


def require_rank_outcomes(outcomes, phase):
    leaders = []
    for leader, result in outcomes:
        if leader or result is not None:
            require_update_success(result, phase)
        if leader:
            leaders.append(result)
    if len(leaders) != 1:
        raise IntegrationError(f"weight_sync.{phase}: expected one SGLang TP leader, got {len(leaders)}")
    return leaders[0]
