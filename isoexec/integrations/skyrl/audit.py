"""Hard gate on the pre-update rollout versus trainer measurement.

The gate is exact zero over every masked response token, so at production batch sizes it clears ~17M
tokens a step. A divergence that survives that long is RARE and input-dependent, and the refusal is
the only moment its operands exist -- so it names the magnitude class (one ULP against fp32 logprob
scale vs structural), the clustering (one sequence vs everywhere), and the composition the process
resolved, then dumps the tensor so the next occurrence does not have to be reproduced to be read.
"""

import os
import tempfile

import torch

from isoexec.checks import Refusal

#: fp32 ULP at |logprob| ~1. A diff within an order of magnitude of this is a rounding difference in
#: one op; orders above it is a different kernel or a state bug.
_ULP_AT_ONE = 1.1920929e-7


def require_comparison(batch, logprobs):
    if batch.get("rollout_logprobs") is None or logprobs is None:
        raise Refusal("trainer.enable_isoexec requires rollout_logprobs and a pre-update policy forward")
    if not bool((batch["loss_mask"] > 0).any()):
        raise Refusal("trainer.enable_isoexec has no trainable response tokens to audit")


def _forensics(difference) -> str:
    """Magnitude class and clustering, from the only tensor this gate is handed."""
    d = difference.detach().float().flatten()
    n = d.numel()
    bad = ~torch.isfinite(d)
    nb = int(bad.sum())
    nz = torch.nonzero(torch.nan_to_num(d, 0.0, 0.0, 0.0), as_tuple=False).flatten()
    k = int(nz.numel())
    parts = [f"{k}/{n} masked tokens differ ({100.0 * k / max(n, 1):.6f}%)"]
    if nb:
        parts.append(f"{nb} NON-FINITE")
    if k:
        v = d[nz].abs()
        mx = float(v.max())
        parts.append(f"max={mx:.6e} (={mx / _ULP_AT_ONE:.3g} ULP at |logprob|~1) mean={float(v.mean()):.6e}")
        parts.append(f"min_nonzero={float(v.min()):.6e}")
        parts.append(f"distinct magnitudes={int(torch.unique(v).numel())}")
        # One contiguous run means one sequence's tokens; scattered runs mean a per-token operand class.
        runs = 1 + int((nz[1:] - nz[:-1] != 1).sum()) if k > 1 else 1
        parts.append(f"{runs} contiguous run(s) spanning flat index {int(nz[0])}..{int(nz[-1])}")
    return "; ".join(parts)


def _composition() -> str:
    """What this process resolved -- the arch selection is not in the execution digest for gdn/conv."""
    from isoexec.ops._dispatch import ARCH, resolved

    return f"arch={ARCH} impls={resolved()}"


def _dump(difference) -> str:
    """Persist the operand so a rare refusal does not have to be reproduced to be read.

    TMPDIR, not a flag: the refusal message carries the path, and coupling this to
    ``ISOEXEC_DEBUG_TRACE`` would make choosing a dump location switch on tree-wide region tracing.
    """
    out = tempfile.gettempdir()
    path = os.path.join(out, f"isoexec-audit-refusal-r{os.environ.get('RANK', '0')}-{os.getpid()}.pt")
    torch.save({"difference": difference.detach().cpu(), "composition": _composition()}, path)
    return path


def check_difference(difference, *, batch=None, trainer_logprobs=None, context=None, save_trainer_weights=None):
    if bool(torch.isfinite(difference).all()) and not bool((difference != 0).any()):
        return
    detail = ""
    try:
        detail += f" | {_forensics(difference)}"
        detail += f" | {_composition()}"
    except Exception as exc:  # noqa: BLE001 — diagnostics must preserve the original scoring refusal
        detail += f" | (diagnostic failed: {type(exc).__name__}: {exc})"
    try:
        if batch is not None:
            from isoexec.debug.refusal.bundle import write_bundle

            path = write_bundle(
                batch=batch,
                trainer_logprobs=trainer_logprobs,
                context=context or {},
                save_trainer_weights=save_trainer_weights,
            )
            detail += f" | refusal bundle: {path}"
        else:
            detail += f" | operand dumped to {_dump(difference)}"
    except Exception as exc:  # noqa: BLE001 - the diagnostic must never stand in for the refusal
        detail += f" | (diagnostic failed: {type(exc).__name__}: {exc})"
    raise Refusal(
        "scoring: trainer.enable_isoexec requires exact-zero pre-update rollout/trainer logprob differences" + detail
    )


def trainer_receipt(worker):
    from math import prod

    from isoexec.common.vocabulary import sub_tensor_table, torch_dtype
    from isoexec.debug.refusal.bundle import process_receipt

    from .scoring import _find_isoexec_stage

    stage = _find_isoexec_stage(worker.actor_module)
    receipt = process_receipt(model=stage)
    receipt["weight_bytes"] = sum(
        prod(tensor.shape) * torch_dtype(tensor.dtype).itemsize
        for tensor in sub_tensor_table(stage.unified.cfg).values()
    )
    receipt["trainer_weights"] = {
        **stage._isoexec_trainer_scoring_receipt,
        "provenance": stage._isoexec_trainer_sync.get("provenance"),
    }
    update = getattr(stage, "_isoexec_trainer_update", None)
    if update is not None:
        receipt["trainer_update"] = update
    return receipt


def _capture_results(responses, server_url):
    response = responses.get(server_url) if isinstance(responses, dict) else None
    body = response.get("body") if isinstance(response, dict) else None
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list) or not results:
        raise Refusal(f"refusal capture: server {server_url!r} returned no worker receipts")
    return results


def _worker_identity(receipt, *, ending):
    worker = receipt.get("process_receipt") if ending else receipt.get("worker")
    if not isinstance(worker, dict) or worker.get("pid") is None or worker.get("rank") is None:
        raise Refusal("refusal capture: worker identity is missing")
    return str(worker["pid"]), str(worker["rank"])


def begin_engine_roster(responses, server_urls, step):
    """Retain each server's exact worker roster before flattened RPC results lose ownership."""
    if not server_urls or len(server_urls) != len(set(server_urls)) or set(responses) != set(server_urls):
        raise Refusal("refusal capture: begin server coverage differs from the configured engines")
    roster = {}
    for server_url in server_urls:
        workers = set()
        for receipt in _capture_results(responses, server_url):
            if receipt.get("step") != step or receipt.get("started") is not True:
                raise Refusal(f"refusal capture: server {server_url!r} did not start step {step}")
            identity = _worker_identity(receipt, ending=False)
            if identity in workers:
                raise Refusal(f"refusal capture: duplicate worker {identity} on server {server_url!r}")
            workers.add(identity)
        roster[server_url] = workers
    return {"step": step, "servers": roster}


def end_engine_roster(responses, roster):
    """Reject a missing, duplicated, restarted, or stale engine worker before scoring."""
    if not isinstance(roster, dict) or set(responses) != set(roster.get("servers", {})):
        raise Refusal("refusal capture: end server coverage differs from the started engines")
    receipts = []
    for server_url, expected in roster["servers"].items():
        workers = set()
        for receipt in _capture_results(responses, server_url):
            if receipt.get("step") != roster["step"]:
                raise Refusal(f"refusal capture: server {server_url!r} returned a stale step")
            identity = _worker_identity(receipt, ending=True)
            if identity in workers:
                raise Refusal(f"refusal capture: duplicate worker {identity} on server {server_url!r}")
            workers.add(identity)
            receipts.append({**receipt, "server_url": server_url})
        if workers != expected:
            raise Refusal(f"refusal capture: worker roster changed on server {server_url!r}")
    return receipts


_HARD_ENGINE_MISMATCHES = (
    "sync_mismatches",
    "generation_mismatches",
    "constant_generation_mismatches",
    "post_sync_physical_mismatches",
    "pre_sleep_physical_mismatches",
)


def require_engine_receipts(trainer):
    """A zero logprob difference cannot excuse corrupt resident engine weights."""
    receipts = getattr(trainer, "_isoexec_engine_artifacts", None)
    if not isinstance(receipts, list) or not receipts:
        raise Refusal("refusal capture: no completed engine worker receipts for this training step")
    for receipt in receipts:
        if not isinstance(receipt, dict) or receipt.get("step") != trainer.global_step:
            raise Refusal("refusal capture: missing or stale engine worker receipt")
        hashes = receipt.get("weight_hashes")
        if not isinstance(hashes, dict) or any(key not in hashes for key in _HARD_ENGINE_MISMATCHES):
            raise Refusal("refusal capture: engine worker receipt lacks required weight checks")
        if receipt.get("verdict") not in {"clean", "sync-mismatch", "corrupted-during-generation"}:
            raise Refusal("refusal capture: engine worker verdict is missing or unknown")
        hard = [key for key in _HARD_ENGINE_MISMATCHES if hashes[key]]
        if hard:
            raise Refusal(
                "refusal capture: engine resident weight mismatch before optimizer "
                f"({', '.join(hard)}); artifact={receipt.get('artifact_dir')}"
            )


def require_trainer_receipts(trainer):
    """Make the trainer's resident-scoring and reshard proofs blocking checks."""
    receipts = trainer.dispatch.isoexec_refusal_receipts()
    if not isinstance(receipts, list) or not receipts:
        raise Refusal("refusal capture: no trainer worker receipts for this training step")
    versions = set()
    for receipt in receipts:
        weights = receipt.get("trainer_weights") if isinstance(receipt, dict) else None
        if not isinstance(weights, dict):
            raise Refusal("refusal capture: trainer worker weight receipt is missing")
        if weights.get("verdict") != "clean" or not isinstance(weights.get("provenance"), dict) or (
            weights["provenance"].get("verdict") != "clean"
        ):
            raise Refusal(
                "refusal capture: trainer resident or reshard weight mismatch before optimizer; "
                f"artifact={weights.get('artifact_dir')}"
            )
        version = weights.get("weight_version")
        if not isinstance(version, str) or not version:
            raise Refusal("refusal capture: trainer worker weight version is missing")
        versions.add(version)
    if len(versions) != 1:
        raise Refusal("refusal capture: trainer workers report different weight versions")


def _training_context(trainer):
    from dataclasses import asdict
    from math import prod

    from isoexec.common.vocabulary import sub_tensor_table, torch_dtype
    from isoexec.models import config_for

    context = {
        "run_name": trainer.cfg.trainer.run_name,
        "step": trainer.global_step,
        "config": asdict(trainer.cfg),
        "placement": asdict(trainer.cfg.trainer.placement),
        "model_path": trainer.cfg.trainer.policy.model.path,
        "weight_bytes": 0,
        "process_receipts": [],
        "engine_artifacts": [],
        "weight_hashes": [],
        "errors": [],
    }
    try:
        receipts = trainer.dispatch.isoexec_refusal_receipts()
        context["weight_bytes"] = max(receipt["weight_bytes"] for receipt in receipts)
        context["process_receipts"].extend(receipts)
        context["engine_artifacts"].extend(receipt["trainer_weights"]["artifact_dir"] for receipt in receipts)
        context["weight_hashes"].extend({"side": "trainer", **receipt["trainer_weights"]} for receipt in receipts)
        for receipt in receipts:
            if update := receipt.get("trainer_update"):
                context["weight_hashes"].append({"side": "trainer-update", **update})
                context["engine_artifacts"].append(update["artifact_dir"])
    except Exception as exc:  # noqa: BLE001 - receipt failure must not prevent exact model export
        context["errors"].append({"part": "trainer_receipts", "error": f"{type(exc).__name__}: {exc}"})
    if not context["weight_bytes"]:
        try:
            context["weight_bytes"] = sum(
                prod(tensor.shape) * torch_dtype(tensor.dtype).itemsize
                for tensor in sub_tensor_table(config_for(context["model_path"])).values()
            )
        except Exception as exc:  # noqa: BLE001 - retain the batch even if model metadata is unavailable
            context["errors"].append({"part": "weight_size", "error": f"{type(exc).__name__}: {exc}"})
    try:
        engines = trainer._isoexec_engine_artifacts
        context["process_receipts"].extend(receipt["process_receipt"] for receipt in engines)
        context["engine_artifacts"].extend(receipt["artifact_dir"] for receipt in engines)
        context["engine_artifacts"].extend(
            receipt["request_outputs"] for receipt in engines if "request_outputs" in receipt
        )
        context["weight_hashes"].extend(engines)
    except Exception as exc:  # noqa: BLE001 - engine metadata is independent of the trainer checkpoint
        context["errors"].append({"part": "engine_receipts", "error": f"{type(exc).__name__}: {exc}"})
    return context


def _check_training_batch_with_capture(trainer, batch, logprobs, difference, *, save_trainer_weights):
    sequences, responses = batch["sequences"], batch["response_mask"]
    check_difference(
        difference,
        batch={
            **{
                key: batch[key]
                for key in ("sequences", "attention_mask", "response_mask", "loss_mask", "rollout_logprobs")
            },
            "uids": batch.metadata["uids"],
            "request_sessions": batch.metadata["request_sessions"] + [None] * batch.metadata["pad_size"],
            "prompt_lengths": batch["attention_mask"].sum(-1) - responses.sum(-1),
            "response_lengths": responses.sum(-1),
            "logprob_sequence_offset": sequences.shape[1] - responses.shape[1],
        },
        trainer_logprobs=logprobs,
        context=lambda: _training_context(trainer),
        save_trainer_weights=save_trainer_weights,
    )


def check_training_batch(*args, save_trainer_weights=None):
    """Preserve the pure gate and capture the native SkyRL batch on divergence."""
    if len(args) == 3:
        batch, logprobs, difference = args
        trainer = None
    elif len(args) == 4:
        trainer, batch, logprobs, difference = args
    else:
        raise TypeError("check_training_batch expects three gate inputs or trainer plus three gate inputs")
    require_comparison(batch, logprobs)
    if trainer is None:
        if not bool(torch.isfinite(difference).all()) or bool((difference != 0).any()):
            raise Refusal("scoring: trainer.enable_isoexec requires exact-zero pre-update rollout/trainer logprob differences")
        return
    required = ("sequences", "attention_mask", "response_mask", "loss_mask", "rollout_logprobs")
    metadata = getattr(batch, "metadata", {})
    if any(key not in batch for key in required) or any(
        key not in metadata for key in ("uids", "request_sessions", "pad_size")
    ):
        if not bool(torch.isfinite(difference).all()) or bool((difference != 0).any()):
            raise Refusal("scoring: trainer.enable_isoexec requires exact-zero pre-update rollout/trainer logprob differences")
        raise Refusal("refusal capture: required training batch identity fields are missing")
    if save_trainer_weights is None:
        raise Refusal("refusal capture: trainer weight export callback is missing")
    _check_training_batch_with_capture(
        trainer, batch, logprobs, difference, save_trainer_weights=save_trainer_weights
    )
    require_engine_receipts(trainer)
    require_trainer_receipts(trainer)


def begin_requests(client, run_name, step):
    from pathlib import Path

    from isoexec.debug.refusal.bundle import output_path, root_dir
    from isoexec.debug.refusal.trace import StepTrace

    active = getattr(client, "_isoexec_requests", None)
    if active is not None:
        if active[0] != step:
            raise Refusal("refusal request capture: previous step was not closed")
        return
    if run_name in ("", ".", "..") or Path(run_name).name != run_name:
        raise Refusal("refusal run_name must be a single path component")
    parent = output_path(root_dir() / run_name / f".client-{os.getpid()}")
    path = output_path(parent / f"step{step}")
    path.mkdir(parents=True)
    client._isoexec_requests = (step, StepTrace(path / "request-outputs-pending.jsonl", {}))


def record_request(client, payload, response, session_id):
    active = getattr(client, "_isoexec_requests", None)
    if active is not None:
        active[1].append(
            {
                "request_id": payload["request_id"],
                "session_id": session_id,
                "prompt_token_ids": payload["token_ids"],
                "output_token_ids": response["choices"][0]["token_ids"],
            }
        )


def finish_requests(client, *, request_aliases, mismatch=False):
    import json

    _, trace = client._isoexec_requests
    if mismatch:
        (trace.path.parent / "mismatch").touch()
    trace.close()
    client._isoexec_requests = None
    internal_ids = {}
    for aliases in request_aliases:
        for internal, external in aliases.items():
            if external in internal_ids and internal_ids[external] != internal:
                raise Refusal(f"refusal capture: ambiguous engine request identity for {external}")
            internal_ids[external] = internal
    path = trace.path.with_name("request-outputs.jsonl")
    seen = set()
    with trace.path.open() as source, path.open("w") as output:
        for line in source:
            record = json.loads(line)
            external = record["request_id"]
            if external not in internal_ids or external in seen:
                raise Refusal(f"refusal capture: missing or duplicate engine request identity for {external}")
            seen.add(external)
            record["external_request_id"] = external
            record["request_id"] = internal_ids[external]
            output.write(json.dumps(record) + "\n")
    return str(path)
