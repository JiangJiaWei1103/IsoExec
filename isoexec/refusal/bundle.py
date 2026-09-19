"""Failure-only persistence; a diagnostic failure never replaces the scoring refusal."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import torch

from isoexec.checks import Refusal


def root_dir() -> Path:
    root = Path(os.environ.get("ISOEXEC_REFUSAL_ROOT", "/mnt/local_storage/isoexec-refusals")).resolve()
    workspace = Path("/home/ray/default").resolve()
    if root == workspace or workspace in root.parents:
        raise Refusal("refusal bundle: output under /home/ray/default is forbidden")
    return root


def output_path(path) -> Path:
    path, root = Path(path).resolve(), root_dir()
    if path != root and root not in path.parents:
        raise Refusal("refusal bundle: output escapes configured root (possibly through a symlink)")
    return path


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_receipt(path) -> dict:
    root = Path(subprocess.check_output(["git", "-C", str(path), "rev-parse", "--show-toplevel"], text=True).strip())
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    names = subprocess.check_output(["git", "-C", str(root), "diff", "--name-only", "-z", "HEAD"]).split(b"\0")
    names += subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"]
    ).split(b"\0")
    dirty = {}
    for name in sorted(set(names) - {b""}):
        relative = os.fsdecode(name)
        file = root / relative
        dirty[relative] = sha256(file) if file.is_file() else None
    return {"root": str(root), "head": head, "dirty_files": dirty}


@lru_cache(maxsize=2048)
def _extension_hash(path, inode, size, mtime_ns) -> str:
    return sha256(path)


def loaded_extensions() -> dict:
    # /proc includes dlopen'd torch.ops libraries absent from sys.modules.
    paths = {
        str(Path(m.__file__).resolve())
        for m in tuple(sys.modules.values())
        if getattr(m, "__file__", None) and ".so" in m.__file__
    }
    mapped_inodes = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5].startswith("/") and ".so" in fields[5]:
            paths.add(fields[5])
            mapped_inodes[fields[5]] = int(fields[4])
    result = {}
    for path in sorted(paths):
        stat = Path(path).stat()
        if path in mapped_inodes and mapped_inodes[path] != stat.st_ino:
            raise Refusal(f"loaded extension file was replaced after mapping: {path}")
        result[path] = _extension_hash(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return result


def process_receipt(*, model=None) -> dict:
    import isoexec
    from isoexec.checks.handshake import handshake, process_model, state_of
    from isoexec.ops._dispatch import resolved

    model = process_model() if model is None else model
    return {
        "pid": os.getpid(),
        "rank": torch.distributed.get_rank() if torch.distributed.is_initialized() else os.environ.get("RANK"),
        "weight_bytes": sum(p.numel() * p.element_size() for p in model.parameters()) if model is not None else 0,
        "arch_impls": resolved(),
        "extensions": loaded_extensions(),
        "source_receipts": {
            "isoexec": source_receipt(Path(isoexec.__file__).parent),
            "skyrl": source_receipt("/home/ray/default/SkyRL"),
        },
        "handshakes": {"local": handshake(model), "peer": state_of(model).peer_handshake} if model is not None else {},
    }


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {str(k): _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cpu(v) for v in value]
    return value


def divergence_index(batch, trainer_logprobs) -> list[dict]:
    rollout, mask = batch["rollout_logprobs"], batch["loss_mask"] > 0
    if rollout.ndim != 2 or trainer_logprobs.shape != rollout.shape or mask.shape != rollout.shape:
        raise ValueError("refusal batch requires matching [B,T] scores and loss_mask")
    difference = rollout - trainer_logprobs
    bad = mask & ((difference != 0) | ~torch.isfinite(difference))
    uids = batch.get("uids", batch.get("uid", list(range(len(rollout)))))
    # SkyRL scores response columns: sequences contain left-padded prompts followed by responses.
    offset = int(
        batch.get(
            "logprob_sequence_offset", batch.get("score_token_offset", batch["sequences"].shape[1] - rollout.shape[1])
        )
    )
    rows = []
    for row in bad.any(dim=1).nonzero().flatten().tolist():
        positions = bad[row].nonzero().flatten().tolist()
        start, end = positions[0], positions[0]
        while end + 1 < bad.shape[1] and bool(bad[row, end + 1]):
            end += 1
        absolute = offset + start
        response_mask = batch.get("response_mask", mask)
        first_response = int(response_mask[row].nonzero().flatten()[0])
        prompt = offset + first_response
        values = difference[row, bad[row]].abs()
        rows.append(
            {
                "batch_idx": row,
                "uid": str(uids[row]),
                "onset_position": absolute,
                "onset_score_position": start,
                "onset_region": "prompt" if absolute < prompt else "response",
                "left_censored": start == first_response,
                "onset_scope": "first observed scored token; prompt origin cannot be excluded"
                if start == first_response
                else "observed response divergence",
                "run_length": end - start + 1,
                "differing_tokens": len(positions),
                "last_position": offset + positions[-1],
                "max_diff": float(values.max()),
            }
        )
    return rows


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")


def write_bundle(*, batch, trainer_logprobs, context, save_trainer_weights=None) -> Path:
    context_error = None
    try:
        context = context() if callable(context) else context
    except Exception as exc:  # noqa: BLE001 - preserve independent refusal evidence
        context, context_error = {}, f"{type(exc).__name__}: {exc}"
    root = root_dir()
    run = str(context.get("run_name", "unknown"))
    if run in ("", ".", "..") or Path(run).name != run:
        raise ValueError("refusal run_name must be a single path component")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = output_path(root / run / f"step{int(context.get('step', -1))}-{stamp}")
    path.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        **context,
        "errors": list(context.get("errors", [])),
        "weights": {"status": "pending"},
    }
    if context_error:
        manifest["errors"].append({"part": "context", "error": context_error})
    _json(path / "manifest.json", manifest)

    def attempt(label, operation):
        try:
            return operation()
        except Exception as exc:  # noqa: BLE001 - preserve independent refusal evidence
            manifest["errors"].append({"part": label, "error": f"{type(exc).__name__}: {exc}"})
            return None
        finally:
            _json(path / "manifest.json", manifest)

    payload = _cpu(dict(batch))
    payload["trainer_logprobs"] = _cpu(trainer_logprobs)
    payload["difference"] = payload["rollout_logprobs"] - payload["trainer_logprobs"]
    payload.setdefault("score_token_offset", payload["sequences"].shape[1] - payload["rollout_logprobs"].shape[1])
    attempt("batch", lambda: torch.save(payload, path / "batch.pt"))
    attempt(
        "divergence_index",
        lambda: _json(path / "divergence.json", divergence_index(payload, payload["trainer_logprobs"])),
    )
    manifest["environment"] = {k: v for k, v in os.environ.items() if k.startswith("ISOEXEC_")}
    receipt = attempt("process_receipt", process_receipt)
    manifest["process_receipts"] = [*context.get("process_receipts", []), *([receipt] if receipt else [])]
    manifest["arch_impls"] = receipt["arch_impls"] if receipt else None
    for category in ("engine_artifacts", "trace"):
        for index, source in enumerate(context.get(category, [])):
            source = Path(source)
            destination = path / category / str(index)

            def copy(source=source, destination=destination):
                destination.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, destination)
                else:
                    destination.mkdir()
                    shutil.copy2(source, destination / source.name)

            attempt(f"{category}:{source}", copy)
    required = int(context.get("weight_bytes", 0))
    free = shutil.disk_usage(path).free
    if save_trainer_weights is None:
        manifest["weights"] = {"status": "missing", "reason": "no trainer weight writer supplied"}
    elif required <= 0:
        manifest["weights"] = {
            "status": "missing",
            "reason": "trainer weight size was not supplied; refusing an unbounded write",
        }
    elif free < required + (1 << 30):
        manifest["weights"] = {
            "status": "missing",
            "reason": "insufficient free space",
            "required_bytes": required,
            "free_bytes": free,
        }
    else:
        try:
            weights_path = path / "weights"
            weights_path.mkdir()
            metadata = save_trainer_weights(weights_path)
            manifest["weights"] = {"status": "complete", "path": "weights", "metadata": metadata}
        except Exception as exc:  # noqa: BLE001 - preserve independent refusal evidence
            manifest["weights"] = {"status": "partial", "reason": f"{type(exc).__name__}: {exc}"}
            manifest["errors"].append({"part": "weights", "error": manifest["weights"]["reason"]})
    _json(path / "manifest.json", manifest)
    return path
