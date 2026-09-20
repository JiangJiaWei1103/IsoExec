"""Failure-only persistence; a diagnostic failure never replaces the scoring refusal."""

from __future__ import annotations

import hashlib
import importlib.util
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


def _skyrl_source_receipt() -> dict:
    """Describe the selected checkout without importing the SkyRL runtime."""
    module = sys.modules.get("skyrl")
    if module is not None:
        origin = vars(module).get("__file__")
        locations = tuple(vars(module).get("__path__", ()))
    else:
        spec = importlib.util.find_spec("skyrl")
        origin = spec.origin if spec is not None else None
        locations = tuple(spec.submodule_search_locations or ()) if spec is not None else ()
    if origin and origin not in {"built-in", "frozen"}:
        return source_receipt(Path(origin).resolve().parent)
    if len(locations) == 1:
        return source_receipt(Path(locations[0]).resolve())
    return {"status": "unavailable", "reason": "SkyRL has no unique filesystem source origin"}


def _file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=2048)
def _extension_hash(path, identity) -> str:
    # Validate the opened inode, not a pathname checked before a possible replacement.
    with open(path, "rb") as stream:
        if _file_identity(os.fstat(stream.fileno())) != identity:
            raise OSError("extension changed before hashing")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _file_identity(os.fstat(stream.fileno())) != identity:
            raise OSError("extension changed while hashing")
        return digest


def _mapped_extensions():
    # Includes dlopen'd torch.ops libraries absent from sys.modules. Group segments
    # by inode as well as name: atomic cache replacement can leave both versions mapped.
    libraries = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[5].startswith("/") and ".so" in fields[5]:
            mapped_path = fields[5]
            path = mapped_path.removesuffix(" (deleted)")
            device = os.makedev(*(int(part, 16) for part in fields[3].split(":")))
            key = path, device, int(fields[4])
            library = libraries.setdefault(
                key,
                {"path": path, "mapped_path": mapped_path, "device": device, "inode": key[2], "mappings": []},
            )
            library["mappings"].append(fields[0])
    return list(libraries.values())


def _mapped_extension_receipt(library):
    result = dict(library, status="unavailable", deleted=library["mapped_path"].endswith(" (deleted)"))
    failures = []

    def read(candidate, source):
        try:
            with open(candidate, "rb") as stream:
                stat = os.fstat(stream.fileno())
                if (stat.st_dev, stat.st_ino) != (library["device"], library["inode"]):
                    if source == "pathname":
                        result["pathname_replaced"] = True
                    raise OSError("pathname does not refer to the mapped device/inode")
                identity = _file_identity(stat)
                # Pin the opened file through /proc/self/fd across an atomic rename.
                digest = _extension_hash(f"/proc/self/fd/{stream.fileno()}", identity)
                if _file_identity(os.fstat(stream.fileno())) != identity:
                    raise OSError("extension changed while collecting receipt")
            result.update(status="verified", sha256=digest, source=source, file_identity=list(identity))
            return True
        except OSError as exc:
            failures.append(f"{source}: {type(exc).__name__}: {exc}")
            return False

    if read(library["path"], "pathname"):
        return result
    for address in library["mappings"]:
        if read(f"/proc/self/map_files/{address}", "mapped-file"):
            return result
    # map_files often requires unavailable capabilities; an existing open descriptor
    # may still expose the original inode. Never substitute a replacement's contents.
    for entry in Path("/proc/self/fd").iterdir():
        try:
            stat = entry.stat()
        except OSError:
            continue
        if (stat.st_dev, stat.st_ino) == (library["device"], library["inode"]) and read(str(entry), "open-fd"):
            return result
    result["error"] = "; ".join(dict.fromkeys(failures))
    return result


def loaded_extension_receipt() -> dict:
    libraries = [_mapped_extension_receipt(library) for library in _mapped_extensions()]
    by_path = {}
    for library in libraries:
        if library["status"] == "verified":
            by_path.setdefault(library["path"], set()).add(library["sha256"])
    conflicts = sorted(path for path, digests in by_path.items() if len(digests) > 1)
    return {
        "extensions": {path: next(iter(digests)) for path, digests in by_path.items() if len(digests) == 1},
        "extension_provenance": {
            "complete": not conflicts and all(library["status"] == "verified" for library in libraries),
            "conflicting_paths": conflicts,
            "libraries": libraries,
        },
    }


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
        **loaded_extension_receipt(),
        "source_receipts": {
            "isoexec": source_receipt(Path(isoexec.__file__).parent),
            "skyrl": _skyrl_source_receipt(),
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
    manifest["extension_provenance_complete"] = bool(receipt) and all(
        item.get("extension_provenance", {}).get("complete", True)
        and not item.get("extension_provenance", {}).get("conflicting_paths")
        for item in manifest["process_receipts"]
    )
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
