"""CPU-only validation and fixed-input selection for actual-worker PPO timing."""

import hashlib
import json
import random
import shutil
from pathlib import Path

from performance_common import (
    check_files,
    digest,
    external,
    read_json,
    validate_config,
    validate_manifest,
)

WORKER = "skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py"
ADDED_BEFORE = '''        if self.cfg.enable_isoexec:
            from isoexec.integrations.skyrl.megatron import check_optimizer_update

            check_optimizer_update(self, "before-finalize")
'''
ADDED_AFTER = '''        if self.cfg.enable_isoexec:
            check_optimizer_update(self, "after-finalize")
'''


def restore_worker(source, expected):
    for block in (ADDED_BEFORE, ADDED_AFTER):
        if source.count(block) != 1:
            raise ValueError("historical worker delta is not exactly the two reviewed diagnostic blocks")
        source = source.replace(block, "", 1)
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        raise ValueError("restored worker does not match original source receipt")
    return source.encode()


def snapshot_skyrl(old_manifest, destination):
    """Restore exact receipt bytes; never invent a compatibility API or edit live source."""
    destination = external(destination)
    if destination.exists():
        raise ValueError("historical snapshot destination must be new")
    original = read_json(old_manifest["receipt"]["path"])["skyrl"]
    current = old_manifest["skyrl"]
    changes = {name for name in original["files"].keys() | current["files"].keys()
               if original["files"].get(name) != current["files"].get(name)}
    if changes != {WORKER}:
        raise ValueError(f"unreviewed SkyRL history delta: {changes}")
    root = Path(current["path"])
    size = sum((root / name).stat().st_size for name in original["files"])
    if shutil.disk_usage(destination.parent).free < size + (1 << 30):
        raise OSError("insufficient external space")
    for name, expected in original["files"].items():
        source = (root / name).resolve()
        if not source.is_relative_to(root.resolve()):
            raise ValueError("source receipt escapes repository")
        data = restore_worker(source.read_text(), expected) if name == WORKER else source.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"historical source mismatch: {name}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    check_files(destination, original["files"])
    return {**original, "path": str(destination)}


def select_requests(path, *, seed, samples=512, per_prompt=16):
    """Scan the entire closed file; select complete prompt groups independent of completion order."""
    path = Path(path)
    before = path.stat()
    groups, lengths, seen = {}, [], set()
    with path.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            if not line.endswith("\n") or row["request_id"] in seen:
                raise ValueError("partial or duplicate request record")
            seen.add(row["request_id"])
            session = row["session_id"]
            instance, separator, repetition = session.rpartition("_")
            if not separator or not instance or not repetition.isdigit():
                raise ValueError("session identity cannot establish prompt/repetition grouping")
            repetition = int(repetition)
            if not 0 <= repetition < per_prompt:
                raise ValueError("invalid repetition identity")
            for key in ("prompt_token_ids", "output_token_ids"):
                if not isinstance(row[key], list) or not row[key] or any(type(v) is not int or v < 0 for v in row[key]):
                    raise ValueError("invalid or empty token sequence")
            peers = groups.setdefault(instance, {})
            if repetition in peers:
                raise ValueError("multiple engine calls for one trajectory; multi-turn reconstruction is unsupported")
            peers[repetition] = index
            lengths.append(len(row["prompt_token_ids"]) + len(row["output_token_ids"]))
    complete = sorted(name for name, peers in groups.items() if set(peers) == set(range(per_prompt)))
    if samples % per_prompt or len(complete) < samples // per_prompt:
        raise ValueError("insufficient complete prompt groups")
    chosen = random.Random(seed).sample(complete, samples // per_prompt)
    indices = [groups[group][repeat] for group in chosen for repeat in range(per_prompt)]
    wanted = set(indices)
    rows = {}
    with path.open() as stream:
        for index, line in enumerate(stream):
            if index in wanted:
                rows[index] = json.loads(line)
    sha = digest(path)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise ValueError("recorded request file changed during preparation")
    ordered = [rows[index] for index in indices]
    def stats(values):
        values = sorted(values)
        return {"count": len(values), "mean": sum(values) / len(values),
                "min": values[0], "p50": values[len(values) // 2],
                "p90": values[int((len(values) - 1) * .9)], "max": values[-1]}
    return ordered, {"source": str(path.resolve()), "sha256": sha, "selected_lines": indices,
                     "complete_prompt_groups": len(complete), "all_lengths": stats(lengths),
                     "selected_lengths": stats([len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in ordered])}


def validate_fixture(path, config):
    value = read_json(path)
    if value.get("schema") != 1 or value.get("scope") != "actual-native-ppo-synthetic-controls":
        raise ValueError("unknown PPO fixture")
    production = validate_config(config, value)
    expected = production["trainer"]["policy_mini_batch_size"] * production["generator"]["n_samples_per_prompt"]
    if expected != 512 or len(value["requests"]) != expected:
        raise ValueError("PPO timing requires one production512-sample minibatch")
    if production["trainer"]["max_tokens_per_microbatch"] != 20480:
        raise ValueError("packing budget differs from production")
    if production["trainer"]["algorithm"]["policy_loss_type"] != "dual_clip":
        raise ValueError("expected native dual_clip PPO")
    for name, sha in value["shared_tools"].items():
        if digest(Path(__file__).resolve().parent / name) != sha:
            raise ValueError(f"frozen shared helper changed: {name}")
    for row in value["requests"]:
        for key in ("prompt_token_ids", "output_token_ids"):
            if not row[key] or any(type(v) is not int or not 0 <= v < value["vocab_size"] for v in row[key]):
                raise ValueError("fixture contains invalid token IDs")
    return value, production


def validate_ppo_manifest(path):
    value = read_json(path)
    if digest(value["base_manifest"]["path"]) != value["base_manifest"]["sha256"]:
        raise ValueError("base timing manifest changed")
    base = validate_manifest(value["base_manifest"]["path"])
    expected = read_json(base["receipt"]["path"])["skyrl"] if base["variant"] == "old-recorded" else base["skyrl"]
    runtime = value["runtime_skyrl"]
    if any(runtime.get(k) != v for k, v in expected.items() if k != "path"):
        raise ValueError("runtime SkyRL snapshot differs from exact variant receipt")
    check_files(runtime["path"], runtime["files"])
    return {**base, "skyrl": runtime}
