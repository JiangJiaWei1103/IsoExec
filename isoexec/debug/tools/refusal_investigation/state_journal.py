"""Passive persistent-state history from existing receipts; no worker calls or new measurements."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

PHASES = ("before-finalize", "after-finalize", "after-step")
TRAINER = re.compile(r"\.trainer/rank(\d+)-pid(\d+)/(step|update)(\d+)/(.+)")
ENGINE = re.compile(r"\.engine/step(\d+)/rank(\d+)-pid(\d+)/(.+)")
CLIENT = re.compile(r"\.client-(\d+)/step(\d+)/(.+)")
CHUNK = 1 << 20


def utc():
    return datetime.datetime.now(datetime.UTC).isoformat()


def identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def source_fields(relative):
    if match := TRAINER.fullmatch(relative):
        rank, pid, axis, ordinal, name = match.groups()
        return {"side": "trainer", "rank": int(rank), "pid": int(pid), axis: int(ordinal), "kind": name}
    if match := ENGINE.fullmatch(relative):
        step, rank, pid, name = match.groups()
        return {"side": "engine", "rank": int(rank), "pid": int(pid), "step": int(step), "kind": name}
    if match := CLIENT.fullmatch(relative):
        pid, step, name = match.groups()
        return {"side": "client", "pid": int(pid), "step": int(step), "kind": name}
    raise ValueError(f"unrecognized artifact path: {relative}")


def metadata(value, fields):
    if not isinstance(value, dict):
        raise TypeError("receipt is not a JSON object")
    result = {}
    required = {
        "sync.json": ("weight_version", "hashes", "logical_hashes", "storage"),
        "scoring.json": ("weight_version", "hashes", "verdict", "storage"),
        "provenance.json": ("verdict", "table_sha256"),
        "post-sync.json": ("step", "post_sync", "post_sync_storage"),
        "pre-sleep.json": ("step", "post_sync", "pre_sleep", "verdict", "trace"),
    }
    if any(key not in value for key in required.get(fields["kind"], ())):
        raise ValueError("receipt lacks required fields")
    if fields["kind"] in [f"{phase}.json" for phase in PHASES]:
        expected = {"rank": fields["rank"], "update": fields["update"], "phase": fields["kind"][:-5]}
        if any(value.get(key) != item for key, item in expected.items()):
            raise ValueError("receipt identity disagrees with path")
        for key in ("hashes", "layout"):
            if not isinstance(value.get(key), dict):
                raise TypeError(f"missing {key}")
    if fields["side"] == "engine" and value.get("step") != fields["step"]:
        raise ValueError("engine step disagrees with path")
    version = value.get("weight_version", value.get("version"))
    if version is not None:
        if not isinstance(version, str) or not version:
            raise ValueError("invalid weight version")
        if "step" in fields and fields["side"] == "trainer" and int(version.rsplit(":", 1)[1]) != fields["step"]:
            raise ValueError("trainer version disagrees with sync ordinal")
        result["weight_version"] = version
    for key in ("verdict", "phase", "error", "table_sha256"):
        if key in value:
            result[key] = value[key]
    if "transport" in value:
        result["transport_complete"] = bool(value["transport"].get("digest"))
    return result


def persistent_projection(value, fields):
    """Retain persistent model/optimizer state plus diagnostic continuity, not transient payloads."""
    value = dict(value)
    removed = []
    if fields["kind"] in [f"{phase}.json" for phase in PHASES]:
        # The provider emits tiled /model, /master and /state/<key> hashes.
        keep = lambda name: bool(re.search(r"/(model|master)/tile\d+$|/state/[^/]+/tile\d+$", name))
        value["hashes"] = {name: row for name, row in value["hashes"].items() if keep(name)}
        removed.append("transient full/owned/retained-input gradient hash payloads")
    if fields["side"] == "engine" and "trace" in value:
        trace = value.pop("trace")
        value["trace_reference"] = {key: trace[key] for key in ("path", "steps") if key in trace}
        value["trace_reference"]["retention"] = "original current/previous/failure policy only; may rotate"
        removed.append("scheduler trace request aliases")
    value["journal_projection"] = {"scope": "persistent weights/constants/optimizer state and continuity metadata",
                                    "excluded": removed, "original_full_receipt_preserved": False}
    return value


class Journal:
    def __init__(self, artifact_root, run, output, *, budget=2_000_000_000_000, seed_monitors=()):
        self.root, self.run, self.output = (Path(p).resolve() for p in (artifact_root, run, output))
        if any(self.output.is_relative_to(p) for p in (self.root, self.run, Path("/home/ray/default"))):
            raise ValueError("journal must be outside artifacts, run, and workspace")
        if self.root.name != self.run.name or budget <= 0:
            raise ValueError("run/artifact names must match and budget must be positive")
        self.output.mkdir(parents=True, exist_ok=True)
        self.lock = (self.output / "observer.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise ValueError("another journal observer holds the lock") from None
        self.budget = budget
        self.events, self.latest, self.objects = [], {}, {}
        self.pending, self.anomalies, self.known = {}, [], {}
        self.used = 0
        self.staged = {}
        self.index = self.output / "events.jsonl"
        config = {"artifact_root": str(self.root), "run": str(self.run), "budget_bytes": budget}
        config_path = self.output / "identity.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            self.lock.close()
            raise ValueError("refusing changed run identity or budget")
        atomic_json(config_path, config)
        if self.index.exists():
            with self.index.open("rb+") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.truncate(stream.tell() - len(line))
                        break  # Only an interrupted final append is recoverable.
                    event = json.loads(line)
                    if event["sequence"] != len(self.events) + 1:
                        raise ValueError("journal sequence is corrupt")
                    self._remember(event)
        # Temporary copies never become evidence. Recover orphan objects after a crash
        # by deleting only journal-owned, unreferenced paths, never source artifacts.
        for directory in ("objects",):
            path = self.output / directory
            path.mkdir(exist_ok=True)
            for child in path.iterdir():
                if str(child.relative_to(self.output)) not in self.objects:
                    child.unlink()
        self.temporary = self.output / "snapshot.partial"
        self.temporary.unlink(missing_ok=True)
        if not self.events:
            self.append({"event": "start", "scope": "existing persistent-state projections only; no new measurements"})
            inventory = {}
            for key, pattern, prefix in (("trainer_sync", ".trainer/rank*-pid*/step*", "step"),
                                         ("trainer_update", ".trainer/rank*-pid*/update*", "update"),
                                         ("engine", ".engine/step*", "step")):
                present = sorted({int(p.name[len(prefix):]) for p in self.root.glob(pattern)
                                  if p.is_dir() and (key != "engine" or any(p.glob("rank*-pid*/*.json")))})
                inventory[key] = {"present_ordinals": present,
                                  "earlier_ordinals_raw_unavailable": list(range(1, min(present, default=1)))}
            self.append({"event": "baseline-inventory", "inventory": inventory})
        for path in seed_monitors:
            if not any(e["event"] == "baseline-summary" and e["source"] == str(path) for e in self.events):
                self.seed(Path(path))

    def close(self):
        self.lock.close()

    def _remember(self, event):
        self.events.append(event)
        for obj in ([{"object": event["object"], "bytes": event["bytes"]}] if event.get("object") else []) + event.get("components", []):
            if obj["object"] not in self.objects:
                self.objects[obj["object"]] = obj["bytes"]
                self.used += obj["bytes"]
        if event["event"] == "receipt":
            self.latest[event["source"]] = event
            self.known[event["source"]] = event.get("fields", {})
        elif event["event"] == "baseline-summary":
            self.known.update(event["known_sources"])
        elif event["event"] == "discovered":
            self.known[event["source"]] = event["fields"]
        elif event["event"] == "anomaly":
            self.anomalies.append(event)

    def append(self, event):
        event = {"sequence": len(self.events) + 1, "observed_utc": utc(), **event}
        with self.index.open("ab") as stream:
            stream.write((json.dumps(event, sort_keys=True, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self._remember(event)
        return event

    def anomaly(self, source, reason):
        if not any(row.get("source") == source and row.get("reason") == reason for row in self.anomalies):
            self.append({"event": "anomaly", "source": source, "reason": reason})

    def capacity(self, size):
        if self.used + sum(self.staged.values()) + size > self.budget:
            raise OSError("archive budget exhausted; evidence not retained")
        if shutil.disk_usage(self.output).free < size + (1 << 30):
            raise OSError("insufficient disk space; evidence not retained")

    def commit_object(self, digest, size):
        relative = f"objects/{digest}"
        destination = self.output / relative
        if relative in self.objects or relative in self.staged:
            self.temporary.unlink()
        else:
            self.capacity(size)
            self.temporary.replace(destination)
            self.staged[relative] = size
        return relative

    def encode_object(self, value):
        data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        digest = hashlib.sha256(data).hexdigest()
        if f"objects/{digest}" not in self.objects and f"objects/{digest}" not in self.staged:
            self.capacity(len(data))
        with self.temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return {"object": self.commit_object(digest, len(data)), "sha256": digest, "bytes": len(data)}

    def seed(self, path):
        before = identity(path.stat())
        data = path.read_bytes()
        if identity(path.stat()) != before:
            raise OSError("baseline monitor changed during read; retry startup")
        value = json.loads(data)
        if Path(value.get("artifact_root", "")).resolve() != self.root:
            raise ValueError("baseline monitor belongs to another run")
        known = {}
        for source in value.get("files", {}):
            try:
                known[source] = source_fields(source)
            except ValueError:
                continue
        self.capacity(len(data))
        self.temporary.write_bytes(data)
        obj = self.commit_object(hashlib.sha256(data).hexdigest(), len(data))
        self.append({"event": "baseline-summary", "source": str(path), "known_sources": known,
                     "object": obj, "bytes": len(data), "scope": "summary only; not original full receipts"})
        self.staged.clear()

    def archive_receipt(self, path):
        relative = str(path.relative_to(self.root))
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("source escapes artifact root")
        before = identity(path.stat())
        if self.latest.get(relative, {}).get("source_identity") == before:
            return self.latest[relative]
        self.capacity(before[2])
        digest = hashlib.sha256()
        with path.open("rb") as source, self.temporary.open("wb") as target:
            if identity(os.fstat(source.fileno())) != before:
                raise OSError("source changed before open")
            while block := source.read(CHUNK):
                digest.update(block)
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
            if identity(os.fstat(source.fileno())) != before:
                raise OSError("source changed during copy")
        if identity(path.stat()) != before:
            raise OSError("source replaced during copy")
        fields = source_fields(relative)
        details, components = {}, []
        source_sha256 = digest.hexdigest()
        if path.suffix == ".json":
            with self.temporary.open() as stream:
                value = json.load(stream)
            if path.name == "provenance-table.json":
                if not isinstance(value, dict) or not all(k in value for k in ("fragments", "source", "target")):
                    raise ValueError("invalid provenance table")
            else:
                details = metadata(value, fields)
                value = persistent_projection(value, fields)
            # Constants recur at both engine boundaries. Preserve exact values once
            # by content, with explicit references in each projected receipt.
            for key in ("post_sync_constants", "pre_sleep_constants"):
                if key in value:
                    component = self.encode_object(value[key])
                    components.append(component)
                    value[key] = {"journal_component": component}
            projection = self.encode_object(value)
        elif path.suffix == ".bin":
            if before[2] % 36:
                raise ValueError("partial provenance fingerprint record (expected 36-byte records)")
            details["record_count"] = before[2] // 36
            details["scope"] = "binary fingerprints; interpretation requires matching provenance table"
        if identity(path.stat()) != before:
            raise OSError("source changed during validation")
        if path.suffix != ".json":
            projection = {"object": self.commit_object(source_sha256, before[2]),
                          "sha256": source_sha256, "bytes": before[2]}
        return self.append({"event": "receipt", "source": relative, "source_identity": before,
                            "fields": fields, "metadata": details, "source_sha256": source_sha256,
                            "components": components, **projection})

    def attempt(self, path, function):
        relative = str(path.relative_to(self.root))
        if relative not in self.known:
            self.append({"event": "discovered", "source": relative, "fields": source_fields(relative)})
        try:
            return function(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.pending[relative] = f"{type(exc).__name__}: {exc}"
        finally:
            self.temporary.unlink(missing_ok=True)
            for relative in self.staged:
                if relative not in self.objects:
                    (self.output / relative).unlink(missing_ok=True)
            self.staged.clear()

    def poll(self):
        self.pending = {}
        terminal = None
        try:
            terminal = json.loads((self.run / "exit.json").read_text())
        except (OSError, ValueError):
            pass
        patterns = [f".trainer/rank*-pid*/update*/{phase}.json" for phase in PHASES]
        patterns += [f".trainer/rank*-pid*/step*/{name}" for name in
                     ("sync.json", "scoring.json", "provenance.json", "provenance-source.bin",
                      "provenance-oracle.bin", "provenance-table.json")]
        patterns += [f".engine/step*/rank*-pid*/{name}.json" for name in ("post-sync", "pre-sleep")]
        for pattern in patterns:
            for path in sorted(self.root.glob(pattern)):
                self.attempt(path, self.archive_receipt)
        missing = {source: fields for source, fields in self.known.items()
                   if source not in self.latest
                   and not (self.root / source).exists()}
        # These are summary-backed historical gaps, not inferred clean receipts.
        status = {"polled_utc": utc(), "pid": os.getpid(), "artifact_root": str(self.root), "run": str(self.run),
                  "events": len(self.events), "archived_bytes": self.used, "budget_bytes": self.budget,
                  "receipt_sources": len(self.latest), "retained_traces": 0,
                  "pending": self.pending, "historical_raw_receipt_gaps": missing,
                  "initial_inventory": next((e["inventory"] for e in self.events if e["event"] == "baseline-inventory"), {}),
                  "coverage_limits": [
                      "Existing weight/constants and selected TP-replicated optimizer state receipts are retained; engine host metadata is retained when present in the source receipt.",
                      "Older receipts lack engine host metadata. No scheduler free-list order, private GDN/conv arena ownership maps, full graph-node bindings, or native workspace slot/stream inventory.",
                      "Engine KV/GDN numerical state is discarded before the scoring gate; later refusal cannot dump all earlier state.",
                      "Custom tensor fingerprints are not cryptographic byte-equality proof; archive SHA256 covers receipt bytes/projections only.",
                      "No clean historical traces, client outputs, transient gradient hashes, or comprehensive persistent-state inventory.",
                  ],
                  "anomalies": self.anomalies, "terminal": terminal,
                  "scope": "Existing persistent-state receipt projections only. No historical clean traces/client outputs/gradient payloads, new tensors, numerical KV/GDN contents, guaranteed earlier history, or run-success verdict."}
        atomic_json(self.output / "status.json", status)
        lines = ["# Existing-state journal", "", status["scope"], "",
                 f"Archived {self.used:,} bytes; {len(self.latest)} receipt sources; no historical clean trace/client retention.",
                 f"Historical raw gaps: {len(missing)}. Pending: {len(self.pending)}. Anomalies: {len(self.anomalies)}.", "",
                 "Observed sequence is not a total order of distributed GPU execution.", ""]
        for event in self.events:
            if event["event"] not in ("receipt", "trace", "anomaly"):
                continue
            label = f"{event['sequence']} {event['observed_utc']} {event.get('source')}"
            detail = event.get("metadata", {}).get("verdict", event.get("reason", "recorded"))
            if version := event.get("metadata", {}).get("weight_version"):
                detail += f"; version {version}"
            if event.get("partial"):
                detail = "terminal partial trace; closure unproven"
            obj = event.get("object")
            lines.append(f"- [{label}]({obj}): {detail}" if obj else f"- {label}: {detail}")
        temporary = self.output / "timeline.tmp"
        temporary.write_text("\n".join(lines) + "\n")
        temporary.replace(self.output / "timeline.md")
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact-root", "run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--budget-bytes", type=int, default=2_000_000_000_000)
    parser.add_argument("--seed-monitor", type=Path, action="append", default=[])
    parser.add_argument("--interval", type=float, default=12)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not 0 < args.interval <= 3600:
        parser.error("interval must be in (0, 3600]")
    os.nice(10)
    journal = Journal(args.artifact_root, args.run, args.output, budget=args.budget_bytes, seed_monitors=args.seed_monitor)
    try:
        while True:
            status = journal.poll()
            print(json.dumps({key: status[key] for key in ("events", "archived_bytes", "receipt_sources", "retained_traces")}), flush=True)
            if args.once:
                break
            time.sleep(args.interval)
    finally:
        journal.close()


if __name__ == "__main__":
    main()
