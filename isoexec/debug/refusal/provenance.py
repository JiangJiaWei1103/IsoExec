"""Prove resharded bytes against resident source intersections, without the reshard transport."""

from __future__ import annotations

# Diagnostic errors must be exchanged before ranks enter the next model collective.
# ruff: noqa: BLE001
import dataclasses
import hashlib
import json
import logging
import os
import pickle
import shutil
import struct
import time
from collections import defaultdict
from datetime import timedelta
from itertools import pairwise
from pathlib import Path

import torch

from isoexec.checks import Refusal

from .weights import hash_tensors

SCRATCH_BYTES = 256 << 20
_RECORD = struct.Struct("<I32s")


def _ranges(spec, dim):
    if not spec.ep_local:
        return ()
    return ((0, spec.full_shape[dim] if dim >= 0 else 1),) if spec.dim is None else spec.ranges


def _offset(ranges, lo, hi):
    offset = 0
    for start, end in ranges:
        if start <= lo < hi <= end:
            return offset + lo - start
        offset += end - start
    return None


class IntersectionPlan:
    """A deterministic table shared by source ranks; only layout declarations enter it."""

    def __init__(self, sources, destinations):
        self.fragments = []
        self.source = [defaultdict(list) for _ in sources]
        self.target = [defaultdict(list) for _ in destinations]
        self.source_shapes = [{n: s.local_shape for n, s in p.items() if s.ep_local} for p in sources]
        self.target_shapes = [{n: s.local_shape for n, s in p.items() if s.ep_local} for p in destinations]
        names = set(destinations[0])
        if any(set(p) != names for p in sources + destinations):
            raise Refusal("reshard-provenance: logical name coverage differs across placements")
        digest = hashlib.sha256()
        self.multisource_targets = 0
        for name in sorted(names):
            specs = [p[name] for p in sources + destinations]
            held = [s for s in specs if s.ep_local]
            shape = held[0].full_shape
            if any(s.full_shape != shape or s.dtype != held[0].dtype for s in held):
                raise Refusal(f"reshard-provenance: incompatible declaration for {name}")
            dims = {s.dim for s in held if s.dim is not None}
            if len(dims) > 1:
                raise Refusal(f"reshard-provenance: changing sharding dimension unsupported for {name}")
            dim = next(iter(dims), 0 if shape else -1)
            sr = [_ranges(p[name], dim) for p in sources]
            dr = [_ranges(p[name], dim) for p in destinations]
            for ranges in sr + dr:
                if any(lo < 0 or hi <= lo or hi > (shape[dim] if dim >= 0 else 1) for lo, hi in ranges):
                    raise Refusal(f"reshard-provenance: invalid ranges for {name}")
                if any(a[1] > b[0] for a, b in pairwise(ranges)):
                    raise Refusal(f"reshard-provenance: overlapping/unsorted ranges for {name}")
            boundaries = sorted({x for ranges in sr + dr for pair in ranges for x in pair})
            for lo, hi in pairwise(boundaries):
                targets = [(r, off) for r, ranges in enumerate(dr) if (off := _offset(ranges, lo, hi)) is not None]
                if not targets:
                    continue
                owners = [(r, off) for r, ranges in enumerate(sr) if (off := _offset(ranges, lo, hi)) is not None]
                if not owners:
                    raise Refusal(f"reshard-provenance: uncovered destination {name}[{lo}:{hi}]")
                fid = len(self.fragments)
                fragment = (name, dim, lo, hi)
                self.fragments.append(fragment)
                digest.update(repr((fragment, shape, held[0].dtype, owners, targets)).encode())
                for rank, off in owners:
                    self.source[rank][name].append((fid, off))
                for rank, off in targets:
                    self.target[rank][name].append((fid, off))
            for rank, ranges in enumerate(dr):
                expected = sum(hi - lo for lo, hi in ranges)
                actual = sum(self.fragments[f][3] - self.fragments[f][2] for f, _ in self.target[rank].get(name, ()))
                if expected != actual:
                    raise Refusal(f"reshard-provenance: incomplete destination coverage for {name}")
                if ranges and not any(all(_offset(s, lo, hi) is not None for lo, hi in ranges) for s in sr):
                    self.multisource_targets += 1
        self.digest = digest.hexdigest()

    def views(self, tensors, rank, *, source):
        table = self.source[rank] if source else self.target[rank]
        shapes = self.source_shapes[rank] if source else self.target_shapes[rank]
        for name, tensor in tensors:
            if name not in table or tuple(tensor.shape) != tuple(shapes[name]):
                raise Refusal(f"reshard-provenance: unexpected name/shape {name}: {tuple(tensor.shape)}")
            for fid, offset in table[name]:
                _, dim, lo, hi = self.fragments[fid]
                yield fid, tensor.detach().narrow(dim, offset, hi - lo) if dim >= 0 else tensor.detach().reshape(1)


def _tiles(tensor, limit):
    if tensor.numel() * tensor.element_size() <= limit:
        yield tensor
        return
    dim = next((d for d, n in enumerate(tensor.shape) if n > 1), None)
    if dim is None:
        raise Refusal("reshard-provenance: scratch limit smaller than one element")
    width = tensor.shape[dim] // 2
    yield from _tiles(tensor.narrow(dim, 0, width), limit)
    yield from _tiles(tensor.narrow(dim, width, tensor.shape[dim] - width), limit)


def fingerprints(views, *, scratch_bytes=SCRATCH_BYTES):
    """Bound contiguous scratch and descriptors, including single oversized noncontiguous views."""
    digests, pending, used = {}, [], 0

    def flush():
        for (fid, _), value in zip(pending, hash_tensors(enumerate(t for _, t in pending)).values(), strict=True):
            digests[fid].update(bytes.fromhex(value["sha256"]))
        pending.clear()

    for fid, tensor in views:
        if fid in digests:
            raise Refusal(f"reshard-provenance: duplicate source fragment {fid}")
        digests[fid] = hashlib.sha256()
        for tile in _tiles(tensor, scratch_bytes):
            size = tile.numel() * tile.element_size()
            if pending and used + size > scratch_bytes:
                flush()
                used = 0
            pending.append((fid, tile))
            used += size
    if pending:
        flush()
    return {fid: digest.digest() for fid, digest in digests.items()}


_GENERATIONS = defaultdict(int)


def exchange(value, tag):
    """CPU rendezvous; delete payloads after all readers acknowledge to bound Store memory."""
    if not torch.distributed.is_initialized():
        return [value]
    dist = torch.distributed
    store = dist.distributed_c10d._get_default_store()
    rank, world = dist.get_rank(), dist.get_world_size()
    _GENERATIONS[tag] += 1
    prefix = f"isoexec/refusal/{tag}"
    announce = f"{prefix}/announce/{_GENERATIONS[tag]}"
    timeout = timedelta(seconds=300)
    if rank == 0:
        store.set(announce, str(store.add(f"{prefix}/epoch", 1)))
    store.wait([announce], timeout)
    prefix += "/" + store.get(announce).decode()
    keys = [f"{prefix}/value/{r}" for r in range(world)]
    store.set(keys[rank], pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
    store.wait(keys, timeout)
    result = [pickle.loads(store.get(key)) for key in keys]
    acknowledgments = [f"{prefix}/read/{r}" for r in range(world)]
    store.set(acknowledgments[rank], b"1")
    if rank == 0:
        store.wait(acknowledgments, timeout)
        for key in keys + acknowledgments + [announce]:
            store.delete_key(key)
    return result


def collectively(fn, tag):
    """Complete a local diagnostic phase on every rank before any enters model collectives."""
    value, error = None, None
    try:
        value = fn()
    except Exception as exc:
        error = exc
    errors = exchange(f"{type(error).__name__}: {error}" if error else None, tag)
    if any(errors):
        if error is not None:
            error.add_note(f"Collective diagnostic phase {tag}: {errors}")
            raise error
        raise Refusal(f"Collective diagnostic phase {tag} failed on peers: {errors}")
    return value


def _bare(placement):
    return dataclasses.replace(
        placement,
        host_groups=None,
        **{
            name: dataclasses.replace(getattr(placement, name), group=None)
            for name in ("tp", "ep", "dp", "pp", "etp", "cp")
        },
    )


def model_plan(model, destination):
    from dataclasses import replace

    from isoexec.common.vocabulary import sub_tensor_table, ties_for
    from isoexec.runtimes.parallel import LocalSpec, StageRows, shard_plan, stage_names, stage_rows_of
    from isoexec.schema import decoder_rows
    from isoexec.sync.native_weight_sync import emits_under_ties, is_synced_buffer
    from isoexec.sync.weights import DECLARED_SYNCED_BUFFERS

    metadata, error = None, None
    try:
        buffers = [
            (n, tuple(t.shape), str(t.dtype))
            for n, t in model.named_buffers()
            if is_synced_buffer(n, declared=DECLARED_SYNCED_BUFFERS)
        ]
        metadata = (_bare(model.placement), _bare(destination), buffers, stage_rows_of(model))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    gathered = exchange((metadata, error), "provenance-layout")
    if any(error for _, error in gathered):
        raise Refusal(f"reshard-provenance: invalid layout metadata: {[e for _, e in gathered]}")
    peers = [metadata for metadata, _ in gathered]
    if any(d.pp.size != 1 for _, d, _, _ in peers):
        raise Refusal("reshard-provenance: destination pipeline stages require stage-specific receiver proof")
    stages = {}
    n_rows = len(decoder_rows(model.cfg))
    for source, _destination, _buffers, stage in peers:
        if source.pp.size > 1 and stage is None:
            raise Refusal("reshard-provenance: pipeline source has no stage ownership report")
        if source.pp.size == 1 and stage is not None and not (
            isinstance(stage, StageRows)
            and isinstance(stage.rows, range)
            and stage.rows.start == 0
            and stage.rows.stop == n_rows
            and stage.rows.step == 1
            and stage.pre is True
            and stage.post is True
        ):
            raise Refusal("reshard-provenance: serial source has incomplete pipeline stage rows")
        previous = stages.setdefault(source.pp.rank, stage)
        if previous != stage:
            raise Refusal("reshard-provenance: pipeline peers disagree on stage ownership")
    pp = peers[0][0].pp.size
    if len(stages) != pp or any(source.pp.size != pp for source, _, _, _ in peers):
        raise Refusal("reshard-provenance: pipeline stage coverage is incomplete")
    if pp > 1:
        cursor = 0
        for rank in range(pp):
            stage = stages[rank]
            if stage.rows.start != cursor or bool(stage.pre) != (rank == 0) or bool(stage.post) != (rank == pp - 1):
                raise Refusal("reshard-provenance: pipeline stage rows do not tile the model")
            cursor = stage.rows.stop
        if cursor != n_rows:
            raise Refusal("reshard-provenance: pipeline stage rows do not cover the decoder")
    buffer_owners = {}
    for source, _destination, local_buffers, _stage in peers:
        for name, shape, dtype in local_buffers:
            previous = buffer_owners.setdefault(name, (shape, dtype, source.pp.rank))
            if previous != (shape, dtype, source.pp.rank):
                raise Refusal(f"reshard-provenance: synced buffer {name!r} has conflicting owners or metadata")
    all_buffers = [(name, shape, dtype) for name, (shape, dtype, _) in buffer_owners.items()]
    ties = ties_for(model.cfg)

    def build(placement, stage, local_buffers):
        table = sub_tensor_table(model.cfg)
        owned = stage_names(model.cfg, stage) if stage is not None else None
        plan = {
            name: replace(spec, ep_local=False, ranges=()) if owned is not None and name not in owned else spec
            for name, spec in shard_plan(model.cfg, placement, table).items()
            if emits_under_ties(name, ties)
        }
        held_buffers = {name for name, _, _ in local_buffers}
        for name, shape, dtype in all_buffers:
            plan[name] = LocalSpec(name, shape, None, None, (), dtype, 1, ep_local=name in held_buffers)
        return plan

    return IntersectionPlan(
        [build(source, stage, local_buffers) for source, _, local_buffers, stage in peers],
        [build(destination, None, all_buffers) for _, destination, _, _ in peers],
    )


class ReshardProof:
    def __init__(self, stage, plan, rank):
        self.stage, self.plan, self.rank = stage, plan, rank
        self.expected, self.seen, self.failures = {}, set(), []
        self.path = Path(stage._isoexec_trainer_sync["artifact_dir"])
        self.report = {
            "verdict": "pending",
            "artifact_dir": str(self.path),
            "table_sha256": plan.digest,
            "fragments": len(plan.fragments),
            "destination_tensors": sum(map(len, plan.target)),
            "multisource_targets": plan.multisource_targets,
            "mismatches": self.failures,
        }

    def _write(self):
        self.stage._isoexec_trainer_sync["provenance"] = self.report
        (self.path / "provenance.json").write_text(json.dumps(self.report, sort_keys=True))

    def prepare(self, tensors):
        start = time.perf_counter()
        error, payload = None, b""
        actual, conflicts = {}, set()
        try:
            tensors = list(tensors)
            actual = fingerprints(self.plan.views(tensors, self.rank, source=True))
            wanted = {fid for values in self.plan.source[self.rank].values() for fid, _ in values}
            if set(actual) != wanted:
                raise Refusal("reshard-provenance: resident source fragment coverage incomplete")
            payload = b"".join(_RECORD.pack(fid, value) for fid, value in sorted(actual.items()))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        local_payload = payload
        peers = exchange((self.plan.digest, error, payload), "provenance-source")
        for rank, (digest, error, payload) in enumerate(peers):
            if digest != self.plan.digest or error:
                self.failures.append({"source_rank": rank, "reason": error or "intersection table differs"})
                continue
            wanted = {fid for values in self.plan.source[rank].values() for fid, _ in values}
            received = set()
            for fid, fingerprint in _RECORD.iter_unpack(payload):
                received.add(fid)
                if fid in self.expected and self.expected[fid] != fingerprint:
                    conflicts.add(fid)
                    self.failures.append(
                        {
                            "source_rank": rank,
                            "fragment": self.plan.fragments[fid],
                            "reason": "duplicate source replicas disagree",
                        }
                    )
                self.expected[fid] = fingerprint
            if received != wanted:
                self.failures.append({"source_rank": rank, "reason": "source manifest coverage incomplete"})
        self.report.update(
            source_hash_seconds=time.perf_counter() - start, exchanged_manifest_bytes=sum(len(p[2]) for p in peers)
        )
        self.report["verdict"] = "source-verified" if not self.failures else "reshard-provenance-mismatch"
        error = None
        try:
            if conflicts:
                self._dump_source_conflicts(tensors, actual, conflicts, peers)
            (self.path / "provenance-source.bin").write_bytes(local_payload)
            (self.path / "provenance-oracle.bin").write_bytes(
                b"".join(_RECORD.pack(fid, value) for fid, value in sorted(self.expected.items()))
            )
            table = self.path.parent / f"provenance-table-{self.plan.digest}.json"
            if not table.exists():
                table.write_text(
                    json.dumps(
                        {"fragments": self.plan.fragments, "source": self.plan.source, "target": self.plan.target}
                    )
                )
            linked = self.path / "provenance-table.json"
            if not linked.exists():
                os.link(table, linked)
            self._write()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._write_status(error, "provenance-prepare-write")
        if self.failures:
            self._refuse()

    def _dump_source_conflicts(self, tensors, actual, conflicts, peers):
        replicas = {fid: {} for fid in sorted(conflicts)}
        for rank, (digest, error, payload) in enumerate(peers):
            if digest == self.plan.digest and not error:
                for fid, value in _RECORD.iter_unpack(payload):
                    if fid in replicas:
                        replicas[fid][rank] = value.hex()
        self.report["source_conflicts"] = [
            {"fragment_id": fid, "fragment": self.plan.fragments[fid], "replica_fingerprints": values}
            for fid, values in replicas.items()
        ]
        dumps = self.report["source_dumps"] = []
        names = {self.plan.fragments[fid][0] for fid in conflicts if fid in actual}
        if not names:
            return
        views = self.plan.views(((n, t) for n, t in tensors if n in names), self.rank, source=True)
        for fid, tensor in views:
            if fid not in conflicts or fid not in actual:
                continue
            entry = {"rank": self.rank, "fragment_id": fid, "fragment": self.plan.fragments[fid]}
            dumps.append(entry)
            try:
                needed = tensor.numel() * tensor.element_size()
                if shutil.disk_usage(self.path).free < needed + (1 << 30):
                    raise OSError("insufficient space for conflicting source fragment")
                saved = tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)
                captured, dumped = actual[fid].hex(), fingerprints([(fid, saved)])[fid].hex()
                entry.update(
                    captured_fingerprint=captured,
                    dumped_fingerprint=dumped,
                    dump_matches_capture=dumped == captured,
                    hashes=hash_tensors([(fid, saved)])[fid],
                )
                output = self.path / f"bad-source-{fid}-rank{self.rank}.pt"
                torch.save({"tensor": saved, "proof": dict(entry)}, output)
                entry["tensor_file"] = str(output)
            except Exception as exc:
                entry["dump_error"] = f"{type(exc).__name__}: {exc}"

    def _write_status(self, error, tag):
        errors = exchange(error, tag)
        if any(errors):
            self.failures.append({"reason": "provenance persistence failed", "rank_errors": errors})
            self._refuse()

    def check(self, tensors):
        tensors = list(tensors)
        start = time.perf_counter()
        try:
            actual = fingerprints(self.plan.views(tensors, self.rank, source=False))
            bad = {fid for fid, value in actual.items() if self.expected.get(fid) != value}
            names = [n for n, _ in tensors]
            if len(set(names)) != len(names) or self.seen.intersection(names):
                self.failures.append({"reason": "duplicate outgoing tensor name"})
            self.seen.update(names)
            for name, tensor in tensors:
                fragments = [fid for fid, _ in self.plan.target[self.rank][name] if fid in bad]
                if not fragments:
                    continue
                failure = {
                    "name": name,
                    "fragments": [self.plan.fragments[fid] for fid in fragments],
                    "reason": "resharded output differs from resident source",
                    "fingerprints": {
                        fid: {"expected": self.expected[fid].hex(), "actual": actual[fid].hex()} for fid in fragments
                    },
                }
                self.failures.append(failure)
                try:
                    needed = tensor.numel() * tensor.element_size()
                    if shutil.disk_usage(self.path).free < needed + (1 << 30):
                        raise OSError("insufficient space for bad reshard output")
                    output = self.path / f"bad-reshard-{len(self.failures)}.pt"
                    torch.save({"name": name, "tensor": tensor.detach().cpu(), "proof": failure}, output)
                    failure["tensor_file"] = str(output)
                except Exception as exc:
                    failure["dump_error"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            self.failures.append({"reason": f"{type(exc).__name__}: {exc}"})
        self.report["output_hash_seconds"] = self.report.get("output_hash_seconds", 0) + time.perf_counter() - start

    def _refuse(self):
        self.report["verdict"] = "reshard-provenance-mismatch"
        refusal = Refusal(f"reshard-provenance: {len(self.failures)} failures; artifacts={self.path}")
        try:
            self._write()
        except Exception as exc:
            refusal.add_note(f"Failed to write provenance metadata: {exc}")
        raise refusal

    def finish(self):
        if self.seen != set(self.plan.target[self.rank]):
            self.failures.append(
                {
                    "reason": "outgoing tensor coverage incomplete",
                    "missing": sorted(set(self.plan.target[self.rank]) - self.seen),
                }
            )
        summaries = exchange({"rank": self.rank, "failures": len(self.failures)}, "provenance-finish")
        if any(p["failures"] for p in summaries):
            if not self.failures:
                self.failures.append({"reason": "peer reshard provenance failure", "peers": summaries})
            self._refuse()
        self.report["verdict"] = "clean"
        error = None
        try:
            self._write()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        self._write_status(error, "provenance-finish-write")
        logging.getLogger(__name__).info("[ISOEXEC-RESHARD-PROVENANCE] %s", json.dumps(self.report, sort_keys=True))
