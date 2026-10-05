"""Bounded weight receiver shared by engine transports."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from isoexec.checks import Refusal
from isoexec.checks.weights import WeightDigest
from isoexec.sync.native_weight_sync import is_synced_buffer
from isoexec.sync.weights import DECLARED_SYNCED_BUFFERS, canonical_parameters, canonical_local_plan, local_weights


def destination_identity(placement) -> dict:
    """The axes that select bytes in a local stream, from the receiving host's live placement."""
    if placement is None:
        raise Refusal("weight_sync.destination: receiving worker has no live placement")
    return {axis: [int(getattr(placement, axis).rank), int(getattr(placement, axis).size)] for axis in ("tp", "ep")}


def check_destination(placement, destination, *, layout: str) -> None:
    """Legacy full streams are unsharded; legacy local streams are safe only at TP=EP=1."""
    if layout not in ("local", "full"):
        raise Refusal(f"weight_sync.layout: unsupported {layout!r}")
    expected = {"tp": [0, 1], "ep": [0, 1]} if layout == "full" else destination_identity(placement)
    if destination is None:
        if layout == "full" or expected == {"tp": [0, 1], "ep": [0, 1]}:
            return
        raise Refusal("weight_sync.destination: missing TP/EP identity for a sharded local stream")
    if not isinstance(destination, dict) or set(destination) != {"tp", "ep"}:
        raise Refusal("weight_sync.destination: expected tp and ep rank/size pairs")
    for axis in ("tp", "ep"):
        pair = destination[axis]
        if (
            not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(type(v) is not int for v in pair) or not 0 <= pair[0] < pair[1]
        ):
            raise Refusal(f"weight_sync.destination.{axis}: invalid rank/size {pair!r}")
        if list(pair) != expected[axis]:
            raise Refusal(
                f"weight_sync.destination.{axis}: stream cut for {pair}, receiving layout requires {expected[axis]}"
            )


# Require explicit wire identity so missing metadata cannot bypass receiver checks.
_IN_PROCESS = object()


class WeightUpdate:
    """Verify a complete local-shard or full-logical update across bounded buckets."""

    def __init__(self, model, *, version: str, layout: str = "local", destination=_IN_PROCESS):
        from isoexec.api import names
        from isoexec.schema import ties_for
        from isoexec.sync.native_weight_sync import tie_owner

        if layout not in ("local", "full"):
            raise Refusal(f"weight_sync.layout: unsupported {layout!r}")
        if destination is not _IN_PROCESS:
            check_destination(getattr(model, "placement", None), destination, layout=layout)
        self.model = model
        self.version = version
        self.layout = layout
        physical_parameters = dict(model.named_parameters())
        parameters = canonical_parameters(model, parameters=physical_parameters.items())
        self._buffers = {
            n: b
            for n, b in model.named_buffers()
            if b is not None and is_synced_buffer(n, declared=DECLARED_SYNCED_BUFFERS)
        }
        self._held = parameters | self._buffers
        self._destinations = {n: (id(t), t.data_ptr()) for n, t in self._held.items()}
        self.required = set(names(model))
        # Canonical emission and actual local receipt are different roles: a
        # terminal PP alias must receive its owner's tensor even though it is
        # never a second emitter. Preserve explicit emitter filtering elsewhere.
        ties = ties_for(model.cfg)
        self.required.update(owner for name in physical_parameters
                             if (owner := tie_owner(name, ties)) is not None and owner != name)
        self.required.update(self._buffers)
        self.required_source = (
            (
                set(canonical_local_plan(model))
                | (self.required - set(parameters))
            )
            if layout == "full"
            else self.required
        )
        # Hash the full incoming stream while applying only tensors held by this pipeline stage.
        from isoexec.runtimes.parallel import decoder_row_namespaces, other_stage_prefixes, stage_rows_of

        stage = stage_rows_of(model)
        self._other_stage = other_stage_prefixes(decoder_row_namespaces(model), stage) if stage is not None else ()
        self.other_stage_names: set[str] = set()
        self.seen: set[str] = set()
        self.applied_names: set[str] = set()
        self.source_bytes = 0
        self.applied_bytes = 0
        self.buckets = 0
        self.source = WeightDigest()
        self.applied = WeightDigest()
        self.failed = False
        self.complete = False
        self.refreshed = False

    def apply(self, named_tensors: Iterable[tuple[str, torch.Tensor]], *, expected_digest: str | None = None):
        """Validate the entire bucket before writing, then verify destination bytes."""
        if self.failed or self.complete:
            raise Refusal("weight_sync.session: receiver is failed or complete")
        try:
            received = list(named_tensors)
            names = [n for n, _ in received]
            if len(names) != len(set(names)) or self.seen.intersection(names):
                raise Refusal("digests.weights: duplicate canonical parameter across update buckets")
            elsewhere = [(n, t) for n, t in received if n not in self.required and self._other_stage and n.startswith(self._other_stage)]
            payload = [(n, t) for n, t in received if not (n not in self.required and self._other_stage and n.startswith(self._other_stage))]
            unexpected = sorted({n for n, _ in payload} - self.required_source)
            if unexpected:
                raise Refusal(f"digests.weights: names no parameter or declared synced buffer: {unexpected[:3]}")
            for name, tensor in received:
                if tensor.is_meta:
                    raise Refusal(f"{name}: weight update cannot contain meta tensors")
            local = (
                list(local_weights(self.model, payload, buffers=self._buffers)) if self.layout == "full" else payload
            )
            held = self._held
            expected = WeightDigest()
            for name, tensor in local:
                dest = held[name]
                if dest.is_meta or tensor.is_meta:
                    raise Refusal(f"{name}: weight update cannot contain meta tensors")
                if tensor.dtype != dest.dtype or tuple(tensor.shape) != tuple(dest.shape):
                    raise Refusal(
                        f"{name}: received shape/dtype {tuple(tensor.shape)}/{tensor.dtype} "
                        f"!= held {tuple(dest.shape)}/{dest.dtype}"
                    )
            if self.layout == "local":
                # Hash the bytes actually installed, replacing the incoming-byte
                # hash. A checksum failure leaves the caller's generation paused.
                self._copy(local)
                for name, _ in local:
                    expected.update(name, held[name])
                source = expected
                if elsewhere:
                    # The stream's digest = what this stage installed + the other stages' incoming bytes.
                    source = WeightDigest()
                    source.merge(expected)
                    for name, tensor in elsewhere:
                        source.update(name, tensor)
            else:
                source = WeightDigest()
                for name, tensor in received:
                    source.update(name, tensor)
                if expected_digest is not None and source.hexdigest() != expected_digest:
                    raise Refusal("digests.weights: checksum gate: bucket checksum differs from sender")
                for name, tensor in local:
                    expected.update(name, tensor)
                self._copy(local)
                for name, _ in local:
                    expected.check_tensor(name, held[name])
            if expected_digest is not None and source.hexdigest() != expected_digest:
                raise Refusal("digests.weights: checksum gate: applied bytes differ from sender")
            self.source.merge(source)
            self.applied.merge(expected)
            self.seen.update(names)
            self.other_stage_names.update(name for name, _ in elsewhere)
            self.applied_names.update(name for name, _ in local)
            self.source_bytes += sum(t.numel() * t.element_size() for _, t in received)
            self.applied_bytes += sum(t.numel() * t.element_size() for _, t in local)
            self.buckets += 1
        except Exception:
            self.failed = True
            self._release_destinations()
            raise

    def _copy(self, local):
        # Metadata for the entire bucket has already passed. Resolve only once per
        # paused update, keeping traversal cost independent of transport bucket size.
        with torch.no_grad():
            for name, tensor in local:
                self._held[name].copy_(tensor)

    def _release_destinations(self):
        self._held.clear()
        self._buffers.clear()

    def _check_destinations(self):
        current = canonical_parameters(self.model) | dict(self.model.named_buffers())
        for name, expected in self._destinations.items():
            tensor = current.get(name)
            if tensor is None or (id(tensor), tensor.data_ptr()) != expected:
                raise Refusal(f"weight_sync.destination: {name}: parameter or storage changed during update")

    def finish(self, expected_digest: str, *, refresh: bool = True) -> dict:
        """Close coverage and source-digest checks; refresh derived layouts once."""
        if self.failed or self.complete:
            raise Refusal("weight_sync.session: receiver is failed or complete")
        try:
            missing = sorted((self.required_source - self.seen) | (self.required - self.applied_names))
            if missing:
                raise Refusal(f"digests.weights: {len(missing)} missing parameters or buffers, e.g. {missing[:3]}")
            if expected_digest != self.source.hexdigest():
                raise Refusal("digests.weights: completed stream differs from sender's final digest")
            self._check_destinations()
            if refresh:
                self._refresh()
            self.complete = True
            self._release_destinations()
            return self.receipt()
        except Exception:
            self.failed = True
            self._release_destinations()
            raise

    def _refresh(self):
        from importlib import import_module
        bump_sync_epoch = getattr(import_module("isoexec.ops.moe"), "bump_sync_epoch")

        if not self.refreshed:
            bump_sync_epoch()
            self.refreshed = True

    def verify_after_wake(self) -> dict:
        """Check eight fixed applied-weight witnesses, then refresh once after wake."""
        if not self.complete or self.failed:
            raise Refusal("weight_sync.session: post-wake verification requires a completed update")
        held = canonical_parameters(self.model) | dict(self.model.named_buffers())
        ordered = sorted(self.applied_names)
        count = min(8, len(ordered))
        indices = {i * (len(ordered) - 1) // max(1, count - 1) for i in range(count)}
        try:
            for i in sorted(indices):
                name = ordered[i]
                self.applied.check_tensor(name, held[name])
            self._refresh()
        except Exception:
            self.failed = True
            raise
        return self.receipt()

    def receipt(self) -> dict:
        if not self.complete or self.failed:
            raise Refusal("weight_sync.receipt: update is not complete and verified")
        return {
            "layout": self.layout,
            "source_sha256": self.source.hexdigest(),
            "applied_sha256": self.applied.hexdigest(),
            "weight_version": self.version,
            "updated": len(self.applied_names),
            "other_stage_tensors": len(self.other_stage_names),
            "source_bytes": self.source_bytes,
            "applied_bytes": self.applied_bytes,
            "buckets": self.buckets,
        }
