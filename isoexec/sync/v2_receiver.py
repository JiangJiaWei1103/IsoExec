"""Canonical V2 streams applied to every held replica without changing storage.

This receiver owns byte and coverage checks. Execution authority belongs to the
native host's synchronization controller, which must revoke readiness before
constructing an update and keep it revoked until the fleet commits a version.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from isoexec.checks import Refusal
from isoexec.checks.weights import WeightDigest, WEIGHTS_DIGEST_SCHEMA, require_tensor_bytes_equal
from isoexec.model.v2.prepare import PreparedStage
from isoexec.schema import torch_dtype
from isoexec.sync.receiver import check_destination


class V2WeightUpdate:
    """Hash the complete canonical stream and install all local held aliases."""

    def __init__(self, prepared: PreparedStage, *, version: str, source_identity: str,
                 layout: str, destination: object = None) -> None:
        check_destination(prepared.placement, destination, layout=layout)
        self.prepared = prepared
        self.version = version
        self.source_identity = source_identity
        self.layout = layout
        self._specs = dict(prepared.specs)
        self._all_bindings = prepared.bindings
        self.global_specs = prepared.preparation.sharding.plan(prepared.placement)
        records = prepared.module.plan.tensor_ownership
        if not records:
            raise Refusal("weight_sync.coverage: V2 pipeline has no canonical ownership manifest")
        self.required_source = {record.canonical_name for record in records
                                if layout == "full" or self.global_specs[record.canonical_name].ep_local}
        self._bindings = tuple(binding for binding in prepared.bindings
                               if binding.kind == "parameter" or binding.synced)
        self._canonical_for_local = {binding.local_name: binding.canonical_name for binding in self._bindings}
        if len(self._canonical_for_local) != len(self._bindings):
            raise Refusal("weight_sync.coverage: duplicate held tensor binding")
        self._held = self._live_destinations()
        self.required = set(self._held)
        self.required_held = {binding.local_name for binding in self._bindings}
        if not self.required.issubset(self.required_source):
            raise Refusal("weight_sync.coverage: held canonical tensors are absent from the global stream manifest")
        self._pointers = {name: self._identity(tensor) for name, tensor in self._held.items()}
        self._storages = tuple(tensor.untyped_storage() for tensor in self._held.values())
        # Retain every registered alias, even when its Parameter is the same
        # object. Replacing one alias must fail rather than leave a stale reader.
        self._alias_pointers = self._live_aliases()
        self.seen: set[str] = set()
        self.applied_names: set[str] = set()
        self.applied_held: set[str] = set()
        self.source = WeightDigest()
        self.applied = WeightDigest()
        self.source_bytes = 0
        self.applied_bytes = 0
        self.buckets = 0
        self.complete = False
        self.failed = False
        self.verified = False

    @staticmethod
    def _identity(tensor: torch.Tensor) -> tuple[int, int, tuple[int, ...], torch.dtype, torch.device, tuple[int, ...]]:
        return id(tensor), tensor.data_ptr(), tuple(tensor.shape), tensor.dtype, tensor.device, tuple(tensor.stride())

    def _live_aliases(self) -> dict[str, torch.Tensor]:
        if self.prepared.bindings != self._all_bindings or dict(self.prepared.specs) != self._specs:
            raise Refusal("weight_sync.destination: canonical bindings or local shard layout changed; rebuild before copying")
        module = self.prepared.module
        parameters = dict(module.named_parameters(remove_duplicate=False))
        buffers = dict(module.named_buffers(remove_duplicate=False))
        result: dict[str, torch.Tensor] = {}
        if set(parameters) != {binding.local_name for binding in self._bindings if binding.kind == "parameter"}:
            raise Refusal("weight_sync.destination: registered parameters differ from the held manifest")
        for binding in self._bindings:
            table = parameters if binding.kind == "parameter" else buffers
            value = table.get(binding.local_name)
            if value is None:
                raise Refusal(f"weight_sync.destination: held binding {binding.local_name!r} is missing")
            result[binding.local_name] = value
        return result

    def _live_destinations(self) -> dict[str, torch.Tensor]:
        result: dict[str, torch.Tensor] = {}
        aliases = self._live_aliases()
        for binding in self._bindings:
            value = aliases[binding.local_name]
            spec = self.prepared.specs.get(binding.canonical_name)
            if (spec is None or not spec.ep_local or value.is_meta
                    or tuple(value.shape) != spec.local_shape or value.dtype != torch_dtype(spec.dtype)):
                raise Refusal(f"weight_sync.destination: {binding.local_name}: live tensor differs from its local specification")
            previous = result.setdefault(binding.canonical_name, value)
            if previous is not value:
                raise Refusal(f"weight_sync.destination: aliases of {binding.canonical_name!r} no longer share storage")
        return result

    def _check_destinations(self) -> None:
        aliases = self._live_aliases()
        for name, previous in self._alias_pointers.items():
            value = aliases[name]
            if value is not previous or self._identity(value) != self._pointers[
                    self._canonical_for_local[name]]:
                raise Refusal(f"weight_sync.destination: {name}: tensor or storage changed; retire this owner's native graphs and rebuild before copying")

    def apply(self, named_tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Validate a complete bucket before its first stable-pointer copy."""
        if self.failed or self.complete:
            raise Refusal("weight_sync.session: receiver is failed or complete")
        try:
            self._check_destinations()
            received = list(named_tensors)
            names = [name for name, _ in received]
            if len(set(names)) != len(names) or self.seen.intersection(names):
                raise Refusal("digests.weights: duplicate canonical tensor across V2 update buckets")
            unexpected = set(names) - self.required_source
            if unexpected:
                raise Refusal(f"weight_sync.coverage: unknown or non-owned canonical tensors {sorted(unexpected)[:4]}")
            local: list[tuple[str, torch.Tensor]] = []
            source = WeightDigest()
            expected = WeightDigest()
            for name, tensor in received:
                spec = self.global_specs[name]
                shape = spec.full_shape if self.layout == "full" else spec.local_shape
                if tensor.is_meta or tuple(tensor.shape) != shape or tensor.dtype != torch_dtype(spec.dtype):
                    raise Refusal(f"weight_sync: {name}: received shape/dtype {tuple(tensor.shape)}/{tensor.dtype} != declared {shape}/{torch_dtype(spec.dtype)}")
                source.update(name, tensor)
                if name in self._held:
                    value = self.prepared.specs[name].slice(tensor) if self.layout == "full" else tensor
                    if tuple(value.shape) != tuple(self._held[name].shape) or value.dtype != self._held[name].dtype:
                        raise Refusal(f"weight_sync: {name}: local slice differs from held shape/dtype")
                    local.append((name, value))
                    expected.update(name, value)
            self._copy(local)
            self._check_destinations()
            for name, tensor in local:
                require_tensor_bytes_equal(tensor, self._held[name], name=name)
                # The incoming view can alias destination storage. Its current
                # bytes alone cannot attest the pre-copy snapshot in that case.
                expected.check_tensor(name, self._held[name])
            self.source.merge(source)
            self.applied.merge(expected)
            self.seen.update(names)
            self.applied_names.update(name for name, _ in local)
            self.applied_held.update(binding.local_name for binding in self._bindings
                                     if binding.canonical_name in self.applied_names)
            self.source_bytes += sum(tensor.numel() * tensor.element_size() for _, tensor in received)
            self.applied_bytes += sum(tensor.numel() * tensor.element_size() for _, tensor in local)
            self.buckets += 1
        except BaseException:
            self.failed = True
            raise

    def _copy(self, local: Iterable[tuple[str, torch.Tensor]]) -> None:
        with torch.no_grad():
            for name, tensor in local:
                self._held[name].copy_(tensor)

    def check_applied_storage(self) -> None:
        """Validate refreshed owner storage before reporting local completion."""
        if not self.complete or self.failed:
            raise Refusal("weight_sync.session: applied storage requires a completed V2 update")
        try:
            self._check_destinations()
            for name, tensor in self._held.items():
                self.applied.check_tensor(name, tensor)
        except BaseException:
            self.failed = True
            raise

    def finish(self, expected_digest: str) -> dict[str, Any]:
        """Complete local checks; this receipt does not authorize execution."""
        if self.failed or self.complete:
            raise Refusal("weight_sync.session: receiver is failed or complete")
        try:
            missing = (self.required_source - self.seen) | (self.required - self.applied_names)
            missing_aliases = self.required_held - self.applied_held
            if missing or missing_aliases:
                raise Refusal(f"weight_sync.coverage: missing canonical tensors {sorted(missing)[:4]} or held aliases {sorted(missing_aliases)[:4]}")
            if expected_digest != self.source.hexdigest():
                raise Refusal(f"digests.weights: completed V2 stream differs from sender's final digest; "
                              f"all peers must use {WEIGHTS_DIGEST_SCHEMA}")
            self._check_destinations()
            for name, tensor in self._held.items():
                self.applied.check_tensor(name, tensor)
            self.complete = True
            return self.receipt()
        except BaseException:
            self.failed = True
            raise

    def verify_after_wake(self) -> dict[str, Any]:
        """Check held tensor and alias identity after the native allocator wakes.

        Applied bytes are not rehashed: the framework's wake(weights) -> sync ->
        wake(kv_cache) order keeps a stale sleep backup from overwriting this
        update. The receipt retains the digest verified at apply time.
        """
        if not self.complete or self.failed:
            raise Refusal("weight_sync.session: post-wake verification requires a completed V2 update")
        try:
            self._check_destinations()
            self.verified = True
            return self.receipt()
        except BaseException:
            self.failed = True
            raise

    def receipt(self) -> dict[str, Any]:
        if not self.complete or self.failed:
            raise Refusal("weight_sync.receipt: V2 update is not complete and verified")
        placement = self.prepared.placement
        return {
            "model_api_version": 2,
            "phase": "VERIFIED" if self.verified else "APPLIED",
            "layout": self.layout,
            "source_identity": self.source_identity,
            "source_sha256": self.source.hexdigest(),
            "applied_sha256": self.applied.hexdigest(),
            "weight_version": self.version,
            "updated": len(self.applied_names),
            "other_stage_tensors": len(self.seen - self.applied_names),
            "source_bytes": self.source_bytes,
            "applied_bytes": self.applied_bytes,
            "buckets": self.buckets,
            "required_source": sorted(self.required_source),
            "received_source": sorted(self.seen),
            "required_held": sorted(self.required_held),
            "applied_held": sorted(self.applied_held),
            "participant": {axis: [int(getattr(placement, axis).rank), int(getattr(placement, axis).size)]
                            for axis in ("tp", "pp", "ep", "dp", "etp", "cp")},
            "generation": self.prepared.generation,
        }


__all__ = ["V2WeightUpdate"]
