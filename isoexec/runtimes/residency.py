"""Quiescent residency policy over a native runtime's storage owner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from isoexec.checks import Refusal


@dataclass(frozen=True)
class ResidencyStatus:
    sleeping: bool
    resources: frozenset[str]


class NativeResidencyOwner(Protocol):
    """Retain native scheduler, allocator and worker lifecycle ownership.

    The coordinator pauses and gates execution before entering this interface.
    Implementations validate quiescence rather than resume scheduling.
    Native adapters decode/validate opaque sleep requests before this policy.
    """

    @property
    def managed_resources(self) -> frozenset[str]: ...

    def require_paused(self) -> None: ...

    def residency(self) -> ResidencyStatus: ...

    def sleep(self, request: object) -> None: ...

    def wake(self, resources: Sequence[str] | None) -> None: ...

    def status(self, *, timeout: float | None) -> list[dict[str, Any]]: ...


def _residency(owner: NativeResidencyOwner, managed: frozenset[str]) -> ResidencyStatus:
    current = owner.residency()
    if (
        not isinstance(current, ResidencyStatus)
        or type(current.sleeping) is not bool
        or not isinstance(current.resources, frozenset)
        or not current.resources <= managed
        or current.sleeping != bool(current.resources)
    ):
        raise Refusal("Native owner returned inconsistent residency state")
    return current


def update_residency(
    owner: NativeResidencyOwner, operation: str, request: object, *, timeout: float | None = None
) -> list[dict[str, Any]]:
    """Restore through the native owner while request execution stays blocked."""
    owner.require_paused()
    complete = owner.managed_resources
    if (
        not isinstance(complete, frozenset)
        or not complete
        or any(not isinstance(resource, str) or not resource for resource in complete)
    ):
        raise Refusal("Native residency requires an immutable nonempty managed resource set")
    if operation == "sleep":
        current = _residency(owner, complete)
        # A partial wake cannot be treated as a fresh complete sleep. Restore
        # through the same owner, then release both pools before trainer onload.
        if current.sleeping and current.resources != complete:
            owner.wake(None)
            restored = _residency(owner, complete)
            if restored.sleeping or restored.resources:
                raise Refusal("V2 native owner could not restore partial residency for retry")
        owner.sleep(request)
        sleeping = _residency(owner, complete)
        if not sleeping.sleeping or sleeping.resources != complete:
            raise Refusal("V2 native owner did not complete the requested sleep")
    elif operation == "wake":
        resources = request
        if (
            not isinstance(resources, Sequence)
            or isinstance(resources, (str, bytes))
            or not resources
            or any(not isinstance(resource, str) or resource not in complete for resource in resources)
            or len(set(resources)) != len(resources)
        ):
            raise Refusal("Native wake requires unique declared managed resources")
        _residency(owner, complete)
        owner.wake(resources)
        if set(resources).intersection(_residency(owner, complete).resources):
            raise Refusal("V2 native owner did not complete the requested wake")
    else:
        raise Refusal(f"Unsupported native residency operation {operation!r}")
    owner.require_paused()
    return owner.status(timeout=timeout)


__all__ = ["NativeResidencyOwner", "ResidencyStatus", "update_residency"]
