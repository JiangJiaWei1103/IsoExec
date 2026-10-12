"""Physical replica coverage before publishing a new inference weight version."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from isoexec.checks import Refusal


from .participants import ParticipantIdentity, ParticipantManifest, participants

Participant = ParticipantIdentity


def _names(value: Any, field_name: str) -> frozenset[str]:
    if not isinstance(value, list) or any(not isinstance(name, str) or not name for name in value):
        raise Refusal(f"weight_sync.fleet: missing {field_name} name coverage")
    if len(value) != len(set(value)):
        raise Refusal(f"weight_sync.fleet: duplicate {field_name} names")
    return frozenset(value)


def _sha(value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise Refusal("weight_sync.fleet: receipt needs a SHA256 digest")
    return value


@dataclass
class FleetUpdate:
    members: tuple[Participant, ...]
    identity: str
    version: str
    source_digests: Mapping[tuple[str, str, str], str]
    layout: str
    applied: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    verified: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)
    ready: dict[tuple[str, str, str], dict[str, Any]] = field(default_factory=dict)

    def accept(self, reports: Mapping[str, Sequence[Mapping[str, Any]]], *, phase: str) -> None:
        if phase not in ("APPLIED", "VERIFIED", "READY"):
            raise Refusal(f"weight_sync.fleet: unsupported acknowledgement phase {phase}")
        expected = {member.key: member for member in self.members}
        if set(reports) != {member.server for member in self.members}:
            raise Refusal("weight_sync.fleet: receipt server coverage differs from discovery")
        accepted = {}
        for server, receipts in reports.items():
            if not isinstance(receipts, (list, tuple)) or any(not isinstance(receipt, Mapping) for receipt in receipts):
                raise Refusal(f"weight_sync.fleet: {server}: missing physical worker receipts")
            for receipt in receipts:
                observed = ParticipantIdentity.from_report(server, receipt)
                key = observed.key
                if key not in expected or key in accepted:
                    raise Refusal("weight_sync.fleet: duplicate or unknown physical worker receipt")
                member = expected[key]
                if (
                    observed != member
                    or receipt.get("model_api_version") != 2
                    or receipt.get("phase") != phase
                    or receipt.get("source_identity") != self.identity
                    or receipt.get("weight_version") != self.version
                    or receipt.get("layout") != self.layout
                    or receipt.get("slot_id") != member.slot_id
                ):
                    raise Refusal("weight_sync.fleet: acknowledgement identity/version/phase/topology mismatch")
                source_digest = _sha(receipt.get("source_sha256"))
                _sha(receipt.get("applied_sha256"))
                digest = self.source_digests.get(member.key)
                if digest is None or source_digest != digest:
                    raise Refusal("weight_sync.fleet: applied stream differs from the actual producer digest")
                if _names(receipt.get("required_source"), "required_source") != _names(
                    receipt.get("received_source"), "received_source"
                ) or _names(receipt.get("required_held"), "required_held") != _names(
                    receipt.get("applied_held"), "applied_held"
                ):
                    raise Refusal("weight_sync.fleet: incomplete canonical stream or physical alias coverage")
                baseline = self.applied.get(key)
                if phase != "APPLIED":
                    if baseline is None:
                        raise Refusal("weight_sync.fleet: verification requires APPLIED receipts first")
                    for field_name in (
                        "source_sha256",
                        "applied_sha256",
                        "required_source",
                        "required_held",
                        "applied_held",
                    ):
                        if receipt.get(field_name) != baseline.get(field_name):
                            raise Refusal("weight_sync.fleet: post-wake receipt digest/coverage differs from apply")
                if phase == "READY" and key not in self.verified:
                    raise Refusal("weight_sync.fleet: READY requires fleet verification before commit")
                accepted[key] = deepcopy(dict(receipt))
        if set(accepted) != set(expected):
            raise Refusal("weight_sync.fleet: missing physical replica acknowledgement")
        if phase == "APPLIED":
            self.applied = accepted
        elif phase == "VERIFIED":
            self.verified = accepted
        else:
            self.ready = accepted

    def permit(self) -> dict[str, Any]:
        if not self.verified or len(self.verified) != len(self.members):
            raise Refusal("weight_sync.fleet: commit requires every physical replica VERIFIED")
        return {
            "complete": True,
            "weight_version": self.version,
            "source_identity": self.identity,
            "participants": [member.coordinate_dict() for member in self.members],
            "physical_participants": [
                {
                    "server": member.server,
                    "process_id": member.process_id,
                    "slot_id": member.slot_id,
                    "gpu_uuid": member.gpu_uuid,
                    "participant": member.coordinate_dict(),
                }
                for member in self.members
            ],
        }


__all__ = ["FleetUpdate", "Participant", "ParticipantIdentity", "ParticipantManifest", "participants"]
