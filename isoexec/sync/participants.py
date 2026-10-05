"""Explicit physical participant identities and runtime-authorized slot coverage."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from isoexec.checks import Refusal


def coordinates(value: Any) -> tuple[tuple[str, int, int], ...]:
    if not isinstance(value, Mapping) or not value:
        raise Refusal("weight_sync.fleet: participant needs named rank/size coordinates")
    result = []
    for axis, pair in sorted(value.items()):
        if (
            not isinstance(axis, str)
            or not axis
            or not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(number) is not int for number in pair)
            or not 0 <= pair[0] < pair[1]
        ):
            raise Refusal(f"weight_sync.fleet: invalid coordinate {axis!r}: {pair!r}")
        result.append((axis, pair[0], pair[1]))
    return tuple(result)


@dataclass(frozen=True)
class ParticipantIdentity:
    server: str
    process_id: str
    gpu_uuid: str
    coordinates: tuple[tuple[str, int, int], ...]
    slot_id: str

    def __post_init__(self) -> None:
        if (
            any(
                not isinstance(value, str) or not value
                for value in (self.server, self.process_id, self.gpu_uuid, self.slot_id)
            )
            or not isinstance(self.coordinates, tuple)
            or coordinates(self.coordinate_dict()) != self.coordinates
        ):
            raise Refusal("weight_sync.fleet: invalid immutable participant identity")

    @property
    def key(self) -> tuple[str, str, str]:
        return self.server, self.process_id, self.gpu_uuid

    def coordinate_dict(self) -> dict[str, list[int]]:
        return {axis: [rank, size] for axis, rank, size in self.coordinates}

    @classmethod
    def from_report(cls, server: str, row: Mapping[str, Any]) -> "ParticipantIdentity":
        values = [server, row.get("process_id"), row.get("gpu_uuid"), row.get("slot_id")]
        if any(not isinstance(value, str) or not value for value in values):
            raise Refusal("weight_sync.fleet: participant needs server/process/GPU/slot identity")
        return cls(server, row["process_id"], row["gpu_uuid"], coordinates(row.get("participant")), row["slot_id"])


@dataclass(frozen=True)
class ParticipantManifest:
    members: tuple[ParticipantIdentity, ...]
    expected_slots: tuple[tuple[str, tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        # Runtimes supply this roster independently of responses. The core
        # never derives logical slots from coordinates or participant count.
        if (
            not isinstance(self.members, tuple)
            or any(not isinstance(member, ParticipantIdentity) for member in self.members)
            or not isinstance(self.expected_slots, tuple)
            or any(
                not isinstance(server, str)
                or not isinstance(declared, tuple)
                or any(not isinstance(slot, str) or not slot for slot in declared)
                for server, declared in self.expected_slots
            )
        ):
            raise Refusal("weight_sync.fleet: participant manifest requires immutable typed records")
        slots = [(server, slot) for server, declared in self.expected_slots for slot in declared]
        if (
            not slots
            or len(slots) != len(set(slots))
            or any(not server or not declared for server, declared in self.expected_slots)
            or len({server for server, _ in self.expected_slots}) != len(self.expected_slots)
        ):
            raise Refusal("weight_sync.fleet: invalid expected runtime slot roster")
        held = [(member.server, member.slot_id) for member in self.members]
        physical = [(member.process_id, member.gpu_uuid) for member in self.members]
        if len(physical) != len(set(physical)):
            raise Refusal("weight_sync.fleet: duplicate physical participant")
        if len(held) != len(set(held)) or set(held) != set(slots):
            raise Refusal("weight_sync.fleet: missing or duplicate expected runtime slot")


def participants(
    reports: Mapping[str, Any], *, identity: str, manifest: ParticipantManifest
) -> tuple[ParticipantIdentity, ...]:
    expected = {member.key: member for member in manifest.members}
    if set(reports) != {server for server, _ in manifest.expected_slots}:
        raise Refusal("weight_sync.fleet: missing or extra runtime servers")
    found = {}
    for server, rows in reports.items():
        for row in rows:
            member = ParticipantIdentity.from_report(server, row)
            if row.get("model_api_version") != 2 or row.get("source_identity") != identity:
                raise Refusal("weight_sync.fleet: physical worker model/source identity differs")
            if member.key in found or expected.get(member.key) != member:
                raise Refusal("weight_sync.fleet: duplicate or unknown physical participant")
            found[member.key] = member
    if set(found) != set(expected):
        raise Refusal("weight_sync.fleet: missing physical participant")
    return tuple(sorted(found.values(), key=lambda member: member.key))


__all__ = ["ParticipantIdentity", "ParticipantManifest", "coordinates", "participants"]
