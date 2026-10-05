"""Physical coverage, version and byte gates without a transport or GPU."""

from copy import deepcopy

import pytest

from isoexec.checks import Refusal
from isoexec.sync.fleet import FleetUpdate, participants
from isoexec.sync.participants import ParticipantIdentity, ParticipantManifest


def reports():
    return {server: [{"model_api_version": 2, "source_identity": "identity", "gpu_uuid": f"{server}-{tp}-{pp}",
                     "process_id": f"process-{server}-{tp}-{pp}", "slot_id": str(tp * 2 + pp),
                     "native_world": {"group_id": server, "rank": tp * 2 + pp, "expected_ranks": [0, 1, 2, 3]},
                     "participant": {"tp": [tp, 2], "pp": [pp, 2], "ep": [0, 1], "dp": [0, 1],
                                     "etp": [tp, 2], "cp": [0, 1]}}
                    for tp in range(2) for pp in range(2)] for server in ("engine-a", "engine-b")}


def receipts(phase):
    return {server: [dict(row, phase=phase, layout="full", weight_version="run:1",
                                                     source_sha256="a" * 64, applied_sha256="b" * 64,
                                                     required_source=["shared"], received_source=["shared"],
                                                     required_held=["alias.weight"], applied_held=["alias.weight"])
                                           for row in rows] for server, rows in reports().items()}


def update():
    rows = reports()
    manifest = ParticipantManifest(tuple(ParticipantIdentity.from_report(server, row)
                                         for server, values in rows.items() for row in values),
                                   (("engine-a", ("0", "1", "2", "3")), ("engine-b", ("0", "1", "2", "3"))))
    members = participants(rows, identity="identity", manifest=manifest)
    return FleetUpdate(members, "identity", "run:1", {member.key: "a" * 64 for member in members}, "full")


def test_fleet_counts_physical_replicas_across_engines_and_requires_verified_commit():
    fleet = update()
    assert len(fleet.members) == 8  # Coordinates repeat, physical server/GPU identity does not.
    applied = receipts("APPLIED")
    fleet.accept(applied, phase="APPLIED")
    held = applied["engine-a"][0]["required_held"]
    assert isinstance(held, list)
    held.clear()
    assert fleet.applied[("engine-a", "process-engine-a-0-0", "engine-a-0-0")]["required_held"] == ["alias.weight"]
    with pytest.raises(Refusal, match="every physical replica VERIFIED"):
        fleet.permit()
    fleet.accept(receipts("VERIFIED"), phase="VERIFIED")
    assert len(fleet.permit()["physical_participants"]) == 8
    fleet.accept(receipts("READY"), phase="READY")
    assert len(fleet.ready) == 8


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "version", "source", "applied", "alias", "process"])
def test_fleet_refuses_incomplete_or_stale_physical_acknowledgements(corruption):
    fleet = update()
    fleet.accept(receipts("APPLIED"), phase="APPLIED")
    values = deepcopy(receipts("VERIFIED"))
    rows = values["engine-b"]
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows[-1] = rows[0]
    elif corruption == "version":
        rows[-1]["weight_version"] = "run:0"
    elif corruption == "source":
        rows[-1]["source_sha256"] = "c" * 64
    elif corruption == "applied":
        rows[-1]["applied_sha256"] = "c" * 64
    elif corruption == "process":
        rows[-1]["process_id"] = "restarted-process"
    else:
        rows[-1]["applied_held"] = []
    with pytest.raises(Refusal):
        fleet.accept(values, phase="VERIFIED")
    assert not fleet.verified and not fleet.ready


def test_explicit_manifest_accepts_alternative_packing_and_all_declared_axes():
    # Synthetic core contract only: this does not qualify native vLLM CP/ETP.
    mapping = {"tp": [0, 2], "pp": [0, 1], "dp": [0, 1], "ep": [1, 2], "etp": [0, 2], "cp": [0, 2]}
    first = ParticipantIdentity.from_report("packed", {"process_id": "p1", "gpu_uuid": "shared-gpu", "slot_id": "alpha",
                                                        "participant": mapping})
    second = ParticipantIdentity.from_report("packed", {"process_id": "p2", "gpu_uuid": "shared-gpu", "slot_id": "beta",
                                                         "participant": dict(mapping, tp=[1, 2], ep=[0, 2], cp=[1, 2])})
    manifest = ParticipantManifest((first, second), (("packed", ("alpha", "beta")),))
    values = {"packed": [dict(process_id=member.process_id, gpu_uuid=member.gpu_uuid, slot_id=member.slot_id,
                              participant=member.coordinate_dict(), model_api_version=2, source_identity="identity")
                         for member in manifest.members]}
    assert participants(values, identity="identity", manifest=manifest) == manifest.members
    digests = {first.key: "a" * 64, second.key: "b" * 64}
    fleet = FleetUpdate(manifest.members, "identity", "run:1", digests, "local")
    for phase in ("APPLIED", "VERIFIED", "READY"):
        acknowledged = {"packed": [dict(row, phase=phase, layout="local", weight_version="run:1",
                                         source_sha256=digests[member.key], applied_sha256="c" * 64,
                                         required_source=["shared"], received_source=["shared"],
                                         required_held=["alias.weight"], applied_held=["alias.weight"])
                                    for member, row in zip(manifest.members, values["packed"], strict=True)]}
        fleet.accept(acknowledged, phase=phase)
    assert len(fleet.ready) == 2
    with pytest.raises(Refusal, match="missing"):
        participants({"packed": values["packed"][:1]}, identity="identity", manifest=manifest)
    with pytest.raises(Refusal, match="expected runtime slot"):
        ParticipantManifest((first,), manifest.expected_slots)
