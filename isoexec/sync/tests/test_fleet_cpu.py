"""Physical participant declarations without a transport or GPU."""

import pytest

from isoexec.checks import Refusal
from isoexec.sync.participants import ParticipantIdentity, ParticipantManifest, participants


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
    assert len(manifest.members) == 2
    with pytest.raises(Refusal, match="missing"):
        participants({"packed": values["packed"][:1]}, identity="identity", manifest=manifest)
    with pytest.raises(Refusal, match="expected runtime slot"):
        ParticipantManifest((first,), manifest.expected_slots)
