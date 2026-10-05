"""Producer identity from SkyRL's initialized actor mesh, not destination counts."""

from collections.abc import Mapping
from typing import Any

from isoexec.checks import Refusal

MESH_FIELDS = ("dp", "sp", "tp", "pp", "world_size", "dp_size", "pp_size")


def mesh_identity(value: Any) -> tuple[int, ...]:
    integers = []
    for name in MESH_FIELDS:
        field = value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
        if type(field) is not int or field < 0:
            raise Refusal("weight_sync.producer: invalid initialized native mesh identity")
        integers.append(field)
    fields = tuple(integers)
    if any(field < 1 for field in fields[4:]) or fields[0] >= fields[5] or fields[3] >= fields[6]:
        raise Refusal("weight_sync.producer: invalid initialized native mesh identity")
    return fields


def mesh_record(value: Any) -> dict[str, int]:
    return dict(zip(MESH_FIELDS, mesh_identity(value), strict=True))


def expected_producers(dispatcher: Any) -> tuple[tuple[int, ...], ...]:
    groups = getattr(dispatcher, "_actor_groups", None)
    policy = groups.get("policy") if isinstance(groups, Mapping) else None
    actors = getattr(policy, "actor_infos", None)
    if not isinstance(actors, (list, tuple)) or not actors:
        raise Refusal("weight_sync.producer: actual policy actor roster is unavailable")
    roster = tuple(mesh_identity(actor.rank) for actor in actors)
    if len(set(roster)) != len(roster) or any(member[4] != len(roster) for member in roster):
        raise Refusal("weight_sync.producer: policy actor roster does not cover its declared native world")
    return roster


__all__ = ["mesh_identity", "mesh_record", "expected_producers"]
