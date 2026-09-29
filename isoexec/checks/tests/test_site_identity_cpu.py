"""Site identities and complete pipeline coverage are admission evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from isoexec.checks import Refusal
from isoexec.checks.config import config_snapshot
from isoexec.checks.execution import Record, execution_digest, execution_view, records_from_tree
from isoexec.checks.handshake import _complete_execution
from isoexec.core.registry import ANY, ImplSpec, Registry
from isoexec.nn import RMSNorm, place
from isoexec.ops.table import OpTable
from isoexec.checks.tests._trees import placement


def _registry(version=1):
    return Registry.from_impls(
        [
            ImplSpec("norm", version, frozenset({"cpu"}), {"convention": ANY}, op="norms.rms.final"),
        ]
    )


def _record(site, convention="rms", version=1):
    return Record(site, "norms.rms.final", "norm", version, "ops.norms", {"convention": convention})


def test_heterogeneous_sites_retain_identity_and_location():
    records = [_record("first"), _record("second", "rms_zero_centered")]
    view = execution_view(records, _registry())
    assert set(view["norms.rms.final"]) == {"first", "second"}
    swapped = [replace(records[0], site="second"), replace(records[1], site="first")]
    assert execution_digest(records, {}, _registry()) != execution_digest(swapped, {}, _registry())
    assert execution_digest(records, {}, _registry()) != execution_digest(records[:1], {}, _registry())


def test_recipe_version_changes_identity_and_stale_binding_refuses():
    one = execution_digest([_record("first")], {}, _registry())
    two = execution_digest([_record("first", version=2)], {}, _registry(2))
    assert one != two
    with pytest.raises(Refusal, match="binding version 1 disagrees with declared version 2"):
        execution_digest([_record("first")], {}, _registry(2))


def test_qualified_twins_share_versioned_identity():
    from isoexec.checks.tests._fixtures import registry

    reg = registry()
    a = Record("layer", "conv.short", "causal_conv1d_fn", 1, "trainer", {})
    b = replace(a, impl="causal_conv1d_update", provider="engine")
    assert execution_digest([a], {}, reg) == execution_digest([b], {}, reg)
    changed = Registry.from_impls(
        [
            replace(impl, version=2) if impl.impl_id == b.impl else impl
            for op in reg.ops.values()
            for impl in op.impls.values()
        ]
    )
    assert execution_digest([a], {}, changed) != execution_digest([a], {}, reg)
    assert execution_digest([a], {}, changed) == execution_digest([replace(b, version=2)], {}, changed)


def _pipeline(monkeypatch):
    full = nn.ModuleDict({"first": RMSNorm(hidden=256), "second": RMSNorm(hidden=256)})
    snapshot = config_snapshot(full)
    local = nn.ModuleDict({"first": full["first"]})
    remote = nn.ModuleDict({"second": full["second"]})
    place(local, placement(), op_table=OpTable(mode="reference"))
    place(remote, placement(), op_table=OpTable(mode="reference"))
    pl = SimpleNamespace(pp=SimpleNamespace(size=2, rank=0, group=object()))
    parts = [
        {
            "rank": 0,
            "config": snapshot.digest,
            "sites": ["first"],
            "records": records_from_tree(local),
            "precision": {},
        },
        {
            "rank": 1,
            "config": snapshot.digest,
            "sites": ["second"],
            "records": records_from_tree(remote),
            "precision": {},
        },
    ]
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)

    def gather(output, actual_local, *, group):
        assert actual_local == parts[0]
        output[:] = parts

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    return local, snapshot, pl, parts


def test_pipeline_census_combines_every_site_before_hashing(monkeypatch):
    local, snapshot, pl, parts = _pipeline(monkeypatch)
    records, precision, coverage = _complete_execution(
        local, snapshot, parts[0]["records"], {}, pl, SimpleNamespace(pp=2)
    )
    assert {record.site for record in records} == {"first", "second"}
    assert coverage == {"complete": True, "stages": 2, "sites": 2, "digest": coverage["digest"]}
    assert len(coverage["digest"]) == 64


@pytest.mark.parametrize("defect", ["missing_site", "duplicate_site", "duplicate_rank", "different_config"])
def test_pipeline_census_rejects_incomplete_or_mixed_model(monkeypatch, defect):
    local, snapshot, pl, parts = _pipeline(monkeypatch)
    if defect == "missing_site":
        parts[1]["sites"] = []
    elif defect == "duplicate_site":
        parts[1]["sites"].append("first")
    elif defect == "duplicate_rank":
        parts[1]["rank"] = 0
    else:
        parts[1]["config"] = "other"
    with pytest.raises(Refusal, match="digests.execution.coverage"):
        _complete_execution(local, snapshot, parts[0]["records"], {}, pl, SimpleNamespace(pp=2))


def test_pending_stage_cannot_claim_absence_through_diagnostic_text():
    model = nn.ModuleDict({"norm": RMSNorm(hidden=256)})
    place(model, placement(), op_table=OpTable(mode="reference"))
    model["norm"].slots.declare_unbound("norm", "nothing does: misleading diagnostic")
    with pytest.raises(Refusal, match="still unbound"):
        records_from_tree(model)


def _gloo_pipeline_worker(rank, rendezvous, output):
    """Exercise serialization and actual group membership with a two-stage CPU model."""
    import json
    from pathlib import Path
    import torch.distributed as dist
    from isoexec.schema import Axis

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        full = nn.ModuleDict({"first": RMSNorm(hidden=256), "second": RMSNorm(hidden=256)})
        snapshot = config_snapshot(full)
        name = ("first", "second")[rank]
        local = nn.ModuleDict({name: full[name]})
        pl = replace(placement(), pp=Axis(2, rank, dist.group.WORLD))
        place(local, pl, op_table=OpTable(mode="reference"))
        records, precision, coverage = _complete_execution(
            local, snapshot, records_from_tree(local), {}, pl, SimpleNamespace(pp=2)
        )
        result = {"digest": execution_digest(records, precision, Registry()), "coverage": coverage}
        Path(output, f"{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


def test_two_real_pipeline_ranks_produce_the_same_complete_digest(tmp_path):
    import json
    import torch.multiprocessing as mp

    mp.spawn(_gloo_pipeline_worker, args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2, join=True)
    first = json.loads((tmp_path / "0.json").read_text())
    last = json.loads((tmp_path / "1.json").read_text())
    assert first == last
    assert first["coverage"]["sites"] == 2
    assert first["coverage"]["stages"] == 2
    whole = nn.ModuleDict({"first": RMSNorm(hidden=256), "second": RMSNorm(hidden=256)})
    place(whole, placement(), op_table=OpTable(mode="reference"))
    assert first["digest"] == execution_digest(records_from_tree(whole), {}, Registry())


def test_production_binding_must_supply_its_recipe_version():
    model = nn.ModuleDict({"norm": RMSNorm(hidden=256)})
    place(model, placement(), op_table=OpTable(mode="reference"))
    binding = model["norm"].slots.resolved()["norm"]
    model["norm"].slots.norm = replace(binding, provider="ops.norms")
    with pytest.raises(Refusal, match="does not declare its recipe version"):
        records_from_tree(model)
