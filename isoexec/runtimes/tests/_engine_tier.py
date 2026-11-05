"""Shared composition assertions for independently constructed vLLM and SGLang engine bindings.
Each host supplies its own attachment helpers.
"""

from __future__ import annotations

from isoexec.checks.execution import PLACEMENT_SCOPED, records_from_tree
from isoexec.nn import inventory, resolved_ops, verify_placed
from isoexec.schema import sub_tensor_table

# Engine attachment operations and fused ownership shared by both hosts.
# Only host-specific arithmetic may differ from trainer bindings.
ENGINE_BOUND_OPS = frozenset(
    {"attention.core.gqa", "gdn.core", "gdn.l2norm", "gdn.gating", "conv.short", "logprobs.lm_head_slice"}
)

#: The engine-bound ops whose impl id a trainer would not have named, and the whole of that list.
#: Each is in the registry's ``attention.varlen_ns1`` / ``logprobs.row_select`` twin class, which is
#: the declaration that the two members compute the same bits with different state or different
#: rows arriving.
DIFFERING_OPS = frozenset({"attention.core.gqa", "logprobs.lm_head_slice"})


def composition(model) -> dict[str, tuple[str, tuple]]:
    """Return operation identities and declared inputs from a placed tree before registry
    admission. CPU reference recipes intentionally lack production registry identities, so these
    fixtures compare records without claiming a production digest.
    """
    out: dict[str, tuple[str, tuple]] = {}
    for record in records_from_tree(model):
        # The placement's own byte movement is out of the shared digest on both sides
        # (``checks/execution.PLACEMENT_SCOPED``), which is what lets a TP=1 trainer compare equal
        # to a TP=8 engine.
        if record.op in PLACEMENT_SCOPED:
            continue
        inputs = () if record.inputs is None else tuple(sorted(record.inputs.items(), key=lambda kv: kv[0]))
        if record.op in out and out[record.op] != (record.impl, inputs):
            raise AssertionError(f"{record.op} folds two ways in one model: {out[record.op]} vs {record.impl}")
        out[record.op] = (record.impl, inputs)
    return out


def model_contract_before_engine_placement(case: str):
    """Build a GQA, MLA, or GDN contract before placing its model on the engine side."""
    from isoexec.core.registry_build import build_registry
    from isoexec.frontend.contract.inference import OP_FACTS_BY_OP
    from isoexec.frontend.contract.sema import build_model_contract
    from isoexec.ops.table import OpTable
    from isoexec.runtimes import parallel
    from isoexec.runtimes.engine_surface import engine_surface
    from isoexec.state.inference import STATE_SPECS_BY_OP

    if case in ("gqa", "gdn"):
        import copy

        from isoexec.models.qwen3_5_35b_a3b import Model
        from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf as import_component
        from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
        from isoexec.models.qwen3_5_35b_a3b.config import import_hf as import_schema

        hf = copy.deepcopy(TINY_DENSE_HF)
        hf["text_config"].update(
            full_attention_interval=1 if case == "gqa" else 4,
            num_hidden_layers=1,
            mtp_num_hidden_layers=0,
        )
    elif case == "mla":
        from isoexec.models.glm4_7_flash import Model
        from isoexec.models.glm4_7_flash.component_config import import_hf as import_component
        from isoexec.models.glm4_7_flash.config import config_from_hf as import_schema
        from isoexec.models.tests.test_glm4_7_flash_cpu import HF

        hf = HF
    else:
        raise ValueError(f"expected 'gqa', 'mla', or 'gdn', got {case!r}")

    cfg = import_schema(hf)
    model = Model(import_component(hf))
    whole = inventory(model)
    contract = build_model_contract(
        model,
        op_ids=build_registry().ops,
        inference_registry=STATE_SPECS_BY_OP,
        op_facts_registry=OP_FACTS_BY_OP,
    )
    ref_by_module_id = {
        id(model.get_submodule(ref.module_path)): ref for ref in contract.state_refs
    }
    placement = parallel.trivial_placement(side="engine")
    parallel.shard_component(
        model,
        placement,
        device="cpu",
        weights=None,
        op_table=OpTable(mode="reference"),
    )
    return (
        cfg,
        model,
        contract,
        ref_by_module_id,
        placement,
        engine_surface(model, inventory=whole, snapshot=None),
    )


def assert_no_slot_is_waiting(engine) -> None:
    """Require every engine-dependent slot to be attached and all remaining unfilled slots to be
    explicitly unnecessary.
    """
    owed = {
        site: {slot: verb for slot, verb in slots.items() if not verb.startswith("nothing does:")}
        for site, slots in verify_placed(engine).items()
    }
    still_owed = {site: slots for site, slots in owed.items() if slots}
    assert not still_owed, still_owed


def assert_the_core_settles_the_convolution(trainer, engine) -> None:
    """An attached convolution-owning core removes the standalone stage and names the same
    convolution family the trainer resolves.
    """
    trainer_conv = {slots["conv"].impl for slots in resolved_ops(trainer).values() if "conv" in slots}
    assert trainer_conv, "the trainer fixture resolved no standalone convolution"
    engine_conv = set()
    for site, slots in resolved_ops(engine).items():
        core = slots.get("core")
        if core is None or "conv.short" not in core.owns:
            continue
        engine_conv.add(core.owns["conv.short"])
        assert "conv" not in slots, f"{site}: the core owns conv.short and a standalone conv is also bound"
    assert engine_conv == trainer_conv, f"engine {sorted(engine_conv)} vs trainer {sorted(trainer_conv)}"


def assert_the_arms_run_the_same_ops(trainer, engine, capsys, *, host: str) -> None:
    """Require both compositions to cover the same operation set."""
    left, right = composition(trainer), composition(engine)
    only_trainer, only_engine = sorted(set(left) - set(right)), sorted(set(right) - set(left))
    with capsys.disabled():
        print(
            f"\n  component trainer {len(left)} ops vs component {host} engine {len(right)} ops: "
            f"only_trainer={only_trainer} only_engine={only_engine}"
        )
    assert not only_trainer and not only_engine, (only_trainer, only_engine)


def assert_only_the_adapter_ops_differ(trainer, engine, capsys) -> None:
    """Only adapter-owned stages may differ between trainer and engine records. Twin-class digest
    equivalence is checked by real-kernel tests because CPU reference recipes intentionally lack
    production registry declarations.
    """
    left, right = composition(trainer), composition(engine)
    differing = sorted(op for op in set(left) & set(right) if left[op] != right[op])
    identical = sorted(op for op in set(left) & set(right) if left[op] == right[op])
    with capsys.disabled():
        print(f"  differing per op ({len(differing)}): {differing}")
        print(f"  identical per op ({len(identical)}): {identical}")
    assert differing == sorted(DIFFERING_OPS), (
        {op: (left[op], right[op]) for op in differing},
        "the set of ops an engine binds differently is closed: every member is a slot isoexec.nn "
        "leaves to an adapter, or an op such a slot's callable owns. A member joining or leaving it "
        "is a change to what an engine is, not a detail",
    )
    assert identical, "the two arms agreed on nothing, so this comparison proves nothing"
    # Asserted as a PRESENCE in the identical list, because that is where a reader looks for it.
    assert ENGINE_BOUND_OPS - DIFFERING_OPS <= set(identical), sorted(
        (ENGINE_BOUND_OPS - DIFFERING_OPS) - set(identical)
    )


def assert_inventory_is_the_vocabulary(engine, cfg, capsys) -> None:
    """``nn.inventory`` replaces ``sub_tensor_table``, and the weight sync reads it."""
    got, reference = dict(inventory(engine).tensors), sub_tensor_table(cfg)
    assert set(got) == set(reference), (
        f"only inventory {sorted(set(got) - set(reference))[:4]}, "
        f"only vocabulary {sorted(set(reference) - set(got))[:4]}"
    )
    differing = [n for n in reference if got[n] != reference[n]]
    with capsys.disabled():
        print(f"  engine inventory rows {len(got)} == sub_tensor_table rows {len(reference)}, "
              f"{len(differing)} differing")
    assert not differing, differing[:5]
