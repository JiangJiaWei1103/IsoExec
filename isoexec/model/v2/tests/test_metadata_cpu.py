"""Global metadata survives local placement and feeds existing state projections."""

import pytest

import isoexec.nn as inn
from isoexec.model.v2.capture import capture
from isoexec.model.v2.metadata import prepare_metadata
from isoexec.model.v2.partition import partition
from isoexec.model.v2.tests.test_capture_cpu import Block, Model, example_inputs
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement
from isoexec.runtimes.projection import project_gdn_state
from isoexec.runtimes.vllm.projection import gqa_constructor_kwargs


def test_global_metadata_reuses_contracts_for_local_state_projection():
    model = Model()
    first, second = model.units
    assert isinstance(first, Block) and isinstance(second, Block)
    first.mix = inn.Attention(hidden=16, heads=4, kv_heads=2, head_dim=4, rope_theta=10000)
    second.mix = inn.GDN(hidden=16, key_heads=2, value_heads=4, key_head_dim=4, value_head_dim=4, conv_kernel=4)
    model.units[0] = inn.DecoderBlock(hidden=16, mixer=first.mix, mlp=first.ffn)
    captured = capture(model, example_inputs())
    metadata = prepare_metadata(model, captured)
    stages = partition(captured, ((0, 1), (1, 2)))
    assert metadata.inventory is captured.inventory and metadata.contract is captured.contract
    assert metadata.layers is captured.layers and metadata.layer_count == 2
    assert tuple(layer.path for layer in metadata.layers) == ("units.0", "units.1")
    paths = ("units.0.mixer", "units.1.mix")
    assert set(paths) <= set(metadata.config.execution_sites)
    declarations = {decl.state_id: decl.specs for decl in metadata.contract.state_decls}
    global_specs = {ref.module_path: declarations[ref.state_id] for ref in metadata.contract.state_refs}
    for index, path in enumerate(paths):
        contract = stages[index].plan.contract
        assert tuple(ref.module_path for ref in contract.state_refs) == (path,)
        assert len(contract.state_decls) == 1
        assert contract.state_decls[0].specs is global_specs[path]
        assert path in contract.op_facts
    for tp in (1, 2):
        kwargs = gqa_constructor_kwargs(metadata.contract, "units.0.mixer", tp=tp)
        assert kwargs["num_heads"] == 4 // tp and kwargs["num_kv_heads"] == 2 // tp
        projected = project_gdn_state(metadata.contract, "units.1.mix", tp=tp)
        assert projected.ssm_shape == (4 // tp, 4, 4)
        assert projected.ssm_dtype == "fp32" and projected.conv_dtype == "bf16"
        assert projected.specs is global_specs["units.1.mix"]
    assert "units.1.mix" not in stages[0].plan.contract.op_facts
    assert metadata.inventory["units.1.mix.A_log"].dtype == "bf16"
    before = (metadata.config, dict(metadata.component_facts), tuple(metadata.contract.state_decls))
    inn.place(model, trivial_placement(side="trainer"), op_table=OpTable(mode="reference"))
    assert (metadata.config, dict(metadata.component_facts), tuple(metadata.contract.state_decls)) == before


def test_metadata_refuses_a_different_model_or_changed_inventory():
    model = Model()
    captured = capture(model, example_inputs())
    with pytest.raises(ValueError, match="original captured component"):
        prepare_metadata(Model(), captured)
    model.readout.weight = inn.Embedding(vocab=32, hidden=16).weight
    with pytest.raises(ValueError, match="inventory changed"):
        prepare_metadata(model, captured)
