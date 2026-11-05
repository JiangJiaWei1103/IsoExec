"""Contract-based GDN projection preserves the existing runtime pool geometry."""

from dataclasses import replace

import pytest

from isoexec.core.registry_build import build_registry
from isoexec.frontend.contract.contract import ModelContract
from isoexec.frontend.contract.inference import OP_FACTS_BY_OP
from isoexec.frontend.contract.sema import build_model_contract
from isoexec.models.qwen3_5_35b_a3b import Model, tiny_configs
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.runtimes.errors import ProjectionError
from isoexec.runtimes.projection import project_gdn_state
from isoexec.runtimes.vllm.bindings import gdn_rows
from isoexec.runtimes.vllm.bindings import project_gdn_state as project_legacy_gdn_state
from isoexec.state.inference import STATE_SPECS_BY_OP


def _contract():
    return build_model_contract(
        Model(import_hf(TINY_MOE_HF)),
        op_ids=build_registry().ops,
        inference_registry=STATE_SPECS_BY_OP,
        op_facts_registry=OP_FACTS_BY_OP,
    )


@pytest.mark.parametrize("tp", (1, 2, 4, 8))
@pytest.mark.parametrize("conv_layout", ("DS", "SD"))
def test_contract_projection_preserves_legacy_physical_geometry(tp, conv_layout):
    contract = _contract()
    ref = next(ref for ref in contract.state_refs if ref.op_id == "gdn.core")
    index, spec = gdn_rows(tiny_configs()["tiny_moe"])[0]

    projected = project_gdn_state(contract, ref.module_path, tp=tp, conv_layout=conv_layout)
    legacy = project_legacy_gdn_state(
        tiny_configs()["tiny_moe"],
        index,
        spec,
        tp=tp,
        conv_layout=conv_layout,
    )

    # Legacy declarations carry the full W-wide convolution buffer and subtract one during
    # projection. ModelContract directly declares the W-1 values carried between calls. Those
    # source declarations differ deliberately; the physical pool geometry must not.
    for field in (
        "conv_shape",
        "ssm_shape",
        "conv_dtype",
        "ssm_dtype",
        "conv_channels",
        "taps",
        "conv_layout",
        "ssm_axes",
        "local",
    ):
        assert getattr(projected, field) == getattr(legacy, field), field


def test_projection_rejects_state_geometry_that_disagrees_with_op_facts():
    contract = _contract()
    ref = next(ref for ref in contract.state_refs if ref.op_id == "gdn.core")
    decl = next(decl for decl in contract.state_decls if decl.state_id == ref.state_id)
    bad_specs = tuple(
        replace(spec, shape=(spec.shape[0], spec.shape[1], spec.shape[2] + 1)) if spec.name == "conv_q" else spec
        for spec in decl.specs
    )
    bad_contract = ModelContract(
        state_decls=tuple(
            replace(existing, specs=bad_specs) if existing.state_id == ref.state_id else existing
            for existing in contract.state_decls
        ),
        state_refs=contract.state_refs,
        op_facts=contract.op_facts,
    )

    with pytest.raises(ProjectionError, match="state 'conv_q'.*shape"):
        project_gdn_state(bad_contract, ref.module_path, tp=1)
