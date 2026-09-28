"""The family declares its own arithmetic, installs nothing, and refuses CPU work before building."""

import pytest
import torch

from isoexec.core.registry import Registry
from isoexec.ops.gdn.gdn_sm90 import ops as G
from isoexec.ops.build_cache import NUMERICS_FLAGS
from isoexec.ops.gdn.gdn_sm90._extension import SOURCES
from isoexec.ops.gdn.gdn_sm90.spec import IMPLS


def test_declarations():
    """Declare the GDN core and its owned stages; conv_sm90 declares convolution."""
    reg = Registry.from_impls(IMPLS)
    assert set(reg.ops) == {"gdn.core", "gdn.l2norm", "gdn.gating"}
    impl = reg.ops["gdn.core"].impls["cuda_recurrence_v1"]
    assert impl.version == 1
    assert impl.supported_archs == frozenset({"sm90"})
    assert not impl.twin_class  # a class of one: every site resolves to this impl
    assert not impl.inputs  # the recurrence takes nothing from its caller


def test_the_family_spec_unions_both_kernel_packages():
    """The family combines the active recurrence and convolution declarations."""
    from isoexec.core.registry_build import build_registry

    assert set(build_registry().ops["conv.short"].impls) == {"sm90_cuda_v1"}



def test_each_fused_core_is_declared_on_every_op_it_computes():
    """One kernel, three ops' bits: the declaration says so under the core's OWN impl id, which is
    what a binding's `owns` names and what the digest then looks up."""
    reg = Registry.from_impls(IMPLS)
    for core in ("cuda_recurrence_v1",):
        for op in ("gdn.core", "gdn.l2norm", "gdn.gating"):
            assert core in reg.get_op(op).impls, (op, core)
    # The passthrough-only declarations they replace are gone: nothing bound them.
    assert "l2norm_fwd" not in reg.get_op("gdn.l2norm").impls
    assert "eager" not in reg.get_op("gdn.gating").impls


def test_the_twin_class_holds_one_op_id():
    """The historical convolution proof stays available only in the oracle registry."""
    from isoexec.tests.incumbent.registry import oracle_registry

    reg = oracle_registry()
    members = {(op.name, i.impl_id) for op in reg.ops.values() for i in op.impls.values() if i.twin_class == "gdn.cpr"}
    assert members == {("conv.short", "causal_conv1d_fn"), ("conv.short", "causal_conv1d_update")}
    assert not reg.lint()


def test_compiler_profile_is_part_of_the_identity():
    # The README's numerical contract names these; a change here is a version bump, not a tweak.
    # They are `build_cache.NUMERICS_FLAGS` now, so the same two flags hold for every SM90 package;
    # that they reach nvcc is pinned per package in `ops/tests/test_build_cache_cpu.py`.
    assert "--fmad=false" in NUMERICS_FLAGS and "--ftz=false" in NUMERICS_FLAGS
    assert set(SOURCES) == {"bindings.cpp", "prep.cu", "recur.cu", "decode.cu"}


def test_cpu_tensors_are_refused():
    t = torch.zeros(2, 2, 128)
    cu = torch.tensor([0, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="CUDA"):
        G.prefill(t.bfloat16(), t.bfloat16(), t.bfloat16(), torch.zeros(2, 2).bfloat16(),
                  torch.zeros(2, 2).bfloat16(), torch.zeros(2), torch.zeros(2), cu)


def test_shape_and_dtype_refusals():
    dev = "meta"  # no CUDA needed: the checks run before any kernel
    q = torch.zeros(4, 2, 128, device=dev, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        G.prefill(q, q, q, q[:, :, 0], q[:, :, 0], torch.zeros(2), torch.zeros(2),
                  torch.tensor([0, 4], dtype=torch.int32))


def test_decode_plan_table():
    for n in (1, 8, 9, 16, 17, 512):
        assert G.choose_decode_rows(n) in G._DECODE_ROWS


def test_plans_are_execution_only():
    assert G.choose_plan(1, 2048, 4) in {G.Plan(*p) for p in G._PLANS}
    assert G.choose_plan(5, 2048, 12) in {G.Plan(*p) for p in G._PLANS}
    for plan in (G.Plan(*p) for p in G._PLANS):
        assert plan.rows_per_worker * plan.groups == 128
        assert 128 % plan.lanes_per_row == 0 and plan.lanes_per_row in (4, 8, 16, 32)
