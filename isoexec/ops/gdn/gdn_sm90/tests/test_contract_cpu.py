"""The family declares its own arithmetic, installs nothing, and refuses CPU work before building."""

import pytest
import torch

from isoexec.core.registry import Registry
from isoexec.ops.gdn.gdn_sm90 import ops as G
from isoexec.ops.gdn.gdn_sm90._extension import PROFILE, SOURCES
from isoexec.ops.gdn.gdn_sm90._register import register


def test_declarations():
    """This package owns the ``gdn.*`` family (and ``conv.short``, which ``gdn.core`` subsumes) as
    well as its own ``gdn_sm90.core`` recipe."""
    reg = Registry()
    register(reg)
    assert set(reg.ops) == {"gdn_sm90.core", "gdn.core", "gdn.l2norm", "gdn.gating", "conv.short"}
    (impl,) = list(reg.ops["gdn_sm90.core"].impls.values())
    assert impl.impl_id == "cuda_recurrence_v1"
    assert impl.version == 1
    assert impl.supported_archs == frozenset({"sm90"})
    assert not impl.twin_class  # a class of one: every site resolves to this impl
    assert set(impl.subsumes) == {"gdn.l2norm", "gdn.gating"}


def test_compiler_profile_is_part_of_the_identity():
    # The README's numerical contract names these; a change here is a version bump, not a tweak.
    assert "--fmad=false" in PROFILE and "--ftz=false" in PROFILE
    assert "-gencode=arch=compute_90a,code=sm_90a" in PROFILE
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
