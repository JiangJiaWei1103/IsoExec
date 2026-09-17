"""The standalone provider declares its own arithmetic and never installs itself."""

import pytest
import torch

from isoexec.core.registry import Registry
from isoexec.ops.moe_sm90 import fc1, make_plan, route
from isoexec.ops.moe_sm90._register import register


def test_standalone_declarations():
    reg = Registry()
    register(reg)
    assert set(reg.ops) == {f"moe_sm90.{name}" for name in ("fc1", "fc1_glu", "fc2", "route", "dispatch", "combine")}
    for op in reg.ops.values():
        for impl in op.impls.values():
            assert impl.version == 1
            assert impl.supported_archs == frozenset({"sm90"})
            assert not impl.twin_class


def test_cpu_inputs_are_rejected_before_loading_extension():
    with pytest.raises(ValueError, match="CUDA"):
        make_plan(torch.tensor([0, 1], dtype=torch.int32), 1)
    with pytest.raises(ValueError, match="CUDA"):
        route(torch.zeros((1, 1), dtype=torch.int32), 1)
    with pytest.raises(ValueError, match="CUDA"):
        fc1(torch.zeros((1, 8)), torch.zeros((1, 8, 8)), None)
