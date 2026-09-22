"""The standalone provider declares its own arithmetic and never installs itself."""

import pytest
import torch

from isoexec.core.registry import Registry
from isoexec.ops.moe.moe_sm90 import fc1, make_plan, route
from isoexec.ops.moe.moe_sm90._register import register

#: This package's own SM90 primitives, each a class of one.
PRIMITIVES = {f"moe_sm90.{n}" for n in ("fc1", "fc1_glu", "fc2", "route", "dispatch", "combine")}
#: The table ops of the moe family, whose declarations this package also owns.
FAMILY = {"moe.route_score", "moe.route_mechanics", "moe.expert_mlp", "moe.combine", "moe.shared_expert"}


def test_standalone_declarations():
    reg = Registry()
    register(reg)
    assert set(reg.ops) == PRIMITIVES | FAMILY
    for name in PRIMITIVES:
        for impl in reg.ops[name].impls.values():
            assert impl.version == 1
            assert impl.supported_archs == frozenset({"sm90"})
            assert not impl.twin_class
    # The family's impls carry the twin classes check 2 sees the host asymmetry through, so they are
    # NOT required to be classes of one.
    for name in FAMILY:
        for impl in reg.ops[name].impls.values():
            assert impl.supported_archs == frozenset({"sm90"})


def test_cpu_inputs_are_rejected_before_loading_extension():
    with pytest.raises(ValueError, match="CUDA"):
        make_plan(torch.tensor([0, 1], dtype=torch.int32), 1)
    with pytest.raises(ValueError, match="CUDA"):
        route(torch.zeros((1, 1), dtype=torch.int32), 1)
    with pytest.raises(ValueError, match="CUDA"):
        fc1(torch.zeros((1, 8)), torch.zeros((1, 8, 8)), None)
