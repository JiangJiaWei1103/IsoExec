"""Standalone declaration and CPU refusals (no extension build)."""

import torch

from isoexec.core.registry import Registry
from isoexec.ops.conv.conv_sm90 import integration, ops
from isoexec.ops.conv.conv_sm90._register import register


def test_standalone_declaration():
    reg = Registry()
    register(reg)
    impl = reg.ops["conv_sm90.short"].impls["sm90_cuda_v1"]
    assert impl.version == ops.RECIPE_VERSION == 1
    assert impl.supported_archs == frozenset({"sm90"})
    assert not impl.twin_class


def test_cpu_inputs_refused_and_the_arch_seam_selects_the_family():
    try:
        ops.varlen(torch.zeros(4, 8), torch.zeros(8, 4), cu_seqlens=torch.tensor([0, 4]))
        raise AssertionError("CPU input must be refused")
    except ValueError:
        pass
    from isoexec.ops import _dispatch

    assert _dispatch.FAMILIES["conv"].archs == {"sm90": "conv.conv_sm90", "cpu": None}
    assert _dispatch.FAMILIES["conv"].verbs == ("bind", "install")  # retags conv.short; rebinds the conv


if __name__ == "__main__":
    test_standalone_declaration()
    test_cpu_inputs_refused_and_the_arch_seam_selects_the_family()
    print("OK")
