"""Standalone declarations for the SM90 Gated DeltaNet core.

One impl serves every site (decode, prefill, chunked prefill, trainer forward): the kernels evaluate the
same arithmetic identity, so there is no asymmetric pairing to claim and no twin class to prove -- the
battery in ``tests/`` proves the identity directly, bitwise, across sites and execution plans.

The execution plan (rows per lane, window, threads per block, launch shape) is not a pin: it cannot change
bits, and ``tests/test_sm90_gpu.py`` proves that for every plan the family ships. What the kernels round is
documented in ``csrc/recipe.cuh`` and the README's numerical contract, and rides this impl's version.
"""

from ...core.registry import ImplSpec, OpSpec


def register(reg) -> None:
    reg.register_op(
        OpSpec(name="gdn_sm90.core").add_impl(
            ImplSpec(
                impl_id="cuda_recurrence_v1",
                version=1,
                supported_archs=frozenset({"sm90"}),
                subsumes=("gdn.l2norm", "gdn.gating"),
            )
        )
    )
