"""CPU test for the routing-mechanics REFERENCE and the permute-sort predicate (no GPU, no Triton).

MOST OF THIS FILE WAS THE INSTALL PLUMBING, AND ITS SUBJECT IS GONE (kernel-ownership.md §5.2,
2026-09-04). ``install_dense_scatter`` bridged ``TopKRouter.routing``'s instance mark to the
module-level ``topk_routing_with_score_function`` through a scope flag, and the tests here pinned
both directions of that bridge -- scope never set (an inert flag A/B-ing a baseline against itself)
and scope never reset (a colocated TRAINER router taking a path with no ``autograd.Function``, the
failure that froze 32B of 35B params for five live steps). The unified model builds no
``TopKRouter``, the installer had zero callers, and it is deleted; there is no bridge left to test.

The same goes for ``test_sorted_forcing_is_load_bearing_on_this_router``, which measured 23 of 2048
probs moving when ``moe_batch_invariant._make_sorted_topk_routing``'s ``sorted=True`` forcing was
skipped. That forcing is now STRUCTURAL rather than patched: ``runtimes/eager/host.py::
route_mechanics_megatron`` calls ``torch.topk(logits, k, dim=1, sorted=True)`` in our own code, so
the property no longer depends on a rebind of megatron's router and cannot be lost by not installing
one.

WHAT SURVIVES is the part that was never about the patch: ``ref_dense_from_topk`` -- the reference
the fused kernel is gated against -- IS megatron's dense build, in both determinism branches, and
the ``permute_sort_active`` predicate's flag split and EP=1 guard.
"""

from __future__ import annotations

import pytest
import torch

torch_moe = pytest.importorskip("megatron.core.transformer.moe.router")

from isoexec.ops.moe.moe_dense_scatter_kernel import (  # noqa: E402
    dense_can_handle,
    permute_sort_active,
    ref_dense_from_topk,
)

E, K, T = 32, 4, 64


def _reference(logits, bias):
    """The eager reference, reached through ``moe_utils`` unpatched. Both arms of the comparison
    below go through this one call, so its ``sorted`` argument cancels and the equality it asserts --
    ``ref_dense_from_topk`` reproduces megatron's dense build -- holds either way."""
    from megatron.core.transformer.moe import moe_utils

    return moe_utils.topk_routing_with_score_function(
        logits,
        K,
        use_pre_softmax=False,
        scaling_factor=1.8,
        score_function="sigmoid",
        expert_bias=bias,
    )


@pytest.fixture()
def fixture():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(T, E, dtype=torch.float32, generator=g)
    bias = torch.randn(E, dtype=torch.float32, generator=g) * 0.05
    return logits, bias


def test_envelope_refuses_cpu_so_this_file_exercises_plumbing_not_kernels():
    idx = torch.zeros(4, K, dtype=torch.int64)
    prb = torch.zeros(4, K, dtype=torch.float32)
    assert not dense_can_handle(idx, prb, E), "a CPU tensor must fall back, never launch Triton"


def test_permute_sort_predicate(monkeypatch):
    """The flag split: independent of ROUTER_O2, and the EP=1 guard survives it."""

    class _Disp:
        ep_size = 1

    d = _Disp()
    monkeypatch.setenv("ISOEXEC_MOE_ROUTER_O2", "0")
    monkeypatch.setenv("ISOEXEC_MOE_PERMUTE_SORT", "1")
    assert not permute_sort_active(d), "an unmarked (trainer) dispatcher must never fuse"
    d._isoexec_routing_mechanics = True
    assert permute_sort_active(d)

    from isoexec.ops.moe.moe_router_o2_kernel import (
        dispatch_o2_active,
        router_o2_enabled,
    )

    assert not router_o2_enabled(), "PERMUTE_SORT must not switch on the O2 ROUTER"
    assert not dispatch_o2_active(d)

    d.ep_size = 2
    assert not permute_sort_active(d), "EP>1: megatron's argsort slice spills past the True group"

    monkeypatch.setenv("ISOEXEC_MOE_PERMUTE_SORT", "0")
    d.ep_size = 1
    assert not permute_sort_active(d)


def test_ref_dense_matches_megatron_in_both_determinism_branches(fixture):
    """The reference the fused kernel is gated against IS megatron's dense build, both branches."""
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    logits, bias = fixture
    probs, top_indices = topk_routing_with_score_function(
        logits,
        K,
        use_pre_softmax=False,
        scaling_factor=1.8,
        score_function="sigmoid",
        expert_bias=bias,
        dense_output=True,
    )
    xp, xm = ref_dense_from_topk(top_indices, probs, E)
    for det in (False, True):
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(det, warn_only=True)
        try:
            rp, rm = _reference(logits, bias)
        finally:
            torch.use_deterministic_algorithms(prev, warn_only=True)
        assert torch.equal(xp, rp), f"deterministic={det}"
        assert torch.equal(xm, rm), f"deterministic={det}"

    # the precondition the dense build rests on: torch.topk returns K DISTINCT columns
    srt = top_indices.sort(dim=1).values
    assert int((srt[:, 1:] == srt[:, :-1]).sum()) == 0
