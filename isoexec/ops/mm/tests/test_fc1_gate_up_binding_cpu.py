"""The gate/up kernel takes over an ``mm`` binding only from a declared twin."""

from __future__ import annotations

import pytest

from isoexec.ops._resolve import resolution
from isoexec.ops.mm import fc1_gate_up
from isoexec.ops.mm.mm_sm90 import spec


@pytest.fixture(autouse=True)
def _on_sm90(monkeypatch):
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")


def test_binding_replaces_the_triton_kernel_and_refuses_cublaslt():
    """``fn`` falls back to the bound mm for the calls the kernel does not serve, so a bound mm of another recipe
    (``cublaslt_pinned``) would mix two recipes in one site."""
    def bound_mm(x, w):
        return x

    def pair_mm(x, w):
        return x

    triton = resolution("mm", "triton_batch_invariant", bound_mm, provider="ops.mm", site="body.mlp.mm",
                        inputs={"k": 1})
    rebound = fc1_gate_up.binding(triton, pair_mm, site="body.mlp.mm")
    assert (rebound.op, rebound.impl, rebound.version, rebound.provider) == ("mm", spec.IMPL_ID, 1, spec.PROVIDER)
    assert rebound.fn is pair_mm and dict(rebound.inputs) == {"k": 1}

    cublaslt = resolution("mm", "cublaslt_pinned", bound_mm, provider="ops.mm", site="body.mlp.mm")
    assert fc1_gate_up.binding(cublaslt, pair_mm, site="body.mlp.mm") is None
