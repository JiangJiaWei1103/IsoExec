"""Registry entries for the ``residual`` family: the block-owned residual seam (00 A2, R8).

``residual.add.attn`` and ``residual.add.mlp`` are the S=1 seam's two adds (``h + f(norm(h))``),
split so a future fused add+RMSNorm span owns exactly its stages. The eager reference is one bf16
``add`` -- a single rounding -- and is the same aten graph Megatron's bias-dropout-add fusion
produces at eval with dropout 0. ``residual.hc_mix`` (S>1 hyper-connections) is reserved and
unregistered.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them. The two stages are
spelled out rather than looped, because the split is the point: they are two ops, not one op bound
twice.
"""

from __future__ import annotations

from ...core.registry import ImplSpec

_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="residual.add.attn", impl_id="eager", version=1, supported_archs=_SM90),
    ImplSpec(op="residual.add.mlp", impl_id="eager", version=1, supported_archs=_SM90),
)
