"""Preserve gradient dtypes at the pinned Megatron/TE multi-tensor boundary.

TE selects one element type per multi-tensor launch. Megatron 0.19.0 passes bf16 decoupled
gradients and fp32 router gradients together, producing invalid norms and corrupting clipping.
Grouping native calls avoids full gradient casts; Megatron still owns the single global norm
reduction, clipping coefficient, duplicate filtering and optimizer step.
"""

from collections.abc import Callable

import torch

from ...checks import Refusal

_INSTALLED: Callable | None = None


def _make_applier(
    native: Callable, l2_norm: Callable, scales: tuple[Callable, ...]
) -> Callable:
    def apply(op, overflow, tensor_lists: list[list[torch.Tensor]], *args):
        groups: dict[tuple, list[list[torch.Tensor]]] = {}
        for tensors in zip(*tensor_lists, strict=True):
            key = tuple((t.dtype, t.device) for t in tensors)
            group = groups.setdefault(key, [[] for _ in tensors])
            for destination, tensor in zip(group, tensors, strict=True):
                destination.append(tensor)
        if len(groups) <= 1:
            return native(op, overflow, tensor_lists, *args)
        if op is l2_norm:
            if args != (False,):
                raise Refusal(
                    "multi_tensor_applier.per_tensor: mixed-dtype norm requires per_tensor=False"
                )
            results = [native(op, overflow, lists, *args) for lists in groups.values()]
            # Only scalar partial norms are allocated. Input gradient tensors remain aliases of
            # their original DDP buffers, and the caller performs the distributed reduction once.
            total = torch.zeros_like(
                results[0][0], dtype=torch.float32, device=results[0][0].device
            )
            for norm, _ in results:
                total.addcmul_(norm, norm)
            return total.sqrt_(), results[0][1]
        if op not in scales:
            raise Refusal(
                f"multi_tensor_applier.op: unsupported mixed-dtype operation {op}"
            )
        for lists in groups.values():
            native(op, overflow, lists, *args)
        return None

    return apply


def install_mixed_dtype_grad_kernels() -> None:
    """Adapt only Megatron's gradient-statistics calls; leave TE's global applier unchanged."""
    global _INSTALLED
    from megatron.core.optimizer import clip_grads

    if _INSTALLED is not None:
        if clip_grads.multi_tensor_applier is not _INSTALLED:
            raise Refusal(
                "clip_grads.multi_tensor_applier: installed dtype grouping was replaced"
            )
        return
    _INSTALLED = _make_applier(
        clip_grads.multi_tensor_applier,
        clip_grads.l2_norm_impl,
        (clip_grads.multi_tensor_scale_impl, clip_grads.multi_tensor_scale_tensor_impl),
    )
    clip_grads.multi_tensor_applier = _INSTALLED
