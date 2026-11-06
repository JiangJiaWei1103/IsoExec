"""Read a tensor's logical bytes in bounded C-order pieces, so two tensors can be compared bit for
bit (signed zeros and NaN payloads included) without a full-tensor copy.

Device tensors and non-contiguous views are read in at most 4 MiB pieces; there is no full-tensor
CPU copy or non-contiguous flatten. Equal shapes are always cut at the same places, so two tensors
of one shape yield piece sequences that can be compared pairwise.
"""

from __future__ import annotations

from typing import Iterator

import torch

from . import Refusal

_CHUNK_BYTES = 4 << 20


class TensorBytesError(Refusal):
    """A tensor's bytes cannot be read as a logical C-order byte sequence."""


def _byte_chunks(tensor: torch.Tensor, *, host: bool = True) -> Iterator[torch.Tensor]:
    """Materialize bounded C-order uint8 pieces, with identical cuts for equal shapes."""
    if tensor.is_meta or tensor.layout != torch.strided or tensor.is_quantized:
        raise TensorBytesError("weights.bytes: byte comparison requires a real, strided, unquantized tensor")
    value = tensor.detach()
    limit = max(1, _CHUNK_BYTES // value.element_size())
    if value.numel() <= limit:
        flat = value.resolve_conj().resolve_neg().contiguous().reshape(-1)
        # Singleton/empty views can be contiguous while retaining stride 0/2.
        # A dtype-changing view still requires unit stride, even for one word.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        raw = flat.view(torch.uint8)
        yield raw.cpu() if host else raw
        return
    # Split the first non-singleton dimension, preserving C-order. In
    # particular, a column slice is copied in tiles rather than flattened into
    # an allocation as large as its complete logical tensor.
    dim = next(index for index, size in enumerate(value.shape) if size > 1)
    width = max(1, limit // (value.numel() // value.shape[dim]))
    for start in range(0, value.shape[dim], width):
        yield from _byte_chunks(value.narrow(dim, start, min(width, value.shape[dim] - start)), host=host)


__all__ = ["TensorBytesError"]
