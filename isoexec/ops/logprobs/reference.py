"""The plain-torch REFERENCE of the three ``logprobs.*`` stages: slice, head GEMM, log-softmax.

A reference is the SEMANTIC statement of an op id: readable eager torch, layouts thd (``[T, ...]``),
no kernel and no runtime import. It is NOT bitwise with the kernel beside it
(``ops/logprobs/eager.py``) and must never be able to pass for one: it is what the L0/L1 CPU
tests compare against, what the R8 seam gate runs, and what ``isoexec.nn.resolve``
answers with on a non-accelerator host.

The bodies moved here verbatim from ``common/reference.py`` when the reference arm came to sit
beside its families (``docs/nn-component-api.md`` section 9, migration step 2) -- character for
character, because a reference whose arithmetic silently moved is the failure mode this tree exists
to prevent.

``logprobs.lm_head_slice``
    the trainer half of the row-selection stage: the hidden states unchanged, so the head runs over
    every row. It is the IDENTITY, not an absence -- the stage exists on both sides and the sides
    differ in WHICH rows, which is exactly what an op id is for. The engine half is the identity
    too: the selection itself is the ENGINE's (vLLM's ``logits_indices``, SGLang's
    ``LogitsProcessor``), applied to the hidden states before ``compute_logits`` is called, so what
    the op names is which rows arrived.

``logprobs.head``
    ``logits = hidden @ lm.head.weight^T`` with fp32 OUTPUT -- the fp32 residual of Megatron's output
    layer and of vLLM's ``compute_logits``. WHERE THE fp32 IS matters: ``boundary_out_dtype`` is the
    dtype that LEAVES the region, and the GEMM itself is bf16 (``gemm_dtype``, an interior fact)
    with an exact widening at the boundary. Nothing in the reference stack runs an fp32 head GEMM --
    mcore's ``fp32_output`` is a ``Float16Module.forward`` keyword applying ``float16_to_fp32`` to an
    already-bf16 output, and vLLM's ``head_dtype=float32`` is refused for generative runners in the
    pinned wheel -- which is why this is ``ref.head_bf16`` over ``ops/mm``'s ``ref_mm``. A binding
    that declared ``bf16->fp32`` under the ``boundary_out_dtype`` key was describing the interior
    under the boundary's name.

``logprobs.log_softmax``
    the tempered fp32 log-softmax, then a gather of the target column. Same input logits (bitwise
    forward) plus the same ops gives bitwise rollout==train logprobs. The temperature divide is
    ``ops/logprobs/temperature.py``'s, which is the ENGINES' divide -- shared with the trainer
    callable and with the vLLM wrapper so the three cannot part.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..binding import ReferenceBinding
from ..mm.reference import ref_mm
from .temperature import temperature_divide

if TYPE_CHECKING:  # the plan is DUCK-TYPED at runtime -- ops/reference.py imports this module, never the reverse
    from ..reference import ReferencePlan


def ref_head(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return ref_mm(h, w)


def ref_log_softmax(logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float):
    lp = torch.log_softmax(temperature_divide(logits_fp32, temperature), dim=-1)
    if targets is None:
        return lp
    return lp.gather(-1, targets[:, None].long())[:, 0]


def ref_lm_head_slice(h):
    return h


def bindings(plan: "ReferencePlan") -> dict[str, ReferenceBinding]:
    """This family's contribution to ``ops/reference.py::reference_table``."""
    del plan
    return {
        "logprobs.lm_head_slice": ReferenceBinding(ref_lm_head_slice, "ref.identity"),
        "logprobs.head": ReferenceBinding(ref_head, "ref.head_bf16"),
        "logprobs.log_softmax": ReferenceBinding(ref_log_softmax, "ref.log_softmax"),
    }


__all__ = [
    "bindings",
    "ref_head",
    "ref_lm_head_slice",
    "ref_log_softmax",
]
