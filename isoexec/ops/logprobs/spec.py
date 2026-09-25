"""Architecture-neutral declarations for the logprobs family: the selected package's flat ``IMPLS``.

Reading ``IMPLS`` is what resolves the seam's architecture, and it is deferred to that read;
``_dispatch.family_impls``, which installs this module's ``__getattr__``, says why.

The output head's dtype boundary sits here as plain module constants. ``logprobs.head`` is one GEMM,
and its three facts are properties of that GEMM rather than choices: the operands are bf16, the region
is the process-global batch-invariant ``mm`` (so the head's rounding is the same kernel the rest of
the model uses), and the boundary widens to fp32 before the log-softmax, which is where the
sampled-logprob contract begins.

NOTHING READS THESE THREE. The head has no kernel of its own -- the trainer binds ``eager.head_bf16``,
which is one call to ``ops/mm/trainer.mm_trainer`` and so IS the ``mm`` region, and each engine binds
its own GEMM -- so there is no single implementation to point a reader at, and these are the family's
written statement of what any such binding has to be. They are words, not a check: no host and no
declaration imports them, so changing a value here changes no behaviour and refuses nothing. What
catches a host that binds a DIFFERENT head is the execution digest comparing the two bound tables,
which compares impl ids; a host that keeps the id and narrows the boundary is invisible to it, and to
these constants too. Reading them resolves no architecture: they are real module attributes, so the
lazy ``__getattr__`` never sees them.
"""

from typing import TYPE_CHECKING

from .._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    from ...core.registry import ImplSpec

    IMPLS: tuple[ImplSpec, ...]

#: The head GEMM's operand dtype and the region it runs in.
HEAD_GEMM_DTYPE = "bf16"
HEAD_GEMM_REGION = "mm"

#: The widening at the head's output, before the log-softmax row.
HEAD_BOUNDARY_OUT_DTYPE = "fp32"

__all__ = ("HEAD_BOUNDARY_OUT_DTYPE", "HEAD_GEMM_DTYPE", "HEAD_GEMM_REGION", "IMPLS")


__getattr__ = family_impls(__name__, "logprobs")
