"""Which scoring kernel serves a ``logprobs.*`` op id on the live arch.

Three stages, and only one of them has an arch seam.

``logprobs.head`` is one GEMM: the ``mm`` region at the vocabulary projection, widened to fp32 at
the boundary the sampled-logprob contract begins at. The family declares no kernel of its own for it
-- the trainer binds this callable and each engine binds its own -- so there is nothing to select
and the impl id is the family's ``eager``.

``logprobs.lm_head_slice`` is the IDENTITY on a trainer, because every row is scored. It is an impl
id rather than an absence: the engine half of the same stage SELECTS rows (``sampled_rows``, the
other member of the ``logprobs.row_select`` twin class), and which rows arrived is exactly what the
two sides compare. A stage that reported nothing would compare equal to nothing.

``logprobs.log_softmax`` is the seam. The callable is the same either way -- it hands the selected
provider its own eager reference and REFUSES a decline rather than falling back to bits nobody
compared -- and what the arch changes is which recipe serves inside it, which is why
``logprobs_sm90/integration.bind`` retags the id and leaves ``b.fn`` alone. This resolver does the
same thing from the other side: it names the callable and reads the id off the selected package.

The vocab-parallel group is NOT a fact here. It is a host handle a component never creates, so
``nn/head.py`` hands it over as a keyword seam through ``_seams.bind_seam`` after the resolution --
recorded on the resolution as a seam name, which is what tells a reader of the identity report that
this rank's normalizer is vocab-parallel.
"""

from __future__ import annotations

from typing import Any

from .._resolve import integration, kernel_package, provider_of, refuse, resolution

#: The two stages this family states with no arch seam behind them, and their declared impl ids.
HEAD_IMPL = "eager"
SLICE_IMPL = "identity"


def resolve(op: str, *, site: str, **unused: Any):
    """The head GEMM, the row selection, or the log-softmax, on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="the scoring stages take no caller-supplied fact; the TP group is a seam, not an input.")

    if op == "logprobs.head":
        from .eager import head_bf16

        return resolution(op, HEAD_IMPL, head_bf16, provider="ops.logprobs", site=site)

    if op == "logprobs.lm_head_slice":
        from .eager import lm_head_slice_identity

        return resolution(op, SLICE_IMPL, lm_head_slice_identity, provider="ops.logprobs", site=site)

    if op == "logprobs.log_softmax":
        package = kernel_package("logprobs", op=op, site=site)
        integ = integration(package)
        from .eager import log_softmax_rowinv

        return resolution(op, integ.IMPL, log_softmax_rowinv, provider=provider_of(package), site=site)

    raise refuse(op, site=site, asked={},
                 on_offer=("logprobs.head", "logprobs.lm_head_slice", "logprobs.log_softmax"),
                 why="the logprobs family states these op ids and no others.")


__all__ = ["HEAD_IMPL", "SLICE_IMPL", "resolve"]
