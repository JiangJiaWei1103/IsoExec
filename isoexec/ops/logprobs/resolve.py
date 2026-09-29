"""Resolve the head, row-selection and log-softmax stages, with architecture selection only for log-softmax.
The head widens bf16 GEMM output to fp32; the trainer row stage is identity and vocabulary groups arrive as host handles."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import integration, kernel_package, provider_of, refuse, resolution

#: The two stages this family states with no arch seam behind them, and their declared impl ids.
HEAD_IMPL = "eager"
SLICE_IMPL = "identity"


def resolve(op: str, *, site: str, **unused: Any):
    """The head GEMM, the row selection, or the log-softmax, on the live arch."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="the scoring stages take no caller-supplied fact; the TP group is a seam, not an input.")

    if op == "logprobs.head":
        from isoexec.ops.logprobs.eager import head_bf16

        return resolution(op, HEAD_IMPL, head_bf16, provider="ops.logprobs", site=site)

    if op == "logprobs.lm_head_slice":
        from isoexec.ops.logprobs.eager import lm_head_slice_identity

        return resolution(op, SLICE_IMPL, lm_head_slice_identity, provider="ops.logprobs", site=site)

    if op == "logprobs.log_softmax":
        package = kernel_package("logprobs", op=op, site=site)
        integ = integration(package)
        from isoexec.ops.logprobs.eager import log_softmax_rowinv

        return resolution(op, integ.IMPL, log_softmax_rowinv, provider=provider_of(package), site=site)

    raise refuse(op, site=site, asked={},
                 on_offer=("logprobs.head", "logprobs.lm_head_slice", "logprobs.log_softmax"),
                 why="the logprobs family states these op ids and no others.")


__all__ = ["HEAD_IMPL", "SLICE_IMPL", "resolve"]
