"""vLLM's Triton `causal_conv1d`, vendored. This is `conv.short`.

WHY (kernel-ownership.md 1): the varlen `causal_conv1d_fn` and the in-place window slide
`causal_conv1d_update` are two DISTINCT kernels that the contract requires to agree bitwise across
prefill and decode -- `ops/gdn/_register.py` records them as separate impls of one op for exactly
that reason. They determine a pinned schedule (test 1: yes), and their upstream is
`vllm.model_executor.layers.mamba.ops.causal_conv1d`, an internal engine module with no
API-stability contract (test 2: no). So: vendor.

The copy is `header + rewrite(upstream)` under the rules in PROVENANCE.json; see
`ops/gdn/vendored_fla/_provenance.py` for the checker and the re-diff. Do not edit the kernel.
"""

from .causal_conv1d import causal_conv1d_fn, causal_conv1d_update

__all__ = ["causal_conv1d_fn", "causal_conv1d_update"]
