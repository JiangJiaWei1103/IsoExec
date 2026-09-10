"""The two vLLM utilities the vendored ``causal_conv1d`` kernels reach for, without vLLM.

* ``vllm.triton_utils`` -- with Triton installed it is ``import triton`` plus
  ``import triton.language as tl``; the remainder is a no-Triton placeholder that cannot run
  these kernels anyway.
* ``vllm.v1.attention.backends.utils.{PAD_SLOT_ID, NULL_BLOCK_ID}`` -- two module-level ``int``
  sentinels, reproduced here as literals. They are part of the KERNEL's calling convention (a
  padded lane carries ``PAD_SLOT_ID``), so they are copied with the kernel and re-diffed with it;
  see PROVENANCE.json.

Deliberately a separate file from ``ops/gdn/vendored_fla/_compat.py``: a vendored tree stands on
its own, and an import edge between the two would make one fork's compat layer a dependency of the
other's kernels.
"""

from __future__ import annotations

import triton
import triton.language as tl

# vllm/v1/attention/backends/utils.py @ commit 6f573f486, lines 45-46. Verified by the re-diff
# test, which reads them back out of the live vLLM when one is importable.
PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0

__all__ = ["tl", "triton", "PAD_SLOT_ID", "NULL_BLOCK_ID"]
