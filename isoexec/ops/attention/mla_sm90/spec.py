"""The SM90 deterministic absorbed-MLA kernel's constants and hazard list.

This module declares no ``ImplSpec``: ``attention.core.mla:sm90_absorbed_segtree`` is declared in
``ops/attention/spec.py`` with the rest of the family, because a declaration sitting beside the
kernel and reached by no family is one no registry lists.
``ops/attention/resolve.core_mla_impl`` selects it and ``mla_trainer.mla_core_segtree`` is the
execution behind it. What stays here is the kernel's own numbers:

* :data:`PAGE`, the KV tile, anchored at key 0. Not a capacity knob: a segment is anchored at key 0
  and merged by the balanced tree in page-sized tiles, so the page IS the KV tile the QK GEMM
  consumes, and changing it changes the reduction tree.
* :data:`HAZARDS`, which ``tests/README.md`` maps to its tests and witnesses.

Split/grid/SM-part choices are execution and are proved free by the battery's override relations.

The rounding schedule (documentary; identity enters through ``version``): FlashMLA SM90 worker
arithmetic per 64-token tile (576-wide QK GEMM, masked scores replaced before the max, 4-lane
butterfly max, ``exp2f`` rescale, bf16 ``P``, float32 ``rO``/``rL``); ONE program for every row,
with no row roles (DESIGN.md "One program for every row"): SEG segments anchored at key 0 merged by
the canonical balanced tree with full-precision float32 partials, a function only of (logical
position, KV bits, deployment constants); one bf16 rounding at the root with FlashMLA's
``L == 0 || NaN -> 1`` policy; one compiler profile (``--fmad=false --ftz=false``, no fast-math) for
every kernel of the op. The backward (FA3 varlen backward on the per-head basis) is numerical only.

What each declared hazard means (``tests/README.md`` maps each to its test and witness):

* ``nonfinite_unused_pages``: NaN/inf beyond ``seqused_k`` must not reach arithmetic.
* ``logprob_contract``: a token's row is bitwise identical in decode, MTP verify, full prefill,
  chunked prefill (splits at SEG and SEG+-1), a later turn's longer prefill, and the trainer op.
* ``seg_boundary_lengths``: borders at SEG-1/SEG/SEG+1 and multiples of 64/128, length 1.
* ``phase_dependent_program``: the retired role split is detected failing the multi-turn layout
  (sensitivity witness).
* ``null_lane_and_empty_batch``: T = 0, zero-KV padded rows, vLLM profiling shapes.
* ``occupancy_split_nondeterminism``: stock FlashMLA / FA3 ``num_splits=0`` is detected failing the
  same relations (sensitivity witness).
* ``bf16_probability_cast``: forward accuracy is bounded by the lossy bf16 ``P``; tolerances are
  measured, not assumed.

Nothing here imports a kernel: reading op metadata must not build or load the extension.
"""

from __future__ import annotations

#: KV tile == page. The CUDA side states the same number as ``PAGE_BLOCK_SIZE`` in
#: ``csrc/fwd/config.h``; the two must agree, and a change to either is a recipe version bump.
PAGE = 64

HAZARDS = (
    "nonfinite_unused_pages",
    "logprob_contract",
    "seg_boundary_lengths",
    "phase_dependent_program",
    "null_lane_and_empty_batch",
    "occupancy_split_nondeterminism",
    "bf16_probability_cast",
)
