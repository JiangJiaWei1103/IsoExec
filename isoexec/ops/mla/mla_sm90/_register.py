"""Registry declaration for the SM90 deterministic absorbed-MLA impl (declarations only).

``attention.core.mla`` already exists (``ops/attention/_register.py``: ``fa3_absorbed_ns1``). This
module adds ONE impl to that op and claims nothing about the other one:

* no ``twin_class``: the SEG-tree program is a different rounding schedule from FA3 ``num_splits=1``
  (and from stock FlashMLA, whose split count follows batch occupancy). It is a class of one.
* pins, i.e. the host decisions that change bits:
  - ``seg_tokens``: ``PER_MODEL``. The generated-role segment size is a deployment table over
    (h_q per rank, max context), a multiple of 128 (candidates 256/512/1024), compared by digest.
  - ``kv_dtype``: ``bf16``. The cache format the kernel reads.
  - ``page_size``: ``64``. The page equals the KV tile, anchored at key 0.
  There is deliberately no ``num_splits`` pin: split/grid/SM-part choices are execution and are
  proved free by the override relations of the battery.

The rounding schedule (documentary; identity enters through ``version``): FlashMLA SM90 worker
arithmetic per 64-token tile (576-wide QK GEMM, masked scores replaced before the max, 4-lane
butterfly max, ``exp2f`` rescale, bf16 ``P``, float32 ``rO``/``rL``); ONE program for every row, with no
row roles (DESIGN.md "One program for every row"): SEG segments anchored at key 0 merged by the canonical
balanced tree with full-precision float32 partials, a function only of (logical position, KV bits,
deployment constants); one bf16 rounding at the root with FlashMLA's
``L == 0 || NaN -> 1`` policy; one compiler profile (``--fmad=false --ftz=false``, no fast-math) for
every kernel of the op. The backward (FA3 varlen backward on the per-head basis) is numerical only.

Hazards the battery EXERCISES (``tests/README.md`` maps each to its test and witness):

* ``nonfinite_unused_pages``: NaN/inf beyond ``seqused_k`` (page tail, table padding, unreferenced
  pages) must not reach arithmetic.
* ``logprob_contract``: a token's row is bitwise identical in decode, MTP verify (s_q 2/4), full
  prefill, chunked prefill (splits at SEG and SEG+-1), a later turn's longer prefill, and the trainer
  op, for rows up to at least 8 segments.
* ``seg_boundary_lengths``: borders at SEG-1/SEG/SEG+1 and multiples of 64/128, length 1.
* ``phase_dependent_program``: the retired role split (unsplit prompt rows, segmented generated
  rows) is detected failing the multi-turn layout (sensitivity witness).
* ``null_lane_and_empty_batch``: T = 0, zero-KV padded rows, vLLM profiling shapes.
* ``occupancy_split_nondeterminism``: the suite detects stock FlashMLA / FA3 ``num_splits=0``
  failing the same relations (sensitivity witness).
* ``bf16_probability_cast``: forward accuracy is bounded by the lossy bf16 ``P``; tolerances are
  measured, not assumed.

Registration order: call after the attention family registered ``attention.core.mla``. Standalone
(a fresh ``Registry`` without the attention family) the op is created here.
"""

from __future__ import annotations

from ....core.registry import PER_MODEL, ImplSpec, OneOf, OpSpec

OP = "attention.core.mla"
IMPL_ID = "sm90_absorbed_segtree"
VERSION = 1  # the role-free program; the role-split draft was never registered in a digest
PINS = {"seg_tokens": PER_MODEL, "kv_dtype": OneOf("bf16"), "page_size": 64}

HAZARDS = (
    "nonfinite_unused_pages",
    "logprob_contract",
    "seg_boundary_lengths",
    "phase_dependent_program",
    "null_lane_and_empty_batch",
    "occupancy_split_nondeterminism",
    "bf16_probability_cast",
)


def register(reg) -> None:
    op = reg.get_op(OP) if reg.has_op(OP) else reg.register_op(OpSpec(name=OP))
    op.add_impl(ImplSpec(impl_id=IMPL_ID, version=VERSION, supported_archs=frozenset({"sm90"}), pins=dict(PINS)))
