"""The cpr GDN boundary-resync driver for SGLang (design 04 section 3.2 decision 5; M7-S1 part 3).

``CprGDN.decode`` closes a chunk by re-running the state pass over the C tokens it just buffered, and
in its self-contained form it decides WHETHER to do that by reading the crossing mask back to the
host::

    crossed = (rows > 0) & (self.pos[rows] % C == 0)
    if bool(crossed.any().item()):            # <- a device sync, inside decode
        self._resync(rows[crossed].tolist())

``.item()`` cannot be recorded into a CUDA graph, so that branch is what makes a hybrid decode
uncapturable --- not the attention backend, which is shape-static throughout. The escape is the one
the vLLM host already takes (``runtimes/vllm/gdn_engine_patch.install_cpr_lazy_driver``): set
``lazy_resync`` and move the decision to a PRE-FORWARD host hook that knows, from the scheduler's own
batch facts and without touching the device, exactly which rows are sitting on a boundary. Decode then
becomes pure device work and captures; the resync runs between replays.

**Where the two drivers differ, and why this one is ~60 lines and vLLM's is ~200.** vLLM's driver has
to *reconstruct* the state slot of each request: the slot is a KV block id read out of a block table
whose layout depends on the mamba alignment mode, and the request-to-slot mapping changes under
preemption, resumption and same-id reissue, so most of that file is lifecycle bookkeeping
(``_slot_ids``, ``_sync_slot_lifecycle``, the LRU-ownership latch). SGLang hands the slot over
directly: ``ForwardBatch.req_pool_indices`` IS the state slot id, it is stable for the life of a
request, and it is bounded by ``req_to_token_pool.size``, which the host already refuses to exceed
(``wrapper.on_step_begin``). What is left is arithmetic:

* tokens consumed BEFORE this step --- ``seq_lens - 1`` on a decode step (SGLang increments
  ``seq_lens`` in ``prepare_for_decode``, before the forward), and the cached prefix on an extend
  step, which is 0 for every config that has GDN rows because prefix reuse is refused for them;
* a boundary is a row with ``nct > 0 and nct % C == 0``;
* ``layer_batched_resync`` dedups on ``(row, pos)`` through each layer's ``_entry_pos``, so a
  boundary a prefill already serviced as its last act is a no-op here.

Both numbers come off the CPU mirrors SGLang maintains (``seq_lens_cpu``, and the slot ids
``StepFacts`` already reads), so servicing a step adds no device sync of its own.

**Why the resync is issued PER LAYER rather than stacked.** ``layer_batched_resync`` can fold every
layer's rows into one state-pass call, and the vLLM driver uses it that way. Called with a single
layer it degenerates to exactly the tensors, the ``cu_seqlens`` grid and the entry-state read that the
eager ``CprGDN._resync`` builds for that layer, so a per-layer loop is bitwise-identical to the
capture-off path BY CONSTRUCTION rather than by measurement. The cost is L launches instead of 1, and
only on the steps where a boundary actually closes --- one step in C per request --- which is ~0.05
launches per decode step at C=64 with three GDN rows. That is the cheaper side of the trade.

**Lifecycle: this driver never releases a row, and does not need to.** ``_driver_managed`` forbids the
pool from LRU-evicting a mapped row, which matters under capture for a reason that has nothing to do
with fairness: the LRU stamp (``last_used``) is written by a captured kernel with the CAPTURE-TIME
value of the host-side clock, so under replay it freezes, and an eviction decided on frozen stamps
could hand a live request's row to another request. Forbidding eviction is sound here because the pool
has ``capacity + 1`` rows (row 0 is the null sink) for at most ``req_to_token_pool.size <= capacity``
distinct slot ids: every slot can hold a row for the life of the engine and the free list can never
run dry. A slot reused by a NEW request is not a hazard either --- SGLang refuses chunked prefill and
prefix reuse for a config with GDN rows, so every prefill row is a fresh one and ``CprGDN.prefill``
zeroes its scan state, entry state and position before it runs.
"""

from __future__ import annotations

import logging

from ..vllm.bindings import BindingError
from .bindings import StepFacts

logger = logging.getLogger(__name__)


class CprBoundaryDriver:
    """Fires the cpr chunk-boundary resyncs a step's batch has pending, before the forward."""

    def __init__(self, state_layers: list, *, stacked: bool = False) -> None:
        if not state_layers:
            raise BindingError("the cpr boundary driver needs at least one GDN state layer")
        chunks = {int(st.chunk_size) for st in state_layers}
        if len(chunks) != 1:
            raise BindingError(f"the GDN rows disagree about the cpr chunk size: {sorted(chunks)}")
        self.state_layers = list(state_layers)
        self.chunk_size = chunks.pop()
        self.stacked = bool(stacked)
        self.stats = {"steps": 0, "boundary_steps": 0, "rows": 0}
        for st in self.state_layers:
            pool = st.pool()
            pool.lazy_resync = True
            # Latch scheduler-owned lifetime: from here on the pool may not LRU-evict a mapped row.
            pool._driver_managed = True

    # -- the arithmetic, host-only ---------------------------------------------------------------------
    def tokens_before_step(self, facts: StepFacts) -> tuple[int, ...]:
        """Tokens each request had consumed BEFORE this step, from the CPU mirrors only.

        Decode: ``seq_lens`` already counts this step's token (SGLang adds it in
        ``ScheduleBatch.prepare_for_decode``, before the forward is built), so it is ``seq_lens - 1``.
        Extend: the cached prefix, which ``step_facts`` has already refused to be non-zero for any
        config with GDN rows -- it is read rather than assumed so that admitting prefix reuse later is
        a change in one place.
        """
        if facts.mode == "decode":
            return tuple(int(s) - 1 for s in facts.seq_lens_cpu)
        return tuple(int(p) for p in (facts.extend_prefix_lens_cpu or tuple([0] * facts.batch_size)))

    def pending(self, facts: StepFacts) -> list[tuple[int, int]]:
        """``[(slot, position)]`` for the rows sitting exactly on a chunk boundary."""
        C = self.chunk_size
        slots = facts.req_pool_indices_cpu
        nct = self.tokens_before_step(facts)
        if len(slots) != len(nct):
            raise BindingError(f"{len(slots)} request slots but {len(nct)} lengths in one step")
        return [(int(s), int(n)) for s, n in zip(slots, nct) if n > 0 and n % C == 0]

    # -- the service call ------------------------------------------------------------------------------
    def service(self, facts: StepFacts) -> int:
        """Run the pending resyncs. Returns the number of (layer, row) resyncs issued.

        Never fails soft: a missed boundary moves logprobs silently, so an exception here aborts the
        step rather than letting the forward run against a state that was not brought forward.
        """
        from ...ops.gdn_sm90.gdn_cpr_state import layer_batched_resync

        self.stats["steps"] += 1
        pairs = self.pending(facts)
        if not pairs:
            return 0
        pools = [st.pool_with_live_weights() for st in self.state_layers]
        rows = 0
        if self.stacked:
            rows = layer_batched_resync(pools, pairs) * len(pools)
        else:
            for pool in pools:
                rows += layer_batched_resync([pool], pairs)
        if rows:
            if not self.stats["boundary_steps"]:
                # One line the first time a boundary actually closes. Without it a green gate cannot
                # tell "the driver serviced every boundary" from "no boundary ever came up", and the
                # second is the shape a capture claim quietly passes in.
                print(
                    f"[ISOEXEC-ISOEXEC-SGLANG] cpr boundary resync (first): {len(pairs)} row(s) "
                    f"{pairs} x {len(pools)} layer(s) at C={self.chunk_size}",
                    flush=True,
                )
            self.stats["boundary_steps"] += 1
            self.stats["rows"] += rows
        return rows

    def describe(self) -> dict:
        return {
            "layers": len(self.state_layers),
            "chunk_size": self.chunk_size,
            "stacked": self.stacked,
            "lazy_resync": all(st.pool().lazy_resync for st in self.state_layers),
            "driver_managed": all(st.pool()._driver_managed for st in self.state_layers),
            **dict(self.stats),
        }


__all__ = ["CprBoundaryDriver"]
