"""Service CPR chunk boundaries before SGLang forwards so decode can be captured without
device-to-host synchronization. Request-pool indices identify stable state slots, and resync
uses live weights one layer at a time.
"""

from __future__ import annotations

import logging

from isoexec.runtimes.engine_ops import BindingError
from isoexec.runtimes.sglang.bindings import StepFacts

logger = logging.getLogger(__name__)


class CprBoundaryDriver:
    """Service nonzero chunk-boundary positions before forward using CPU step facts. Per-layer
    resync preserves the eager state-pass shape and deduplicates already-serviced positions.

    Driver-managed pools disable LRU eviction because captured last-used timestamps are stale on
    replay. Capacity covers every stable request slot plus null row zero; fresh prefill resets
    reused slots, so no explicit release is needed.
    """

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

    def tokens_before_step(self, facts: StepFacts) -> tuple[int, ...]:
        """Read consumed-token counts from CPU mirrors: seq_lens - 1 for decode and cached-prefix
        length for extend. GDN extension currently requires a zero cached prefix.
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

    def service(self, facts: StepFacts) -> int:
        """Run the pending resyncs. Returns the number of (layer, row) resyncs issued.

        Never fails soft: a missed boundary moves logprobs silently, so an exception here aborts the
        step rather than letting the forward run against a state that was not brought forward.
        """
        from isoexec.ops.gdn import layer_batched_resync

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
