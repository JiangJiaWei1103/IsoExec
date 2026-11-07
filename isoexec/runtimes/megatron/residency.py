"""Give a colocated trainer's driver-held local memory back when the trainer offloads.

``isoexec.core.local_memory.install_autotune_guard`` removes the common trigger (autotune sweeps
launching spilling candidates). A kernel whose *selected* config needs a large per-thread stack
still raises the context's local-memory reservation for the rest of the process, and a colocated
engine then runs its generation phase beside it. ``install`` wraps the worker's
``strategy.offload_to_cpu`` so each offload also lowers the stack limit to what it was when the
model was built; the next launch that needs more grows it again by itself.
"""

from __future__ import annotations

import functools
from typing import Any

from isoexec.core.local_memory import release_local_memory, stack_limit


def install(worker: Any) -> None:
    """Release driver-held local memory after every ``worker.strategy.offload_to_cpu``. Idempotent."""
    strategy = worker.strategy
    if getattr(strategy, "_isoexec_local_memory_release", False):
        return
    try:
        baseline = stack_limit()
    except (RuntimeError, OSError) as exc:
        print(f"[ISOEXEC-LMEM] offload release NOT installed: {exc}", flush=True)
        return
    offload = strategy.offload_to_cpu

    @functools.wraps(offload)
    def offload_to_cpu(*args: Any, **kwargs: Any) -> Any:
        result = offload(*args, **kwargs)
        release_local_memory(baseline, reason="after trainer offload")
        return result

    strategy.offload_to_cpu = offload_to_cpu
    strategy._isoexec_local_memory_release = True


__all__ = ["install"]
