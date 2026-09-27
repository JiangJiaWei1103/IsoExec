"""IsoExec weight-sync lifecycle contract: the sync-path ordering invariants as executable,
observation-only asserts, so a reorder trips a warning instead of silently reintroducing an OOM or
a stale-weights rollout.

NOTHING IN THIS PACKAGE CALLS THEM, and that is not an oversight to fix here. Every one of the four
invariants observes a seam the FRAMEWORK owns and IsoExec does not: the wake/reapply order in
``worker_dispatch.save_weights_for_sampler``, the tag scoping in ``vllm_engine.sleep``, the IPC
drain in ``vllm_worker.load_weights``, and the prefix-cache flush in
``megatron_worker.broadcast_to_inference_engines``. While IsoExec was vendored inside SkyRL those
four call sites existed; the extraction took the checks and left the callers behind. So this is a
contract offered ACROSS the integration boundary -- a framework calls ``mark_wake`` and the four
``check_*`` functions at its own seams -- and not a check IsoExec runs on itself. Treat the absence
of in-tree callers as the boundary, not as dead code: see ``core/flags.ISOEXEC_LIFECYCLE_ASSERTS``.

Importing this package has no side effects (kept empty on purpose)."""
