"""FSDP2 storage and data parallelism over canonical component execution. Model-parallel sharding
precedes per-layer fully_shard, and weight export explicitly unshards storage; importing the
package has no installation side effects.
"""

from isoexec.runtimes.fsdp2.host import (
    Fsdp2InstallError,
    Fsdp2Output,
    FSDP2UnifiedModel,
    apply_fsdp2,
    broadcast_buffers,
    composition_fingerprint,
    default_run_config,
    placement_from_mesh,
    sequence_context,
    sync_weights,
    unsharded_for_sync,
)

__all__ = [
    "Fsdp2InstallError",
    "Fsdp2Output",
    "FSDP2UnifiedModel",
    "apply_fsdp2",
    "broadcast_buffers",
    "composition_fingerprint",
    "default_run_config",
    "placement_from_mesh",
    "sequence_context",
    "sync_weights",
    "unsharded_for_sync",
]
