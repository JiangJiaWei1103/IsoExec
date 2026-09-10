"""The FSDP2 host (design 04 section 5; round-4 D4: one host, the torchtitan entry lives inside it).

``api.build(host="fsdp2", placement=...)``: meta build -> ``shard()`` (TP/EP via
pik; the trivial placement at TP=1) -> per-transformer-layer ``fully_shard`` with embed / head / final
norm as separate groups. FSDP2/DTensor is STORAGE + DP only -- it never touches a contracted
reduction. thd packing is native (``positions_fn``); recompute re-enters with ``trainer_recompute``
under ``torch.utils.checkpoint`` with the composition fingerprint asserted on re-entry; backward is the
eager-VJP tier; the weight-sync boundary is an explicit FSDP2 unshard feeding ``sync/weights.py``.

Importing this package has no side effects (A20): ``runtimes.eager.host.install_trainer_kernels`` is the
explicit process-wide install, ``fully_shard`` is applied by the host's build / ``apply_fsdp2``.
The torchtitan packaging (``titan.py``) is import-guarded: torchtitan is an optional extra.
"""

from .host import (
    Fsdp2InstallError,
    Fsdp2Output,
    FSDP2UnifiedModel,
    apply_fsdp2,
    broadcast_buffers,
    composition_fingerprint,
    default_run_config,
    fsdp2_trainer_op_table,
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
    "fsdp2_trainer_op_table",
    "placement_from_mesh",
    "sequence_context",
    "sync_weights",
    "unsharded_for_sync",
]
