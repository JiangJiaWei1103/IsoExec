"""The eager host (design 04 section 5, round-4 D5): TP=1, no capture, no state pools.

``api.build(host="eager")`` runs the ONE shard transform at the trivial placement
over the meta-constructed unified model -- materialize, then load the HF safetensors through the
dialect map and the packing recipes -- with an ``OpTable`` bound to the EXACT kernels the production
Megatron trainer runs (``host.trainer_op_table``). Importing this package has no side effects; ``install_trainer_kernels``
is the explicit entry point that performs the process-wide installs.
"""

from .host import (
    TRAINER_ENV,
    install_trainer_kernels,
    trainer_op_table,
)

__all__ = [
    "TRAINER_ENV",
    "install_trainer_kernels",
    "trainer_op_table",
]
