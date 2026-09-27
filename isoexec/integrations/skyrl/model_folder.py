"""Route trainer checkpoints through the canonical model packages shared with engines. Imports stay
free of runtime and CUDA initialization.
"""

from __future__ import annotations


def resolve(model_path: str) -> str:
    """The importable model folder this checkpoint's trainer and engine both build from."""
    from isoexec.models import component_folder_for, raw_config_for

    return component_folder_for(raw_config_for(model_path))


def build(model_path: str):
    """Build an unplaced meta component model from a checkpoint directory. Call after
    install_trainer_kernels because model imports read production kernel flags.
    """
    from isoexec.models import component_model_for

    return component_model_for(model_path)


def attested_ops(placed) -> dict[str, dict[str, str]]:
    """Report implementation IDs by site and operation. Numerical settings are included in the
    execution digest, not this diagnostic.
    """
    from isoexec.checks.execution import records_from_tree

    sites: dict[str, dict[str, str]] = {}
    for record in records_from_tree(placed):
        sites.setdefault(record.site, {})[record.op] = record.impl
    return sites


__all__ = [
    "attested_ops",
    "build",
    "resolve",
]
