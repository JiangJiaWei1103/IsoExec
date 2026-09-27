"""Route a checkpoint to the canonical model package shared by trainer and engine.

The trainer constructs its meta model here. Engines route the same checkpoint
through isoexec.models.component_folder_for. Model selection is determined by
checkpoint architecture, not a SkyRL deployment field. This module imports no
runtime at module scope, so launcher imports do not initialize kernels or CUDA.
"""

from __future__ import annotations



def resolve(model_path: str) -> str:
    """The importable model folder this checkpoint's trainer and engine both build from."""
    from isoexec.models import component_folder_for, raw_config_for

    return component_folder_for(raw_config_for(model_path))


def build(model_path: str):
    """The UNPLACED, meta-constructed ``isoexec.nn`` model ``api.build(component_model=)`` takes.

    Built through :func:`isoexec.models.component_model_for` -- the ONE call a host with a checkpoint
    DIRECTORY makes of a model folder -- so a folder that reads a checkpoint field differently from
    the carrier importer reads it the same way on both sides of the run or not at all. What differs
    between the two sides is only where the raw config comes from: vLLM has already read one, and a
    trainer launcher has the directory instead.

    MUST be called after ``install_trainer_kernels``: half of what that install does is set the
    production flag set the fla shim and the GDN kernels read at IMPORT time, and constructing a
    folder's model imports them.
    """
    from isoexec.models import component_model_for

    return component_model_for(model_path)


def attested_ops(placed) -> dict[str, dict[str, str]]:
    """Report implementation IDs by component site and operation.

    Derived from the same bindings as execution validation. Keeping the site
    preserves different implementations of one operation in the same model.
    This diagnostic report omits numerical settings; the execution digest is
    the complete identity compared with peers.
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
