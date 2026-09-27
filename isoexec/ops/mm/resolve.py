"""Resolve GEMM identity from the installed provider and pin that object for the execution record.
The first call after an incompatible provider replacement refuses because Triton and cuBLASLt have no general twin claim."""

from __future__ import annotations

from typing import Any

from isoexec.ops._resolve import refuse, resolution


def resolve(op: str, *, site: str, **unused: Any):
    """The installed batch-invariant GEMM, under the impl id read off the installed object."""
    if unused:
        raise refuse(op, site=site, asked=unused, on_offer=(),
                     why="which provider serves mm is not something a caller supplies; it IS the op.")
    if op != "mm":
        raise refuse(op, site=site, asked={}, on_offer=("mm",), why="the mm family states one op id.")
    from isoexec.ops.mm.trainer import mm_trainer, pin_recorded_impl

    return resolution(op, pin_recorded_impl(), mm_trainer, provider="ops.mm", site=site)


__all__ = ["resolve"]
