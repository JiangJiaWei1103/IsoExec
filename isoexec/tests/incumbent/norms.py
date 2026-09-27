"""The norm-convention guard the kinds share (design 02 section 6: ``norms.rms.*`` stage-level ids,
``norms.qk``, ``norms.gated_out``; a convention is an IMPL ID, never a runtime flag). No math."""

from __future__ import annotations

from isoexec.tests.incumbent.bindings import OpTable


def check_convention(table: OpTable, op_id: str, kind: str) -> None:
    """Reject a declared norm convention that differs from the model’s checkpoint convention.
    Unbound or unpinned entries impose no convention.
    """
    if op_id not in table:
        return
    pins = table[op_id].pins
    declared = pins.get("convention") if pins else None
    if declared is not None and declared != kind:
        raise ValueError(f"{op_id}: binding convention {declared!r} != model convention {kind!r}")


__all__ = ["check_convention"]
