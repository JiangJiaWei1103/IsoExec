"""The norm-convention guard the kinds share (design 02 section 6: ``norms.rms.*`` stage-level ids,
``norms.qk``, ``norms.gated_out``; a convention is an IMPL ID, never a runtime flag). No math."""

from __future__ import annotations

from isoexec.tests.incumbent.bindings import OpTable


def check_convention(table: OpTable, op_id: str, kind: str) -> None:
    """Refuse at construction when the binding of ``op_id`` declares a norm convention (its
    ``convention`` pin) other than the model's ``kind``.

    A convention mismatch -- ``rms`` weights read by an ``rms_zero_centered`` kernel or the reverse
    -- is the +-1 checkpoint-mapping bug class: it produces plausible numbers, so it has to refuse
    here rather than diverge at step 300. An unbound or pinless op declares nothing and passes.
    """
    if op_id not in table:
        return
    pins = table[op_id].pins
    declared = pins.get("convention") if pins else None
    if declared is not None and declared != kind:
        raise ValueError(f"{op_id}: binding convention {declared!r} != model convention {kind!r}")


__all__ = ["check_convention"]
