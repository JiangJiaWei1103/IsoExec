"""Session-wide collection behaviour. Small on purpose: this file is read before everything else.

Its only job is to make an UNRUN GPU battery impossible to scroll past. Roughly two dozen batteries
are separate processes rather than pytest modules (see ``isoexec/checks/tests/test_gpu_batteries.py``
for why they must be), and on a CPU box each one skips. A skip line in pytest's dot output is
indistinguishable from a pass, and that mistake has already been made twice in this tree -- so the
skips are collected and reprinted at the end under a heading that says what went unwitnessed, on
every run, without needing ``-rs``.

Setting ``ISOEXEC_GPU_BATTERIES=required`` makes those skips hard failures instead; a GPU CI lane
should set it.
"""

from __future__ import annotations

_UNWITNESSED: list[tuple[str, str]] = []
_MARKER = "UNWITNESSED: "


def pytest_runtest_logreport(report):
    """Remember every skip whose reason names an unwitnessed claim."""
    if report.skipped and isinstance(getattr(report, "longrepr", None), tuple):
        reason = report.longrepr[2]
        if _MARKER in reason:
            _UNWITNESSED.append((report.nodeid, reason.split(_MARKER, 1)[1].strip()))


def pytest_terminal_summary(terminalreporter):
    if not _UNWITNESSED:
        return
    terminalreporter.write_sep("=", f"{len(_UNWITNESSED)} GPU BATTERIES DID NOT RUN", yellow=True, bold=True)
    terminalreporter.write_line(
        "These claims were NOT checked by this run. A skip is not a pass. "
        "Set ISOEXEC_GPU_BATTERIES=required to make each one a failure instead."
    )
    for nodeid, claim in _UNWITNESSED:
        terminalreporter.write_line(f"  {nodeid.split('::')[-1]}")
        terminalreporter.write_line(f"      {claim}")
