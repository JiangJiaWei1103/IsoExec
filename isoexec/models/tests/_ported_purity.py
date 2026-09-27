"""PROOF 4 (L0, CPU): building a ported model on meta imports no kernel, initializes no CUDA, and
triggers no arch selection -- the driver, shared by the five folders that owe the proof.

This is what makes a model folder usable from the places a model has to be buildable from: a vLLM
general plugin, which runs in every worker process BEFORE vLLM has chosen the worker's device (a
CUDA context created there breaks the forked worker outright), and pre-instance cache planning,
which asks a model's geometry before any instance exists.

It runs in a SUBPROCESS because ``sys.modules`` in the test session is already full of everything
the probe is looking for. The assertion is the STRONG form -- ``isoexec.ops`` is not imported AT
ALL, and neither is ``isoexec.core.arch`` -- because the weak form ("``_dispatch`` imported but
``selected`` never called") would pass on a folder that imported a kernel package's module table
for its side effects.

The placement probe is the contrast that gives the first one meaning: ``apply_placement`` is where
arch selection happens, and after it the arch probe IS in ``sys.modules``. A model whose
construction were impure would show nothing new at that line.

A folder supplies four module-level names and imports whichever cases it owes:

``BUILD_PROBE``
    The real model built on meta, from :func:`build_probe`.
``IMPORT_PROBE``
    The package imported and nothing else, from :func:`import_probe`.
``PLACEMENT_PROBE``
    A model built and then placed, usually from :func:`placement_probe`.
``PLACEMENT_EXPECT``
    The lines that probe must print. The PLACED count is asserted because the walk's failure mode
    is SKIPPING a component, which every other assertion here would pass over -- so the number is
    per model, and it belongs beside the model that has it.
"""

from __future__ import annotations

import os
import subprocess
import sys

#: What "no runtime was imported" is measured against.
RUNTIME_ROOTS = ("vllm", "megatron", "sglang")

_REPORT = """
print("OPS:" + ",".join(sorted(m for m in sys.modules if m.split(".")[:2] == ["isoexec", "ops"])))
print("ARCH:" + ",".join(sorted(m for m in sys.modules if m in ("isoexec.core.arch", "isoexec.ops._dispatch"))))
print("RUNTIMES:" + ",".join(sorted({m.split(".", 1)[0] for m in sys.modules} & set(__ROOTS__))))
print("CUDA_INIT:" + str(torch.cuda.is_initialized()))
""".replace("__ROOTS__", repr(RUNTIME_ROOTS))

_BUILD_TAIL = """
assert {p.device.type for p in model.parameters()} == {"meta"}
assert torch.empty(0).device.type == "cpu"           # the default device was not moved
"""

_PLACE_TAIL = """
print("BEFORE:" + str(any(m.split(".")[:2] == ["isoexec", "ops"] for m in sys.modules)))
one = Axis(1, 0, None)
p = Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
from isoexec.ops.table import OpTable
print("PLACED:" + str(len(place(model, p, op_table=OpTable(mode="reference")))))
print("AFTER:" + str("isoexec.core.arch" in sys.modules))
"""


def build_probe(body: str) -> str:
    """A build probe: ``body`` imports this folder's names and leaves the model in ``model``.

    ``body`` also asserts the geometry it is entitled to -- the row count, the widths, the one
    config value that is this checkpoint's delta -- because a probe that only counted parameters
    would pass on a model that had silently become a different one with the same tensor count.
    """
    return "import json, sys\nimport torch\n" + body + _BUILD_TAIL + _REPORT


def import_probe(package: str) -> str:
    """An import probe: the package imported, nothing constructed, no device touched."""
    return (
        "import sys\n"
        f"import {package}  # noqa: F401\n"
        'print("OPS:" + ",".join(sorted(m for m in sys.modules if m.split(".")[:2] == ["isoexec", "ops"])))\n'
        'print("TORCH_CUDA:" + str(__import__("torch").cuda.is_initialized()))\n'
    )


def placement_probe(body: str) -> str:
    """A placement probe: ``body`` leaves an UNPLACED model in ``model``, then the walk runs.

    ``body`` must build WITHOUT the folder's ``_fixtures``: that module imports the reference
    table, which lives under ``isoexec.ops``, so a probe that entered through it would report the
    fixture's import as the model's and the BEFORE line would be vacuous.
    """
    return (
        "import sys\nfrom isoexec.nn import place\nfrom isoexec.schema import Axis, Placement\n" + body + _PLACE_TAIL
    )


def run(probe: str, *, hide_accelerators: bool = False) -> list[str]:
    """Run ``probe`` in a clean interpreter and return its stdout lines.

    ``hide_accelerators`` is the SUBPROCESS form of the arch pin ``conftest.py`` applies in
    process. ``CUDA_VISIBLE_DEVICES=""`` makes ``core/arch.detect_arch`` resolve
    ``NON_ACCELERATOR_ARCH`` -- the exact value the fixture monkeypatches ``ops/_dispatch.ARCH`` to
    -- so a probe that PLACES a model resolves the reference composition these proofs are about,
    rather than meeting the nn tier's accelerator refusal on the 8xH100 node.

    It is a second spelling of the pin because monkeypatch cannot cross an exec boundary and this
    probe may not pin it from inside: whether ``isoexec.core.arch`` is in ``sys.modules`` IS what
    the probe measures, so importing that module to set the attribute would make the measurement
    vacuous. Stated at the call site rather than applied to every probe, so that the two that
    assert CONSTRUCTION purity keep running on whatever the host really is.
    """
    env = dict(os.environ)
    if hide_accelerators:
        env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=600, check=False, env=env
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.splitlines()


def test_building_the_real_model_on_meta_is_pure(request):
    lines = run(request.module.BUILD_PROBE)
    assert "OPS:" in lines, lines  # no isoexec.ops module imported at all
    assert "ARCH:" in lines, lines  # and therefore no arch probe and no dispatch table
    assert "RUNTIMES:" in lines, lines
    assert "CUDA_INIT:False" in lines, lines


def test_importing_the_package_constructs_nothing_and_touches_no_device(request):
    lines = run(request.module.IMPORT_PROBE)
    assert "OPS:" in lines, lines
    assert "TORCH_CUDA:False" in lines, lines


def test_arch_selection_happens_at_placement_and_not_before(request):
    """The contrast: construction imports no kernel package, ``apply_placement`` asks the arch."""
    lines = run(request.module.PLACEMENT_PROBE, hide_accelerators=True)
    for want in request.module.PLACEMENT_EXPECT:
        assert want in lines, lines
