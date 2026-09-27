"""Subprocess checks for kernel-free meta construction and architecture selection at placement.
Families supply build, import and placement probes plus expected placement output.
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
    """Create a probe whose body builds ``model`` and checks family geometry before reporting
    construction purity.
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
    """Create a probe whose body builds an unplaced ``model`` without importing reference fixtures,
    then runs placement.
    """
    return (
        "import sys\nfrom isoexec.nn import place\nfrom isoexec.schema import Axis, Placement\n" + body + _PLACE_TAIL
    )


def run(probe: str, *, hide_accelerators: bool = False) -> list[str]:
    """Run the probe in a fresh interpreter and return stdout lines. ``hide_accelerators`` sets
    subprocess visibility for placement tests; construction probes retain host visibility so the
    purity measurement remains meaningful.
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
