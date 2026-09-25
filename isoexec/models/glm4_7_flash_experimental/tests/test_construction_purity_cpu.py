"""PROOF 4 (L0, CPU): building this model on meta imports no kernel, initializes no CUDA, and
triggers no arch selection.

This is what makes the model folder usable from the places a model has to be buildable from: a vLLM
general plugin, which runs in every worker process BEFORE vLLM has chosen the worker's device (a
CUDA context created there breaks the forked worker outright), and pre-instance cache planning,
which asks a model's geometry before any instance exists.

It runs in a SUBPROCESS because ``sys.modules`` in the test session is already full of everything
the probe is looking for. The assertion is the STRONG form -- ``isoexec.ops`` is not imported AT
ALL, and neither is ``isoexec.core.arch`` -- because the weak form ("``_dispatch`` imported but
``selected`` never called") would pass on a folder that imported a kernel package's module table
for its side effects.

The second probe is the contrast that gives the first one meaning: ``apply_placement`` is where
arch selection happens, and after it the arch probe IS in ``sys.modules``. A model whose
construction were impure would show nothing new at that line.

THIS FOLDER'S OWN REASON FOR THE PROOF
======================================

The other ported folders compose components the tier already ships, so their construction purity is
mostly the tier's. This one writes a component of its own (``mla.py``), and a component is exactly
the kind of file that acquires a module-scope kernel import by accident -- a rope table, a core, a
dtype helper reached through a package that pulls a dispatch table with it. The build probe below
therefore constructs the REAL 47-row model, whose every row holds that mixer.
"""

from __future__ import annotations

import os
import subprocess
import sys

from . import _fixtures as F

_RUNTIME_ROOTS = ("vllm", "megatron", "sglang")

_BUILD_PROBE = """
import json, sys
import torch
from isoexec.models.glm4_7_flash_experimental import Model, import_hf

cfg = import_hf(json.load(open(%(config)r)))
model = Model(cfg)                                   # device="meta" by default

assert cfg.num_layers == 47 and cfg.hidden == 2048 and cfg.num_experts == 64, cfg
assert cfg.rope_style == "interleaved" and cfg.declared_mtp_depth == 1, cfg
assert {p.device.type for p in model.parameters()} == {"meta"}
assert sum(1 for _ in model.parameters()) == 9445, sum(1 for _ in model.parameters())
assert sum(1 for _ in model.buffers()) == 46, sum(1 for _ in model.buffers())
assert not hasattr(model, "mtp")                     # GLM excludes the MTP head at import
assert torch.empty(0).device.type == "cpu"           # the default device was not moved

print("OPS:" + ",".join(sorted(m for m in sys.modules if m.split(".")[:2] == ["isoexec", "ops"])))
print("ARCH:" + ",".join(sorted(m for m in sys.modules if m in ("isoexec.core.arch", "isoexec.ops._dispatch"))))
print("RUNTIMES:" + ",".join(sorted({m.split(".", 1)[0] for m in sys.modules} & set(%(roots)r))))
print("CUDA_INIT:" + str(torch.cuda.is_initialized()))
"""

_IMPORT_PROBE = """
import sys
import isoexec.models.glm4_7_flash_experimental  # noqa: F401
print("OPS:" + ",".join(sorted(m for m in sys.modules if m.split(".")[:2] == ["isoexec", "ops"])))
print("TORCH_CUDA:" + str(__import__("torch").cuda.is_initialized()))
"""

_PLACEMENT_CONTRAST_PROBE = """
import json, sys
from isoexec.models.glm4_7_flash_experimental import Model, import_hf
from isoexec.nn import place
from isoexec.schema import Axis, Placement

# The REAL model, and built WITHOUT this folder's test fixtures or the incumbent suite's tiny dict:
# both of those modules import a reference table that lives under ``isoexec.ops``, so a probe that
# entered through either would report their import as the model's and the BEFORE line would be
# vacuous. Placing 47 rows on meta costs nothing and makes the contrast the shipped model's.
model = Model(import_hf(json.load(open(%(config)r))))
print("BEFORE:" + str(any(m.split(".")[:2] == ["isoexec", "ops"] for m in sys.modules)))
one = Axis(1, 0, None)
p = Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)
print("PLACED:" + str(len(place(model, p))))
print("AFTER:" + str("isoexec.core.arch" in sys.modules))
"""


def _run(probe: str, *, hide_accelerators: bool = False) -> list[str]:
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


def test_building_the_real_model_on_meta_is_pure():
    lines = _run(_BUILD_PROBE % {"config": F.REAL_CONFIG_PATH, "roots": _RUNTIME_ROOTS})
    assert "OPS:" in lines, lines  # no isoexec.ops module imported at all
    assert "ARCH:" in lines, lines  # and therefore no arch probe and no dispatch table
    assert "RUNTIMES:" in lines, lines
    assert "CUDA_INIT:False" in lines, lines


def test_importing_the_package_constructs_nothing_and_touches_no_device():
    """Including ``mla.py``, which is imported by ``__init__`` and by ``weights.py``."""
    lines = _run(_IMPORT_PROBE)
    assert "OPS:" in lines, lines
    assert "TORCH_CUDA:False" in lines, lines


def test_arch_selection_happens_at_placement_and_not_before():
    """The contrast: construction imports no kernel package, ``apply_placement`` asks the arch.

    The count is asserted because the walk's failure mode is SKIPPING a component: 47 rows x (the
    block, its two norms, its mixer, its MLP), plus the embedding, the final norm and the head. GLM
    holds no MTP row, so -- unlike Qwen3.5 -- there is no unexecuted subtree for the walk to skip
    and the placed count is every component in the tree.
    """
    lines = _run(_PLACEMENT_CONTRAST_PROBE % {"config": F.REAL_CONFIG_PATH}, hide_accelerators=True)
    assert "BEFORE:False" in lines, lines
    assert "AFTER:True" in lines, lines
    assert "PLACED:238" in lines, lines  # 3 + 47 x 5
