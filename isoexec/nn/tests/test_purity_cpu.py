"""The two import-purity properties the third tier is required to hold (design section 7).

Both run in a SUBPROCESS, because ``sys.modules`` in the test session is already full of everything
either probe is looking for. Both are cheap and neither needs a GPU.

1. Importing ``isoexec.nn`` imports no serving framework and initializes no CUDA context. The
   component tier is what a vLLM general plugin and a pre-instance cache planner reach for, in every
   worker process, BEFORE vLLM has chosen the worker's device. A CUDA context created there breaks
   the forked worker outright, which is vLLM's own reason for offering string model registration.

2. Constructing a component on meta triggers no ARCH SELECTION. Resolution happens at
   ``apply_placement``; construction registers parameters and nothing else. The probe asserts the
   strong form -- ``isoexec.ops`` is not imported AT ALL -- because the weaker form (``_dispatch``
   imported but ``selected`` not called) would pass on a tier that imported a kernel package's
   module table for its side effects.
"""

from __future__ import annotations

import subprocess
import sys

_RUNTIME_ROOTS = ("vllm", "megatron", "sglang")

_IMPORT_PROBE = """
import sys
import torch
import isoexec.nn
leaked = sorted({m.split(".", 1)[0] for m in sys.modules} & set(%(roots)r))
print("LEAKED:" + ",".join(leaked))
print("CUDA_INIT:" + str(torch.cuda.is_initialized()))
print("EXPORTS:" + ",".join(sorted(isoexec.nn.__all__)))
"""

_CONSTRUCT_PROBE = """
import sys
import isoexec.nn as nn
attn = nn.Attention(hidden=256, heads=4, kv_heads=2, head_dim=64, rope_theta=1e7, rotary_fraction=0.25)
norm = nn.RMSNorm(hidden=256)
rows = nn.inventory(attn, prefix="lm.layers.0.mixer")
assert len(rows) == 7 and all(p.device.type == "meta" for p in attn.parameters())
assert norm.weight.device.type == "meta"
print("OPS:" + ",".join(sorted(m for m in sys.modules if m.split(".")[:2] == ["isoexec", "ops"])))
print("ARCH:" + ",".join(sorted(m for m in sys.modules if m == "isoexec.core.arch")))
"""


def _run(probe: str) -> str:
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=600, check=False
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


def test_importing_the_component_tier_imports_no_runtime_and_initializes_no_cuda():
    lines = _run(_IMPORT_PROBE % {"roots": _RUNTIME_ROOTS}).splitlines()
    assert "LEAKED:" in lines, lines
    assert "CUDA_INIT:False" in lines, lines
    assert any(line.startswith("EXPORTS:Attention,") for line in lines), lines


def test_constructing_a_component_on_meta_never_triggers_arch_selection():
    lines = _run(_CONSTRUCT_PROBE).splitlines()
    assert "OPS:" in lines, lines  # no isoexec.ops module imported at all
    assert "ARCH:" in lines, lines  # and therefore no ARCH probe either
