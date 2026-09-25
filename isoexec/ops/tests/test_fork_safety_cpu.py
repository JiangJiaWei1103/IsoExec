"""Importing the public surface creates no CUDA context, and the probe that says so can see one.

A CUDA context in the PARENT process breaks vLLM's forked workers outright. That is why
``isoexec.nn`` is import-light, why ``core/arch.py`` detects the arch through NVML rather than
through torch, and why the vLLM general plugin registers a model by STRING: every one of those is
the same requirement, which is that nothing on the path from ``import isoexec`` to
``register_plugin()`` may touch a device.

The hazard this file pins is one hoisted import away and is not ours to remove.
``ops/gdn/gdn_sm90/vendored_fla/utils.py`` runs ``device_platform = _check_platform()`` at MODULE
SCOPE, which reaches ``triton.runtime.driver.active.get_current_target()`` and initializes CUDA. It
is vendored verbatim and upstream has exactly this bug -- it is what makes ``vllm.config.ModelConfig``
create a context on newer vLLM. Today it is harmless, because the kernels are pulled in on the first
forward and ``vendored_fla`` is not in ``sys.modules`` after any import below. "Today it is
harmless" is a property of the import graph, not of the code, and a property of the import graph is
exactly the kind of thing that changes by accident.

TWO PROBES, because one of them alone would be a test that cannot fail. The first imports the
surface and asserts no context. The second imports the surface AND the vendored module and asserts
that a context DOES appear -- the positive control, without which a probe that had silently stopped
detecting contexts would report the property it was written to guard for as long as it was broken.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

#: Everything a host reaches before it forks: the three tiers, and -- where vLLM is installed -- the
#: plugin surface, whose registration call is the last thing to run in the parent.
_SURFACE = """
import torch
import isoexec.ops, isoexec.tests.incumbent, isoexec.nn
try:
    from isoexec.runtimes.vllm import registration, wrapper  # noqa: F401
    registration.register_plugin()
except Exception as exc:  # vLLM is not installed in every validation environment
    print("PLUGIN_SKIPPED:" + type(exc).__name__)
%(extra)s
print("CUDA_INIT:" + str(torch.cuda.is_initialized()))
print("FLA_LOADED:" + str("isoexec.ops.gdn.gdn_sm90.vendored_fla.utils" in __import__("sys").modules))
"""

#: The positive control's one extra line: the module whose import-time ``_check_platform()`` is the
#: hazard. Written out here rather than in the probe so the two probes differ by exactly it.
_HOIST = "import isoexec.ops.gdn.gdn_sm90.vendored_fla.utils  # noqa: F401"


def _run(extra: str = "") -> dict[str, str]:
    """The probe, in a subprocess with the GPUs VISIBLE. Hiding them would answer another question."""
    out = subprocess.run(
        [sys.executable, "-c", _SURFACE % {"extra": extra}], capture_output=True, text=True,
        timeout=900, check=False,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return dict(line.split(":", 1) for line in out.stdout.splitlines() if ":" in line)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="a context can only be created where a device is")
def test_importing_the_public_surface_creates_no_cuda_context():
    """The property, and then the proof that the probe can see it fail.

    If a module-scope ``vendored_fla`` import is ever hoisted anywhere onto this path -- into a
    family facade, into a spec, into the plugin -- the first assertion goes red with the module
    named, rather than the fork hazard being discovered by a worker that dies at launch.
    """
    clean = _run()
    assert clean["FLA_LOADED"] == "False", "the vendored fla utils are on the import path"
    assert clean["CUDA_INIT"] == "False", (
        "importing the public surface initialized CUDA; a context in the parent breaks vLLM's "
        "forked workers. Look for a new module-scope import that reaches a triton driver."
    )

    hoisted = _run(_HOIST)
    assert hoisted["FLA_LOADED"] == "True"
    assert hoisted["CUDA_INIT"] == "True", (
        "the positive control did not create a context, so the probe above cannot detect one and "
        "would report the property it guards whatever the import graph did"
    )
