"""Check class-object model registration and side-effect-free architecture lookup. Plugin
registration must not initialize CUDA before vLLM selects a worker device.
"""

import subprocess
import sys

import pytest

from isoexec.runtimes.vllm.registration import (
    _CLASS_BY_CAPS,
    ModelCapabilities,
    _register_model_to_vllm,
    arch_name_for,
    wrapper_class_for,
)

vllm = pytest.importorskip("vllm", reason="the registry assertions need the pinned vLLM wheel")


def test_registry_holds_the_class_object_for_every_shipped_capability():
    from vllm.model_executor.models.registry import (
        ModelRegistry,
        _LazyRegisteredModel,
        _RegisteredModel,
    )

    names = _register_model_to_vllm()
    assert set(names) == {arch_name_for(c) for c in _CLASS_BY_CAPS}
    for caps in _CLASS_BY_CAPS:
        entry = ModelRegistry.models[arch_name_for(caps)]
        assert isinstance(entry, _RegisteredModel), entry
        assert not isinstance(entry, _LazyRegisteredModel)
        assert entry.load_model_cls() is wrapper_class_for(caps)


def test_model_info_is_computed_in_process_and_answers_is_hybrid_per_class():
    """The reason there is one class per capability tuple: ``_ModelInfo`` is per registered arch."""
    from vllm.model_executor.models.registry import ModelRegistry

    _register_model_to_vllm()
    for caps in _CLASS_BY_CAPS:
        info = ModelRegistry.models[arch_name_for(caps)].inspect_model_cls()
        assert info.is_hybrid is caps.is_hybrid, (caps, info)
        assert info.is_text_generation_model


def test_the_hybrid_arch_is_mapped_onto_vllms_hybrid_config_pass():
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        HybridAttentionMambaModelConfig,
    )

    _register_model_to_vllm()
    hybrid = ModelCapabilities(is_hybrid=True, supports_mrope=True)
    assert MODELS_CONFIG_MAP[arch_name_for(hybrid)] is HybridAttentionMambaModelConfig


def test_registration_is_idempotent_and_stable_across_repeats():
    """It runs once per process -- driver, EngineCore, every worker -- so repeats must not drift."""
    from vllm.model_executor.models.registry import ModelRegistry

    first = {n: ModelRegistry.models.get(n) for n in _register_model_to_vllm()}
    second = {n: ModelRegistry.models[n] for n in _register_model_to_vllm()}
    assert set(first) == set(second)
    for name in first:
        assert second[name].load_model_cls() is first[name].load_model_cls()


_PURE_PROBE = """
import sys
import isoexec.runtimes.vllm.registration as R
from isoexec.schema import GDN  # noqa: F401
caps = R.ModelCapabilities(is_hybrid=True, supports_mrope=True)
assert R.arch_name_for(caps) == "IsoExecUnifiedModelHybridForCausalLM"
assert R._hf_overrides_for(caps) == {"architectures": ["IsoExecUnifiedModelHybridForCausalLM"]}
leaked = [m for m in ("vllm", WRAP) if m in sys.modules]
print("LEAKED:" + ",".join(leaked))
"""


def test_the_driver_side_arch_name_imports_neither_vllm_nor_the_wrapper():
    """The split V1 exists for: the driver needs the arch name before the engine exists, and paying
    the wrapper's import graph (and vLLM's) for a dictionary lookup would defeat the point of having
    a pure table. A subprocess, because ``sys.modules`` in this one is already full of both."""
    wrap = "isoexec.runtimes.vllm.wrapper"
    out = subprocess.run(
        [sys.executable, "-c", f"WRAP={wrap!r}\n" + _PURE_PROBE],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("LEAKED:")]
    assert line == ["LEAKED:"], (line, out.stdout[-2000:])


def test_importing_the_register_module_and_the_plugin_module_initializes_no_cuda():
    """vLLM's own reason for offering the string form (``registry.py:985-987``) is that importing a
    model class can initialize CUDA, which then breaks a forked worker. We register class objects, so
    the property has to be held somewhere else: these two module imports stay CUDA-free."""
    probe = (
        "import torch\n"
        "import isoexec.runtimes.vllm.registration\n"
        "import isoexec.runtimes.vllm.vllm_plugin\n"
        "print('CUDA_INIT:' + str(torch.cuda.is_initialized()))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "CUDA_INIT:False" in out.stdout, out.stdout[-2000:]


def test_register_plugin_initializes_no_cuda():
    """Run the real plugin entry point in a subprocess with production flags, including GDN, and
    require no CUDA context initialization.
    """
    probe = (
        "import os, torch\n"
        "from isoexec.runtimes.trainer_installs import TRAINER_ENV\n"
        "for k, v in TRAINER_ENV.items(): os.environ.setdefault(k, v)\n"
        "os.environ['ISOEXEC'] = '1'\n"
        "assert os.environ.get('ISOEXEC_GDN') == '1', os.environ.get('ISOEXEC_GDN')\n"
        "from isoexec.runtimes.vllm import vllm_plugin\n"
        "vllm_plugin.register()\n"
        "print('CUDA_INIT:' + str(torch.cuda.is_initialized()))\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-4000:]
    assert "CUDA_INIT:False" in out.stdout, out.stdout[-3000:]


def test_detect_arch_does_not_initialize_cuda_and_agrees_with_torch():
    """The NVML read must answer the same thing ``get_device_capability()`` would -- it is folded into
    the manifest hash, so a disagreement would silently re-key every bitwise gate table. Skipped
    where there is no accelerator; the comparison is the point, not the tag."""
    probe = (
        "import torch\n"
        "from isoexec.core.arch import NON_ACCELERATOR_ARCH, _arch_tag, detect_arch\n"
        "got = detect_arch()\n"
        "print('CUDA_INIT:' + str(torch.cuda.is_initialized()))\n"
        "if got == NON_ACCELERATOR_ARCH:\n"
        "    print('NO_ACCELERATOR')\n"
        "else:\n"
        "    print('AGREE:' + str(got == _arch_tag(*torch.cuda.get_device_capability())) + ':' + got)\n"
    )
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "CUDA_INIT:False" in out.stdout, out.stdout[-2000:]
    if "NO_ACCELERATOR" not in out.stdout:
        assert "AGREE:True:" in out.stdout, out.stdout[-2000:]
