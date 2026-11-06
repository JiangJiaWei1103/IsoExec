"""L0 (CPU): every vLLM config field ``install_refusals`` reads must exist on the PINNED wheel, and
must be readable off a config vLLM actually built -- check 8 rule 3, scoped to this host.

Three assertions, and the third is the one the namespace-shaped test in
``test_refusals_cpu.py`` structurally cannot make:

1. **No defaulted read.** ``install_refusals`` must not reach a config field through a
   ``getattr(obj, name, default)``. A read that cannot fail is a refusal upstream can retire by
   renaming a field, silently -- which is exactly how the SGLang host's
   ``enable_piecewise_cuda_graph`` refusal stayed dead for a whole milestone.
2. **Every name is declared.** Each ``<config>.<field>`` the function reads is declared by the
   pinned class.
3. **Every name is readable off a LIVE config.** ``VllmConfig``, ``ModelConfig``, ``CacheConfig``,
   ``SchedulerConfig`` and ``ParallelConfig`` are constructed here -- CPU only, no engine, no
   weights, no CUDA -- and every field is fetched off the instance. A field that exists as a class
   annotation but is ``init=False`` and unset, or a property that raises without a model, passes (2)
   and fails (3); that is the difference this test is for.

The scan is AST-only: the module is parsed, never imported. It reuses ``checks/lint.scan_field_reads``
rather than reimplementing it, so the package-wide rule and this test cannot disagree about what a
"read" is.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys

import pytest

from isoexec.checks import lint
from isoexec.runtimes.vllm import validation, wrapper

WRAPPER_PY = os.path.abspath(wrapper.__file__)
VALIDATION_PY = os.path.abspath(validation.__file__)
REFUSAL_FUNCTION = "install_refusals"

#: local name in ``install_refusals`` -> the wheel class it holds. ``vllm_config`` is the root;
#: everything else is one of its sub-configs, bound to a local of the SAME name as the field, which
#: is what lets ``checks/lint``'s package-wide scan recognise the reads too.
CONFIG_CLASSES = {
    "vllm_config": "VllmConfig",
    "model_config": "ModelConfig",
    "cache_config": "CacheConfig",
    "parallel_config": "ParallelConfig",
    "scheduler_config": "SchedulerConfig",
    "speculative_config": "SpeculativeConfig",
}


def _refusal_source_span() -> tuple[int, int]:
    """``(first line, last line)`` of ``install_refusals`` in the wrapper module."""
    with open(WRAPPER_PY, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=WRAPPER_PY)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == REFUSAL_FUNCTION:
            return node.lineno, node.end_lineno
    raise AssertionError(f"{WRAPPER_PY} has no {REFUSAL_FUNCTION}()")


def _reads() -> list[lint.FieldRead]:
    """Every engine-config field read by ``install_refusals`` and shared checks."""
    lo, hi = _refusal_source_span()
    return [
        *[r for r in lint.scan_field_reads(WRAPPER_PY, "wrapper.py") if lo <= r.line <= hi],
        *lint.scan_field_reads(VALIDATION_PY, "validation.py"),
    ]


def test_the_scan_finds_the_refusal_surface():
    """Guards the scanner: a scan that silently found nothing would pass every other test here."""
    names = {(r.obj, r.field) for r in _reads()}
    for expected in (
        ("model_config", "logprobs_mode"),
        ("model_config", "max_logprobs"),
        ("model_config", "disable_cascade_attn"),
        ("cache_config", "enable_prefix_caching"),
        ("cache_config", "mamba_cache_mode"),
        ("scheduler_config", "enable_chunked_prefill"),
        ("parallel_config", "enable_expert_parallel"),
        ("vllm_config", "kv_transfer_config"),
    ):
        assert expected in names, f"{expected} not among the scanned reads {sorted(names)}"


def test_no_refusal_reads_a_config_field_through_a_default():
    defaulted = [str(r) for r in _reads() if r.defaulted]
    assert defaulted == [], (
        f"{REFUSAL_FUNCTION} reads a vLLM config field through a getattr default: {defaulted}. "
        "A read that cannot fail is a refusal upstream can delete by renaming the field."
    )


def test_every_local_name_is_one_this_test_knows_the_class_of():
    """A new local holding a config must be added to ``CONFIG_CLASSES`` or the field goes unchecked."""
    unknown = sorted({r.obj for r in _reads()} - set(CONFIG_CLASSES))
    assert unknown == [], f"install_refusals reads fields off {unknown}, which map to no pinned class here"


#: A tiny local checkpoint the gates already carry, used ONLY so ``ModelConfig`` has an HF config to
#: resolve. What is under test is the vLLM class's field surface, not our importer.
#: Set ``ISOEXEC_TEST_CHECKPOINT`` to a tiny local HF checkpoint directory (e.g. ``tiny-qwen35-attn``).
#: There is no default: unset, the ``ModelConfig`` halves skip; set to a non-directory, they fail.
TINY_CHECKPOINT = os.environ.get("ISOEXEC_TEST_CHECKPOINT")
_NO_CHECKPOINT = "ISOEXEC_TEST_CHECKPOINT is unset (a tiny local HF checkpoint dir), so no ModelConfig can be built"


@pytest.fixture(scope="module")
def config_classes():
    """The pinned wheel's config CLASSES, for the declaration half."""
    pytest.importorskip("vllm", reason="the refusal fields are a claim about the pinned vLLM wheel")
    from vllm import config as vllm_config_module

    return {local: getattr(vllm_config_module, name) for local, name in CONFIG_CLASSES.items()}


@pytest.fixture(scope="module")
def live_configs():
    """One INSTANCE of each config class, built on CPU: no engine, no weights, no CUDA context.

    ``SpeculativeConfig`` needs a draft model to construct and ``ModelConfig`` needs an HF config to
    resolve, so both may be absent; the declaration half covers them either way and this half reports
    what it could not build rather than silently checking less.
    """
    pytest.importorskip("vllm", reason="the refusal fields are a claim about the pinned vLLM wheel")
    from vllm.config import CacheConfig, DeviceConfig, ParallelConfig, SchedulerConfig, VllmConfig

    built = {
        "vllm_config": VllmConfig(device_config=DeviceConfig(device="cpu")),
        "cache_config": CacheConfig(),
        "parallel_config": ParallelConfig(),
        "scheduler_config": SchedulerConfig(max_model_len=128, is_encoder_decoder=False),
    }
    if TINY_CHECKPOINT is not None and os.path.isdir(TINY_CHECKPOINT):
        from vllm.config import ModelConfig

        built["model_config"] = ModelConfig(
            model=TINY_CHECKPOINT, tokenizer=TINY_CHECKPOINT, trust_remote_code=True, dtype="bfloat16"
        )
    return built


def test_every_refusal_field_is_declared_by_the_pinned_class(config_classes):
    missing = []
    for read in _reads():
        cls = config_classes[read.obj]
        if not hasattr(cls, read.field) and read.field not in getattr(cls, "__annotations__", {}):
            missing.append(f"{read} -- not declared by {cls.__name__}")
    assert (
        missing == []
    ), "install_refusals names fields the pinned vLLM config classes do not declare:\n  " + "\n  ".join(missing)


def test_every_refusal_field_is_readable_off_a_live_config(live_configs):
    """The half a declaration check cannot make: an ``init=False`` field, or a property that raises.

    ``model_config`` is the one that matters most here -- ``VllmConfig().model_config`` is ``None``,
    so a test that read fields off THAT would have been checking ``NoneType``.
    """
    assert "model_config" in live_configs or TINY_CHECKPOINT is None, (
        f"{TINY_CHECKPOINT} is absent, so no live ModelConfig could be built and the four "
        "model_config refusal fields would go unchecked here"
    )
    unreadable = []
    for read in _reads():
        holder = live_configs.get(read.obj)
        if holder is None:
            continue  # declaration-only (SpeculativeConfig needs a draft model to construct)
        try:
            getattr(holder, read.field)
        except Exception as error:  # noqa: BLE001 -- the failure IS the result
            unreadable.append(f"{read} -- {type(error).__name__}: {error}")
    assert (
        unreadable == []
    ), "install_refusals reads fields that a freshly built vLLM config cannot answer:\n  " + "\n  ".join(unreadable)
    if "model_config" not in live_configs:
        pytest.skip(f"{_NO_CHECKPOINT}; the other configs were read, the model_config refusal fields were not")


_NO_CUDA_PROBE = """
import torch
from vllm.config import CacheConfig, DeviceConfig, ModelConfig, ParallelConfig, SchedulerConfig, VllmConfig

VllmConfig(device_config=DeviceConfig(device="cpu"))
CacheConfig()
ParallelConfig()
SchedulerConfig(max_model_len=128, is_encoder_decoder=False)
ModelConfig(model=CKPT, tokenizer=CKPT, trust_remote_code=True, dtype="bfloat16")
print("CUDA_INITIALIZED:", torch.cuda.is_initialized())
"""


def test_building_these_configs_initializes_no_cuda():
    """They are built in the DRIVER as well as the worker; design section 3.0 forbids a context there.

    In a SUBPROCESS, because `torch.cuda.is_initialized()` is process-global and by the time the rest
    of this suite has run something else has created a context -- a same-process assertion would be
    measuring the suite, not the constructors.
    """
    pytest.importorskip("vllm", reason="the refusal fields are a claim about the pinned vLLM wheel")
    if TINY_CHECKPOINT is None:
        pytest.skip(_NO_CHECKPOINT)
    if not os.path.isdir(TINY_CHECKPOINT):
        pytest.skip(f"{TINY_CHECKPOINT} is absent, so no ModelConfig can be built")
    out = subprocess.run(
        [sys.executable, "-c", f"CKPT={TINY_CHECKPOINT!r}\n" + _NO_CUDA_PROBE],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert "CUDA_INITIALIZED: False" in out.stdout, out.stdout[-2000:]


def test_the_config_locals_are_named_after_their_fields(live_configs):
    """``model_config``, not ``mc``: it is what makes the package-wide lint see these reads at all.

    ``checks/lint.ENGINE_CONFIG_NAMES`` recognises a config read by the LOCAL NAME it is bound to, so
    a short alias would take the whole refusal surface out of the package rule silently.
    """
    vllm_config = live_configs["vllm_config"]
    for local in CONFIG_CLASSES:
        assert local in lint.ENGINE_CONFIG_NAMES, f"{local!r} is not in checks/lint.ENGINE_CONFIG_NAMES"
        if local != "vllm_config":
            assert hasattr(vllm_config, local), f"VllmConfig has no field named {local!r}"
