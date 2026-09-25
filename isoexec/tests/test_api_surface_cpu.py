"""The ``api.py`` surface, checked without a GPU, a runtime, or a checkpoint.

Four claims, and each of them is a claim the design makes rather than a restatement of the code:

1. the seven names of design section 3.0 exist and are exported;
2. ``import isoexec.api`` pulls in NO runtime and NO ``runtimes/*`` module -- checked over the AST
   (every ``runtimes`` import inside a function body) AND by actually importing the module in a
   subprocess with ``vllm``/``megatron``/``sglang`` poisoned, because an AST check cannot see an
   import that arrives through ``.schema`` or ``.checks``;
3. ``BUILD_OPTS`` is closed: every key it lists is a real parameter of the constructor that host's
   ``_build_*`` calls, and an unlisted key refuses.

The fourth claim -- that the per-host constructors are reached from ``api.py`` and from
``runtimes/<host>/`` only -- lands with the internalization itself, in
``test_api_internal_cpu.py``.
"""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys

import pytest

from isoexec import api

ISOEXEC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_PATH = os.path.join(ISOEXEC_DIR, "api.py")
REPO = os.path.dirname(ISOEXEC_DIR)

#: design section 3.0's surface, verbatim.
SEVEN = ("build", "register", "weights", "load", "names", "handshake", "check")


def test_the_seven_functions_exist_and_are_exported():
    for name in SEVEN:
        assert callable(getattr(api, name)), f"api.{name} is missing"
        assert name in api.__all__, f"api.{name} is not in __all__"


def test_hosts_partition_into_trainer_and_engine():
    assert set(api.TRAINER_HOSTS) | set(api.ENGINE_HOSTS) == set(api.HOSTS)
    assert not set(api.TRAINER_HOSTS) & set(api.ENGINE_HOSTS)
    assert set(api.BUILD_OPTS) == set(api.HOSTS), "every host needs a row in the closed option table"


# ======================================================================================================
# claim 2: no runtime at import
# ======================================================================================================


def _module_level_imports(path: str) -> list[str]:
    """Every dotted import target that executes when the module is imported (module scope only)."""
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    out: list[str] = []
    for node in tree.body:  # MODULE scope only -- a function body is not executed at import
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.append("." * node.level + (node.module or ""))
    return out


def test_api_imports_no_runtime_and_no_runtimes_package_at_module_scope():
    targets = _module_level_imports(API_PATH)
    for t in targets:
        root = t.lstrip(".").split(".", 1)[0]
        assert root not in ("vllm", "megatron", "sglang", "torch"), f"api.py imports {t!r} at module scope"
        assert not t.lstrip(".").startswith("runtimes"), (
            f"api.py imports {t!r} at module scope; every runtimes/* import must live inside a function "
            "body so that importing the surface builds nothing and initializes no CUDA"
        )


def test_every_runtimes_import_in_api_is_function_local():
    """The complement of the test above: the runtimes imports EXIST, and every one is nested."""
    tree = ast.parse(open(API_PATH, encoding="utf-8").read(), filename=API_PATH)
    nested = 0
    for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for node in ast.walk(fn):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("runtimes"):
                nested += 1
    assert nested >= 5, f"expected the per-host builds to import runtimes/* inside their bodies, found {nested}"


def test_importing_api_in_a_clean_process_touches_no_runtime():
    """The AST cannot see a runtime that arrives transitively. Import the module for real, with the
    three runtimes poisoned, and assert none of them landed in ``sys.modules``."""
    script = (
        "import sys\n"
        "import isoexec.api as api\n"
        "bad = [m for m in ('vllm', 'megatron', 'sglang') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "assert all(callable(getattr(api, n)) for n in %r)\n" % (SEVEN,)
    )
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr


def test_importing_api_initializes_no_cuda():
    """``register()`` runs inside a vLLM plugin before the worker's device is chosen (audit
    build-step 2). Importing the surface may not create a CUDA context."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this host")
    script = (
        "import torch\n"
        "import isoexec.api  # noqa: F401\n"
        "assert not torch.cuda.is_initialized(), 'importing api.py created a CUDA context'\n"
    )
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr


# ======================================================================================================
# claim 3: the option table is closed, and every key in it is real
# ======================================================================================================


@pytest.mark.parametrize("host", ["eager", "megatron", "fsdp2"])
def test_build_opts_name_real_parameters_of_the_translation(host):
    """Every advertised option is a parameter of the ``_build_<host>`` that receives it. A key that
    named nothing would be accepted by ``_check_opts`` and then explode as a TypeError."""
    fn = {"eager": api._build_eager, "megatron": api._build_megatron, "fsdp2": api._build_fsdp2}[host]
    params = set(inspect.signature(fn).parameters)
    missing = [k for k in api.BUILD_OPTS[host] if k not in params]
    assert not missing, f"api.BUILD_OPTS[{host!r}] advertises {missing}, which _build_{host} does not take"


def test_an_unknown_host_option_refuses_by_name():
    with pytest.raises(api.ApiError) as e:
        api.build("/nonexistent", host="eager", placement=None, reompute=True)  # typo on purpose
    assert "reompute" in str(e.value)
    assert "component_model" in str(e.value), "the refusal must list what the host does take"


def test_an_unknown_host_refuses():
    with pytest.raises(api.ApiError) as e:
        api.build("/nonexistent", host="deepspeed", placement=None)
    assert "deepspeed" in str(e.value)


def test_build_refuses_the_engine_hosts_and_points_at_register():
    for host in api.ENGINE_HOSTS:
        with pytest.raises(api.ApiError) as e:
            api.build("/nonexistent", host=host, placement=None)
        assert "api.register" in str(e.value)


def test_precision_is_closed():
    with pytest.raises(api.ApiError) as e:
        api.build("/nonexistent", host="eager", placement=None, precision="fp8")
    assert "fp8" in str(e.value)


def test_weights_refuses_an_undelivered_dialect():
    with pytest.raises(api.ApiError) as e:
        api.weights(object(), dst=None, dialect="hf")
    assert "torchtitan" in str(e.value)


def test_register_refuses_an_unknown_host():
    with pytest.raises(api.ApiError):
        api.register("deepspeed")


def test_register_vllm_refuses_the_retired_posture_argument():
    with pytest.raises(api.ApiError) as e:
        api.register("vllm", model="/nonexistent", posture="whatever")
    assert "posture" in str(e.value)
