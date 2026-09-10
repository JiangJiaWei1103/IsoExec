"""L0 (CPU): every ``ServerArgs`` field name ``install.install_refusals`` reads must exist on the PINNED
``ServerArgs`` -- check 8 rule 3 in miniature, scoped to this host.

Two assertions, and the first is why the second was worth writing:

1. **No defaulted read.** ``install_refusals`` must not reach a ``ServerArgs`` field through a
   ``getattr(sa, name, default)`` (nor through a helper that wraps one, which is how the
   ``enable_piecewise_cuda_graph`` refusal stayed dead for a whole milestone: the field does not exist
   on the pinned ``ServerArgs``, the getattr returned the default, and the refusal never fired). A read
   that cannot fail is a refusal that upstream can retire by renaming a field, silently.
2. **Every name exists.** Each ``sa.<field>`` the function reads is a field of the pinned
   ``ServerArgs``. This half needs sglang importable, so it skips in the trainer venv and runs under
   ``/mnt/local_store/venvs/sglang-core_model/bin/python`` (and in ``gate_sglang_engine``'s refusal probes,
   which build a LIVE ``ServerArgs``).

The scan is AST-only -- the module is parsed, never imported -- and is deliberately shaped like
``checks/lint.scan_field_reads`` / ``checks/lint.refusal_field_violations`` (M6) so that when ``checks/``
lands the package-wide rule, this test becomes a call into it rather than a second implementation.
"""

import ast
import os

import pytest

from isoexec.runtimes.sglang import install as sgl_install

#: Local names that hold a ``ServerArgs`` inside ``install_refusals`` (``checks/lint.ENGINE_CONFIG_NAMES``).
ENGINE_CONFIG_NAMES = frozenset({"sa", "server_args"})

#: The function whose reads are the deployment's refusal surface.
REFUSAL_FUNCTION = "install_refusals"


def _refusal_function_node(path: str) -> ast.FunctionDef:
    with open(path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == REFUSAL_FUNCTION:
            return node
    raise AssertionError(f"{path} has no {REFUSAL_FUNCTION}()")


def scan_field_reads(path: str, func: str = REFUSAL_FUNCTION):
    """``([(line, field)], [(line, how)])`` -- the plain reads, and every DEFAULTED read (the bug)."""
    node = _refusal_function_node(path)
    fields: list[tuple[int, str]] = []
    defaulted: list[tuple[int, str]] = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            args = n.args
            # getattr(sa, "x", default) -- and any single-purpose helper that takes (sa, "x", default).
            if len(args) >= 3 and isinstance(args[0], ast.Name) and args[0].id in ENGINE_CONFIG_NAMES:
                name = args[1].value if isinstance(args[1], ast.Constant) else "<computed>"
                defaulted.append((n.lineno, f"{n.func.id}({args[0].id}, {name!r}, ...)"))
            elif len(args) == 2 and isinstance(args[0], ast.Name) and args[0].id in ENGINE_CONFIG_NAMES:
                if isinstance(args[1], ast.Constant) and isinstance(args[1].value, str):
                    fields.append((n.lineno, args[1].value))
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.value.id in ENGINE_CONFIG_NAMES:
                fields.append((n.lineno, n.attr))
    return fields, defaulted


INSTALL_PY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(sgl_install.__file__))), "sglang", "install.py"
)


def test_install_py_path_resolves():
    assert os.path.isfile(INSTALL_PY), INSTALL_PY


def test_no_refusal_reads_a_server_args_field_through_a_default():
    _, defaulted = scan_field_reads(INSTALL_PY)
    assert defaulted == [], (
        f"{REFUSAL_FUNCTION} reads a ServerArgs field through a default: {defaulted}. "
        "A read that cannot fail is a refusal upstream can delete by renaming the field."
    )


def test_the_scan_finds_the_refusal_surface():
    """Guards the scanner itself: a scan that silently found nothing would pass every other test here."""
    fields, _ = scan_field_reads(INSTALL_PY)
    names = {f for _, f in fields}
    for expected in (
        "enable_deterministic_inference",
        "rl_on_policy_target",
        "attention_backend",
        "disable_cuda_graph",
    ):
        assert expected in names, f"{expected!r} not among the scanned reads {sorted(names)}"


def test_every_refusal_field_exists_on_the_pinned_server_args():
    sglang_server_args = pytest.importorskip(
        "sglang.srt.server_args", reason="needs the pinned SGLang venv (/mnt/local_store/venvs/sglang-core_model)"
    )
    import dataclasses

    declared = {f.name for f in dataclasses.fields(sglang_server_args.ServerArgs)}
    fields, _ = scan_field_reads(INSTALL_PY)
    missing = sorted({f"{install_line}: {name}" for install_line, name in fields if name not in declared})
    assert missing == [], f"{REFUSAL_FUNCTION} names fields the pinned ServerArgs does not declare: {missing}"


def test_piecewise_backend_value_is_a_server_args_choice():
    """The replacement for the dead ``enable_piecewise_cuda_graph`` refusal must name a real VALUE too."""
    pytest.importorskip("sglang.srt.server_args", reason="needs the pinned SGLang venv")
    from sglang.srt.server_args import ServerArgs

    hints = ServerArgs.__annotations__["cuda_graph_backend_prefill"]
    assert sgl_install.PIECEWISE_GRAPH_BACKEND in repr(
        hints
    ), f"{sgl_install.PIECEWISE_GRAPH_BACKEND!r} is not among cuda_graph_backend_prefill's choices: {hints!r}"
