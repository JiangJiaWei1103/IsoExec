"""The compilation command cannot request a GPU or repeat an existing run."""

import ast
from pathlib import Path

import pytest


SCRIPT = Path(__file__).with_name("modal_decode_iteration_cpu.py")


def test_only_one_bounded_cpu_function_is_declared():
    tree = ast.parse(SCRIPT.read_text())
    remote_functions = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if (isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "function"):
                limits = {kw.arg: ast.literal_eval(kw.value) for kw in decorator.keywords
                          if kw.arg != "image"}
                assert "gpu" not in limits
                assert limits["cpu"] == 4 and limits["memory"] == 16384
                assert limits["timeout"] == 260 and limits["retries"] == 0
                assert limits["max_containers"] == 1 and limits["single_use_containers"]
                remote_functions.append(node.name)
    assert remote_functions == ["check_cpu"]


def test_existing_result_refuses_before_any_remote_call(tmp_path):
    tree = ast.parse(SCRIPT.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    main.decorator_list = []
    source = tmp_path / "snapshot"
    source.mkdir()
    (source / "cpu-result.json").write_text("{}")
    namespace = {"SOURCE": source}
    exec(compile(ast.Module(body=[main], type_ignores=[]), str(SCRIPT), "exec"), namespace)
    # No check_cpu, json or manifest is supplied: touching any would fail this
    # proof instead of taking the intended early refusal.
    with pytest.raises(RuntimeError, match="Refusing to run again"):
        namespace["main"]()
