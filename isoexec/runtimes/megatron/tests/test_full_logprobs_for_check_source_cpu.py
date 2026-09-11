"""Import-free CPU wiring check for the Megatron full-distribution observation surface.

This proves only the checked-in class shape and delegation. Runtime behavior still requires an
environment with Megatron installed (and the real observation path requires CUDA).
"""

from __future__ import annotations

import ast
from pathlib import Path


def test_isoexec_model_has_a_distinct_last_stage_full_logprob_delegate() -> None:
    source = Path(__file__).resolve().parents[1] / "host.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    model = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "IsoExecModel")
    method = next(
        node
        for node in model.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "compute_full_logprobs_for_check"
    )

    assert [argument.arg for argument in method.args.args] == ["self", "logits_fp32", "temperature"]
    guard = next(node for node in method.body if isinstance(node, ast.If))
    assert isinstance(guard.test, ast.UnaryOp) and isinstance(guard.test.op, ast.Not)
    assert (
        isinstance(guard.test.operand, ast.Attribute)
        and isinstance(guard.test.operand.value, ast.Name)
        and guard.test.operand.value.id == "self"
        and guard.test.operand.attr == "post_process"
    )
    assert any(isinstance(node, ast.Raise) for node in guard.body)

    imported = next(node for node in method.body if isinstance(node, ast.ImportFrom))
    assert imported.level == 2 and imported.module == "eager.host"
    assert [alias.name for alias in imported.names] == ["compute_full_logprobs_for_check"]
    delegated = [
        node
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "compute_full_logprobs_for_check"
    ]
    assert len(delegated) == 1
    assert [argument.id for argument in delegated[0].args if isinstance(argument, ast.Name)] == [
        "logits_fp32",
        "temperature",
    ]
