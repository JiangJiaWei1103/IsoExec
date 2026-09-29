"""Check eager reference bindings run without Megatron and import no engine runtime. Static checks
cover eager modules; the separate softmax vendor test exercises the no-vLLM runtime path.
"""

from __future__ import annotations

import builtins

import pytest
import torch

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.tests.incumbent.trainer_table import trainer_op_table
ROT = 16
HEAD_DIM = 64


# The oracle is the reference composition -- what a host with no accelerator resolves to -- so
# this file asserts the same bindings on a GPU node as in the dev venv.
from isoexec.ops.tests._arch_pin import _reference_composition  # noqa: F401  (autouse here)


class _RefuseMegatron:
    """Make any `import megatron...` raise, however it is spelled, for the duration of the block."""

    def __enter__(self):
        self.calls: list[str] = []
        self._real = builtins.__import__

        def guard(name, *a, **k):
            if name == "megatron" or name.startswith("megatron."):
                self.calls.append(name)
                raise AssertionError(
                    f"the eager reference host reached megatron ({name}). It is the A19 oracle: it "
                    "arbitrates disagreements between the trainer and the engine and must not need "
                    "either of them installed. See kernel-ownership.md §3.2 and §5 step 5."
                )
            return self._real(name, *a, **k)

        builtins.__import__ = guard
        return self

    def __exit__(self, *exc):
        builtins.__import__ = self._real
        return False


def _freqs(T: int, rot: int) -> torch.Tensor:
    inv = 1.0 / (1.0e7 ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot))
    return torch.outer(torch.arange(T, dtype=torch.float32), inv)


def test_rope_and_gate_bindings_run_without_megatron():
    """Build the table and call both bindings with megatron refused."""
    cfg = tiny_configs()["tiny_moe"]
    with _RefuseMegatron():
        table = trainer_op_table(cfg)
        rope, gate = table["rope.apply"], table["attention.gate"]

        T, hq, hk = 5, 4, 2
        q = torch.randn(T, hq, HEAD_DIM, dtype=torch.bfloat16)
        k = torch.randn(T, hk, HEAD_DIM, dtype=torch.bfloat16)
        oq, ok = rope.fn(q, k, _freqs(T, ROT), style="neox", rotary_dim=ROT)
        assert oq.shape == q.shape and ok.shape == k.shape and oq.dtype == torch.bfloat16

        o = torch.randn(T, hq, HEAD_DIM, dtype=torch.bfloat16)
        g = torch.randn(T, hq, HEAD_DIM, dtype=torch.bfloat16)
        y = gate.fn(o, g)
        assert y.shape == o.shape and y.dtype == o.dtype


def test_the_two_bindings_resolve_into_our_tree():
    """Require callable provenance and implementation IDs from this repository."""
    table = trainer_op_table(tiny_configs()["tiny_moe"])
    rope, gate = table["rope.apply"], table["attention.gate"]
    assert rope.fn.__module__.endswith("ops.attention.rope_sm90.rope_reference")
    assert gate.fn.__module__.endswith("ops.attention.attention_gate")
    assert rope.impl_id == "eager"
    assert gate.impl_id == "compiled_sigmoid_gate_fp32", "the vendored gate's impl id must not name mcore"


def test_host_module_source_names_no_megatron_import():
    """Reject Megatron imports statically, including paths the dynamic binding tests do not
    execute.
    """
    import ast
    import pathlib

    from isoexec.runtimes.eager import host

    tree = ast.parse(pathlib.Path(host.__file__).read_text())
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [a.name for a in node.names if a.name.split(".")[0] == "megatron"]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "megatron":
            bad += [f"{node.module}.{a.name}" for a in node.names]
    assert not bad, f"runtimes/eager/host.py imports megatron: {bad}"


def test_no_file_under_runtimes_eager_imports_vllm():
    """Check AST imports across the entire eager package for vLLM dependencies."""
    import ast
    import pathlib

    from isoexec.runtimes import eager

    root = pathlib.Path(eager.__file__).resolve().parent
    offenders: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found += [a.name for a in node.names if a.name.split(".")[0] == "vllm"]
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "vllm":
                found += [f"{node.module}.{a.name}" for a in node.names]
        if found:
            offenders[str(path.relative_to(root))] = found
    assert not offenders, (
        f"the A19 reference oracle names a runtime again: {offenders}. `mm` reads the VENDORED "
        f"ops/mm/mm_batch_invariant, and a borrow that is not vendored yet (the router softmax) "
        f"belongs behind an ops/ forwarder with an entry in lint/runtime_import_exemptions.json, "
        f"not in a host."
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
