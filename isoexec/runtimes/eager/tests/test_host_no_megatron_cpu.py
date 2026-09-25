"""The A19 reference oracle must not need the runtimes it arbitrates. Enforced, not observed.

kernel-ownership.md §3.2: *"The reference oracle depends on both things it arbitrates.
`isoexec/runtimes/eager/host.py` cannot start without megatron-core and vLLM importable. The A19
oracle should be the one host with no runtime dependency at all."* §6's acceptance: *"The eager
reference host imports torch and our tree only."*

The megatron half of that is true as of kernel-ownership §5 step 5, and this test is what keeps it
true. It is worth an enforced test rather than a note because of HOW the dependency used to be
spelled: two FUNCTION-LOCAL imports inside the `rope.apply` and `attention.gate` bindings
(`host.py:292` and `:355`). Import-time checks saw nothing -- the host imported clean, built its
table clean, and only discovered megatron on the FIRST FORWARD, in a process that had already
claimed to be up. So this test does not merely import the host: it builds the op table and CALLS
both bindings, with `megatron` made un-importable for the duration.

The vLLM half closed in two steps. v4 M1 vendored `mm`: `matmul_persistent` is read off
`ops/mm/mm_batch_invariant.py`, not off vLLM. The perf2 track vendored the last one, the router's
fp32 `softmax_batch_invariant`, into that same file -- it used to be reached through a forwarder in
`ops/moe/moe_sm90/moe_batch_invariant.py` that imported vLLM lazily, which is exactly the shape of borrow
this test's STATIC assertion cannot see. So the assertion below stays the positive one (no `vllm`
import anywhere under `runtimes/eager/`), and the dynamic claim it could never make --
"the oracle BUILDS AND RUNS in a process where vLLM is unimportable" -- is now made by
`ops/mm/tests/test_softmax_vendor_no_vllm_cpu.py`, which runs the router path in a subprocess with
`sys.modules["vllm"] = None`. (`install_trainer_kernels` still reaches vLLM for the process-wide
aten overrides; that is a separate install the oracle does not need to route through.)

CPU-only, no GPU, no runtime installed. It passes in the dev venv precisely BECAUSE megatron is
absent there.
"""

from __future__ import annotations

import builtins

import pytest
import torch

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.tests.incumbent.trainer_table import trainer_op_table
ROT = 16
HEAD_DIM = 64


@pytest.fixture(autouse=True)
def _reference_composition(monkeypatch):
    """The oracle is the REFERENCE composition, which is what a host with no accelerator resolves to;
    state the arch so this file asserts the same bindings on a GPU node as in the dev venv."""
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)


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
    """Build the table AND call both bindings with megatron refused."""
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
    """A binding that still pointed at megatron would pass the call test if megatron were installed.

    So the provenance of the callable is asserted separately, and it is the impl id that travels
    into the manifest: `OpBinding.impl_id` is the string `record_installs` attests, which is why the
    rename from `mcore_output_gate_fp32` was a digest bump rather than a cosmetic edit.
    """
    table = trainer_op_table(tiny_configs()["tiny_moe"])
    rope, gate = table["rope.apply"], table["attention.gate"]
    assert rope.fn.__module__.endswith("ops.attention.rope_sm90.rope_reference")
    assert gate.fn.__module__.endswith("ops.attention.attention_gate")
    assert rope.impl_id == "eager"
    assert gate.impl_id == "compiled_sigmoid_gate_fp32", "the vendored gate's impl id must not name mcore"


def test_host_module_source_names_no_megatron_import():
    """Static backstop for the dynamic test: no `import megatron` survives anywhere in host.py.

    The call test only exercises the paths it calls. This one reads the file, so a megatron import
    added to a binding no test happens to call still fails.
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
    """kernel-ownership.md §6's second acceptance line, as an assertion.

    Whole-directory rather than host.py alone: the previous version of this test watched one file,
    and a new binding in a sibling module would have walked straight past it. AST rather than grep,
    so a name inside a string or a comment cannot fail it and a real import cannot hide from it.
    """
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
