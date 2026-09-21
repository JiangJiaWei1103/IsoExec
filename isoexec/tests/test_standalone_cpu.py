"""The installed public package has no dependency on a training framework."""

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from isoexec.models import ResolutionError, _folder_for


def test_public_import_has_no_framework_or_cuda_side_effect():
    program = """
import sys
for name in ('skyrl', 'verl', 'vllm', 'sglang', 'megatron'):
    sys.modules[name] = None
import isoexec
from isoexec import build, register, weights, load, names, handshake, check, IsoExecConfig
import torch
assert not torch.cuda.is_initialized()
assert all(callable(f) for f in (build, register, weights, load, names, handshake, check))
assert IsoExecConfig().precision == 'bf16_cublaslt'
assert IsoExecConfig().policy(True).bound == 0.0
assert IsoExecConfig().scoring == 'contracted'
"""
    result = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("raw", [
    {"model_type": "llama", "num_experts": 8},
    {"model_type": "llama", "hidden_size": 5120},
    {"model_type": "qwen3_5_not_supported"},
    {"model_type": "other", "output_gate_type": "swish"},
])
def test_unknown_model_is_not_admitted_by_dimension_or_expert_count(raw):
    with pytest.raises(ResolutionError, match="no model folder"):
        _folder_for(raw)


def test_owned_reduction_kernels_match_recorded_source_bytes():
    root = Path(__file__).resolve().parents[1] / "ops/mm"
    source = (root / "batch_invariant_reductions.py").read_text()
    lines = source.splitlines()
    recorded = json.loads((root / "batch_invariant_reductions.json").read_text())["symbols_sha256"]
    actual = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        actual[node.name] = hashlib.sha256("\n".join(lines[start - 1:node.end_lineno]).encode()).hexdigest()
    assert actual == recorded


def test_owned_conv_metadata_preserves_recorded_source():
    root = Path(__file__).resolve().parents[1] / "ops/gdn/gdn_sm90"
    source = (root / "conv_metadata.py").read_text()
    recorded = json.loads((root / "conv_metadata.json").read_text())
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    function = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    for original, replacement in recorded["substitutions"].items():
        assert function.count(replacement) == 1
        function = function.replace(replacement, original)
    assert hashlib.sha256(function.encode()).hexdigest() == recorded["sha256"]


def _framework_import_violations(root):
    violations = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        # Standalone diagnostic executables moved here from repository tools/.
        # Core debug and refusal modules remain subject to the library boundary.
        if relative.parts[0] == "integrations" or relative.parts[:2] == ("debug", "tools"):
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            targets = ([node.module] if isinstance(node, ast.ImportFrom)
                       else [item.name for item in node.names] if isinstance(node, ast.Import) else [])
            if any(name and name.split(".")[0] in ("skyrl", "verl") for name in targets):
                violations.append(f"{relative}:{node.lineno}")
    return violations


def test_framework_imports_stay_inside_their_adapters():
    violations = _framework_import_violations(Path(__file__).resolve().parents[1])
    assert not violations, violations


def test_framework_import_boundary_still_covers_debug_runtime(tmp_path):
    for relative in (
        "debug/refusal/capture.py", "debug/install.py",
        "debug/tools/investigation.py", "integrations/skyrl/adapter.py",
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import skyrl\n")
    assert set(_framework_import_violations(tmp_path)) == {
        "debug/refusal/capture.py:1", "debug/install.py:1",
    }
