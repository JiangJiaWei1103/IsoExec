"""Allocation defaults and auxiliary Tensor attributes fail the production lint."""

from isoexec.checks.lint import (
    scan_tensor_ownership,
    tensor_ownership_violations,
)


def test_tensor_ownership_tree_is_clean():
    assert tensor_ownership_violations() == []


def test_allocation_and_tensor_alias_negatives(tmp_path):
    path = tmp_path / "kernel.py"
    path.write_text('''
import torch

def kernel(x: torch.Tensor):
    a = torch.empty(4, dtype=torch.float32)
    b = torch.zeros(4, device="cpu")
    good = torch.ones(4, dtype=torch.float32, device="cpu")
    alias = x
    setattr(alias, "rows", good)
    setattr(torch.zeros(4, dtype=torch.int64, device="cpu"), "metadata", 1)
    return a, b

def model(x: ModelConfig):
    setattr(x, "metadata", 1)
''')
    problems = scan_tensor_ownership(str(path), "ops/kernel.py")
    assert sum("IMPLICIT TENSOR ALLOCATION" in p for p in problems) == 2
    assert sum("TENSOR ATTRIBUTE" in p for p in problems) == 2
    assert len(problems) == 4
