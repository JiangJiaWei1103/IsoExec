"""The unchanged row-parallel expression determines when a root store may be BF16."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize('bf16_leaves', [False, True])
@pytest.mark.parametrize('tp_size', [1, 2, 4, 8])
@pytest.mark.parametrize('has_bias', [False, True])
@pytest.mark.parametrize('out_dtype', [torch.bfloat16, torch.float32])
def test_row_parallel_root_cast_preserves_expression(bf16_leaves, tp_size, has_bias, out_dtype):
    source = (Path(__file__).parents[1] / 'pik/linear.py').read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'row_parallel_linear')
    part = torch.tensor([[1.00390625, -0.0, -1.00390625], [2.0078125, 0.0, -2.0078125]])
    if bf16_leaves and tp_size == 8:
        part = part.bfloat16()
    bias = torch.full((3,), 2**-8) if has_bias else None
    plan = SimpleNamespace(bf16_leaves=bf16_leaves, leaves_per_rank=lambda tp: 8 // tp)
    calls = []

    def reduce(partial, **kwargs):
        calls.append('separate')
        return partial.clone()

    def rounded(partial, **kwargs):
        calls.append('rounded')
        return partial.bfloat16()

    namespace = dict(torch=torch, DEFAULT_PLAN=plan, ti_gemm=lambda *args, **kwargs: part.clone(),
                     p2p_available=lambda group: False, tree_all_reduce=reduce, tree_all_reduce_rounded=rounded)
    exec('from __future__ import annotations\n' + ast.get_source_segment(source, node), namespace)  # noqa: S102
    got = namespace['row_parallel_linear'](torch.zeros((2, 4), dtype=torch.bfloat16),
        torch.zeros((3, 4), dtype=torch.bfloat16), bias, plan=plan, tp_size=tp_size, out_dtype=out_dtype)
    expected = part.clone()
    if bf16_leaves:
        expected = expected.bfloat16()
    if bias is not None:
        expected = expected + bias.to(expected.dtype)
    expected = expected.to(out_dtype)
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    want = tp_size > 1 and bias is None and part.dtype == torch.float32 and out_dtype == torch.bfloat16
    assert calls == ([] if tp_size == 1 else ['rounded' if want else 'separate'])
