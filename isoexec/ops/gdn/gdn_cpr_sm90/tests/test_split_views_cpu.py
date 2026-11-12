"""The SM90 engine can pass convolution column views without copying their values."""

import pytest
import torch

from isoexec.ops.gdn.gdn_cpr_sm90 import ops as G


def _bits(tensor):
    return tensor.contiguous().view(torch.uint8)


@pytest.mark.parametrize("tokens,hk,hv", [(0, 2, 4), (1, 1, 1), (7, 2, 4), (5, 2, 6), (65, 16, 16)])
def test_column_views_preserve_bits_and_storage(tokens, hk, hv, monkeypatch):
    def no_extension():
        raise AssertionError("splitting tensor views must not build a CUDA extension")

    monkeypatch.setattr(G, "extension", no_extension)
    width = (2 * hk + hv) * 128
    bits = (torch.arange(tokens * width, dtype=torch.int64) % 65536).to(torch.uint16)
    mixed = bits.view(torch.bfloat16).view(tokens, width)
    gate_bits = (torch.arange(tokens * hv * 4, dtype=torch.int64) % 65536).to(torch.uint16)
    gates = gate_bits.view(torch.bfloat16).view(tokens, hv * 4)
    a, b = gates[:, :2 * hv:2], gates[:, 2 * hv::2]
    got = G.split_qkv_views(mixed, hk, hv, a, b)
    assert got is not None
    q, k, v, ac, bc = got
    assert ac is a and bc is b
    assert len(G.split_qkv_views(mixed, hk, hv)) == 3
    for result, expected in zip((q, k, v), mixed.split((hk * 128, hk * 128, hv * 128), dim=1), strict=True):
        assert result.untyped_storage().data_ptr() == mixed.untyped_storage().data_ptr()
        assert torch.equal(_bits(result.flatten(1)), _bits(expected))
    assert q.shape == (tokens, hk, 128) and v.shape == (tokens, hv, 128)
    if tokens:
        mixed[:, 0] = 2
        assert torch.equal(q[:, 0, 0], mixed[:, 0])


@pytest.mark.parametrize("case", ["nonunit_stride", "unaligned_pointer", "unaligned_rows", "bad_width",
                                  "dtype", "one_gate", "gate_shape", "gate_dtype", "head_ratio"])
def test_layouts_needing_materialization_decline(case):
    hk, hv, tokens = 2, 4, 3
    width = (2 * hk + hv) * 128
    mixed = torch.zeros(tokens, width, dtype=torch.bfloat16)
    a, b = torch.zeros(tokens, hv, dtype=torch.bfloat16), torch.zeros(tokens, hv, dtype=torch.bfloat16)
    if case == "nonunit_stride":
        mixed = torch.zeros(tokens, width * 2, dtype=mixed.dtype)[:, ::2]
    elif case == "unaligned_pointer":
        mixed = torch.zeros(tokens * width + 1, dtype=mixed.dtype)[1:].view(tokens, width)
    elif case == "unaligned_rows":
        mixed = torch.zeros(tokens, width + 1, dtype=mixed.dtype)[:, :width]
    elif case == "bad_width":
        mixed = mixed[:, :-128]
    elif case == "dtype":
        mixed = mixed.float()
    elif case == "one_gate":
        b = None
    elif case == "gate_shape":
        b = b[:, :-1]
    elif case == "gate_dtype":
        a = a.float()
    else:
        hv = 3
    assert G.split_qkv_views(mixed, hk, hv, a, b) is None


def test_padded_aligned_rows_need_no_materialization():
    hk, hv, tokens, width = 2, 4, 3, 1024
    mixed = torch.randn(tokens, width + 8, dtype=torch.bfloat16)[:, :width]
    assert mixed.stride(0) != width
    got = G.split_qkv_views(mixed, hk, hv)
    assert got is not None
    assert all(tensor.stride(0) == mixed.stride(0) for tensor in got)
    assert all(tensor.untyped_storage().data_ptr() == mixed.untyped_storage().data_ptr() for tensor in got)
