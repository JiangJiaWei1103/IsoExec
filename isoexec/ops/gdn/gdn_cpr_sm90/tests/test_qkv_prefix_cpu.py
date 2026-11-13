"""Only a real adjacent q/k/v prefix is exposed as a row-strided read view."""

import pytest
import torch

from isoexec.ops.gdn.gdn_cpr_sm90.ops import adjacent_qkv_view


def _views(packed, hk=4, hv=8):
    kd, vd = hk*128, hv*128
    return (packed[:, :kd].unflatten(1, (hk, 128)),
            packed[:, kd:2*kd].unflatten(1, (hk, 128)),
            packed[:, 2*kd:2*kd+vd].unflatten(1, (hv, 128)))


@pytest.mark.parametrize("n,hv", [(1, 8), (2, 8), (176, 12), (400, 8)])
def test_packed_qkv_prefix_is_the_exact_cat_words_without_copy(n,hv):
    width = (8+2*hv)*128+2*hv
    packed = torch.randint(-32768, 32767, (n, width), dtype=torch.int16).view(torch.bfloat16)
    q, k, v = _views(packed, hv=hv)
    joined = adjacent_qkv_view(q,k,v)
    expected = torch.cat([t.flatten(1) for t in (q,k,v)], dim=1)
    assert joined is not None
    assert joined.data_ptr() == q.data_ptr()
    assert n==1 or joined.stride(0) == packed.stride(0)
    assert torch.equal(joined.contiguous().view(torch.int16), expected.view(torch.int16))
    packed[0,0] = 3
    assert joined[0,0] == 3


def test_independent_storage_nonadjacent_columns_and_bad_strides_decline():
    packed = torch.zeros(3, (8+2*8)*128+16, dtype=torch.bfloat16)
    q,k,v = _views(packed)
    assert adjacent_qkv_view(q.clone(),k,v) is None
    assert adjacent_qkv_view(q,v,k) is None
    assert adjacent_qkv_view(q,k,v[:, :, ::2]) is None
    assert adjacent_qkv_view(q,k,v[:2]) is None
    assert adjacent_qkv_view(q,k,v.float()) is None
    unaligned = torch.zeros(3, packed.shape[1]+1, dtype=torch.bfloat16)[:, 1:]
    assert adjacent_qkv_view(*_views(unaligned)) is None


def test_empty_and_tensor_subclasses_decline_without_storage_queries():
    empty = torch.empty(0, 4096, dtype=torch.bfloat16)
    assert adjacent_qkv_view(*_views(empty)) is None
    meta = torch.empty(3, 4096, device="meta", dtype=torch.bfloat16)
    assert adjacent_qkv_view(*_views(meta)) is None
