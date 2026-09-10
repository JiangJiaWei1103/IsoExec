"""L0 (CPU): the engine GDN core's ``[T, q|k|v]`` operand is a VIEW of the fused in_proj output.

``adjacent_columns`` returns the one row-major view when the parts are adjacent column slices of one
storage (what ``common/gdn.py::_in_proj`` hands out), and ``None`` -- so the caller cats -- for
anything else: a gap, a different row stride, a foreign storage, a non-unit last stride.
"""

import torch

from isoexec.runtimes.vllm.wrapper import adjacent_columns


def test_adjacent_slices_are_one_view_with_the_same_bytes():
    out = torch.randn(7, 40).to(torch.bfloat16)
    q, k, v, z = out[:, :8], out[:, 8:16], out[:, 16:32], out[:, 32:]
    m = adjacent_columns(q, k, v)
    assert m is not None and m.shape == (7, 32) and m.stride() == (40, 1) and m.data_ptr() == q.data_ptr()
    assert torch.equal(m.view(torch.int16), torch.cat([q, k, v], -1).view(torch.int16))
    # the 3-D forms the stages carry reshape back to the same 2-D views
    q3 = q.reshape(7, 2, 4)
    assert adjacent_columns(q3.reshape(7, -1), k, v) is not None
    del z


def test_non_adjacent_or_foreign_parts_return_none():
    out = torch.randn(5, 24).to(torch.bfloat16)
    q, k, v = out[:, :8], out[:, 8:16], out[:, 16:]
    assert adjacent_columns(q, v) is None  # gap
    assert adjacent_columns(k, q, v) is None  # wrong order
    assert adjacent_columns(q, k, torch.randn(5, 8).to(torch.bfloat16)) is None  # foreign storage
    assert adjacent_columns(q.t(), k.t()) is None  # non-unit last stride
    assert adjacent_columns(q, k.float()) is None  # dtype
    assert adjacent_columns(q, k[:4]) is None  # row count
    assert adjacent_columns(q.contiguous(), k.contiguous()) is None  # separate storages
