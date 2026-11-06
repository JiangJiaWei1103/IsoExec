"""L0 (CPU): bounded C-order byte pieces, the reader behind bitwise model-image comparison.

The pieces concatenate to the tensor's logical bytes whatever its strides, no piece exceeds the
bound, and the comparison built on them sees bit differences numerical equality cannot.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.checks import weights as W
from isoexec.checks.weights import TensorBytesError


def _oracle(tensor: torch.Tensor) -> bytes:
    """Independent, deliberately unbounded oracle for these small CPU inputs."""
    return tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _bytes(tensor: torch.Tensor) -> bytes:
    return b"".join(chunk.numpy().tobytes() for chunk in W._byte_chunks(tensor))


def _same_bytes(left: torch.Tensor, right: torch.Tensor) -> bool:
    from isoexec.sync.optimizer_binding import same_model_image

    return same_model_image(left, right)


def test_noncontiguous_views_are_read_in_bounded_pieces_in_c_order(monkeypatch: pytest.MonkeyPatch) -> None:
    original = torch.arange(17 * 23 * 5, dtype=torch.float32).reshape(17, 23, 5)
    value = original[1::2, :, 1::2]
    expected = _oracle(value)
    assert _bytes(value) == expected
    monkeypatch.setattr(W, "_CHUNK_BYTES", 97)
    contiguous, cpu = torch.Tensor.contiguous, torch.Tensor.cpu
    copied = []

    def bounded_contiguous(tensor: torch.Tensor, *args, **kwargs):
        assert tensor.numel() * tensor.element_size() <= 97
        return contiguous(tensor, *args, **kwargs)

    def bounded_cpu(tensor: torch.Tensor, *args, **kwargs):
        copied.append(tensor.numel() * tensor.element_size())
        assert copied[-1] <= 97
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", bounded_contiguous)
    monkeypatch.setattr(torch.Tensor, "cpu", bounded_cpu)
    assert _bytes(value) == expected
    assert len(copied) > 1 and sum(copied) == value.numel() * value.element_size()


def test_equal_shapes_are_cut_at_the_same_places(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(W, "_CHUNK_BYTES", 64)
    left = torch.arange(40 * 6, dtype=torch.float32).reshape(40, 6)
    right = torch.arange(40 * 12, dtype=torch.float32).reshape(40, 12)[:, ::2]
    cuts = [chunk.numel() for chunk in W._byte_chunks(left)]
    assert len(cuts) > 1
    assert cuts == [chunk.numel() for chunk in W._byte_chunks(right)]


def test_bit_differences_numerical_equality_cannot_see_are_seen() -> None:
    value = torch.tensor([0, 0x7FC00001], dtype=torch.int32).view(torch.float32)
    assert _same_bytes(value[:1], value[:1].clone())
    changed = value.clone()
    changed.view(torch.int32)[0] = -(2**31)  # +0 -> -0; numerical equality cannot attest it.
    assert torch.equal(value[:1], changed[:1])
    assert not _same_bytes(value[:1], changed[:1])
    assert _bytes(value) != _bytes(changed)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["stride2", "expanded", "empty", "one_row_column"])
def test_singleton_and_empty_strides_preserve_logical_bytes(dtype, layout):
    value = {
        "stride2": lambda: torch.arange(4, dtype=dtype)[::2][1:],
        "expanded": lambda: torch.tensor(0.5, dtype=dtype).expand(1),
        "empty": lambda: torch.empty_strided((0,), (2,), dtype=dtype),
        "one_row_column": lambda: torch.arange(4, dtype=dtype).reshape(1, 4)[:, 1:2],
    }[layout]()
    dense = value.clone(memory_format=torch.contiguous_format)
    assert _bytes(value) == _oracle(dense)
    assert _same_bytes(value, dense)
    if value.numel():
        changed = dense.clone()
        changed.reshape(-1)[0] += 1
        assert not _same_bytes(value, changed)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_default_four_mib_strided_singleton_tail_remains_bounded(dtype, monkeypatch):
    limit = W._CHUNK_BYTES // torch.empty((), dtype=dtype).element_size()
    value = torch.arange((limit + 1) * 2, dtype=torch.float32).to(dtype)[::2]
    dense = value.clone(memory_format=torch.contiguous_format)
    expected = _bytes(dense)
    original = torch.Tensor.clone
    copied = []

    def bounded_clone(tensor, *args, **kwargs):
        copied.append(tensor.numel() * tensor.element_size())
        assert copied[-1] <= W._CHUNK_BYTES
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", bounded_clone)
    assert _bytes(value) == expected
    assert copied and min(copied) == value.element_size()


def test_a_tensor_without_real_bytes_refuses():
    with pytest.raises(TensorBytesError, match="real, strided, unquantized") as exc:
        list(W._byte_chunks(torch.empty(4, device="meta")))
    assert isinstance(exc.value, Refusal)
