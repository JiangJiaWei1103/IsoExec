"""NCCL fallbacks retain rank order, raw words and the original adjoints."""

import pytest
import torch

from isoexec.ops.collectives import byte_gather as B
from isoexec.ops.collectives import tp_bytes as T
from isoexec.runtimes.engine_ops import gather_vocab


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cpu_stays_on_the_existing_transport(dtype):
    x = torch.empty((3, 7), dtype=dtype)
    assert B.try_gather(x, 4, object()) is None
    assert B.try_gather(x, 4, object(), owner=torch.tensor([0, 1, 2])) is None


@pytest.mark.parametrize("out_dtype", [None, torch.float32, torch.float64])
def test_vocab_fallback_retains_words_and_optional_torch_conversion(monkeypatch, out_dtype):
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(4, -1)
    peers = [torch.roll(bits, rank, 1).view(torch.bfloat16) for rank in range(4)]
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    def collect(parts, x, group=None):
        _same(x, peers[0])
        for dst, src in zip(parts, peers):
            dst.copy_(src)
    monkeypatch.setattr(torch.distributed, "all_gather", collect)
    expected = torch.cat(peers, dim=-1)
    if out_dtype is not None:
        expected = expected.to(out_dtype)
    _same(gather_vocab(peers[0], object(), out_dtype=out_dtype), expected)


def test_unsharded_vocab_retains_the_original_identity():
    x = torch.randn(2, 4, dtype=torch.bfloat16)
    assert gather_vocab(x, None) is x
    _same(gather_vocab(x, None, out_dtype=torch.float32), x.float())


class _CudaMetadataOnly(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def test_vocab_default_does_not_select_the_new_transport(monkeypatch):
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).as_subclass(_CudaMetadataOnly)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(B, "try_gather", lambda *args, **kw: pytest.fail("vLLM default changed transport"))
    def collect(parts, value, group=None):
        for part in parts:
            part.copy_(value)
    monkeypatch.setattr(torch.distributed, "all_gather", collect)
    _same(gather_vocab(x, object()), torch.cat([x]*4, dim=-1))


def test_explicit_vocab_fp32_can_use_the_new_transport(monkeypatch):
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).as_subclass(_CudaMetadataOnly)
    wanted = torch.cat([x]*4, dim=-1).float()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 4)
    def collect(value, world, group, *, out_dtype):
        assert value is x and world == 4 and out_dtype == torch.float32
        return wanted
    monkeypatch.setattr(B, "try_gather", collect)
    monkeypatch.setattr(torch.distributed, "all_gather", lambda *args, **kw: pytest.fail("P2P output was ignored"))
    assert gather_vocab(x, object(), out_dtype=torch.float32) is wanted


def test_column_default_keeps_the_existing_transport(monkeypatch):
    x = torch.arange(15, dtype=torch.float32).reshape(3, 5).requires_grad_()
    peers = [x.detach() + rank*100 for rank in range(4)]
    def collect(flat, value, group=None):
        flat.copy_(torch.cat(peers))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", collect)
    monkeypatch.setattr(B, "try_gather", lambda *args, **kw: pytest.fail("generic column gather changed transport"))
    with torch.no_grad():
        got = T._make_all_gather(4, object())(x, select=(1, 3))
    _same(got, torch.cat(peers[1:3], dim=-1))


def test_owner_fallback_retains_exact_forward_and_masks_gradients(monkeypatch):
    peers = [torch.arange(15, dtype=torch.float32).reshape(3, 5) + rank*100 for rank in range(4)]
    def collect(flat, value, group=None):
        flat.copy_(torch.cat(peers))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", collect)
    owner = torch.tensor([3, 0, 2])
    local = peers[2].clone().requires_grad_()
    got = T._OwnerSelect.apply(local, owner, 2, 4, object())
    _same(got, torch.stack([peers[rank][row] for row, rank in enumerate(owner)]))
    got.sum().backward()
    _same(local.grad, (owner == 2).float()[:, None].expand_as(local))


def test_embedding_without_grad_skips_the_unused_context(monkeypatch):
    def collect(flat, value, group=None):
        flat.copy_(value.repeat(4, 1))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", collect)
    monkeypatch.setattr(T._OwnerSelect, "apply", lambda *args: pytest.fail("unused inference context"))
    calls = []
    def p2p(local, tp, group, *, owner):
        calls.append(owner)
        return local.clone()
    monkeypatch.setattr(B, "try_gather", p2p)
    weight = torch.nn.Parameter(torch.arange(20, dtype=torch.float32).reshape(4, 5))
    fn = T._make_vocab_parallel_embed(torch.nn.functional.embedding, 4, 0, object(), byte_p2p=True)
    ids = torch.tensor([0, 7, 14])
    with torch.no_grad():
        got = fn(ids, weight)
    _same(got, weight.detach()[torch.tensor([0, 3, 3])])
    assert len(calls) == 1 and torch.equal(calls[0], torch.tensor([0, 1, 3]))


@pytest.mark.parametrize("byte_p2p,grad_enabled", [(False, False), (False, True), (True, True)])
def test_default_and_grad_enabled_embedding_leave_p2p_unused(monkeypatch, byte_p2p, grad_enabled):
    def collect(flat, value, group=None):
        flat.copy_(value.repeat(4, 1))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", collect)
    monkeypatch.setattr(B, "try_gather", lambda *args, **kw: pytest.fail("unrequested P2P path"))
    weight = torch.nn.Parameter(torch.arange(20, dtype=torch.float32).reshape(4, 5))
    fn = T._make_vocab_parallel_embed(torch.nn.functional.embedding, 4, 0, object(), byte_p2p=byte_p2p)
    with torch.set_grad_enabled(grad_enabled):
        out = fn(torch.tensor([0, 7, 14]), weight)
    _same(out, weight.detach()[torch.tensor([0, 3, 3])])
    if grad_enabled:
        out.sum().backward()
        _same(weight.grad, torch.tensor([[1.]*5, [0.]*5, [0.]*5, [0.]*5]))
