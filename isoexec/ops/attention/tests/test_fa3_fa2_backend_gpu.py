"""Actual pinned H100 operator proof; not a distributed model/optimizer claim."""

import pytest
import torch
from typing import Protocol, cast
from torch.nn import attention
from torch.nn.attention import varlen

from isoexec.ops.attention import fa3_fa2_backend_v213 as backend


class _Varlen(Protocol):
    def __call__(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                 cu_q: torch.Tensor, cu_k: torch.Tensor, max_q: int, max_k: int,
                 *, scale: float, num_splits: int, enable_gqa: bool,
                 window_size: tuple[int, int]) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def test_native_h100_hybrid_preserves_fa3_forward_and_repeats_gradients():
    if (str(torch.__version__) != '2.13.0+cu130' or not torch.cuda.is_available()
            or 'H100' not in torch.cuda.get_device_properties(0).name):
        pytest.skip('Native numerical selector requires the qualified H100 SDK')
    previous = attention.current_flash_attention_impl()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original, _ = backend.sdk_forward()
    # The preceding real SDK ABI admission checks these version-specific public
    # keywords; local Torch stubs can describe an older varlen signature.
    native_varlen = cast(_Varlen, varlen.varlen_attn)
    generator = torch.Generator(device='cuda').manual_seed(42)
    q = torch.randn((200, 4, 256), dtype=torch.bfloat16, device='cuda', generator=generator)
    k = torch.randn((200, 1, 256), dtype=torch.bfloat16, device='cuda', generator=generator)
    v = torch.randn(k.shape, dtype=k.dtype, device=k.device, generator=generator)
    upstream = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=generator)
    cu = torch.tensor([0, 64, 132, 200], dtype=torch.int32, device='cuda')
    try:
        backend.activate()
        with torch.no_grad():
            fa3, *_ = original(q, k, v, cu, cu, 68, 68, 0., True, False,
                               scale=256**-.5, window_size_left=-1, window_size_right=0, num_splits=1)
        first: tuple[torch.Tensor, ...] | None = None
        for _ in range(8):
            inputs = tuple(value.detach().clone().requires_grad_() for value in (q, k, v))
            query, key, value = inputs
            output = native_varlen(query, key, value, cu, cu, 68, 68, scale=256**-.5,
                                        num_splits=1, enable_gqa=True, window_size=(-1, 0))
            assert isinstance(output, torch.Tensor)
            gradients = torch.autograd.grad(output, inputs, upstream)
            values = (output, *gradients)
            assert torch.equal(output.view(torch.uint16), fa3.view(torch.uint16))
            if first is None:
                first = tuple(value.detach().clone() for value in values)
            for got, expected in zip(values, first, strict=True):
                assert torch.isfinite(got).all()
                assert torch.equal(got.view(torch.uint16), expected.view(torch.uint16))
        # Independent public CPU FP64 attention; no FA2/FA3 result is its oracle.
        inputs64 = tuple(value.detach().cpu().double().requires_grad_() for value in (q, k, v))
        oq, ok, ov = inputs64
        pieces = []
        for start, stop in ((0, 64), (64, 132), (132, 200)):
            query = oq[start:stop].transpose(0, 1)
            key = ok[start:stop].repeat_interleave(4, dim=1).transpose(0, 1)
            value = ov[start:stop].repeat_interleave(4, dim=1).transpose(0, 1)
            scores = (query @ key.transpose(-1, -2)) * (256**-.5)
            mask = torch.ones((stop-start, stop-start), dtype=torch.bool).triu(1)
            pieces.append((scores.masked_fill(mask, -torch.inf).softmax(-1) @ value).transpose(0, 1))
        expected = torch.cat(pieces)
        gradients64 = torch.autograd.grad(expected, inputs64, upstream.cpu().double())
        assert first is not None
        for got, target in zip(first, (expected, *gradients64), strict=True):
            error = (got.cpu().double() - target.detach()).norm() / target.detach().norm()
            assert float(error) < .01
    finally:
        torch.cuda.synchronize()
        if attention.current_flash_attention_impl() == backend.RECIPE:
            attention.restore_flash_attention_impl()
        backend._HANDLE = None
        if previous is not None:
            attention.activate_flash_attention_impl(previous)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
