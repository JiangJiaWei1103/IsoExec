"""Forward-only SM100 adapters reject gradients before touching CUDA resources."""

import pytest
import torch


def test_packed_mla_refuses_requires_grad_before_shape_or_device_checks():
    from isoexec.ops.attention.mla_sm100.ops import mla_sm100_attention

    x = torch.empty(1, requires_grad=True)
    with pytest.raises(RuntimeError, match="forward-only; no backward"):
        mla_sm100_attention(x, x, x, x, x, x, seq_lens=(1,), scale=1.0, seg_tokens=128)


def test_fused_qk_refuses_requires_grad_before_extension_load():
    from isoexec.ops.attention.rope_sm100.ops import qk_norm_rope

    x = torch.empty(1, requires_grad=True)
    with pytest.raises(RuntimeError, match="forward-only; deterministic weight gradients"):
        qk_norm_rope(x, x, x, x, None, None, 1e-6)
