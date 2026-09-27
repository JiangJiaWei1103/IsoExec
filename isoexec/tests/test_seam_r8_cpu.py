"""L0 (CPU): the residual seam at n_streams == 1 is the SAME aten graph as ``h + f(norm(h))`` (R8).

``Block.forward`` runs the seam inline -- pre-norm, sublayer, residual add -- so the block itself is
traced against a hand-written reference with a TorchDispatchMode collecting the aten op sequence.
The sequences must be identical AND the outputs bitwise equal. A row has both sublayers, so the
trace covers both seams composed; the parameter is the MLP sublayer's output dtype, which is what
distinguishes the two cases -- the attention seam takes a bf16 sublayer output, the MoE seam an fp32
one that the seam rounds once.
"""

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from isoexec.tests.incumbent.block import Block
from isoexec.ops.norms.reference import ref_rms_zero_centered
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.ops.residual.reference import ref_residual_add
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import record_sites


class _AtenLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func.overloadpacket))
        return func(*args, **(kwargs or {}))


class _Stub(nn.Module):
    """A stand-in sublayer producing the declared boundary dtype (both call shapes: the mixer is
    called ``(x, seq)``, the MLP ``(x, seq, aux)``)."""

    def __init__(self, weight: torch.Tensor, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.w, self.out_dtype = weight, out_dtype

    def forward(self, x, seq=None, aux=None):
        return (x.float() @ self.w.float().t()).to(self.out_dtype)


def _trace(fn):
    with _AtenLog() as log:
        out = fn()
    return log.ops, out


def _run(mlp_out_dtype):
    cfg = tiny_configs()["tiny_moe"]
    block = Block(cfg, cfg.layers[0], 0, "lm.layers.0", reference_table(), torch.device("cpu"))
    for p in block.parameters():
        p.requires_grad_(False)
    torch.manual_seed(0)
    H, eps = cfg.hidden, cfg.rms_eps
    h = (torch.randn(11, H) * 0.7).to(torch.bfloat16)
    w_attn = (torch.randn(H) * 0.05).to(torch.bfloat16)
    w_mlp = (torch.randn(H) * 0.05).to(torch.bfloat16)
    mixer = _Stub((torch.randn(H, H) * 0.05).to(torch.bfloat16), torch.bfloat16)
    mlp = _Stub((torch.randn(H, H) * 0.05).to(torch.bfloat16), mlp_out_dtype)
    block.mixer, block.mlp = mixer, mlp
    block.pre_attn_norm.weight.copy_(w_attn)
    block.pre_mlp_norm.weight.copy_(w_mlp)

    def reference():
        y = ref_residual_add(h, mixer(ref_rms_zero_centered(h, w_attn, eps)))
        return ref_residual_add(y, mlp(ref_rms_zero_centered(y, w_mlp, eps)))

    ops_seam, out_seam = _trace(lambda: block(h, None))
    ops_ref, out_ref = _trace(reference)
    return ops_seam, out_seam, ops_ref, out_ref


def test_seam_attn_same_aten_graph_and_bits():
    ops_seam, out_seam, ops_ref, out_ref = _run(torch.bfloat16)
    assert ops_seam == ops_ref, (ops_seam, ops_ref)
    assert out_seam.dtype == torch.bfloat16
    assert torch.equal(out_seam.view(torch.int16), out_ref.view(torch.int16))
    assert any("rms_norm" in o or "rsqrt" in o for o in ops_seam) and "aten.add" in ops_seam


def test_seam_mlp_fp32_sublayer_boundary_cast_same_graph_and_bits():
    ops_seam, out_seam, ops_ref, out_ref = _run(torch.float32)
    assert ops_seam == ops_ref, (ops_seam, ops_ref)
    assert out_seam.dtype == torch.bfloat16  # ONE bf16 round after the sublayer's boundary cast
    assert torch.equal(out_seam.view(torch.int16), out_ref.view(torch.int16))
    assert "aten._to_copy" in ops_seam  # the declared boundary cast is visible in the graph


def test_seam_has_no_parameters_of_its_own():
    cfg = tiny_configs()["tiny_moe"]
    block = Block(cfg, cfg.layers[0], 0, "lm.layers.0", reference_table(), torch.device("cpu"))
    seam_params = [n for n, _ in block.named_parameters() if not n.startswith(("mixer.", "mlp."))]
    assert seam_params == ["pre_attn_norm.weight", "pre_mlp_norm.weight"]
    for seam in ("seam_attn", "seam_mlp"):
        stages = [f.rsplit(".", 1)[1] for f, _ in record_sites(cfg, 0) if f".{seam}." in f]
        assert stages == ["pre_norm", "residual"], (seam, stages)
