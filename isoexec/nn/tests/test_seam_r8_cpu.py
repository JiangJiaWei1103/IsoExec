"""L0 (CPU): the nn residual seam at n_streams == 1 is the SAME aten graph as ``h + f(norm(h))`` (R8).

The twin of ``isoexec/tests/test_seam_r8_cpu.py``, which asserts R8 of the INCUMBENT ``common.Block``.
This one asserts it of ``nn.DecoderBlock``, which is the row every shipped folder composes and the
one a host actually runs.

``DecoderBlock.forward`` runs the seam inline -- pre-norm, sublayer, residual add -- so the block
itself is traced against a hand-written reference with a ``TorchDispatchMode`` collecting the aten
op sequence. The sequences must be IDENTICAL and the outputs bitwise equal. Sequence equality is
the half a bitwise gate cannot supply: a seam that grew a ``contiguous()``, split one cast into two,
or reordered the round and the add can still produce the same bits on these inputs, and only the
graph shows it.

A row has both sublayers, so each trace covers both seams composed; the parameter is the MLP
sublayer's output dtype, which is what distinguishes the two cases -- the attention seam takes a
bf16 sublayer output, the MoE seam an fp32 one that the seam rounds once.

There is deliberately no incumbent-versus-component trace here. Both files compare their tier
against the SAME hand-written reference, so agreement with it is agreement with each other, and a
third comparison would only restate the first two.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from isoexec.nn import DecoderBlock, place, resolved_ops
from isoexec.ops.norms.reference import ref_rms_zero_centered
from isoexec.ops.residual.reference import ref_residual_add
from isoexec.ops.table import OpTable

from . import _fixtures as F

T = 11


class _AtenLog(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func.overloadpacket))
        return func(*args, **(kwargs or {}))


class _Stub(nn.Module):
    """A stand-in sublayer producing the declared boundary dtype (both call shapes: the mixer is
    called ``(x, seq)``, the MLP ``(x, seq, aux)``).

    A stub and not a real mixer on purpose: the subject is the SEAM, and a real mixer would put its
    own hundred ops into the trace and hide the four this file is about.
    """

    def __init__(self, weight: torch.Tensor, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.w, self.out_dtype = weight, out_dtype

    def forward(self, x, seq=None, aux=None):
        return (x.float() @ self.w.float().t()).to(self.out_dtype)


def _trace(fn):
    with _AtenLog() as log:
        out = fn()
    return log.ops, out


def _block(mlp_out_dtype: torch.dtype):
    """A PLACED ``nn.DecoderBlock`` whose two residual adds are real resolutions.

    Placement is what fills the two seam slots, and it is the whole point of tracing this class
    rather than a bare ``h + y``: the row runs ``residual.add.attn`` and ``residual.add.mlp`` as
    ops with owners a peer comparison can read, and R8 says that costs the graph nothing.
    """
    torch.manual_seed(0)
    H, eps = F.HIDDEN, F.EPS
    h = (torch.randn(T, H) * 0.7).to(torch.bfloat16)
    w_attn = (torch.randn(H) * 0.05).to(torch.bfloat16)
    w_mlp = (torch.randn(H) * 0.05).to(torch.bfloat16)
    mixer = _Stub((torch.randn(H, H) * 0.05).to(torch.bfloat16), torch.bfloat16)
    mlp = _Stub((torch.randn(H, H) * 0.05).to(torch.bfloat16), mlp_out_dtype)
    block = DecoderBlock(mixer=mixer, mlp=mlp, hidden=H, eps=eps, device="cpu")
    place(block, F.placement(), prefix=F.NS, op_table=OpTable(mode="reference"))
    for p in block.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        block.pre_attn_norm.weight.copy_(w_attn)
        block.pre_mlp_norm.weight.copy_(w_mlp)
    return block, h, (mixer, mlp), (w_attn, w_mlp), eps


def _run(mlp_out_dtype: torch.dtype):
    block, h, (mixer, mlp), (w_attn, w_mlp), eps = _block(mlp_out_dtype)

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


@pytest.mark.parametrize("mlp_out_dtype", [torch.bfloat16, torch.float32])
def test_the_seam_moves_no_bytes_of_its_own(mlp_out_dtype):
    """No ``cat``, ``clone``, ``copy_`` or ``contiguous`` anywhere in the row.

    The graph equality above already implies it, and it is asserted separately because it is the
    property that decays silently: a seam that starts materializing its input is bit-neutral, costs
    two full-width copies per row per forward, and would only turn the equality above red long
    after somebody had also "fixed" the reference to match.
    """
    ops_seam, _out, _ops_ref, _ref = _run(mlp_out_dtype)
    assert [o for o in ops_seam if o in ("aten.cat", "aten.copy_", "aten.clone", "aten.contiguous")] == []


def test_the_seam_holds_two_gammas_and_runs_exactly_two_ops_of_its_own():
    """What the row itself owns: the two pre-norm gammas, and the two residual adds.

    The incumbent twin reads the same statement off ``record_sites`` (``pre_norm`` then
    ``residual``, per seam). Here it is read off the module that executes -- the parameters it
    registers and the slots it fills -- which is the tier's whole premise.
    """
    block, *_ = _block(torch.bfloat16)
    own = [n for n, _ in block.named_parameters() if not n.startswith(("mixer.", "mlp."))]
    assert own == ["pre_attn_norm.weight", "pre_mlp_norm.weight"]
    assert dict(block.tensor_axes()) == {}
    seams = resolved_ops(block)[F.NS]
    assert [r.op for r in seams.values()] == ["residual.add.attn", "residual.add.mlp"]
    assert block.slots.unfilled() == {}
