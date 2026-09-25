"""WHICH registered ``eager`` impls the reference arm actually proves, measured rather than assumed.

Every CPU parity proof in this tree -- the model folders' ``test_forward_parity_cpu.py``, the tree
invariants under ``checks/tests/`` -- builds BOTH of its sides out of ``ops/reference.py``. That is
the right shape for what those proofs are about (the COMPOSITION: row order, which mixer a row runs,
where the final norm sits), but it means none of them touches the impl the registry declares and the
accelerator arm resolves. ``ops/embed/eager.py::embed_lookup`` and ``ops/embed/reference.py::
ref_embed_lookup`` are two functions, and a proof that ran the second says nothing about the first.

For some op ids the two functions compute the same bits, and then the reference-composition proofs
DO cover the registered impl, transitively. For others they do not, and the reference arm is running
different arithmetic from the one production selects. Which of the two an op id is has been a matter
of reading a docstring; this file measures it.

So each case below is an EQUALITY or an INEQUALITY, and both are claims:

* an equality closes the gap -- the registered impl is bitwise the reference, so every proof written
  against the reference holds for it;
* an inequality states a gap that EXISTS -- the reference is a different rounding schedule, no CPU
  proof of the registered impl follows from it, and the proof it needs is elsewhere. Writing it as a
  passing assertion rather than a comment is the point: a gap nobody asserts is a gap that silently
  closes the day somebody "fixes" the reference to match, and the coverage claim moves without
  anyone deciding it should.

Comparison is on BIT PATTERNS, never ``allclose``: ``+0.0 == -0.0`` is true in float and false in
bits, and a rounding-schedule change is exactly what produces the difference.

CPU, no device, no kernel. Every function here is plain torch on both sides -- these are the op ids
whose accelerator "kernel" IS the eager statement -- so what this file measures on a CPU box is what
the 8xH100 node computes for them.
"""

from __future__ import annotations

import pytest
import torch

#: Small, ragged, and not a power of two in either dimension: a schedule that depended on the tiling
#: would show it here rather than on a round shape.
ROWS, WIDTH, VOCAB, EXPERTS = 48, 132, 500, 7

#: bf16 is the fleet's activation dtype, and it is where a fp32-upcast-then-round schedule and a
#: native-dtype one part company. A test written in fp32 would find every pair below equal.
DTYPE = torch.bfloat16


def _bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern. See the module docstring for why."""
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16,
            torch.float32: torch.int32, torch.float64: torch.int64}
    return t.contiguous().view(view[t.dtype]) if t.dtype in view else t.contiguous()


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return left.dtype == right.dtype and left.shape == right.shape and bool(torch.equal(_bits(left), _bits(right)))


def _differing(left: torch.Tensor, right: torch.Tensor) -> int:
    return int((_bits(left) != _bits(right)).sum())


@pytest.fixture
def inputs():
    """One seeded set of activations, shared by every case, so the cases compare like with like."""
    gen = torch.Generator().manual_seed(0x15E0)
    return {
        "x": (torch.randn(ROWS, WIDTH, generator=gen) * 2).to(DTYPE),
        "y": (torch.randn(ROWS, WIDTH, generator=gen) * 2).to(DTYPE),
        "embed_w": torch.randn(VOCAB, WIDTH, generator=gen).to(DTYPE),
        "ids": torch.randint(0, VOCAB, (ROWS,), generator=gen),
        "router_w": torch.randn(EXPERTS, WIDTH, generator=gen).to(DTYPE),
    }


# -- the gaps that are CLOSED: the registered impl is bitwise the reference -------------------------


def test_embed_lookup_eager_is_bitwise_the_reference_embedding(inputs):
    """``embed.lookup:eager`` == ``ref.embedding``, so the composition proofs cover the real impl."""
    from isoexec.ops.embed.eager import embed_lookup
    from isoexec.ops.embed.reference import ref_embed_lookup

    got, want = embed_lookup(inputs["ids"], inputs["embed_w"]), ref_embed_lookup(inputs["ids"], inputs["embed_w"])
    assert _same_bits(got, want), f"{_differing(got, want)} elements differ"


def test_residual_add_eager_is_bitwise_the_reference_add(inputs):
    """``residual.add.attn:eager`` and ``residual.add.mlp:eager`` are ONE callable, and it == ``ref.add``.

    Both op ids resolve ``ops/residual/eager.py::residual_add_megatron``, so one comparison settles
    two rows of the readiness matrix; the parametrization names both so the matrix can be read off
    the test ids.
    """
    from isoexec.ops.residual.eager import residual_add_megatron
    from isoexec.ops.residual.reference import ref_residual_add

    got, want = residual_add_megatron(inputs["x"], inputs["y"]), ref_residual_add(inputs["x"], inputs["y"])
    assert _same_bits(got, want), f"{_differing(got, want)} elements differ"


def test_route_score_eager_is_bitwise_the_reference_router_gemm(inputs):
    """``moe.route_score:deterministic_fp32_gemm`` == ``ref.router_gemm_fp32``.

    Two different spellings of the same contraction (``torch.mm`` on upcast operands against
    ``@`` on them), and the fp32 router is the one place in the mixture where a last-bit difference
    reorders a top-k rather than perturbing a sum -- so it is worth knowing they agree exactly.
    """
    from isoexec.ops.moe.eager import route_score_fp32
    from isoexec.ops.moe.reference import ref_route_score

    got = route_score_fp32(inputs["x"], inputs["router_w"])
    want = ref_route_score(inputs["x"], inputs["router_w"])
    assert got.dtype == torch.float32
    assert _same_bits(got, want), f"{_differing(got, want)} elements differ"


# -- the gaps that are OPEN, asserted so they cannot close by accident ------------------------------


def test_mlp_act_eager_is_NOT_the_reference_and_the_gap_is_real(inputs):
    """``mlp.act:eager`` is a DIFFERENT rounding schedule from ``ref.silu_mul``.

    ``ops/mlp/eager.py`` computes ``silu(g) * u`` at the activation dtype; ``ops/mlp/reference.py``
    upcasts both operands to fp32, multiplies there and rounds once. Both files say so. This case
    measures it, so that "the CPU parity proofs cover mlp.act" stays false out loud: they cover the
    reference, and the registered impl's own proof is the accelerator battery.
    """
    from isoexec.ops.mlp.eager import silu_mul_megatron
    from isoexec.ops.mlp.reference import ref_silu_mul

    got, want = silu_mul_megatron(inputs["x"], inputs["y"]), ref_silu_mul(inputs["x"], inputs["y"])
    assert got.dtype == want.dtype == DTYPE
    assert not _same_bits(got, want)
    # Not one straggler element: the schedules genuinely differ over a measurable fraction.
    assert _differing(got, want) > got.numel() // 100


def test_the_reference_arm_has_no_swish_gate_so_it_cannot_prove_eager_swish(inputs):
    """``ops/reference.py`` binds ONE ``attention.gate`` and it is the sigmoid.

    Qwen3.6-27B declares ``output_gate_type: "swish"`` and the accelerator arm selects
    ``attention.gate:eager_swish`` for it (``checks/tests/test_fleet_resolution_cpu.py`` pins that
    map). On a non-accelerator host the same component resolves ``ref.sigmoid_gate``, because the
    reference table states no swish and the gate fact does not select there -- so a CPU proof
    written against the reference agrees with itself about a function the checkpoint does not run.

    That is asserted here, at the op tier where the missing binding actually is, rather than only
    noted in the 27B folder's docstring: the two functions differ on nearly every element, so the
    substitution is not a last-bit matter, and if somebody adds the swish reference this case fails
    and the 27B's coverage claim gets revisited on purpose.
    """
    from isoexec.ops.attention.attention_gate import attention_gate_swish
    from isoexec.ops.attention.reference import bindings, ref_attention_gate

    assert bindings(plan=None)["attention.gate"].fn is ref_attention_gate
    swish, sigmoid = attention_gate_swish(inputs["x"], inputs["y"]), ref_attention_gate(inputs["x"], inputs["y"])
    assert not _same_bits(swish, sigmoid)
    assert _differing(swish, sigmoid) > (swish.numel() * 9) // 10
