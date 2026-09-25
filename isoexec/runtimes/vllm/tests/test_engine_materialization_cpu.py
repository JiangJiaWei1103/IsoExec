"""L0 (CPU): two engine claims that were stated through the Stack arm, re-pointed at the component.

Both were real and both are still true; only the tier they were written against is gone.

1. **The engine's GDN core receives PRE-CONV column views, bitwise.** Stated before as
   ``runtimes/vllm/tests/test_bindings_cpu.py::test_conv_subsumption_is_pure_data_movement_on_cpu``,
   over a ``Stack`` built from ``engine_op_table``. The claim is about the MIXER, not the table: a
   core that says it computes the convolution in kernel leaves the row's q/k/v as the adjacent
   column views of the one in-projection GEMM, and "subsumed" therefore has to mean pure data
   movement rather than a second launch that happens to agree.
   ``nn/tests/test_gdn_ownership_cpu.py`` proves the standalone conv is not CALLED; what it does
   not compare is the operands, which is what a bitwise engine claim needs.

2. **The engine's materialization keeps every logical shape and the packed-expert alias across a
   weight write.** Stated before as
   ``runtimes/vllm/tests/test_mla_wake_cpu.py::test_direct_expert_materialization_preserves_full_logical_weight_updates``,
   over ``shard(..., pack_experts_at_allocation=True)``. ``shard_component`` attaches the same
   ``ops/moe`` packer to the same duck-typed hook, so the claim survives the tier move unchanged:
   a mixture whose experts are aliased onto one packed buffer must still report its per-expert
   logical shapes and must still see a ``load_state_dict`` land in the packed storage, or a weight
   sync would write tensors the forward does not read.

The arch is pinned to the reference for the reason every nn parity file pins it: the tiny geometry
has no sm90 kernel at width 32.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.nn import GDN, MoE, inventory
from isoexec.ops.moe.moe_sm90 import packed_experts
from isoexec.runtimes import parallel as P
from isoexec.runtimes.engine_surface import GDN_KIND, engine_surface
from isoexec.runtimes.vllm.bindings import engine_sequence_context


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


def _engine_model():
    """The tiny hybrid MoE, sharded and placed for an ENGINE at the trivial placement."""
    model = Model(import_hf(TINY_MOE_HF))
    P.shard_component(model, P.trivial_placement(side="engine"), device="cpu", weights=None)
    return model


def test_the_engine_core_receives_the_in_projections_own_column_views():
    """With ``conv.short`` owned by the attached core, q/k/v reach it as views, not as a conv output.

    The spy core stands in for the paged cpr kernel and records its operands; what is compared is
    ``q`` against the column view this row's one GEMM produces, as INTEGERS. A conv that ran and
    happened to be near enough would fail this, which is the point of comparing bits.
    """
    from isoexec.nn import ResolvedOp

    model = _engine_model()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    seen: dict[str, torch.Tensor] = {}

    def spy_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None):
        seen.update(q=q, k=k, v=v)
        return torch.zeros(q.shape[0], v.shape[1], v.shape[2], dtype=v.dtype)

    # ``owns`` is what says "this core computes the convolution", and it is the SAME statement the
    # production ``gdn_core_resolution`` makes -- read off the callable, never off the host.
    spy_core.owns = {"gdn.core": "spy", "gdn.l2norm": "spy", "gdn.gating": "spy", "conv.short": "spy"}
    gdn_rows = [row for row in surface.rows if row.kind == GDN_KIND]
    assert gdn_rows, "the fixture holds no GDN row"
    for row in gdn_rows:
        row.attach_core(ResolvedOp("gdn.core", "spy", None, "runtimes.vllm", {}, spy_core))

    mixer = gdn_rows[0].block.mixer
    assert isinstance(mixer, GDN)
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter, dtype=torch.float32).to(parameter.dtype) * 0.02)
    x = torch.randn(5, model.cfg.hidden).to(torch.bfloat16)
    seq = engine_sequence_context(
        None, torch.arange(5), query_start_loc=torch.tensor([0, 5]), max_query_len=5, num_tokens=5
    )
    with torch.no_grad():
        mixer(x, seq)

    from isoexec.nn.gdn import packed_view, split_columns

    members = mixer.packed_proj_members()
    q_ref, _k, _v, _z, _beta, _alpha = split_columns(mixer.slots.mm(x, packed_view(*members)), members)
    hk, dk = mixer.key_heads_local, mixer.key_head_dim
    hv, dv = mixer.value_heads_local, mixer.value_head_dim
    assert torch.equal(seen["q"].view(torch.int16), q_ref.reshape(5, hk, dk).view(torch.int16))
    assert seen["k"].shape == (5, hk, dk) and seen["v"].shape == (5, hv, dv)


def test_materialization_keeps_logical_shapes_and_the_packed_expert_alias():
    """The packer aliases every held expert onto one buffer; the logical parameters must not move.

    Two generations of a full ``load_state_dict`` are written, because the failure this guards
    against is a SECOND write landing somewhere the first did not: an alias re-created per call
    would pass generation one and diverge at generation two.
    """
    model = _engine_model()
    expected = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert model.shard_report["packed_expert_layers"] > 0, "the packer attached to no mixture"
    layers = [m for m in model.modules() if isinstance(m, MoE)]
    assert layers and all(m.expert_views is not None and m.expert_views() is not None for m in layers)
    pointers = [[buffer.data_ptr() for buffer in packed_experts.packed_expert_weights(m)] for m in layers]

    for generation in (1, 2):
        state = {name: torch.full_like(p, generation * 0.125) for name, p in model.named_parameters()}
        result = model.load_state_dict(state, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        assert {name: tuple(p.shape) for name, p in model.named_parameters()} == expected
        assert all(torch.equal(p, state[name]) for name, p in model.named_parameters())
        for layer, held in zip(layers, pointers):
            pair = packed_experts.packed_expert_weights(layer)
            # The SAME storage, still: a reallocation here is a forward reading last generation's
            # bytes out of a buffer the weight write never reached.
            assert [buffer.data_ptr() for buffer in pair] == held
            assert torch.equal(pair[0], torch.stack([torch.cat((e.gate, e.up)) for e in layer.held_experts()]))
            assert torch.equal(pair[1], torch.stack([e.down for e in layer.held_experts()]))
