"""Check pre-convolution GDN column views and packed-expert aliases through component
materialization and weight updates. Tiny reference-pinned fixtures exercise storage behavior on
CPU.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import torch

from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf
from isoexec.nn import GDN, MoE, inventory
from isoexec.ops.moe.moe_sm90 import packed_experts
from isoexec.runtimes import parallel as P
from isoexec.runtimes.engine_surface import GDN_KIND, engine_surface
from isoexec.runtimes.vllm.bindings import engine_sequence_context


from isoexec.ops.tests._arch_pin import _reference_composition_module as _reference_composition  # noqa: F401  (autouse here)


def _engine_model():
    """The tiny hybrid MoE, sharded and placed for an engine at the trivial placement."""
    model = Model(import_hf(TINY_MOE_HF))
    P.shard_component(model, P.trivial_placement(side="engine"), device="cpu", weights=None, op_table=ImplementationTable(mode='reference'))
    return model


def test_the_engine_core_receives_the_in_projections_own_column_views():
    """Compare the convolution-owning core's inputs bitwise with adjacent views of the packed
    projection output.
    """
    from isoexec.nn import BoundOp

    model = _engine_model()
    surface = engine_surface(model, inventory=inventory(model), snapshot=None)
    seen: dict[str, torch.Tensor] = {}

    def spy_core(q, k, v, alpha, beta, A_log, dt_bias, cu_seqlens, chunk_size=None):
        seen.update(q=q, k=k, v=v)
        return torch.zeros(q.shape[0], v.shape[1], v.shape[2], dtype=v.dtype)

    # ``owns`` is what says "this core computes the convolution", and it is the same statement the
    # production ``gdn_core_resolution`` makes -- read off the callable, never off the host.
    owned_ops = {"gdn.core": "spy", "gdn.l2norm": "spy", "gdn.gating": "spy", "conv.short": "spy"}
    gdn_rows = [row for row in surface.rows if row.kind == GDN_KIND]
    assert gdn_rows, "the fixture holds no GDN row"
    for row in gdn_rows:
        row.attach_core(BoundOp("gdn.core", "spy", None, "runtimes.vllm", {}, spy_core, owns=owned_ops))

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
    against is a second write landing somewhere the first did not: an alias re-created per call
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
            # The same storage, still: a reallocation here is a forward reading last generation's
            # bytes out of a buffer the weight write never reached.
            assert [buffer.data_ptr() for buffer in pair] == held
            assert torch.equal(pair[0], torch.stack([torch.cat((e.gate, e.up)) for e in layer.held_experts()]))
            assert torch.equal(pair[1], torch.stack([e.down for e in layer.held_experts()]))
