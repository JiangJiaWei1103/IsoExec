"""L0 (CPU): the vLLM host's StateSpec -> allocator projection, the SequenceContext translation, and
the engine OpTable (seams rebound, conv subsumed) over the tiny configs. No vLLM, no CUDA."""

from dataclasses import replace

import pytest
import torch

from isoexec.common import (
    build_unified_model,
)
from isoexec.common import state as state_declarations
from isoexec.ops.reference import reference_table
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes.vllm.bindings import (
    BindingError,
    attention_rows,
    collapse_mrope_positions,
    cpr_chunk_size,
    cu_seqlens_from_query_start_loc,
    divide_sharded,
    engine_sequence_context,
    gdn_rows,
    project_attention_kv,
    project_gdn_state,
    vllm_mamba_state_dtypes,
    vllm_mamba_state_shapes,
)
from isoexec.runtimes.vllm.registration import (
    _hf_overrides_for,
    arch_name_for,
    capabilities_for_config,
)
from isoexec.runtimes.vllm.wrapper import (
    engine_op_table,
)
from isoexec.schema import col, replicated


#: This module asserts the engine composition before the arch seam binds -- the eager references,
#: `logprobs.log_softmax:aten_reference`. That is the composition of a host with no accelerator, so
#: state the arch instead of chasing per-family overrides; what each SM90 package
#: binds when the arch selects it is covered by `ops/*_sm90/tests/` and `ops/tests/`.
@pytest.fixture(autouse=True)
def _legacy_composition(monkeypatch):
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)


def _moe():
    return tiny_configs()["tiny_moe"]


# ---- StateSpec -> vLLM projection -------------------------------------------------------------------------


def test_gdn_projection_tp1_matches_declared_specs():
    cfg = _moe()
    i, spec = gdn_rows(cfg)[0]
    p = project_gdn_state(cfg, i, spec, tp=1, conv_layout="DS")
    # tiny: hk=4, dk=32, hv=8, dv=32, W=4 -> conv channels 2*4*32 + 8*32 = 512, taps W-1 = 3
    assert p.conv_shape == (512, 3) and p.conv_channels == 512 and p.taps == 3
    assert p.ssm_shape == (8, 32, 32) and p.ssm_axes == ("num_value_heads", "value_head_dim", "key_head_dim")
    assert p.conv_dtype == "bf16" and p.ssm_dtype == "fp32"
    assert p.layer_ref == "lm.layers.0"
    assert [s.name for s in p.specs] == ["conv_q", "conv_k", "conv_v", "ssm"]
    sd = project_gdn_state(cfg, i, spec, tp=1, conv_layout="SD")
    assert sd.conv_shape == (3, 512)


def test_gdn_projection_divides_per_shard_axis():
    cfg = _moe()
    i, spec = gdn_rows(cfg)[0]
    p2 = project_gdn_state(cfg, i, spec, tp=2)
    assert p2.conv_shape == (256, 3) and p2.ssm_shape == (4, 32, 32)
    assert p2.local["num_key_heads"] == 2 and p2.local["num_value_heads"] == 4
    p4 = project_gdn_state(cfg, i, spec, tp=4)
    assert p4.conv_shape == (128, 3) and p4.ssm_shape == (2, 32, 32)
    # tp=8 > key heads (4): units replicate PER UNIT (shard()'s rule: each rank holds one key head, shared
    # by tp // units ranks), value heads split
    p8 = project_gdn_state(cfg, i, spec, tp=8)
    assert p8.local["num_key_heads"] == 1 and p8.local["num_value_heads"] == 1
    assert p8.conv_shape == (2 * 1 * 32 + 1 * 32, 3)


def test_divide_sharded_rules():
    plain = col()
    assert divide_sharded(8, 1, plain) == 8 and divide_sharded(8, 2, plain) == 4
    assert divide_sharded(8, 4, replicated()) == 8
    kv = col(units=2)
    assert divide_sharded(2, 8, kv) == 1  # whole units replicate below granularity (== shard())
    assert divide_sharded(2, 2, kv) == 1
    # the rule IS shard()'s: same extents as runtimes/parallel.colwise_ranges for every (n, tp)
    from isoexec.runtimes.parallel import (
        colwise_ranges,
        ranges_extent,
    )

    for n, tp, u in [(8, 2, None), (8, 4, None), (2, 4, 2), (4, 8, 4), (16, 2, 4)]:
        assert divide_sharded(n, tp, col(units=u)) == ranges_extent(
            colwise_ranges(n, tp, 0, units=u, below_units="replicate")
        )


def test_model_wide_mamba_shapes_and_dtypes():
    cfg = _moe()
    assert vllm_mamba_state_shapes(cfg, tp=1) == ((512, 3), (8, 32, 32))
    assert vllm_mamba_state_dtypes(cfg) == (torch.bfloat16, torch.float32)
    assert cpr_chunk_size(cfg) == 64
    dense = tiny_configs()["tiny_dense"]
    assert vllm_mamba_state_shapes(dense, tp=1) is not None  # the 9B-shaped dense variant is ALSO a GDN hybrid


def test_attention_kv_projection():
    cfg = _moe()
    i, spec = attention_rows(cfg)[0]
    pk = project_attention_kv(cfg, i, spec, tp=1)
    assert (pk.num_q_heads_local, pk.num_kv_heads_local, pk.head_dim, pk.v_head_dim) == (4, 2, 64, 64)
    assert pk.kv_dtype == "bf16" and pk.layer_ref == "lm.layers.3"
    pk4 = project_attention_kv(cfg, i, spec, tp=4)
    assert (pk4.num_q_heads_local, pk4.num_kv_heads_local) == (
        1,
        1,
    )  # one kv head per rank, shared by 2 ranks (shard()'s rule)
    pk2 = project_attention_kv(cfg, i, spec, tp=2)
    assert (pk2.num_q_heads_local, pk2.num_kv_heads_local) == (2, 1)


def test_attention_kv_projection_rejects_per_request_state(monkeypatch):
    cfg = tiny_configs()["tiny_moe"]
    i, attn_spec = attention_rows(cfg)[0]
    _, gdn_spec = gdn_rows(cfg)[0]

    (valid_spec,) = state_declarations.attention_state_specs(attn_spec)
    request_granularity = state_declarations.gdn_state_specs(gdn_spec)[0].granularity
    invalid_spec = replace(valid_spec, granularity=request_granularity)

    # project_attention_kv imports this function at call time from common.state.
    monkeypatch.setattr(
        state_declarations,
        "attention_state_specs",
        lambda _spec: (invalid_spec,),
    )

    with pytest.raises(BindingError, match="per_token"):
        project_attention_kv(cfg, i, attn_spec, tp=1)


@pytest.mark.parametrize("state_name", ("conv_q", "conv_k", "conv_v", "ssm"))
def test_gdn_projection_rejects_per_token_state(monkeypatch, state_name):
    cfg = tiny_configs()["tiny_moe"]
    i, gdn_spec = gdn_rows(cfg)[0]
    _, attn_spec = attention_rows(cfg)[0]

    valid_specs = state_declarations.gdn_state_specs(gdn_spec)
    token_granularity = state_declarations.attention_state_specs(attn_spec)[0].granularity
    invalid_specs = tuple(
        replace(s, granularity=token_granularity) if s.name == state_name else s
        for s in valid_specs
    )

    # project_gdn_state looks up this function in the bindings module's namespace.
    monkeypatch.setattr(
        "isoexec.runtimes.vllm.bindings.gdn_state_specs",
        lambda _spec: invalid_specs,
    )

    with pytest.raises(BindingError, match=rf"^{state_name}:.*per_request"):
        project_gdn_state(cfg, i, gdn_spec, tp=1)


# ---- SequenceContext translation -----------------------------------------------------------------------------


def test_mrope_collapse_and_guard():
    p = torch.arange(7)
    assert torch.equal(collapse_mrope_positions(p), p)
    m = p.unsqueeze(0).repeat(3, 1)
    assert torch.equal(collapse_mrope_positions(m), p)
    bad = m.clone()
    bad[1, 3] += 5
    with pytest.raises(BindingError):
        collapse_mrope_positions(bad)
    assert torch.equal(collapse_mrope_positions(bad, check=False), p)  # capture: guard skipped, row 0 used
    with pytest.raises(BindingError):
        collapse_mrope_positions(torch.zeros(2, 7))


def test_engine_sequence_context_from_vllm_facts():
    ids = torch.tensor([5, 6, 7, 8, 9, 10])
    pos = torch.tensor([0, 1, 2, 0, 1, 2]).unsqueeze(0).repeat(3, 1)
    qsl = torch.tensor([0, 3, 6], dtype=torch.int32)
    seq = engine_sequence_context(ids, pos, query_start_loc=qsl, max_query_len=3, max_seq_len=11, num_tokens=6)
    assert seq.positions.dtype == torch.int64 and (seq.max_q, seq.max_kv) == (3, 11)
    assert torch.equal(seq.cu_seqlens, qsl) and seq.cu_seqlens.dtype == torch.int32
    assert seq.input_ids is ids
    dec = engine_sequence_context(
        ids[:2], torch.tensor([9, 4]), query_start_loc=torch.tensor([0, 1, 2]), max_query_len=1, num_tokens=2
    )
    assert (dec.max_q, dec.max_kv) == (1, None)
    # no metadata (vLLM's dummy run): one pseudo-request of every token
    none = engine_sequence_context(ids, torch.arange(6), query_start_loc=None, max_query_len=None, num_tokens=6)
    assert none.cu_seqlens.tolist() == [0, 6] and none.max_q == 6
    with pytest.raises(BindingError):
        engine_sequence_context(ids, torch.arange(5), query_start_loc=None, max_query_len=None, num_tokens=6)
    assert cu_seqlens_from_query_start_loc(None, 4, "cpu").tolist() == [0, 4]


# ---- engine OpTable / meta construction -----------------------------------------------------------------------


def test_engine_op_table_rebinds_seams_and_owns_conv():
    cfg = _moe()
    base = reference_table()
    table = engine_op_table(cfg, base)
    assert "conv.short" not in table and "gdn.l2norm" not in table and "gdn.gating" not in table
    core = table["gdn.core"]
    # Each owned op names the impl whose bits this one callable computes for it: the conv the base
    # table bound standalone, and the core's own id for the l2norm and the gate.
    assert dict(core.owns) == {
        "conv.short": base["conv.short"].impl_id,
        "gdn.l2norm": core.impl_id,
        "gdn.gating": core.impl_id,
    }
    assert core.pins["chunk_size"] == 64 and core.pins["state"] == "cpr_pool"
    assert table["attention.core.gqa"].impl_id == "torch_varlen_fa3_ns1_paged"
    # The paged binding's pins are report material only: the impl declares no inputs, so num_splits
    # and the cache dtype are the kernel's and are written once in ops/attention/spec.py.
    assert table["attention.core.gqa"].pins["kernel"] == "torch.nn.attention.varlen.varlen_attn_out"
    assert not {"num_splits", "kv_dtype", "flash_impl"} & set(table["attention.core.gqa"].pins)
    assert table["logprobs.lm_head_slice"].impl_id == "sampled_rows"
    assert table["logprobs.log_softmax"].impl_id == "aten_reference"
    # The norm, rope and expert sites keep the trainer's binding: no engine-only twin exists for them,
    # and the arch seam moves them on both hosts at once.
    for op in ("rope.apply", "norms.qk", "norms.rms.pre_attn", "norms.rms.pre_mlp", "norms.rms.final",
               "norms.gated_out", "moe.expert_mlp"):
        assert table[op] is base[op], op
    # The one MoE region the contract's engine half names (`_mechanics_rule` is
    # `_split(deterministic_sorted_topk, fused_o2)`), bound by `engine_fused_moe`: the kernel is in
    # this tree, its installer reaches a seam a unified host does not have, and `OpBinding.impl_id` is
    # what `record_installs` attests.
    assert table["moe.route_mechanics"].impl_id == "fused_o2"
    assert table["moe.route_mechanics"].fn is not base["moe.route_mechanics"].fn
    assert table["moe.route_mechanics"].pins == base["moe.route_mechanics"].pins
    # `moe.combine` and `moe.shared_expert` take the OWNER COMBINE (`engine_owner_moe`): the SAME
    # registered impl ids the contract names on both sides (`pik_leaf_tree`, `eager`) and the same
    # pins, because the function is the same -- the fixed trees, the k-order fp32 fold and the single
    # round executed by the owning rank -- and only the seam `shard()` fills changes. The combine
    # exposes the `owner_group` seam, which is what `sharded_op_table` keys the deferral on.
    for op in ("moe.combine", "moe.shared_expert"):
        assert table[op].impl_id == base[op].impl_id, op
        assert table[op].fn is not base[op].fn, op
        assert all(table[op].pins.get(k) == v for k, v in base[op].pins.items()), op
    assert table["moe.combine"].pins == base["moe.combine"].pins
    # The shared expert records WHICH launch computes its glu (the admitted one-launch twin of the
    # eager chain) as an extra key the comparator does not read, like `seams` / `tree_site`.
    extra = set(table["moe.shared_expert"].pins) - set(base["moe.shared_expert"].pins)
    assert extra == {"glu_epilogue"} and table["moe.shared_expert"].pins["glu_epilogue"] == "fused_o12_admitted"
    import inspect

    assert "owner_group" in inspect.signature(table["moe.combine"].fn).parameters
    assert getattr(table["moe.shared_expert"].fn, "accepts_partial_row_parallel", False)
    # `moe.route_score` is NOT rebound: the contract names one impl on both sides and no engine twin.
    assert table["moe.route_score"] is base["moe.route_score"]
    # every other op is the base (reference) binding, untouched
    rebound = {
        "conv.short",
        "attention.core.gqa",
        "gdn.core",
        "logprobs.lm_head_slice",
        "logprobs.log_softmax",
        "moe.route_mechanics",
        "moe.combine",
        "moe.shared_expert",
    }
    for op in base.op_ids():
        if op in rebound:
            continue
        assert table[op] is base[op], op
    m = build_unified_model(cfg, table)
    d = m.describe()["layers"]
    assert d["lm.layers.0"]["mixer"]["conv.short"] == "subsumed<gdn.core>"
    assert m.lm.layers[0].mixer.conv is None
    assert d["lm.layers.0"]["mixer"]["gdn.core"] == "native_fused_sigmoid"
    assert d["lm.layers.3"]["mixer"]["attention.core.gqa"] == "torch_varlen_fa3_ns1_paged"
    assert all(p.device.type == "meta" for p in m.parameters())
    # the placeholders refuse until bind() rebinds them per layer
    with pytest.raises(BindingError):
        table["attention.core.gqa"].fn(None, None, None, None, 0, 1.0)
    with pytest.raises(BindingError):
        table["gdn.core"].fn(None, None, None, None, None, None, None, None, 64)


def test_conv_subsumption_is_pure_data_movement_on_cpu():
    """With conv.short subsumed there is no conv stage: the PRE-conv q/k/v the engine core receives are
    the in_proj's own column views, bitwise (the state machine owns the conv)."""
    from isoexec.core.bindings import OpBinding

    cfg = _moe()
    seen = {}

    def spy_core(q, k, v, alpha, beta, A_log, dt_bias, cu, C):
        seen.update(q=q, k=k, v=v)
        return torch.zeros(q.shape[0], v.shape[1], v.shape[2], dtype=v.dtype)

    table = engine_op_table(cfg, reference_table()).with_entries(
        {"gdn.core": OpBinding(spy_core, "spy", owns=dict.fromkeys(("conv.short", "gdn.l2norm", "gdn.gating"), "spy"))}
    )
    m = build_unified_model(cfg, table)
    m.to_empty(device="cpu")
    torch.manual_seed(0)
    for p in m.parameters():
        p.data.copy_(torch.randn_like(p, dtype=torch.float32).to(p.dtype) * 0.02)
    mixer = m.lm.layers[0].mixer
    x = torch.randn(5, cfg.hidden).to(torch.bfloat16)
    seq = engine_sequence_context(
        None, torch.arange(5), query_start_loc=torch.tensor([0, 5]), max_query_len=5, num_tokens=5
    )
    mixer(x, seq)
    q_ref = mixer.mm(x, mixer.q).view(5, mixer.hk, mixer.dk)
    assert torch.equal(seen["q"], q_ref)
    assert seen["k"].shape == (5, mixer.hk, mixer.dk) and seen["v"].shape == (5, mixer.hv, mixer.dv)


# ---- registration ---------------------------------------------------------------------------------------------


def test_capability_tuple_and_arch_name():
    cfg = _moe()
    caps = capabilities_for_config(cfg)
    assert caps.is_hybrid and caps.supports_mrope
    assert arch_name_for(caps) == "IsoExecUnifiedModelHybridForCausalLM"
    assert _hf_overrides_for(caps, {"x": 1}) == {"x": 1, "architectures": ["IsoExecUnifiedModelHybridForCausalLM"]}


# ---- the engine's RunConfig, through the check that consumes it -------------------------------------------------


def test_engine_run_config_carries_the_precision_variant_the_digest_reads():
    """This used to build the generic CONTRACT from the engine's ``RunConfig`` and assert its schema
    version, its case set and its handshake message. Nothing derives a contract now; what the
    RunConfig is still FOR is the precision variant, which ``_attach_checks`` materializes into the
    execution digest, and the placement, which check 7 admits."""
    from isoexec.models import precision_for
    from isoexec.runtimes.vllm.wrapper import (
        HOST,
        PROFILE_VARIANT,
    )
    from isoexec.schema import PlacementSpec, RunConfig

    cfg = _moe()
    rc = RunConfig(
        profile_variant=PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=HOST,
        placement=PlacementSpec(tp=2, ep=1, dp=1, leaves=8, side="engine", etp=2),
        backward_tier="none",
        capture_regime="none",
    )
    precision = precision_for(cfg, rc.precision_variant)
    assert precision and {fp.gemm_impl for fp in precision.values()} == {"cublaslt_pinned"}
    assert (rc.placement.tp, rc.placement.side) == (2, "engine")
