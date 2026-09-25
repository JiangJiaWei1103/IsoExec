"""L0 (CPU): the vLLM host's StateSpec -> allocator projection and its SequenceContext translation,
over the tiny configs. No vLLM, no CUDA."""

from dataclasses import replace

import pytest
import torch

from isoexec.schema import state as state_declarations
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

    # project_attention_kv imports this function at call time from schema.state.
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
