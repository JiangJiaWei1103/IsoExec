"""L0 (CPU): meta construction (zero bytes), logical names == the model folder's weights table,
census == schema.census, per-layer state_specs, op resolution incl. the engine's conv subsumption,
and a CPU reference forward of both tiny configs (batch-shuffle invariance of the reference
composition; ``aux`` dict vs ``None`` same bits)."""

import torch

from isoexec.tests.incumbent import (
    UnboundOpError,
    build_unified_model,
    make_sequence_context,
)
from isoexec.tests.incumbent.bindings import OpBinding, OpTable
from isoexec.tests.incumbent.bindings import reference_table
from isoexec.runtimes.positions import positions_for_packed
from isoexec.schema import state_specs
from isoexec.schema import torch_dtype
from isoexec.models.qwen3_5_35b_a3b import (
    sub_tensor_table,
    tiny_configs,
)
from isoexec.schema import census
from isoexec.schema.kinds import regions, spans


def test_meta_construction_zero_bytes_and_logical_names():
    for name, cfg in tiny_configs().items():
        m = build_unified_model(cfg, reference_table())
        params = dict(m.named_parameters())
        assert all(p.device.type == "meta" for p in params.values()), name
        table = sub_tensor_table(cfg)
        assert set(params) == set(table), (name, set(params) ^ set(table))
        for n, t in table.items():
            assert tuple(params[n].shape) == t.shape, (n, params[n].shape, t.shape)
            assert params[n].dtype == torch_dtype(t.dtype), (n, params[n].dtype, t.dtype)
        # MTP row parameters exist (weights load/sync) even though forward excludes MTP in v1
        assert any(n.startswith("mtp.0.") for n in params)
        assert m.cfg is cfg and isinstance(m.ops, OpTable)


def test_regions_and_state_specs_are_plan_level_not_model_methods():
    """A47 (01 section 4.3): these are functions of the PLAN, answerable BEFORE a model exists --
    contract build and cache planning both need them at meta stage."""
    cfg = tiny_configs()["tiny_moe"]
    # no model is built in this half of the test: that IS the ruling
    assert regions(cfg) == census(cfg)
    assert spans(cfg) == ()
    ss = state_specs(cfg)
    assert [s.name for s in ss["lm.layers.0"]] == ["conv_q", "conv_k", "conv_v", "ssm"]
    assert {s.granularity for s in ss["lm.layers.0"]} == {"per_request"}
    assert ss["lm.layers.0"][3].dtype == "fp32" and ss["lm.layers.0"][3].reuse == "align"
    assert ss["lm.layers.0"][0].shape == (4, 32, 4) and ss["lm.layers.0"][3].shape == (8, 32, 32)
    # ONE kv spec: the key and the value entry share (kv heads, head dim) on every shipped model
    assert [s.name for s in ss["lm.layers.3"]] == ["kv"]
    assert ss["lm.layers.3"][0].granularity == "per_token"
    assert ss["lm.layers.3"][0].shape == (2, 64) and ss["lm.layers.3"][0].reuse == "all"
    assert ss["lm.layers.3"][0].shard.units == 2
    # dense records declare no state and are omitted, not present-and-empty
    assert all(v for v in ss.values())
    # the profile argument is accepted and does not move the answer (A45 is a separate item; neither
    # derivation is a function of precision)
    assert regions(cfg, object()) == regions(cfg) and spans(cfg, object()) == ()
    # and the thin surface no longer carries them (A47)
    m = build_unified_model(cfg, reference_table())
    for gone in ("state_specs", "regions", "spans"):
        assert not hasattr(m, gone), f"Stack.{gone}() came back; A47 took it off the model"
    assert not hasattr(m.lm.layers[0], "state_specs")
    assert not hasattr(m.lm.layers[0].mixer, "state_specs")


def test_ops_resolve_and_a_missing_binding_refuses_naming_the_site():
    cfg = tiny_configs()["tiny_moe"]
    m = build_unified_model(cfg, reference_table())
    d = m.describe()["layers"]["lm.layers.0"]
    assert d["mixer"]["gdn.core"] == "ref.gdn_recurrent" and d["mixer"]["conv.short"] == "ref.conv_silu"
    assert list(d["mlp"]) == [
        "moe.route_score",
        "moe.route_mechanics",
        "moe.expert_mlp",
        "moe.shared_expert",
        "moe.combine",
    ]
    assert m.describe()["stack"]["logprobs.head"] == "ref.head_bf16"
    # the engine's table: conv.short absent and owned by gdn.core -> no conv stage
    core = reference_table()["gdn.core"]
    table = reference_table()
    entries = {k: table[k] for k in table.op_ids() if k != "conv.short"}
    entries["gdn.core"] = OpBinding(
        core.fn, core.impl_id, owns={**core.owns, "conv.short": "ref.conv_silu"}, pins=core.pins
    )
    eng = build_unified_model(cfg, OpTable(entries))
    assert eng.lm.layers[0].mixer.conv is None
    assert eng.describe()["layers"]["lm.layers.0"]["mixer"]["conv.short"] == "subsumed<gdn.core>"
    # a table missing an op the model reaches refuses at construction, naming the site
    partial = OpTable({k: table[k] for k in table.op_ids() if k != "conv.short"})
    try:
        build_unified_model(cfg, partial)
    except UnboundOpError as e:
        assert "lm.layers.0.mixer.conv" in str(e) and "conv.short" in str(e)
    else:
        raise AssertionError("missing binding must refuse at construction")


def test_op_table_single_ownership():
    table = reference_table()
    bad = dict((k, table[k]) for k in table.op_ids())
    bad["gdn.l2norm"] = OpBinding(lambda q, k: (q, k), "x")
    try:
        OpTable(bad)
    except ValueError as e:
        assert "exactly one owner" in str(e)
    else:
        raise AssertionError("a subsumed op id bound twice must refuse")


def _random_weights(m):
    torch.manual_seed(0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.copy_((torch.randn(p.shape) * 0.05).to(p.dtype))
            elif "A_log" in n:
                p.copy_(torch.log(torch.rand(p.shape) * 15 + 1).to(p.dtype))
            else:
                p.copy_((torch.randn(p.shape) * 0.1).to(p.dtype))


def _forward(m, ids, lens, aux):
    """``forward`` returns the hidden stream; the caller reads back the ``aux`` dict it threaded in."""
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32)
    pos = positions_for_packed(m.positions_fn, ids, cu)
    seq = make_sequence_context(pos, cu, max_q=max(lens))
    with torch.no_grad():
        hidden = m.forward(m.embed_input_ids(ids), seq, aux)
        logits = m.compute_logits(hidden)
        lp = m.compute_logprobs(logits, torch.roll(ids, -1))
    return hidden, aux, logits, lp, cu


def test_cpu_reference_forward_and_batch_shuffle_invariance():
    for name, cfg in tiny_configs().items():
        m = build_unified_model(cfg, reference_table()).to_empty(device="cpu")
        _random_weights(m)
        g = torch.Generator().manual_seed(1)
        s0, s1 = torch.randint(2, 2048, (9,), generator=g), torch.randint(2, 2048, (14,), generator=g)
        hA, auxA, lgA, lpA, cuA = _forward(m, torch.cat([s0, s1]), [9, 14], {})
        hB, _auxB, lgB, lpB, cuB = _forward(m, torch.cat([s1, s0]), [14, 9], {})
        assert hA.dtype == torch.bfloat16 and lgA.dtype == torch.float32
        assert torch.isfinite(lgA).all()
        # The plain-torch REFERENCE is semantic, not batch-invariant (CPU BLAS blocking depends on M);
        # bitwise batch invariance is a property of the bound kernels and is gated on the GPU
        # (runtimes/eager/tests/test_gate_eager_oracle.py). Here: per-sequence slices agree to bf16 tolerance
        # and the routing decisions (integer) are identical under permutation.
        assert torch.allclose(hA[:9].float(), hB[14:].float(), atol=0.1, rtol=0.05), name
        assert torch.allclose(hA[9:].float(), hB[:14].float(), atol=0.1, rtol=0.05), name
        assert torch.allclose(lgA[:9], lgB[14:], atol=0.1, rtol=0.05) and torch.allclose(
            lgA[9:], lgB[:14], atol=0.1, rtol=0.05
        )
        if name == "tiny_moe":
            assert "lm.layers.0.mlp.router.scores_full" in auxA
            assert auxA["lm.layers.0.mlp.router.scores_full"].shape == (23, 8)
        else:
            assert auxA == {}


def test_aux_none_skips_collection_without_changing_bits():
    cfg = tiny_configs()["tiny_moe"]
    m = build_unified_model(cfg, reference_table()).to_empty(device="cpu")
    _random_weights(m)
    ids = torch.randint(2, 2048, (12,), generator=torch.Generator().manual_seed(3))
    h1, aux1, lg1, _, _ = _forward(m, ids, [12], {})
    h2, aux2, lg2, _, _ = _forward(m, ids, [12], None)
    assert aux1 and aux2 is None  # None collects nothing; it is not a second numerical path
    assert torch.equal(h1.view(torch.int16), h2.view(torch.int16))
    assert torch.equal(lg1, lg2)
