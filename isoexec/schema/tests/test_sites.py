"""L0: the census fold.

The site list of both shipped tiny configs is byte-identical to the snapshot frozen at v4 M1 -- the
fold changed shape in M3 (rows instead of records, no optional-stage rules beyond ``out_gate``) and
the sites it produces did not move. Plus FQN uniqueness, the fold/stack decomposition, and totality.
"""

import json
import os

import pytest

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.schema import (
    GDN,
    REGION_IDS,
    Attn,
    KindError,
    Mlp,
    census,
    mixer_sites,
    mlp_sites,
    record_sites,
    sites,
)
from isoexec.schema.kinds import STACK_SITES, row_sites

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "sites_qwen35.json")

ATTN = Attn(num_q_heads=4, num_kv_heads=2, head_dim=64, rope_theta=1e7, partial_rotary=0.25)
GDN_ROW = GDN(num_key_heads=4, num_value_heads=8, key_head_dim=32, value_head_dim=32, conv_kernel=4)


def test_sites_match_the_frozen_snapshot():
    with open(FIX, encoding="utf-8") as f:
        frozen = json.load(f)
    got = {name: [list(s) for s in sites(cfg)] for name, cfg in tiny_configs().items()}
    assert set(got) == set(frozen)
    for name in frozen:
        assert got[name] == frozen[name], name


def test_sites_is_the_row_fold_plus_the_stack():
    for name, cfg in tiny_configs().items():
        folded = tuple(s for i in range(len(cfg.layers)) for s in record_sites(cfg, i))
        folded += tuple((f"lm.{stage}", op) for stage, op in STACK_SITES)
        assert folded == sites(cfg), name
        fqns = [f for f, _ in folded]
        assert len(set(fqns)) == len(fqns), name
        assert fqns[-1] == "lm.lm_head_slice"
        assert all(op in REGION_IDS for _, op in folded)


def test_census_groups_sites_per_family_in_sorted_order():
    cfg = tiny_configs()["tiny_moe"]
    regs = census(cfg)
    assert [r.op_family for r in regs] == sorted(r.op_family for r in regs)
    by = {r.op_family: r.sites for r in regs}
    assert by["gdn.core"] == ("lm.layers.0.mixer.core", "lm.layers.1.mixer.core", "lm.layers.2.mixer.core")
    assert by["attention.core.gqa"] == ("lm.layers.3.mixer.core", "mtp.0.layers.mixer.core")
    assert by["moe.shared_expert"][0] == "lm.layers.0.mlp.shared"
    assert sum(len(v) for v in by.values()) == len(sites(cfg))
    # the dense config reaches mlp.act and no moe region
    dense = {r.op_family for r in census(tiny_configs()["tiny_dense"])}
    assert "mlp.act" in dense and not any(f.startswith("moe.") for f in dense)


def test_out_gate_is_the_one_remaining_optional_stage():
    import dataclasses

    assert ("out_gate", "attention.gate") in mixer_sites(ATTN)
    assert ("out_gate", "attention.gate") not in mixer_sites(dataclasses.replace(ATTN, out_gate=None))
    # every other stage is unconditional
    assert [s for s, _ in mixer_sites(GDN_ROW)] == ["in_proj", "conv", "l2norm", "core", "gating", "out_norm", "o_proj"]
    assert [s for s, _ in mlp_sites(Mlp(intermediate_size=8))] == ["fc1", "act", "fc2"]
    moe = Mlp(intermediate_size=8, num_experts=4, top_k=1)
    assert [s for s, _ in mlp_sites(moe)] == ["score", "mechanics", "experts", "combine"]
    shared = Mlp(intermediate_size=8, num_experts=4, top_k=1, shared_intermediate=8)
    assert "shared" in [s for s, _ in mlp_sites(shared)]


def test_totality_refuses_an_unknown_spec():
    class Odd:
        pass

    with pytest.raises(KindError):
        row_sites("lm.layers.0", (Odd(), Mlp(intermediate_size=8)))
    with pytest.raises(KindError):
        row_sites("lm.layers.0", (ATTN, Odd()))
