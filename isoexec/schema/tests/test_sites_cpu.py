"""L0: the site fold.

The site list of both tiny row tables is byte-identical to the frozen snapshot. Plus FQN
uniqueness, the fold/stack decomposition, and totality.
"""

import json
import os

import pytest

from isoexec.schema import (
    GDN,
    Attn,
    KindError,
    Mlp,
    mixer_sites,
    mlp_sites,
    record_sites,
    sites,
)
from isoexec.schema.kinds import STACK_SITES, row_sites
from isoexec.schema.tests._configs import tiny_configs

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


def test_out_gate_is_the_one_remaining_optional_stage():
    import dataclasses

    assert ("out_gate", "attention.gate") in mixer_sites(ATTN)
    assert ("out_gate", "attention.gate") not in mixer_sites(dataclasses.replace(ATTN, out_gate=None))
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
