"""L0 (CPU): an all-attention config is structurally conforming (M7-S8).

``check_structural_constraints`` used to assert the 3:1 interleave positionally --- ``i % 4 == 3`` is
attention, everything else is GDN --- which refuses a config built with
``full_attention_interval=1``. The relaxation itself landed one merge earlier, on
``core_model-v4-m7vllm-p2``, which states it as an ADMITTED SET of intervals
(``ADMITTED_FULL_ATTENTION_INTERVALS = (1, 4)``) under the constraint name ``attention_interval``;
this module is the same claim read from the row table rather than from an HF config. That config is not an exotic variant: it is where prefix caching and
chunked prefill land first, because the GDN rows are the part whose resume is not certified (SGLang's
mamba prefix reuse rides an int8 checkpoint pool whose rounding is not this host's), and it is the only
shape with no cpr boundary resync in the decode path.

The relaxation is narrow on purpose: only k in (1, 4) is admitted, so a config with a *different*
interleave (say 2:1) is still refused --- that would be a model this host has never measured, wearing
the same profile.
"""

from __future__ import annotations

from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.models.qwen3_5_35b_a3b.profile import (
    STRUCTURAL_CONSTRAINTS,
    check_structural_constraints,
    decoder_rows,
)


def _attention_only(cfg):
    """The same config with every GDN row replaced by a copy of its attention row."""
    import dataclasses

    dec = decoder_rows(cfg)
    attn = next(m for m, _ in dec if type(m).__name__ == "Attn")
    layers = tuple((attn, mlp) for _, mlp in cfg.layers)
    return dataclasses.replace(cfg, layers=layers)


def _cfg():
    return tiny_configs()["tiny_moe"]


def test_the_hybrid_config_still_conforms():
    assert check_structural_constraints(_cfg()) == []


def test_an_all_attention_config_conforms():
    cfg = _attention_only(_cfg())
    assert all(type(m).__name__ == "Attn" for m, _ in decoder_rows(cfg))
    assert check_structural_constraints(cfg) == [], (
        "full_attention_interval=1 carries no GDN rows, so the 3:1 interleave has nothing to say "
        "about it; it is the config M7-S8's prefix-reuse admission lands on"
    )


def test_a_different_interleave_is_still_refused():
    """The relaxation is the admitted SET (1, 4), not 'any interleave'."""
    import dataclasses

    cfg = _cfg()
    dec = decoder_rows(cfg)
    attn = next(m for m, _ in dec if type(m).__name__ == "Attn")
    gdn = next(m for m, _ in dec if type(m).__name__ == "GDN")
    # 1:1 -- attention on the even rows, which is neither the pinned 3:1 nor all-attention.
    layers = tuple((attn if i % 2 == 0 else gdn, mlp) for i, (_, mlp) in enumerate(cfg.layers))
    bad = check_structural_constraints(dataclasses.replace(cfg, layers=layers))
    assert any(r.startswith("attention_interval") for r in bad), bad


def test_the_constraint_text_says_what_the_code_does():
    text = dict(STRUCTURAL_CONSTRAINTS)["attention_interval"]
    assert "full_attention_interval" in text and "uniform full attention" in text
