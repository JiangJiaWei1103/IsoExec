"""Declarations, the arch seam and the table bindings -- all CPU, no extension build."""

from __future__ import annotations

import pytest
import torch

from isoexec.core.registry import Registry
from isoexec.ops.norms.norms_sm90 import integration as I
from isoexec.ops.norms.norms_sm90 import ops as O
from isoexec.ops.norms.norms_sm90._register import GATED_IMPL, RMS_IMPL, VERSION, register


def test_declarations():
    reg = Registry()
    register(reg)
    assert set(reg.ops) == {
        "norms.rms.pre_attn",
        "norms.rms.pre_mlp",
        "norms.rms.final",
        "norms.mla",
        "norms.qk",
        "norms.gated_out",
        "norms_sm90.add_rms",
    }
    SM90 = {RMS_IMPL, GATED_IMPL, "cuda_v1"}
    for op in reg.ops.values():
        for impl in op.impls.values():
            assert impl.supported_archs == frozenset({"sm90"})
            if impl.impl_id in SM90:
                assert impl.version == VERSION
                # a class of one: recipe v1 reproduces no other impl's bits, so it claims no twin
                assert not impl.twin_class


def test_recipe_widths():
    assert [O.supported_width(n) for n in (2048, 4096, 5120, 768, 512, 128, 384)] == [True] * 7
    assert not any(O.supported_width(n) for n in (0, 100, 130, 1000, 4095))


def test_the_arch_selects_the_family(monkeypatch):
    from isoexec.ops import _dispatch

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    assert _dispatch.selected("norms") == "norms.norms_sm90"
    monkeypatch.setattr(_dispatch, "ARCH", "cpu")
    assert _dispatch.selected("norms") is None  # no accelerator: the reference impls


def _cfg(name):
    from isoexec.models.qwen3_6_27b.config import config

    if name == "qwen3_6_27b":
        return config()
    from isoexec.models import config_for

    return config_for(f"/mnt/local_storage/isoexec-bringup/models/{name}")


@pytest.mark.parametrize(
    "model,zero_centered,has_mla,has_gdn",
    [("qwen3_6_27b", True, False, True), ("GLM-4.7-Flash", False, True, False), ("MiMo-7B-RL", False, False, False)],
)
def test_bind_rebinds_every_norm_site(model, zero_centered, has_mla, has_gdn):
    from isoexec.common.bindings import OpBinding

    cfg = _cfg(model)
    entries = {op: OpBinding(lambda *a: None, "eager") for op in I.RMS_STAGES}
    entries["norms.qk"] = OpBinding(lambda *a: None, "eager_zero_centered")
    if has_mla:
        entries["norms.mla"] = OpBinding(lambda *a: None, "eager_torch_rms", pins={"convention": "rms"})
    if has_gdn:
        entries["norms.gated_out"] = OpBinding(
            lambda *a: None, "eager", pins={"convention": "gated_rms_zero_centered"}
        )
    I.bind(entries, cfg)
    for op in I.RMS_STAGES:
        assert entries[op].impl_id == RMS_IMPL
        assert entries[op].pins["convention"] == ("rms_zero_centered" if zero_centered else "rms")
    assert entries["norms.qk"].impl_id == "eager_zero_centered"  # rope_sm90's site, untouched
    if has_mla:
        assert entries["norms.mla"].impl_id == RMS_IMPL
    if has_gdn:
        assert entries["norms.gated_out"].impl_id == GATED_IMPL


def test_bind_refuses_an_unsupported_width():
    from isoexec.common.bindings import OpBinding

    cfg = _cfg("MiMo-7B-RL")
    bad = type(cfg)(**{**{f: getattr(cfg, f) for f in cfg.__dataclass_fields__}, "hidden": 4095})
    with pytest.raises(ValueError, match="4095"):
        I.bind({op: OpBinding(lambda *a: None, "eager") for op in I.RMS_STAGES}, bad)


def test_cpu_tensors_are_rejected_before_any_kernel_runs():
    x = torch.zeros(4, 2048)
    with pytest.raises(Exception):
        O.rms_norm(x, torch.zeros(2048), 1e-6, True)
