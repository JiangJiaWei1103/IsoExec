"""Engine receipts preserve site-specific and fused operation identities."""

import pytest

from isoexec.core.bindings import BoundOp
from isoexec.runtimes.engine_surface import BindingError, _component_ops_report


def binding(op, impl, *, owns=None):
    return BoundOp(op, impl, 1, "test", {}, lambda value: value, owns=owns or {})


def test_report_keeps_heterogeneous_sites_and_primary_of_fused_binding():
    report = _component_ops_report({
        "lm.norm_a": {"norm": binding("norms.rms.pre_attn", "plain")},
        "lm.norm_b": {"norm": binding("norms.rms.pre_attn", "zero_centered")},
        "lm.mixer": {
            "core": binding("gdn.core", "fused", owns={"conv.short": "convolution"}),
        },
    })
    assert report == {
        "sites": 3,
        "ops": {
            "lm.norm_a": {"norms.rms.pre_attn": "plain"},
            "lm.norm_b": {"norms.rms.pre_attn": "zero_centered"},
            "lm.mixer": {"gdn.core": "fused", "conv.short": "convolution"},
        },
    }


def test_report_refuses_conflicting_ownership_within_one_site():
    with pytest.raises(BindingError, match="conflicting reported implementations for conv.short"):
        _component_ops_report({"lm.mixer": {
            "core": binding("gdn.core", "fused", owns={"conv.short": "convolution"}),
            "conv": binding("conv.short", "different_convolution"),
        }})
