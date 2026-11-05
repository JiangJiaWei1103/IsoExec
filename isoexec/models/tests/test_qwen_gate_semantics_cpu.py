"""Checkpoint gate fields select GDN normalization, independently of full attention."""

import copy

import pytest

from isoexec.models.common.qwen3_5_config import import_hf
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.dialect import DialectError


def test_qwen_rejects_a_checkpoint_gate_outside_the_shared_hf_native_profile():
    raw = copy.deepcopy(TINY_DENSE_HF)
    raw["text_config"]["output_gate_type"] = "sigmoid"
    with pytest.raises(DialectError, match="not representable"):
        import_hf(raw)


def test_production_gdn_refuses_a_gate_the_selected_kernel_does_not_implement(monkeypatch):
    from isoexec.ops.norms import resolve as norms

    monkeypatch.setattr(norms, "kernel_package", lambda *args, **kwargs: "unused")
    monkeypatch.setattr(norms, "integration", lambda *args: None)
    with pytest.raises(RuntimeError, match="SiLU only"):
        norms.resolve("norms.gated_out", site="gdn.norm", convention="gated_rms_zero_centered",
                      width=128, activation="sigmoid")
