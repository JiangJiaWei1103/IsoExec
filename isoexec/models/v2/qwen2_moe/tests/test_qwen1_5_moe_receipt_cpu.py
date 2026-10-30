"""The complete two-step verifier rejects absent numerical evidence."""

from copy import deepcopy

import pytest

from isoexec.models.v2.qwen2_moe.tests.test_qwen1_5_moe_two_steps_gpu import verify_receipt


def complete_receipt():
    return {"optimizer_updates": 2, "weight_versions": [0, 1, 2], "tokens": 16, "trainable_parameters": 4659,
        "comparisons": [{"weight_version": index, "rows": 16, "vocabulary": 151936,
                         "dtype": "torch.float32", "mismatches": 0, "finite": True,
                         "aux_equal": True, "weights_equal": True, "aux_layers": 24,
                         "expert_forward_calls": 48} for index in range(3)],
        "steps": [{"task_loss": 2.0, "aux_loss": 4.0, "total_loss": 2.004,
                   "finite_gradients": True, "aux_router_grad_norm": 0.01, "parameters_with_gradients": 4659,
                   "training_forward_mismatches": 0, "training_forward_rows": 16, "training_aux_equal": True,
                   "router_weights_changed": True, "expert_backward_calls": 24} for _ in range(2)]}


def test_complete_two_step_receipt():
    verify_receipt(complete_receipt())


@pytest.mark.parametrize("field,value", [("optimizer_updates", 1), ("weight_versions", [0, 1]),
                                         ("tokens", 17), ("steps", []), ("comparisons", [])])
def test_verifier_requires_full_lifecycle(field, value):
    receipt = complete_receipt()
    receipt[field] = value
    with pytest.raises(ValueError):
        verify_receipt(receipt)


@pytest.mark.parametrize("field,value", [("mismatches", 1), ("aux_equal", False), ("weights_equal", False),
                                         ("dtype", "torch.bfloat16"), ("vocabulary", 1), ("rows", 0),
                                         ("finite", False), ("aux_layers", 0), ("expert_forward_calls", 0)])
def test_verifier_checks_final_weight_version(field, value):
    receipt = deepcopy(complete_receipt())
    receipt["comparisons"][-1][field] = value
    with pytest.raises(ValueError):
        verify_receipt(receipt)


@pytest.mark.parametrize("field,value", [("aux_router_grad_norm", 0), ("task_loss", float("nan")),
                                         ("aux_router_grad_norm", float("inf")),
                                         ("parameters_with_gradients", 24),
                                         ("training_forward_mismatches", 1), ("training_aux_equal", False),
                                         ("finite_gradients", False), ("router_weights_changed", False),
                                         ("expert_backward_calls", 0)])
def test_verifier_checks_actual_training(field, value):
    receipt = deepcopy(complete_receipt())
    receipt["steps"][1][field] = value
    with pytest.raises(ValueError):
        verify_receipt(receipt)
