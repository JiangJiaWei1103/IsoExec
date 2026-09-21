"""Row chunking must preserve the FP32 scoring boundary and BF16 head gradient."""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("verl.utils")

from isoexec.common.stack import temperature_divide
from isoexec.integrations.verl.policy_stats import policy_statistics
from isoexec.integrations.verl.scoring import score_outputs


def scorer(device, vocab):
    def compute(logits, targets, temperature):
        assert logits.dtype == torch.float32
        scaled = temperature_divide(logits, temperature)
        if device == "cuda":
            from isoexec.ops.logprobs_sm90.ops import sampled_logprobs
            return sampled_logprobs(scaled, targets)
        return scaled.log_softmax(-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    return SimpleNamespace(compute_logprobs=compute,
                           cfg=SimpleNamespace(vocab=vocab, padded_vocab=vocab),
                           placement=SimpleNamespace(tp=SimpleNamespace(size=1, group=None)))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("entropy,squared", [(False, False), (True, False), (False, True), (True, True)])
def test_chunked_scoring_matches_full_fp32_scores_and_head_gradient(device, temperature, entropy, squared):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(17)
    rows, vocab = 2051, 256
    head = torch.randn(rows, vocab, device=device, dtype=torch.bfloat16, requires_grad=True)
    reference = head.detach().clone().requires_grad_()
    targets = torch.randint(vocab, (rows,), device=device)
    offsets = torch.tensor([0, 1023, rows], device=device)
    unified = scorer(device, vocab)
    actual = score_outputs(unified, head, targets, offsets, temperature,
                           {"calculate_entropy": entropy, "calculate_sum_pi_squared": squared})
    full = reference.float()
    expected = {"log_probs": unified.compute_logprobs(full, targets, temperature)}
    if entropy or squared:
        h, s = policy_statistics(temperature_divide(full, temperature), None,
                                 entropy=entropy, sum_squared=squared)
        if entropy:
            expected["entropy"] = h
        if squared:
            expected["sum_pi_squared"] = s
    actual_loss = expected_loss = 0
    for key, value in expected.items():
        observed = actual[key].values()
        assert observed.dtype == torch.float32
        assert torch.equal(observed, value), key
        weights = torch.randn_like(value)
        actual_loss = actual_loss + (observed * weights).sum()
        expected_loss = expected_loss + (value * weights).sum()
    actual_loss.backward()
    expected_loss.backward()
    assert torch.equal(head.grad, reference.grad)


def test_precomputed_logprobs_need_no_logits_without_statistics():
    values = torch.tensor([-1., -2., -3.], device="cpu")
    offsets = torch.tensor([0, 1, 3], device="cpu")
    output = score_outputs(None, None, None, offsets, 1.0, {}, log_probs=values)
    assert output["log_probs"].values().data_ptr() == values.data_ptr()


def test_precomputed_logprobs_are_preserved_with_fp32_statistics():
    logits = torch.randn(1025, 64, dtype=torch.bfloat16, device="cpu")
    targets = torch.zeros(1025, dtype=torch.int64, device="cpu")
    offsets = torch.tensor([0, 1025], device="cpu")
    values = torch.randn(1025, device="cpu")
    output = score_outputs(scorer("cpu", 64), logits, targets, offsets, 0.7,
                           {"calculate_entropy": True}, log_probs=values)
    expected, _ = policy_statistics(temperature_divide(logits.float(), 0.7), None,
                                    entropy=True, sum_squared=False)
    assert output["log_probs"].values().data_ptr() == values.data_ptr()
    assert torch.equal(output["entropy"].values(), expected)
