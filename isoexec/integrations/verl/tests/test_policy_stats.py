import pytest
import torch

from isoexec.integrations.verl.policy_stats import policy_statistics


@pytest.mark.parametrize("entropy,squared,use_entropy,use_squared", [
    (True,False,True,False), (False,True,False,True), (True,True,True,True),
    (True,True,True,False), (True,True,False,True),
])
def test_statistics_and_gradients_match_full_softmax_without_mutating_logits(entropy, squared, use_entropy, use_squared):
    logits=torch.tensor([[2.1,-0.4,1.3,4.2],[-3.2,0.1,2.7,-0.6]],dtype=torch.float64,device="cpu",requires_grad=True)
    reference=logits.detach().clone().requires_grad_()
    saved=logits.detach().clone()
    actual_h,actual_s=policy_statistics(logits,None,entropy=entropy,sum_squared=squared)
    logp=reference.log_softmax(dim=-1)
    prob=logp.exp()
    expected_h=-(prob*logp).sum(-1)
    expected_s=prob.square().sum(-1)
    actual_loss=0
    expected_loss=0
    if entropy:
        torch.testing.assert_close(actual_h,expected_h,rtol=1e-12,atol=1e-12)
        if use_entropy:
            actual_loss=actual_loss+actual_h.sum()
            expected_loss=expected_loss+expected_h.sum()
    if squared:
        torch.testing.assert_close(actual_s,expected_s,rtol=1e-12,atol=1e-12)
        if use_squared:
            actual_loss=actual_loss+0.3*actual_s.sum()
            expected_loss=expected_loss+0.3*expected_s.sum()
    # A second consumer makes accidental backward writes to the logits observable.
    (actual_loss+logits.square().sum()).backward()
    (expected_loss+reference.square().sum()).backward()
    assert torch.equal(logits,saved)
    torch.testing.assert_close(logits.grad,reference.grad,rtol=1e-12,atol=1e-12)
