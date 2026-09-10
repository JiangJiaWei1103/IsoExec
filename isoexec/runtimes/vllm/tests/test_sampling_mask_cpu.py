import pytest
import torch
from torch import nn

from isoexec.runtimes.vllm.sampling_mask import install_native_token_mask


class Sampler:
    def apply_logits_processors(self, logits, metadata, bonus):
        self.seen = logits.clone()
        return logits


def test_mask_preserves_raw_scores_and_native_argmax():
    owner, sampler = nn.Module(), Sampler()
    install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=4, banned_token_ids=[2], device="cpu")
    logits = torch.tensor([[1., 3., 100., 2., 200.]], dtype=torch.float32, device="cpu")
    raw_scores = torch.log_softmax(logits, dim=-1)
    expected_raw = raw_scores.clone()
    expected_sampling = logits.clone()
    expected_sampling[..., 4:] = -torch.inf
    expected_sampling[..., [2]] = -torch.inf
    result = sampler.apply_logits_processors(logits, None, False)
    assert torch.equal(raw_scores, expected_raw)
    assert torch.equal(sampler.seen, expected_sampling)
    assert torch.equal(result, expected_sampling)
    assert result.argmax(-1).item() == 1
    assert dict(owner.named_buffers())["_isoexec_native_token_mask.banned_ids"].tolist() == [2]
    assert not owner.state_dict()


def test_no_effective_mask_has_no_hook_or_buffer():
    owner, sampler = nn.Module(), Sampler()
    original = sampler.apply_logits_processors
    install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=5, banned_token_ids=[], device="cpu")
    assert sampler.apply_logits_processors == original
    assert not dict(owner.named_buffers())


def test_installed_restrictions_cannot_silently_change_to_no_mask():
    owner, sampler = nn.Module(), Sampler()
    install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=4, banned_token_ids=[2], device="cpu")
    original = sampler.apply_logits_processors
    with pytest.raises(ValueError, match="sampling restrictions changed"):
        install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=5, banned_token_ids=[], device="cpu")
    assert sampler.apply_logits_processors is original
    logits = torch.tensor([[1., 3., 100., 2., 200.]], dtype=torch.float32, device="cpu")
    assert sampler.apply_logits_processors(logits, None, False).argmax(-1).item() == 1


def test_identical_reinstallation_reuses_hook_and_buffer():
    owner, sampler = nn.Module(), Sampler()
    install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=4, banned_token_ids=[2], device="cpu")
    original = sampler.apply_logits_processors
    pointer = owner._isoexec_native_token_mask.banned_ids.data_ptr()
    install_native_token_mask(owner, sampler, model_vocab=5, vocab_size=4, banned_token_ids=[2, 2], device="cpu")
    assert sampler.apply_logits_processors is original
    assert owner._isoexec_native_token_mask.banned_ids.data_ptr() == pointer


@pytest.mark.parametrize("size,banned,field", [(0, [], "vocab_size"), (2, [0, 1], "banned_token_ids")])
def test_empty_sampling_distribution_is_refused(size, banned, field):
    with pytest.raises(ValueError, match=field):
        install_native_token_mask(nn.Module(), Sampler(), model_vocab=5, vocab_size=size,
                                  banned_token_ids=banned, device="cpu")
