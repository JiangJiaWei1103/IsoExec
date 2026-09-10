"""Native illegal-token restrictions affect sampling, after contracted raw scoring."""
import torch
from torch import nn


class NativeTokenMask(nn.Module):
    def __init__(self, model_vocab: int, vocab_size: int, banned_token_ids, *, device):
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size: sampling requires a positive tokenizer vocabulary")
        self.vocab_size = min(vocab_size, model_vocab)
        self.configuration = (self.vocab_size, tuple(sorted(set(
            token for token in (banned_token_ids or []) if 0 <= token < self.vocab_size))))
        if len(self.configuration[1]) == self.vocab_size:
            raise ValueError("banned_token_ids: sampling requires at least one available token")
        self.register_buffer("banned_ids", torch.tensor(self.configuration[1], dtype=torch.int64, device=device),
                             persistent=False)

    def forward(self, logits):
        # Same restrictions as the native compute_logits patch, now applied
        # after raw logprobs are materialized and before native penalties.
        if self.vocab_size < logits.shape[-1]:
            logits[..., self.vocab_size:] = float("-inf")
        if self.banned_ids.numel():
            logits.index_fill_(-1, self.banned_ids, float("-inf"))
        return logits


def install_native_token_mask(model, sampler, *, model_vocab, vocab_size, banned_token_ids, device):
    if vocab_size <= 0:
        raise ValueError("vocab_size: sampling requires a positive tokenizer vocabulary")
    limit = min(vocab_size, model_vocab)
    banned = tuple(sorted(set(token for token in (banned_token_ids or []) if 0 <= token < limit)))
    if len(banned) == limit:
        raise ValueError("banned_token_ids: sampling requires at least one available token")
    if "_isoexec_native_token_mask" in model._modules:
        if model._isoexec_native_token_mask.configuration != (limit, banned):
            raise ValueError("vocab_size/banned_token_ids: sampling restrictions changed after installation")
        return
    if limit == model_vocab and not banned:
        return
    mask = NativeTokenMask(model_vocab, vocab_size, banned, device=device)
    model.add_module("_isoexec_native_token_mask", mask)
    original = sampler.apply_logits_processors

    def apply(logits, sampling_metadata, predict_bonus_token):
        return original(mask(logits), sampling_metadata, predict_bonus_token)

    sampler.apply_logits_processors = apply
