"""Frozen canonical prompt construction, independent of training frameworks."""

def build_inputs(lengths, seq_ids, vocab, pad_id, seed, device):
    """Right-padded [B, L] sequences (one per row, as the RL path feeds them) + trainer position_ids.

    Tokens are drawn per canonical sequence id, so a permuted batch reuses the same tokens.
    """
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    per_seq = {}
    for sid, n in sorted(zip(seq_ids, lengths), key=lambda x: x[0]):
        # ids in [2, vocab): 0/1 are pad/eos in the tiny tokenizer
        per_seq[sid] = torch.randint(2, vocab, (n,), generator=g, dtype=torch.long, device="cpu")
    L = max(lengths)
    B = len(lengths)
    seqs = torch.full((B, L), pad_id, dtype=torch.long, device="cpu")
    mask = torch.zeros((B, L), dtype=torch.long, device="cpu")
    for r, (sid, n) in enumerate(zip(seq_ids, lengths)):
        seqs[r, :n] = per_seq[sid]
        mask[r, :n] = 1
    # exactly what MegatronWorker._forward_logprobs derives
    position_ids = mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(mask == 0, 0)
    return seqs.to(device), mask.to(device), position_ids.to(device)
