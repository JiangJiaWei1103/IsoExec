import pytest
import torch
from torch import distributed as dist

from isoexec.nn import LMHead


@pytest.mark.parametrize("rank", [0, 1])
def test_native_tp_group_masks_local_vocabulary_padding(rank):
    head = LMHead(vocab=6, hidden=4, padded_vocab=8)
    head.tp_group = dist.ProcessGroup(rank, 2)
    logits = torch.zeros(3, 4)

    trimmed = head.trim_to_vocab(logits)

    masked = [False] * 4 if rank == 0 else [False, False, True, True]
    assert trimmed.shape == (3, 4)
    assert torch.isneginf(trimmed).tolist() == [masked] * 3
    assert head.trim_to_vocab(torch.zeros(3, 8)).shape == (3, 6)
