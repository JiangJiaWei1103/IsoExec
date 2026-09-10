"""Bound the temporary storage of full-vocabulary logprob backward."""
from types import SimpleNamespace
import unittest

import torch

from isoexec.ops.logprobs.rowinv import _RowInvSampledLogprob


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class BackwardMemoryTest(unittest.TestCase):
    def test_one_full_vocabulary_temporary(self):
        device = torch.device("cuda", torch.cuda.current_device())
        rows, vocab = 64, 248320
        logits = torch.zeros((rows, vocab), dtype=torch.float32, device=device)
        target = torch.zeros(rows, dtype=torch.int64, device=device)
        lse = torch.full((rows,), 12.5, dtype=torch.float32, device=device)
        upstream = torch.ones(rows, dtype=torch.float32, device=device)
        ctx = SimpleNamespace(saved_tensors=(logits, target, lse), full_vocab=vocab, vocab_start_index=0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        grad = _RowInvSampledLogprob.backward(ctx, upstream)[0]
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        # One fp32 vocabulary matrix plus row metadata and allocator rounding.
        # A second vocabulary temporary exceeds this bound by about 60 MiB.
        self.assertLessEqual(peak, logits.numel() * logits.element_size() + (1 << 20))
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(torch.count_nonzero(logits).item(), 0)


if __name__ == "__main__":
    unittest.main()
