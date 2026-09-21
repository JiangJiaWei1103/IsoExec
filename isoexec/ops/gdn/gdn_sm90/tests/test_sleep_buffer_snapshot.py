"""Discard-only registered state must never enter vLLM's restore snapshot."""
import unittest
from unittest.mock import patch

import torch

from isoexec.ops.gdn.gdn_sm90 import gdn_cpr_sleep as sleep


class BufferSnapshotTest(unittest.TestCase):
    def test_registered_arena_and_offset_views_are_excluded(self):
        model = torch.nn.Module()
        arena = torch.ones(32, dtype=torch.float32, device="cpu")
        model.register_buffer("arena", arena, persistent=False)
        model.register_buffer("offset_view", arena[8:16], persistent=False)
        model.register_buffer("metadata", torch.tensor([7, 9], dtype=torch.int64, device="cpu"))
        with patch.object(sleep, "_ARENAS", [(None, arena, arena.numel() * arena.element_size())]):
            saved = sleep._save_non_arena_buffers(model)
        self.assertEqual(set(saved), {"metadata"})
        self.assertEqual(set(dict(model.named_buffers())), {"arena", "offset_view", "metadata"})
        self.assertTrue(torch.equal(saved["metadata"], model.metadata))
        self.assertNotEqual(saved["metadata"].data_ptr(), model.metadata.data_ptr())
        model.metadata.zero_()
        self.assertEqual(saved["metadata"].tolist(), [7, 9])

    def test_without_arena_every_buffer_is_preserved(self):
        model = torch.nn.Module()
        model.register_buffer("value", torch.tensor([2.5], dtype=torch.float32, device="cpu"), persistent=False)
        with patch.object(sleep, "_ARENAS", []):
            saved = sleep._save_non_arena_buffers(model)
        self.assertEqual(saved["value"].dtype, model.value.dtype)
        self.assertTrue(torch.equal(saved["value"], model.value))


if __name__ == "__main__":
    unittest.main()
