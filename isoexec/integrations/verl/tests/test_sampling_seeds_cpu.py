"""GRPO trajectories must retain independent deterministic sampling streams."""
import unittest

from isoexec.integrations.verl.sglang import sampling_parameters


class SamplingSeedsTest(unittest.TestCase):
    def test_retries_and_reordering_preserve_stream(self):
        params = {"temperature": 0.7}
        seeds = {rid: sampling_parameters(params, rid, 42) for rid in ("a", "b", "c", "d")}
        self.assertEqual(len({p["sampling_seed"] for p in seeds.values()}), 4)
        for rid in reversed(seeds):
            self.assertEqual(sampling_parameters(params, rid, 42), seeds[rid])
            self.assertGreaterEqual(seeds[rid]["sampling_seed"], 0)
            self.assertLess(seeds[rid]["sampling_seed"], 1 << 63)
        self.assertEqual(params, {"temperature": 0.7})
        self.assertNotEqual(sampling_parameters(params, "a", 43), seeds["a"])

    def test_explicit_seed_including_zero_is_preserved(self):
        for seed in (0, 123):
            params = {"sampling_seed": seed, "temperature": 0.7}
            self.assertIs(sampling_parameters(params, "request", 42), params)
        params = {"sampling_seed": None, "temperature": 0.7}
        self.assertIsInstance(sampling_parameters(params, "request", 42)["sampling_seed"], int)


if __name__ == "__main__":
    unittest.main()
