"""Native cache defaults resolve according to the selected model's state."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from isoexec.integrations.verl.rollout import configure


class RolloutCacheTest(unittest.TestCase):
    def test_vllm_prefix_cache_respects_model_state(self):
        model = SimpleNamespace(local_path="checkpoint", isoexec_score_temperature=0.7)
        for gdn in (False, True):
            cfg = SimpleNamespace(layers=((SimpleNamespace(kind="gdn" if gdn else "attn"), None),))
            for requested in (False, True):
                rollout = SimpleNamespace(
                    quantization=None, checkpoint_engine=SimpleNamespace(backend="naive"),
                    data_parallel_size=1, enable_prefix_caching=requested,
                    enable_chunked_prefill=True, enforce_eager=False,
                )

                def register(host, *, model, engine_kwargs, isoexec_config):
                    self.assertEqual(isoexec_config.enable_prefix_caching, requested and not gdn)
                    self.assertTrue(isoexec_config.enable_chunked_prefill)
                    self.assertEqual(isoexec_config.cudagraph_mode, "FULL_DECODE_ONLY")
                    self.assertEqual(isoexec_config.score_temperature, 0.7)
                    return {"enable_prefix_caching": isoexec_config.enable_prefix_caching,
                            "enable_chunked_prefill": isoexec_config.enable_chunked_prefill}

                with self.subTest(gdn=gdn, requested=requested), \
                     patch("isoexec.integrations.verl.rollout.validate_model", return_value=cfg), \
                     patch("isoexec.integrations.verl.rollout.api.register", side_effect=register):
                    configure("vllm", model, rollout, {})


if __name__ == "__main__":
    unittest.main()
