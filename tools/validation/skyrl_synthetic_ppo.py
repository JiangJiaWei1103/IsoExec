"""Native BasePPOExp with a synthetic response-checksum reward for plumbing tests."""

import hashlib
import os
import sys

import ray


def main():
    from skyrl.train.config import SkyRLTrainConfig
    from skyrl.train.utils import validate_cfg
    from skyrl.train.utils.utils import initialize_ray

    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(run.remote(cfg))


@ray.remote(num_cpus=1)
def run(cfg):
    from skyrl.train.entrypoints.main_base import BasePPOExp
    from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
    from skyrl_gym.envs.registration import register

    class ResponseChecksumEnv(BaseTextEnv):
        def __init__(self, env_config=None, extras=None):
            super().__init__()

        def step(self, action):
            # Continuous deterministic synthetic scores make distinct sampled
            # responses have distinct rewards, without changing PPO or logits.
            score = int.from_bytes(hashlib.sha256(action.encode()).digest()[:4], "big") / (2**32 - 1)
            return BaseTextEnvStepOutput(
                observations=[], reward=score, done=True, metadata={"synthetic_response_checksum": True}
            )

    register(id="isoexec_synthetic_checksum", entry_point=ResponseChecksumEnv)
    if os.environ.get("ISOEXEC_VALIDATION_KEEP_ENGINE_RESIDENT") == "1":
        from skyrl.backends.skyrl_train.inference_servers.remote_inference_client import RemoteInferenceClient

        async def keep_resident_sleep(self, level=2, tags=None):
            """Validation-only substitute for a platform-broken CuMem suspend."""

            return {}

        async def keep_resident_wake(self, tags=None):
            """Retain IsoExec's post-broadcast verification without remapping memory."""

            if self.uses_isoexec and tags != ["weights"]:
                await self._call_all_servers(
                    "/collective_rpc",
                    {"method": "isoexec_verify_after_wake"},
                )
            return {}

        RemoteInferenceClient.sleep = keep_resident_sleep
        RemoteInferenceClient.wake_up = keep_resident_wake
    BasePPOExp(cfg).run()


if __name__ == "__main__":
    main()
