"""Production CPU-Adam settings must reach the host's qualified optimizer path."""

import pytest

pytest.importorskip("skyrl.train.config")
pytest.importorskip("megatron.core")

from skyrl.train.config import SkyRLTrainConfig

from isoexec.checks import Refusal
from isoexec.integrations.skyrl.megatron import validate_model_options
from isoexec.runtimes.megatron.host import check_optimizer_config, default_optimizer_config


def test_production_precision_aware_cpu_adam_allowed_for_training():
    cfg = SkyRLTrainConfig.from_cli_overrides(
        {
            "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_cpu_offload": True,
            "trainer.policy.megatron_config.optimizer_config_kwargs.optimizer_offload_fraction": 1.0,
            "trainer.policy.megatron_config.optimizer_config_kwargs.overlap_cpu_optimizer_d2h_h2d": True,
            "trainer.policy.megatron_config.optimizer_config_kwargs.use_precision_aware_optimizer": True,
        }
    )
    validate_model_options(cfg.trainer.policy.megatron_config)
    opt = default_optimizer_config()
    for key, value in cfg.trainer.policy.megatron_config.optimizer_config_kwargs.items():
        setattr(opt, key, value)
    check_optimizer_config(opt)
    with pytest.raises(Refusal, match="checkpoint"):
        check_optimizer_config(opt, checkpoint=True)


def test_optimizer_support_does_not_admit_mtp():
    cfg = SkyRLTrainConfig.from_cli_overrides({"trainer.policy.megatron_config.mtp_num_layers": 1})
    with pytest.raises(ValueError, match="mtp_num_layers"):
        validate_model_options(cfg.trainer.policy.megatron_config)
