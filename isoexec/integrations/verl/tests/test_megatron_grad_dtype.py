"""Use verl's native optimizer/DDP dtype resolver, including explicit overrides."""
import pytest

pytest.importorskip("verl.utils")
from omegaconf import OmegaConf
from isoexec.integrations.verl.megatron import IsoExecMegatronEngine


@pytest.mark.parametrize("override,expected", [({}, True), ({"grad_reduce_in_fp32": False}, False)])
def test_isoexec_ddp_respects_native_conventional_adam_grad_dtype(override, expected):
    engine = IsoExecMegatronEngine.__new__(IsoExecMegatronEngine)
    engine.engine_config = OmegaConf.create({"override_ddp_config": override})
    engine.optimizer_config = OmegaConf.create({"optimizer": "adam", "use_precision_aware_optimizer": False,
                                               "main_grads_dtype": "fp32"})
    config = engine._isoexec_ddp_config(ep_size=8)
    assert config.grad_reduce_in_fp32 is expected
    assert config.use_distributed_optimizer
