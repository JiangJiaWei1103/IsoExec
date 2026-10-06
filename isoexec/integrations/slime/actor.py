"""slime trainer actor using IsoExec model initialization."""

from argparse import Namespace

from isoexec.integrations.slime import megatron
from slime.backends.megatron_utils.actor import MegatronTrainRayActor


class IsoExecMegatronTrainRayActor(MegatronTrainRayActor):
    """Use IsoExec loading, DDP, and optimizer inside slime's actor lifecycle."""

    def initialize_model_and_optimizer(self, args: Namespace, role: str):
        """Replace native model initialization without replacing the rest of actor init."""
        return megatron.initialize_model_and_optimizer(args, role)

    def create_weight_updater(self):
        """Use IsoExec extraction and applied-receipt verification instead of slime's HF converter."""
        from isoexec.integrations.slime.weights import WeightUpdater

        return WeightUpdater(self.args, self.model)

    def after_optimizer_step(self, optimizer, model, grad_norm) -> None:
        """Finish the update before the updater can publish the model."""
        self.weight_updater.finish_optimizer_step(optimizer, model, grad_norm)


__all__ = ["IsoExecMegatronTrainRayActor"]
