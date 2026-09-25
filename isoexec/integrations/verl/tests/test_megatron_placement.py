"""MCore's expert grid and the unified weight-sharding axis have distinct meanings.

``integrations.verl.megatron`` imports ``verl.utils.device`` AND ``megatron.core.parallel_state``
at module scope, so importing this file needs both. Without the guards below that is a COLLECTION
error and pytest abandons the entire run before executing anything, which is how a bare
``pytest isoexec`` came to return in six seconds having proved nothing. BOTH are guarded and not
just mcore: a venv that carries megatron without verl is a real configuration on this node, and a
guard that named only one of the two would move the abort rather than remove it.

The skips follow the same convention as the vLLM-gated files and each reason names the claim that
goes unmade, so ``pytest -rs`` makes a run without either package visibly a run that did not check
the expert grid.
"""
import unittest
from unittest.mock import patch

import pytest

_UNPROVEN = (
    "NOT PROVEN ON THIS HOST: that MCore's expert grid (ep/etp) and the unified weight-sharding "
    "axis stay distinct, and that a contradictory pair refuses. That claim is about how this "
    "integration reads {what}, which is not installed in this environment."
)

pytest.importorskip("verl", reason=_UNPROVEN.format(what="verl's device/config surface"))
pytest.importorskip("megatron", reason=_UNPROVEN.format(what="megatron-core's parallel_state"))

from isoexec.integrations.verl import megatron  # noqa: E402
from isoexec.integrations.verl.config import IntegrationError  # noqa: E402
from isoexec.runtimes.megatron.checkpoint import HostTopology  # noqa: E402


class MegatronPlacementTest(unittest.TestCase):
    def placement(self, ep_size=1, etp_size=1):
        tp_group, ep_group, dp_group, host_groups = (object() for _ in range(4))
        values = {
            "get_tensor_model_parallel_world_size": 2,
            "get_tensor_model_parallel_rank": 1,
            "get_tensor_model_parallel_group": tp_group,
            "get_expert_model_parallel_world_size": ep_size,
            "get_expert_model_parallel_rank": 0,
            "get_expert_model_parallel_group": ep_group,
            "get_expert_tensor_parallel_world_size": etp_size,
            "get_data_parallel_world_size": 2,
            "get_data_parallel_rank": 0,
            "get_data_parallel_group": dp_group,
        }
        from contextlib import ExitStack
        with ExitStack() as stack:
            for name, value in values.items():
                stack.enter_context(patch.object(megatron.mpu, name, return_value=value))
            stack.enter_context(patch.object(megatron, "mpu_process_groups", return_value=host_groups))
            return megatron.placement_from_mpu()

    def test_native_tp2_etp1_preserves_both_axis_meanings(self):
        placement = self.placement()
        self.assertIs(placement.etp, placement.tp)
        topology = HostTopology.from_placement(placement)
        self.assertEqual((topology.etp_size, topology.expt_tp_size, topology.expt_tp_rank), (1, 2, 1))

    def test_expert_parallel_weights_use_singleton_etp(self):
        placement = self.placement(ep_size=2)
        self.assertEqual((placement.tp.size, placement.ep.size, placement.etp.size), (2, 2, 1))

    def test_unsupported_mcore_expert_tensor_grid_is_refused(self):
        with self.assertRaisesRegex(IntegrationError, "expert_tensor_parallel_size=2"):
            self.placement(etp_size=2)
