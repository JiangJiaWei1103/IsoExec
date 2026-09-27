"""Public metadata and weight APIs accept wrappers without importing a framework."""
import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from isoexec import api
from isoexec.runtimes.host_protocol import logical_model
from isoexec.schema import Axis, ModelConfig, Placement
from isoexec.runtimes.parallel import shard_plan


class LogicalFixture(nn.Module):
    def __init__(self, *, tied):
        super().__init__()
        self.cfg = ModelConfig(model_id="fixture", hidden=8, vocab=16, padded_vocab=16, tied_head=tied)
        one = Axis(1, 0, None)
        self.placement = Placement(tp=one, ep=one, etp=one, dp=one, pp=one, cp=one, side="trainer",
                                   leaves=8, leaf_dtype="bf16")
        self.shard_plan = shard_plan(self.cfg, self.placement)
        self.lm = nn.Module()
        holders = [("embed", (16, 8)), ("final_norm", (8,))]
        if not tied:
            holders.append(("head", (16, 8)))
        for name, shape in holders:
            holder = nn.Module()
            holder.register_parameter("weight", nn.Parameter(torch.ones(shape, dtype=torch.bfloat16, device="cpu")))
            self.lm.add_module(name, holder)


class HostFixture(nn.Module):
    def __init__(self, logical):
        super().__init__()
        self.runtime_storage = logical

    @property
    def logical_model(self):
        return self.runtime_storage


@pytest.mark.parametrize("tied", [False, True])
def test_public_names_metadata_and_weights_use_logical_owners(tied):
    model = LogicalFixture(tied=tied)
    host = HostFixture(model)
    assert logical_model(model) is model
    assert logical_model(host) is model
    expected = dict(model.named_parameters())
    assert set(api.names(host)) == set(expected)
    metadata = list(api.weights_metadata(host, dst=model.placement))
    assert {name: shape for name, dtype, shape in metadata} == {name: list(p.shape) for name, p in expected.items()}
    for name, tensor in api.weights(host, dst=model.placement):
        assert tensor.data_ptr() == expected[name].data_ptr()


def test_the_public_surface_reaches_no_runtime_in_a_clean_process():
    """The same three calls, in a process that has imported nothing else.

    This was a ``set(sys.modules)`` DELTA taken inside the test above, and the delta is empty in the
    gate: by the time this file runs, the megatron, vLLM and SGLang tests have already imported
    every runtime it looks for, so the subtraction is over a set that already holds them. A lazy
    ``import megatron`` added to ``api.weights`` leaves that form green in ``pytest isoexec -k cpu``
    and red only when this one file is run alone -- mutation-checked, both directions. A fresh
    process has no such history, so the membership test is absolute and order-independent.
    """
    script = (
        "import sys\n"
        "from isoexec import api\n"
        "from isoexec.tests.test_host_protocol_cpu import HostFixture, LogicalFixture\n"
        "for tied in (False, True):\n"
        "    model = LogicalFixture(tied=tied)\n"
        "    host = HostFixture(model)\n"
        "    api.names(host)\n"
        "    list(api.weights_metadata(host, dst=model.placement))\n"
        "    list(api.weights(host, dst=model.placement))\n"
        "bad = sorted({m.split('.')[0] for m in sys.modules} & {'vllm', 'sglang', 'megatron'})\n"
        "assert not bad, bad\n"
    )
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""))
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=repo)
    assert run.returncode == 0, run.stdout + run.stderr[-3000:]


def test_public_load_normalizes_wrapper_and_refuses_transient_storage():
    model = LogicalFixture(tied=False)
    host = HostFixture(model)
    payload = [(name, torch.zeros_like(value, dtype=value.dtype, device=value.device))
               for name, value in model.named_parameters()]
    assert api.load(host, payload) == len(payload)
    assert all(torch.count_nonzero(value).item() == 0 for value in model.parameters())

    class StorageHostFixture(HostFixture):
        borrowed_weight_storage = True

        def stream_weights(self, *, dst, synced_buffers, full_provider=None):
            raise AssertionError("load must not enter transient storage")

    with pytest.raises(api.ApiError, match="persistent shards"):
        api.load(StorageHostFixture(model), payload)
