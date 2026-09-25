import pytest
import torch

from isoexec.runtimes.fsdp.host import FsdpInstallError, _build_fsdp_model, _StageCall, _TiedStages
from isoexec.runtimes.sharded import ShardedHostError

#: ``component_model=None`` is deliberate in the three refusal cases below and is the whole point of
#: them: the host takes the model as a required keyword now, and these prove the storage-option
#: refusals fire before anything reads it. A call that reached the model would raise an
#: AttributeError on ``None`` rather than the install error each case names.
NO_MODEL = dict(leaves=8, weights=None, device=None, component_model=None)


def test_cpu_offload_refuses_before_model_or_mesh_access():
    with pytest.raises(FsdpInstallError, match="cpu_offload=True"):
        _build_fsdp_model(None, None, None, cpu_offload=True, **NO_MODEL)


def test_wide_recompute_refuses_before_model_or_mesh_access():
    with pytest.raises(ShardedHostError, match="recompute_span"):
        _build_fsdp_model(None, None, None, recompute_span=2, **NO_MODEL)


@pytest.mark.parametrize("reshard", [False, 1, 2, None])
def test_retained_groups_refuse_before_model_or_mesh_access(reshard):
    with pytest.raises(FsdpInstallError, match="reshard_after_forward"):
        _build_fsdp_model(None, None, None, reshard_after_forward=reshard, **NO_MODEL)


class _Head(torch.nn.Module):
    """A stand-in for ``nn.LMHead`` under a tie: the SAME Parameter, and ``head_output`` as the call
    the stage makes (the component's own method, not its ``forward``, which would trim and cast)."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def head_output(self, value):
        return value @ self.weight.t()


def test_tied_stage_calls_enter_one_registered_owner_and_accumulate_both_uses():
    embed = torch.nn.Embedding(5, 3, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        embed.weight.fill_(0.25)
    owner = _TiedStages(embed, _Head(embed.weight))
    parent = torch.nn.Module()
    parent.owner = owner
    parent.embed = _StageCall(owner, head=False)
    parent.head = _StageCall(owner, head=True)
    entered = []
    owner.register_forward_pre_hook(lambda *args: entered.append(1))
    ids = torch.tensor([1, 3], device="cpu", dtype=torch.int64)
    parent.head(parent.embed(ids)).sum().backward()
    assert entered == [1, 1]
    assert list(parent.named_parameters()) == [("owner.embed.weight", embed.weight)]
    # Every vocabulary row receives the head gradient; looked-up rows also
    # receive the embedding gradient through the same logical Parameter.
    assert torch.equal(embed.weight.grad[0], torch.full((3,), .5, device="cpu", dtype=torch.float32))
    assert torch.equal(embed.weight.grad[1], torch.full((3,), 1.75, device="cpu", dtype=torch.float32))
