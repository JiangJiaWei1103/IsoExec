"""CPU queries of the actual native hybrid optimizer type; no CUDA constructor proof."""

from importlib import metadata as installed_metadata
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.multiprocessing.spawn import spawn

from isoexec.runtimes.megatron.native_optimizer import MegatronOptimizerBinding
from isoexec.runtimes.megatron.optimizer_copy import (
    copy_policy_errors, copyback_errors, full_master_image, public_master_view,
)
from isoexec.schema import ShardError
from isoexec.sync.optimizer_binding import same_model_image


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_copyback_requires_signed_zero_bits_and_keeps_nan_refusal(dtype: torch.dtype) -> None:
    parameter = nn.Parameter(torch.tensor([0.], dtype=dtype))
    master = nn.Parameter(torch.tensor([-0.], dtype=torch.float32))
    setattr(parameter, 'main_param', master)
    native = SimpleNamespace(optimizer=torch.optim.SGD([master], lr=0.1), config=SimpleNamespace())
    assert copyback_errors(native, (('weight', parameter),))
    with torch.no_grad():
        parameter.copy_(master.to(dtype))
    assert copyback_errors(native, (('weight', parameter),)) == []
    assert not same_model_image(torch.tensor(float('nan')), torch.tensor(float('nan')))
    assert same_model_image(torch.tensor(-0.), torch.tensor(-0.))


def _master_transport_worker(rank: int, rendezvous: str, corrupt_range: bool) -> None:
    torch.distributed.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=8))
    try:
        # Non-overlapping native DP ownership, including a real zero-owner peer.
        expected = torch.tensor([-2147483648, 2143294004], dtype=torch.int32).view(torch.float32)
        parameter = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
        master = nn.Parameter(expected.clone())
        native = SimpleNamespace(model_param_group_index_map={parameter: (0, 0)} if rank == 0 else {},
                                 per_model_buffers={0: [SimpleNamespace(param_index_map={parameter: (0, 2, 0)})]},
                                 optimizer=SimpleNamespace(param_groups=[{'params': [master]}] if rank == 0 else []),
                                 config=SimpleNamespace(), data_parallel_group=torch.distributed.group.WORLD,
                                 _get_model_param_range_map=lambda _parameter: {
                                     'param': SimpleNamespace(start='invalid' if corrupt_range and rank == 0 else 0)})
        if corrupt_range:
            with pytest.raises(ShardError, match='native master metadata'):
                full_master_image(native, parameter)
            return
        actual = full_master_image(native, parameter)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert torch.signbit(actual[0])
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('corrupt_range', [False, True])
def test_native_dp_master_transport_preserves_signed_zero_and_payload_bits(tmp_path: Path, corrupt_range: bool) -> None:
    """Real Gloo transport over native-layout metadata, not a native optimizer step."""
    spawn(_master_transport_worker, args=((tmp_path / 'master-rendezvous').as_uri(), corrupt_range), nprocs=2, join=True)


@pytest.mark.parametrize("precision_aware", [False, True])
def test_actual_hybrid_optimizer_attests_executing_cpu_master_and_public_metadata(precision_aware):
    module = pytest.importorskip("megatron.core.optimizer.cpu_offloading.hybrid_optimizer")
    assert installed_metadata.version("megatron-core").split("+")[0] == "0.20.0"
    assert not torch.cuda.is_initialized()
    parameter = nn.Parameter(torch.tensor([1., 2.], dtype=torch.bfloat16, device="cpu"))
    public = nn.Parameter(parameter.detach().clone() if precision_aware else parameter.detach().float().clone())
    leaf = public.detach().float().clone()
    cpu_optimizer = torch.optim.Adam([leaf], lr=0.125)
    # The real HDO constructor needs CUDA streams. This is an explicit partial
    # owner image exercising its published query ABI, not a replacement class,
    # native step, D2H/H2D hook or CUDA constructor.
    hybrid = module.HybridDeviceOptimizer.__new__(module.HybridDeviceOptimizer)
    torch.optim.Optimizer.__init__(hybrid, [public], {"lr": 0.125})
    hybrid.cpu_optimizers = [cpu_optimizer]
    hybrid.gpu_optimizer = None
    hybrid.param_to_inner_param = {public: leaf}
    hybrid.inner_param_to_orig_param = {leaf: public}
    hybrid.gpu_params_map_cpu_copy = {public: leaf}
    hybrid.cpu_copys_map_gpu_param = {leaf: public}
    hybrid.param_to_fp32_param = {public: leaf} if precision_aware else {}
    hybrid.param_update_in_fp32 = True
    native = SimpleNamespace(optimizer=hybrid, config=SimpleNamespace(optimizer_cpu_offload=True,
        use_precision_aware_optimizer=precision_aware, use_precision_aware_optimizer_no_fp8_or_ds_fp8=precision_aware))
    setattr(parameter, "main_param", public)
    assert copy_policy_errors(native, [parameter]) == []
    model = nn.Module()
    model.register_parameter("weight", parameter)
    binding = MegatronOptimizerBinding(None)
    binding.attach(model, None, native)
    binding.mark_replica(parameter, owner=False)
    setattr(public, "shared", True)  # CPU cloning does not retain this native metadata.
    assert not hasattr(leaf, "shared")
    assert public_master_view(native, parameter) == (public, 0, False)
    assert torch.equal(full_master_image(native, parameter), leaf.reshape(parameter.shape))
    assert torch.equal(binding.master_image(parameter, initial=True).value, leaf)
    assert copyback_errors(native, (("weight", parameter),)) == []

    leaf.grad = torch.ones_like(leaf)
    cpu_optimizer.step()  # Real CPU optimizer update; deliberately omit both publication copies.
    hybrid._sync_sub_optimizers_state_to_hdo()
    assert not torch.equal(leaf, public) and torch.equal(parameter.float(), public)
    # The attested master is the executing CPU leaf, not the stale public copy.
    assert torch.equal(full_master_image(native, parameter), leaf.reshape(parameter.shape))
    assert "master was not copied back" in copyback_errors(native, (("weight", parameter),))[0]
    with torch.no_grad():
        public.copy_(leaf)
        parameter.copy_(public)
    assert copyback_errors(native, (("weight", parameter),)) == []
    setattr(public, "shared", False)
    with pytest.raises(ShardError, match="gradient-statistics ownership"):
        binding.master_image(parameter, initial=False)
    setattr(public, "shared", True)

    forward, inverse = dict(hybrid.param_to_inner_param), dict(hybrid.inner_param_to_orig_param)
    for invalid in ({}, {public: leaf.to(torch.bfloat16)}, {public: leaf[:1]}):
        hybrid.param_to_inner_param = invalid
        with pytest.raises(ShardError, match="mapping|shape/dtype/storage"):
            full_master_image(native, parameter)
    hybrid.param_to_inner_param = forward
    hybrid.inner_param_to_orig_param = {}
    with pytest.raises(ShardError, match="inverse mapping"):
        full_master_image(native, parameter)
    if precision_aware:
        assert copy_policy_errors(native, [parameter])
    hybrid.inner_param_to_orig_param = inverse
    hybrid.cpu_copys_map_gpu_param = {}
    with pytest.raises(ShardError, match="CPU copy owner"):
        full_master_image(native, parameter)
    hybrid.cpu_copys_map_gpu_param = {leaf: public}
    hybrid.cpu_optimizers = []
    with pytest.raises(ShardError, match="exactly one suboptimizer"):
        full_master_image(native, parameter)
    hybrid.cpu_optimizers = [cpu_optimizer]
    assert torch.equal(full_master_image(native, parameter), leaf.reshape(parameter.shape))
    assert not torch.cuda.is_initialized()
    native.config.stochastic_rounding = True
    assert copy_policy_errors(native, [parameter])
