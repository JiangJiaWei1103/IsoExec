"""Metadata/control-flow checks; the separate native selector attests SDK ABI."""

from collections.abc import Iterator
from typing import Any, cast

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.nn import attention

from isoexec.ops.attention import fa3_fa2_backend_v213 as backend
from isoexec.runtimes import trainer_installs


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mode = FakeTensorMode()
    def fake(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        return FakeTensor(mode, torch.empty(shape, dtype=dtype, device='meta'), torch.device('cuda:0'))
    return fake((200, 4, 256), torch.bfloat16), fake((200, 1, 256), torch.bfloat16), \
        fake((200, 1, 256), torch.bfloat16), fake((4,), torch.int32)


def _call(forward: backend._Forward, values: tuple[torch.Tensor, ...], **kwargs: Any):
    q, k, v, cu = values
    settings = {'num_splits': 1, 'window_size_right': 0, **kwargs}
    return forward(q, k, v, cu, cu, 68, 68, 0., True, False, **settings)


def test_profile_refuses_unqualified_metadata_before_any_native_call(monkeypatch: pytest.MonkeyPatch):
    calls = []
    def native(*args: Any, **kwargs: Any):
        calls.append(args)
        raise AssertionError('A refused profile reached native attention')
    monkeypatch.setattr(backend, 'require_active', lambda: None)
    forward = backend._wrap(cast(backend._Forward, native))
    q, k, v, cu = _inputs()
    # FakeTensor supplies real Tensor metadata without allocating or running CUDA.
    for inputs, options in [
        ((q.flatten(0, 1), k, v, cu), {}), ((q.unsqueeze(0), k, v, cu), {}),
        ((q.to(torch.float8_e4m3fn), k, v, cu), {}), ((q.to(torch.float16), k, v, cu), {}),
        ((q.reshape(400, 4, 128), k, v, cu), {}), ((q, k, v, cu.long()), {}),
        ((q, k, v, cu), {'num_splits': 2}), ((q, k, v, cu), {'num_splits': True}),
        ((q, k, v, cu), {'block_table': cu.unsqueeze(0)}),
        ((q, k, v, cu), {'seqused_k': cu}), ((q, k, v, cu), {'out': q}),
        ((q, k, v, cu), {'window_size_left': 16}),
    ]:
        with pytest.raises(RuntimeError, match=backend.RECIPE):
            _call(forward, inputs, **options)
    for missing, dropout, causal in [(None, 0., True), (cu, .1, True), (cu, 0., False)]:
        with pytest.raises(RuntimeError, match=backend.RECIPE):
            forward(q, k, v, missing, cu, 68, 68, dropout, causal, False, num_splits=1)
    assert not calls


def test_forward_preserves_sdk_auxiliary_handles_and_refuses_changed_lse(monkeypatch: pytest.MonkeyPatch):
    q, k, v, cu = _inputs()
    result = (q.clone(), q.new_empty((4, 200), dtype=torch.float32),
              q.new_empty((2,), dtype=torch.uint64), q.new_empty((), dtype=torch.uint64), q.new_empty((0,)))
    seen = []
    def native(*args: Any, **kwargs: Any):
        seen.append((args, kwargs))
        return result
    monkeypatch.setattr(backend, 'require_active', lambda: None)
    forward = backend._wrap(cast(backend._Forward, native))
    actual = _call(forward, (q, k, v, cu))
    assert actual is result and seen[0][0][:3] == (q, k, v)
    assert seen[0][1]['num_splits'] == 1 and seen[0][1]['out'] is None
    result = (result[0], result[1].transpose(0, 1), *result[2:])
    with pytest.raises(RuntimeError, match='saved FA3 output/auxiliary metadata'):
        _call(forward, (q, k, v, cu))
    result = (result[0], result[1].transpose(0, 1), result[2].new_empty((1,)), *result[3:])
    with pytest.raises(RuntimeError, match='saved FA3 output/auxiliary metadata'):
        _call(forward, (q, k, v, cu))


@pytest.fixture
def registration(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Any]]:
    from torch.nn.attention import _registry

    previous = attention.current_flash_attention_impl()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if previous is not None:
        attention.restore_flash_attention_impl()
    # Isolate the real public registry's names, not a fake Torch/SDK module.
    monkeypatch.setattr(_registry, '_FLASH_ATTENTION_IMPLS', dict(_registry._FLASH_ATTENTION_IMPLS))
    monkeypatch.setattr(backend, '_HANDLE', None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda: (9, 0))
    calls = []
    def native(*args: Any, **kwargs: Any):
        raise AssertionError('Control-flow fixture cannot execute a native kernel')
    monkeypatch.setattr(backend, 'sdk_forward', lambda: (cast(backend._Forward, native), lambda: calls.append('load')))
    try:
        yield calls
    finally:
        if attention.current_flash_attention_impl() == backend.RECIPE:
            attention.restore_flash_attention_impl()
        if previous is not None:
            attention.activate_flash_attention_impl(previous)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_real_registry_lifetime_reentry_and_installer_profile_fence(registration: list[Any], monkeypatch: pytest.MonkeyPatch):
    before_backward = str(torch.ops.aten._flash_attention_backward.default._schema)
    first = backend.activate()
    assert first['recipe'] == backend.RECIPE and first['cpp_fa3_flag_policy'] is False
    assert first['cpp_fa3_flag_readback'] is None
    handle = backend._HANDLE
    assert handle is not None and handle.library is not None
    torch.use_deterministic_algorithms(False)
    assert backend.activate()['deterministic_algorithms'] is True
    assert backend._HANDLE is handle and registration == ['load']
    assert str(torch.ops.aten._flash_attention_backward.default._schema) == before_backward
    # Source/control-flow evidence: a real CUDA dispatch fragment was installed,
    # but no CUDA Tensor or kernel was executed in this portable fixture.
    monkeypatch.setattr(trainer_installs, '_INSTALLED', {
        'deterministic_attention_backward': True, 'attention_recipe': first,
    })
    assert trainer_installs.install_trainer_kernels(deterministic_attention_backward=True)['attention_recipe']['recipe'] == backend.RECIPE
    with pytest.raises(RuntimeError, match='cannot mix'):
        trainer_installs.install_trainer_kernels()
    with pytest.raises(TypeError, match='must be a bool'):
        trainer_installs.install_trainer_kernels(deterministic_attention_backward=cast(bool, 1))
    attention.restore_flash_attention_impl()
    with pytest.raises(RuntimeError, match='changed or was retired'):
        backend.require_active()
    with pytest.raises(RuntimeError, match='changed or was retired'):
        backend.activate()


def test_activation_failure_releases_its_dispatch_fragment_and_restores_algorithm_flags(
    registration: list[Any], monkeypatch: pytest.MonkeyPatch,
):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    original = torch.use_deterministic_algorithms
    failed = False
    def fail(mode: bool, *, warn_only: bool = False) -> None:
        nonlocal failed
        if mode and not failed:
            failed = True
            raise RuntimeError('algorithm policy failed')
        original(mode, warn_only=warn_only)
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', fail)
    with pytest.raises(RuntimeError, match='algorithm policy failed'):
        backend.activate()
    assert attention.current_flash_attention_impl() is None and backend._HANDLE is None
    assert torch.are_deterministic_algorithms_enabled() == deterministic
    assert torch.is_deterministic_algorithms_warn_only_enabled() == warn_only


def test_actual_v213_sdk_forward_and_backward_abis_are_qualified_native_interfaces():
    if str(torch.__version__) != '2.13.0+cu130':
        pytest.skip('Mandatory native SDK CPU preflight requires Torch 2.13.0+cu130')
    from torch.nn.attention import _fa3

    forward, load = backend.sdk_forward()
    assert forward is _fa3._fa3_flash_attention_forward_impl_default and callable(load)
    schema = torch.ops.aten._flash_attention_backward.default._schema
    assert tuple(argument.name for argument in schema.arguments) == (
        'grad_out', 'query', 'key', 'value', 'out', 'logsumexp', 'cum_seq_q', 'cum_seq_k',
        'max_q', 'max_k', 'dropout_p', 'is_causal', 'rng_state', 'unused',
        'scale', 'window_size_left', 'window_size_right',
    )
    assert len(schema.returns) == 3
