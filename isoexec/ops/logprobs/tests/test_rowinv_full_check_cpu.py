"""CPU contracts for the side-effect-free rowinv full-distribution observer.

The production leaf kernel is CUDA-only. These tests inject an already-admitted TP=1 contract and
a CPU leaf-kernel stand-in so they can prove dispatch, state isolation, and expression ownership
without claiming that the real Triton kernel ran.
"""

from __future__ import annotations

import copy

import pytest
import torch

from isoexec.ops.collectives.pik.plan import combine_order
from isoexec.ops.logprobs import rowinv

G = 8
V = 64


class _CpuLeafKernel:
    """Only the Triton launch protocol and leaf output needed by ``_shared_pieces``."""

    def __getitem__(self, grid):
        del grid

        def launch(out, x, row_max, row_stride, out_stride, *, L, BLOCK, num_warps):
            del row_stride, out_stride, BLOCK, num_warps
            for leaf in range(out.shape[1]):
                values = torch.exp(x[:, leaf * L : (leaf + 1) * L] - row_max.unsqueeze(1))
                out[:, leaf].copy_(values.sum(dim=1))

        return launch


@pytest.fixture(autouse=True)
def _fresh_rowinv_state():
    rowinv._reset_for_test()
    yield
    rowinv._reset_for_test()


def _arm_cpu_sampled_contract(*, agreed: bool = True, served: int = 1, admitted: bool = True) -> tuple:
    kernel = (object(), _CpuLeafKernel(), object(), combine_order)
    rowinv._KERNEL = kernel
    contract = (
        True,
        "1",
        "cpu",
        None,
        1,
        0,
        V,
        0,
        V,
        G,
        None,
        True,
        "",
    )
    rowinv._GROUP_ADMISSION[rowinv._group_key(None)] = {
        "group": None,
        "contract": contract,
        "env_sig": ("1", str(G)),
        "verdicts": {("sampled",): admitted},
        "hot": {},
        "latched_off": False,
        "agreed": agreed,
        "served": served,
    }
    return kernel


def _frozen_old_leaf_fold(leaf_sums: torch.Tensor, g_leaves: int) -> torch.Tensor:
    """The exact loop that existed at both call sites before the helper was extracted."""
    slots = list(leaf_sums.unbind(dim=1))
    for dst, lhs, rhs in combine_order(g_leaves):
        slots[dst] = slots[lhs] + slots[rhs]
    return torch.log(slots[0])


def _snapshot_owners() -> tuple:
    kernel = rowinv._KERNEL
    targets = tuple(
        sorted(
            (
                str(device),
                id(value),
                value.untyped_storage().data_ptr(),
                tuple(value.shape),
                tuple(value.stride()),
                str(value.dtype),
                tuple(value.view(torch.int64).tolist()),
            )
            for device, value in rowinv._FULL_TARGET.items()
        )
    )
    return (
        id(kernel),
        None if kernel is None else tuple(id(item) for item in kernel),
        rowinv._KERNEL_ERROR,
        id(rowinv._GROUP_ADMISSION),
        copy.deepcopy(rowinv._GROUP_ADMISSION),
        id(rowinv._S),
        copy.deepcopy(rowinv._S),
        id(rowinv._FULL_ROW),
        copy.deepcopy(rowinv._FULL_ROW),
        id(rowinv._FULL_TARGET),
        targets,
    )


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("g_leaves", [1, 2, 4, 8, 16])
def test_leaf_tree_log_normalizer_is_the_frozen_old_loop(rows: int, g_leaves: int) -> None:
    generator = torch.Generator().manual_seed(10_000 + 100 * rows + g_leaves)
    exponents = torch.randint(-40, 40, (rows, g_leaves), generator=generator)
    mantissas = 1.0 + torch.rand(rows, g_leaves, generator=generator)
    leaf_sums = torch.ldexp(mantissas, exponents).to(torch.float32)

    old = _frozen_old_leaf_fold(leaf_sums, g_leaves)
    new = rowinv._leaf_tree_log_normalizer(leaf_sums, g_leaves, combine_order)

    assert torch.equal(old.view(torch.int32), new.view(torch.int32))


@pytest.mark.parametrize("rows", [1, 3, 17])
@pytest.mark.parametrize("g_leaves", [1, 2, 8])
def test_sampled_and_full_reference_sites_share_bit_identical_normalizer_arguments(
    rows: int, g_leaves: int, monkeypatch
) -> None:
    rowinv._KERNEL = (object(), _CpuLeafKernel(), object(), combine_order)
    vocab = 7 * g_leaves
    logits = torch.randn(rows, vocab, generator=torch.Generator().manual_seed(20_000 + rows + g_leaves))
    targets = (torch.arange(rows, dtype=torch.int64) * 11 + 3) % vocab
    row_max, leaf_sums, sampled = rowinv._shared_pieces(logits, targets, 0, 1, None, g_leaves)
    assert sampled is None

    real_normalizer = rowinv._leaf_tree_log_normalizer
    calls = []

    def observe_arguments(got_sums, got_leaves, got_order):
        calls.append((got_sums.detach().clone(), got_leaves, got_order))
        return real_normalizer(got_sums, got_leaves, got_order)

    monkeypatch.setattr(rowinv, "_leaf_tree_log_normalizer", observe_arguments)
    sampled_rows, _lse = rowinv._finalize_reference(logits, targets, row_max, leaf_sums, None, vocab, g_leaves)
    full_rows, _full_max, _full_sums = rowinv._full_row_eager(logits, targets, g_leaves)

    assert len(calls) == 2
    assert calls[0][1:] == calls[1][1:] == (g_leaves, combine_order)
    assert torch.equal(calls[0][0].view(torch.int32), calls[1][0].view(torch.int32))
    gathered = torch.gather(full_rows, 1, targets.unsqueeze(1)).squeeze(1)
    assert torch.equal(sampled_rows.view(torch.int32), gathered.view(torch.int32))


def test_check_observer_dispatches_and_changes_no_global_owner(monkeypatch) -> None:
    kernel = _arm_cpu_sampled_contract()
    cached_target = torch.tensor([91, 92, 93], dtype=torch.int64)
    rowinv._FULL_TARGET[torch.device("cpu")] = cached_target

    def forbidden(*args, **kwargs):
        del args, kwargs
        raise AssertionError("the check observer crossed a stateful production boundary")

    for name in ("_load_kernel", "_admit", "_full_target", "_probe_full_row", "_probe_final", "_report", "_decline"):
        monkeypatch.setattr(rowinv, name, forbidden)

    before = _snapshot_owners()

    logits = torch.randn(5, V, generator=torch.Generator().manual_seed(47), requires_grad=True)
    out = rowinv.rowinv_full_logprobs_for_check(logits)

    assert out.shape == logits.shape and out.dtype is torch.float32
    assert not out.requires_grad
    assert bool(torch.isfinite(out).all())
    assert rowinv._KERNEL is kernel
    assert rowinv._FULL_TARGET[torch.device("cpu")] is cached_target
    assert _snapshot_owners() == before


@pytest.mark.parametrize(
    ("agreed", "served", "admitted", "message"),
    [
        (False, 1, True, "probe-agreed"),
        (True, 0, True, "served production"),
        (True, 1, False, "no admitted sampled signature"),
    ],
)
def test_check_observer_requires_production_sampled_evidence(
    agreed: bool, served: int, admitted: bool, message: str
) -> None:
    _arm_cpu_sampled_contract(agreed=agreed, served=served, admitted=admitted)
    before = _snapshot_owners()
    with pytest.raises(RuntimeError, match=message):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V))
    assert _snapshot_owners() == before


def test_check_observer_does_not_load_or_admit_on_missing_state() -> None:
    sentinel_error = "do not retry this failed load"
    rowinv._KERNEL_ERROR = sentinel_error
    before = _snapshot_owners()

    with pytest.raises(RuntimeError, match="no prior TP=1 sampled admission"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V))

    assert _snapshot_owners() == before


def test_check_observer_does_not_retry_a_kernel_load_after_sampled_admission(monkeypatch) -> None:
    _arm_cpu_sampled_contract()
    rowinv._KERNEL = None
    monkeypatch.setattr(
        rowinv,
        "_load_kernel",
        lambda: (_ for _ in ()).throw(AssertionError("check observer must not load the kernel")),
    )
    before = _snapshot_owners()

    with pytest.raises(RuntimeError, match="already-loaded kernel"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V))

    assert _snapshot_owners() == before


def test_check_observer_uses_the_recorded_device_and_vocabulary_contract() -> None:
    _arm_cpu_sampled_contract()
    cache = rowinv._GROUP_ADMISSION[rowinv._group_key(None)]

    contract = list(cache["contract"])
    contract[2:4] = ["cuda", 0]
    cache["contract"] = tuple(contract)
    before = _snapshot_owners()
    with pytest.raises(RuntimeError, match="device differs"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V))
    assert _snapshot_owners() == before

    contract[2:4] = ["cpu", None]
    cache["contract"] = tuple(contract)
    before = _snapshot_owners()
    with pytest.raises(RuntimeError, match="vocabulary differs"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V // 2))
    assert _snapshot_owners() == before


def test_check_observer_requires_already_tempered_contiguous_fp32_rows() -> None:
    _arm_cpu_sampled_contract()
    before = _snapshot_owners()
    with pytest.raises(RuntimeError, match="contiguous fp32"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(2, V, dtype=torch.float64))
    assert _snapshot_owners() == before
    before = _snapshot_owners()
    with pytest.raises(RuntimeError, match="contiguous fp32"):
        rowinv.rowinv_full_logprobs_for_check(torch.randn(V, 2).transpose(0, 1))
    assert _snapshot_owners() == before
