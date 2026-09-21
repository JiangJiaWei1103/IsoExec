"""The mutation epoch and the sync boundary are SHARED between the two aliased-buffer layouts.

``ops/moe/moe_sm90/moe_fused_weights.py`` (mcore's ``SequentialMLP``: one ``[E, *param_shape]`` buffer per
role) and ``ops/moe/moe_sm90/packed_experts.py`` (the unified model's ``_Expert``: one ``[E, 2I, H]``
buffer whose slots are ``cat(gate, up)``) give different parameter sets a contiguous layout, and each
verifies its alias with an O(1) epoch compare, falling back to a full O(E) rescan only after a
recorded mutation.

That fast path is sound ONLY while there is exactly one epoch. Two epochs and a ``.data`` rebind
raised through one module's watcher is invisible to the other's compare, whose buffer then keeps
serving an alias it never re-verified -- the stale read A41 exists to make unreachable. The epoch was
shared by accident of both modules living in ``ops/moe/moe_sm90/``; it is now shared on purpose, from
``ops/moe/moe_sm90/param_storage.py``, and this file is what stops it being split again.

Run: uv run --isolated --extra dev python -m pytest \
       isoexec/ops/moe/moe_sm90/tests/test_shared_param_epoch_cpu.py -q
"""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from isoexec.common import (  # noqa: E402
    MoE,  # noqa: E402
    build_unified_model,
)
from isoexec.ops.moe.moe_sm90 import (  # noqa: E402
    packed_experts as P,
)
from isoexec.common.reference import (  # noqa: E402
    reference_table,
)
from isoexec.models.qwen3_5_35b_a3b import (  # noqa: E402
    tiny_configs,
)
from isoexec.ops.moe.moe_sm90 import (  # noqa: E402
    moe_fused_weights as FW,
)
from isoexec.ops.moe.moe_sm90 import param_storage as PS  # noqa: E402


class _Role(nn.Module):
    def __init__(self, out_f, in_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f))


class _McoreLikeExpert(nn.Module):
    def __init__(self, h, i):
        super().__init__()
        self.linear_fc1 = _Role(2 * i, h)
        self.linear_fc2 = _Role(h, i)


class _McoreLikeMLP(nn.Module):
    """The shape ``moe_fused_weights`` fuses: ``local_experts[e].linear_fc{1,2}.weight``."""

    def __init__(self, e=4, h=8, i=6):
        super().__init__()
        self.local_experts = nn.ModuleList(_McoreLikeExpert(h, i) for _ in range(e))


@pytest.fixture
def layer():
    cfg = tiny_configs()["tiny_moe"]
    m = build_unified_model(cfg, reference_table())
    m.to_empty(device="cpu")
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g).mul_(0.05).to(p.dtype))
    P.attach(m)  # what every build path does once the parameters are final
    return next(lay.mlp for lay in m.lm.layers if isinstance(lay.mlp, MoE))


def test_both_layouts_bind_the_same_bookkeeping_module():
    """Not a style check: two module objects would be two epochs, whatever they are named."""
    assert FW._ps is PS
    assert P._ps is PS


def test_the_watch_classes_are_one_set():
    """A parameter watched by one module must be watched BY THE SAME class the other checks for."""
    assert FW._ps.WatchedParamDict is P._ps.WatchedParamDict
    assert FW._ps.DataWatch is P._ps.DataWatch
    assert PS.watched_class(nn.Parameter) is PS.watched_class(nn.Parameter)


def test_a_rebind_on_the_fused_side_is_seen_by_the_packed_side(layer):
    """The load-bearing claim. A mutation raised through the FUSED watcher must force the PACKED
    buffer to re-verify, because both compare against one epoch."""
    assert P.pack_layer(layer) is not None
    pb = getattr(layer, P._STATE_ATTR)["gate_up"]
    # A fresh read re-baselines the packed buffer onto the current epoch: its fast path is armed.
    assert layer.expert_weight_views()[0].data_ptr() == pb.buf.data_ptr()
    assert pb.epoch == PS.EPOCH

    mod = _McoreLikeMLP()
    assert FW.fuse_module(mod) is not None

    before = PS.EPOCH
    with torch.no_grad():
        p = mod.local_experts[0].linear_fc1.weight
        p.data = p.data.clone()  # exactly what DDP / the distributed optimizer does
    assert PS.EPOCH > before, "a rebind on the fused side did not bump the shared epoch"
    assert pb.epoch != PS.EPOCH, "the packed buffer's O(1) fast path did not notice the mutation"

    # ... and the rescan it now runs still finds this layer intact, re-baselining the fast path.
    gate_up, _ = layer.expert_weight_views()
    assert gate_up.data_ptr() == pb.buf.data_ptr()
    assert pb.epoch == PS.EPOCH


def test_a_rebind_on_the_packed_side_is_seen_by_the_fused_side(layer):
    """The same claim, the other way round -- the epoch is one counter, not two that agree."""
    mod = _McoreLikeMLP()
    assert FW.fuse_module(mod) is not None
    rb = getattr(mod, FW._STATE_ATTR)["linear_fc1"]
    assert FW.fused_expert_weights(mod, "linear_fc1") is not None
    assert rb.epoch == PS.EPOCH

    assert P.pack_layer(layer) is not None
    before = PS.EPOCH
    with torch.no_grad():
        e0 = layer.held_experts()[0]
        e0.gate.data = e0.gate.data.clone()
    assert PS.EPOCH > before
    assert rb.epoch != PS.EPOCH, "the fused buffer's O(1) fast path did not notice the mutation"


def test_the_sync_boundary_runs_both_refreshers():
    """``bump_sync_epoch`` is one boundary. Both layouts register with it at import; a process that
    imported neither runs neither."""
    assert FW._sync_boundary in PS._SYNC_HOOKS
    assert P.refresh_all_packed in PS._SYNC_HOOKS
    before = PS.SYNC_EPOCH
    assert FW.bump_sync_epoch() == before + 1
    assert PS.SYNC_EPOCH == before + 1


def test_bump_sync_epoch_is_still_importable_from_moe_fused_weights():
    """The engine's receiver (``inference_servers/vllm_worker.py``) imports it from there."""
    from isoexec.ops.moe.moe_sm90.moe_fused_weights import (
        bump_sync_epoch,
    )

    assert bump_sync_epoch is PS.bump_sync_epoch


def test_the_buffer_allocator_is_injectable_and_both_layouts_use_it(layer):
    """``common/`` may not import a runtime, so the vLLM sleepable-pool allocation cannot live in
    ``param_storage``. It is injected instead (``runtimes/vllm/vllm_plugin.py`` does it once per
    worker, before any model is built) -- and BOTH layouts must go through the injection point, or
    one of them silently allocates outside the pool and level-1 sleep cannot offload it."""
    seen = []

    def recording(shape, dtype, device):
        seen.append(tuple(shape))
        return torch.empty(shape, dtype=dtype, device=device)

    PS.set_buffer_allocator(recording)
    try:
        assert P.pack_layer(layer, force=True) is not None
        assert seen, "the packed layout did not allocate through the injected allocator"
        n_packed = len(seen)
        assert FW.fuse_module(_McoreLikeMLP()) is not None
        assert len(seen) > n_packed, "the fused layout did not allocate through the injected allocator"
    finally:
        PS.set_buffer_allocator(None)

    # Unregistered, the default is a plain torch.empty -- what a trainer process gets today.
    assert PS.alloc_param_buffer((2, 3), torch.float32, torch.device("cpu")).shape == (2, 3)
