"""L0 (CPU): the cpr GDN state pool is the model's own REGISTERED BUFFERS, allocated in ``__init__``.

M7-S5. Two mechanisms in SGLang depend on this and on nothing else, and both are silent when it is
wrong:

* ``ModelRunner.load_model`` builds the model inside
  ``memory_saver_adapter.region(GPU_MEMORY_TYPE_WEIGHTS)`` and measures
  ``weight_load_mem_usage = before_avail - after_avail`` around the whole load. A pool built on the
  first forward is outside both, so the KV-cache budget is computed as if the pool did not exist and a
  ``release_memory_occupation(["weights"])`` never frees it.
* ``Scheduler.release_memory_occupation`` stashes ``_export_static_state(model)``, which is
  ``model.named_buffers()`` cloned and NOTHING else, and ``resume_memory_occupation`` writes them back
  in place. A plain attribute holding a tensor is neither exported nor restored.

So the test runs SGLang's OWN ``_export_static_state`` / ``_import_static_state`` over a module tree
holding a state layer, rather than asserting against a paraphrase of them. The pool itself is stubbed:
building a real ``CprGDN`` needs CUDA and the FLA kernels, while everything this file is about --- which
tensors become buffers, when, under what names, and with which persistence --- is pure ``nn.Module``
bookkeeping that must hold on a CPU.

The one thing a stub cannot check is that ``_build_pool`` actually hands ``on_alloc`` to the pool
constructor, so that is checked at the SOURCE, the way ``test_refusal_fields_cpu`` checks the refusal
surface.
"""

from __future__ import annotations

import ast
import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from isoexec.runtimes.sglang import bindings as B
from isoexec.runtimes.sglang.bindings import (
    BindingError,
    SGLangGDNStateLayer,
)
from isoexec.runtimes.engine_surface import GdnLive

CHUNK = 64


class _StubMixer(nn.Module):
    """The GDN parameters :class:`~isoexec.runtimes.engine_surface.GdnLive` reads off a row.

    A real module rather than a namespace because ``GdnLive`` reaches the tensors THROUGH it on every
    call -- a weight sync rebinds ``.data`` and the pool must see the object the module holds now --
    and because that is the one property of the view this stub has to preserve.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv_w = nn.Parameter(torch.zeros(24, 1, 4), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(2), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.zeros(2), requires_grad=False)


def _live() -> GdnLive:
    """The tier-neutral view of one GDN row: the SAME record on the Stack and component tiers."""
    return GdnLive(
        mixer=_StubMixer(),
        key_heads=2,
        value_heads=2,
        key_head_dim=4,
        value_head_dim=4,
        chunk_size=CHUNK,
    )


class _StubPool:
    """A ``CprGDN`` stand-in: a bag of published tensors, one of them a view into a shared arena."""

    def __init__(self, on_alloc, rows: int = 5):
        # `RecurrentGDN._publish` in miniature: set the attribute, then tell the owner.
        def publish(name, t):
            setattr(self, name, t)
            on_alloc(name, t)

        arena = torch.zeros(rows * 8, dtype=torch.float32)
        publish("_flat_arena", arena)
        publish("ssm_state", arena.view(rows, 8)[:, :4])
        publish("entry_state", arena.view(rows, 8)[:, 4:])
        publish("conv_state", torch.zeros(rows, 3, dtype=torch.bfloat16))
        publish("pos", torch.zeros(rows, dtype=torch.int64))
        self.lazy_resync = True
        self.conv_weight = self.conv_bias = self.A_log = self.dt_bias = None


class _Layer(SGLangGDNStateLayer):
    """The real ``__init__`` / ``_register_pool_tensor`` / ``assert_pool_buffers_current`` over a stub
    pool. Only the allocation is replaced; the registration path under test is the shipped one."""

    def _build_pool(self):
        pool = _StubPool(self._register_pool_tensor)
        pool.lazy_resync = False
        return pool


def _layer(capacity: int = 4) -> _Layer:
    return _Layer(prefix="lm.layers.0.mixer.state", live=_live(), projection=None, capacity=capacity)


# ------------------------------------------------------------------------------------------------------
# allocation happens in __init__, and every allocated tensor is a buffer at that moment
# ------------------------------------------------------------------------------------------------------


def test_pool_exists_after_construction_with_no_forward():
    st = _layer()
    assert st.pool() is not None
    assert st.describe()["built"] is True


def test_every_published_tensor_is_a_buffer_named_after_it():
    st = _layer()
    assert set(st._pool_buffers) == {"_flat_arena", "ssm_state", "entry_state", "conv_state", "pos"}
    buffers = dict(st.named_buffers())
    for name, buf in st._pool_buffers.items():
        assert buf == "cpr_" + name.lstrip("_")
        assert buf in buffers
        assert buffers[buf] is getattr(st.pool(), name)


def test_buffers_are_not_persistent_so_state_dict_stays_the_weight_namespace():
    st = _layer()
    assert dict(st.state_dict()) == {}
    # ...but named_buffers(), which is what release/resume carries, still sees all of them.
    assert len(dict(st.named_buffers())) == len(st._pool_buffers)


def test_pool_bytes_deduplicates_the_arena_and_its_views():
    st = _layer()
    arena = st.pool()._flat_arena
    conv = st.pool().conv_state
    pos = st.pool().pos
    expect = sum(t.numel() * t.element_size() for t in (arena, conv, pos))
    assert st.pool_bytes() == expect
    assert st.describe()["pool_bytes"] == expect


def test_republication_reregisters_instead_of_leaving_a_stale_buffer():
    st = _layer()
    fresh = torch.ones(5, 3, dtype=torch.bfloat16)
    st.pool().conv_state = fresh
    st._register_pool_tensor("conv_state", fresh)  # what RecurrentGDN._publish does
    assert dict(st.named_buffers())["cpr_conv_state"] is fresh
    st.assert_pool_buffers_current()


def test_the_row_is_held_through_the_view_and_never_registered_as_a_submodule():
    """``live`` carries the row, and the row's parameters stay the ROW's.

    Two facts at once, and both are why the mixer travels in a list rather than as an attribute:
    registering it would put the model's own weights under this layer's names (and into
    ``_export_static_state``'s clone on every sleep), and the pool must read the tensors the module
    holds NOW, because a weight sync rebinds ``.data`` between two decode steps.
    """
    live = _live()
    st = _Layer(prefix="lm.layers.0.mixer.state", live=live, projection=None, capacity=4)
    assert list(st.named_parameters()) == [], "the row's parameters were re-registered on the state layer"
    assert st._live[0] is live
    fresh = torch.ones(24, 1, 4)
    live.mixer.conv_w.data = fresh
    assert live.conv_weight().data_ptr() == fresh.data_ptr()


def test_a_bypassing_assignment_is_caught_not_silently_tolerated():
    st = _layer()
    st.pool().conv_state = torch.ones(5, 3, dtype=torch.bfloat16)  # no _publish, so no re-registration
    with pytest.raises(BindingError, match="no longer the tensor registered"):
        st.assert_pool_buffers_current()


# ------------------------------------------------------------------------------------------------------
# SGLang's own release/resume state functions carry the pool
# ------------------------------------------------------------------------------------------------------


def _model_with(st) -> nn.Module:
    m = nn.Module()
    m.state_layers = nn.ModuleList([st])
    m.register_buffer("unrelated", torch.arange(4, dtype=torch.float32))
    return m


def test_sglang_export_import_static_state_round_trips_the_pool():
    weight_updater = pytest.importorskip("sglang.srt.managers.scheduler_components.weight_updater")
    st = _layer()
    model = _model_with(st)
    st.pool().ssm_state.copy_(torch.arange(20, dtype=torch.float32).view(5, 4))
    st.pool().conv_state.fill_(3)
    before = {n: b.clone() for n, b in model.named_buffers()}

    stash = weight_updater._export_static_state(model)
    # What release() does to the WEIGHTS region: the pages go away. Simulated by clobbering them.
    for _, b in model.named_buffers():
        b.zero_()
    weight_updater._import_static_state(model, stash)

    after = dict(model.named_buffers())
    for n, b in before.items():
        assert torch.equal(after[n], b), f"{n} did not survive the release/resume round trip"
    # The pool object still points at the same tensors the module registered (the import writes in
    # place, so identity is preserved and the kernels keep reading the restored storage).
    st.assert_pool_buffers_current()


def test_a_plain_attribute_pool_would_NOT_survive_the_round_trip():
    """The negative control: this is what the lazy pool was, and why the change is not cosmetic."""
    weight_updater = pytest.importorskip("sglang.srt.managers.scheduler_components.weight_updater")
    model = nn.Module()
    model.not_a_buffer = torch.arange(4, dtype=torch.float32)
    stash = weight_updater._export_static_state(model)
    assert stash["buffers"] == []
    model.not_a_buffer.zero_()
    weight_updater._import_static_state(model, stash)
    assert torch.equal(model.not_a_buffer, torch.zeros(4))


# ------------------------------------------------------------------------------------------------------
# the one claim a stub pool cannot make: _build_pool hands on_alloc to the real constructor
# ------------------------------------------------------------------------------------------------------


def _fn_ast(fn):
    return ast.parse(inspect.getsource(fn).lstrip()).body[0]


def test_init_builds_the_pool_and_build_pool_passes_on_alloc():
    init = _fn_ast(SGLangGDNStateLayer.__init__)
    assigns_cc = [
        n
        for n in ast.walk(init)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "_cc" for t in n.targets)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "_build_pool"
    ]
    assert assigns_cc, "SGLangGDNStateLayer.__init__ must allocate the pool (self._cc = self._build_pool())"

    build = _fn_ast(SGLangGDNStateLayer._build_pool)
    calls = [
        n
        for n in ast.walk(build)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "build_pool"
    ]
    assert len(calls) == 1, "_build_pool must call the selected GDN constructor exactly once"
    kw = {k.arg: k.value for k in calls[0].keywords}
    assert "on_alloc" in kw, (
        "_build_pool must pass on_alloc= so RecurrentGDN._publish registers each tensor as a buffer AT "
        "THE POINT OF ALLOCATION; a list of names copied afterwards can fall behind the pool"
    )
    on_alloc = kw["on_alloc"]
    assert isinstance(on_alloc, ast.Attribute) and on_alloc.attr == "_register_pool_tensor"
    assert "max_num_seqs" in kw, "the capacity must be passed explicitly, never defaulted"


def test_pool_factory_uses_family_provider(monkeypatch):
    """The runtime delegates construction to the same family as its op-table bindings."""
    from isoexec.ops import gdn

    calls = []

    def builder(**kw):
        calls.append(kw)
        return _StubPool(kw["on_alloc"], rows=kw["max_num_seqs"] + 1)

    monkeypatch.setattr(gdn, "build_state_pool", builder)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fla.ops.utils",
        SimpleNamespace(FLA_CHUNK_SIZE=CHUNK),
    )
    # The LOCAL head geometry comes off the view and not off the parameter shapes: the two tiers
    # spell that geometry under different attribute names, and reading it once in the adapter is
    # what lets this constructor be the same constructor on both.
    mixer = _StubMixer()
    mixer.conv_w = nn.Parameter(torch.zeros(512, 1, 4, dtype=torch.bfloat16), requires_grad=False)
    live = GdnLive(
        mixer=mixer, key_heads=2, value_heads=2, key_head_dim=128, value_head_dim=128, chunk_size=CHUNK
    )
    layer = SGLangGDNStateLayer(prefix="test.state", live=live, projection=None, capacity=4)
    assert len(calls) == 1
    kw = calls[0]
    assert kw["slot_map_hint"] == kw["max_num_seqs"] == 4
    assert kw["num_k_heads"] == kw["num_v_heads"] == 2
    assert kw["A_log"] is mixer.A_log and kw["dt_bias"] is mixer.dt_bias
    assert kw["dtype"] == torch.bfloat16
    layer.assert_pool_buffers_current()


def test_state_asserts_the_buffers_before_handing_the_pool_out():
    src = inspect.getsource(SGLangGDNStateLayer._state)
    assert "assert_pool_buffers_current" in src
    # and _state no longer builds anything
    assert "build_cpr_gdn" not in src


def test_module_no_longer_reaches_a_lazy_build_from_the_step_path():
    """``core`` runs per layer per step; it must not be able to allocate."""
    src = inspect.getsource(B.SGLangGDNStateLayer.core)
    assert "build_cpr_gdn" not in src and "_build_pool" not in src
