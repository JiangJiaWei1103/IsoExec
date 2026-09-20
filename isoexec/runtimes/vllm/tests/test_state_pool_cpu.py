"""L0 (CPU): the cpr GDN state pool is owned by the state layer, built once, and published as buffers.

The pool itself is CUDA-only (fp32 recurrent state, bf16 conv window and open-chunk buffers), so the
LIVE assertions -- ``get_kv_cache_spec`` equal on a second call, every pool tensor reachable through
``model.named_buffers()``, ``assert_pool_buffers_current()``, and the per-layer MiB the weight-memory
delta now includes -- are made by ``gate_vllm_engine.py`` (``gdn_pool_facts``; ``gate.json:gdn_pool``
and the RESULT line). What is pinned here is the STRUCTURE, which is what would silently rot: that
registration happens at the point of allocation, that nothing allocates on the forward path, and that
no allocation site bypasses the one publication seam.
"""

import inspect
import re

import pytest

pytest.importorskip("vllm", reason="the state layer subclasses vLLM's MambaBase")


def _state_cls():
    from isoexec.runtimes.vllm.wrapper import (
        state_layer_cls,
    )

    return state_layer_cls()


def test_registration_happens_at_the_point_of_allocation():
    """Design 00 section 2.2 / 2.5: the model owns its state as registered buffers.

    The state layer hands ``on_alloc=self._register_pool_tensor`` to the pool constructor, and
    ``RecurrentGDN._publish`` calls it as each tensor is allocated. There is deliberately no list of
    the pool's attribute names on this class: a list is a promise, this is a mechanism.
    """
    cls = _state_cls()
    assert not hasattr(cls, "POOL_BUFFERS"), "the hand-maintained name list must not come back"
    build_src = inspect.getsource(cls._build_pool)
    assert "on_alloc=self._register_pool_tensor" in build_src
    reg_src = inspect.getsource(cls._register_pool_tensor)
    assert "persistent=False" in reg_src and "persistent=True" not in reg_src


def test_every_owned_pool_tensor_is_allocated_through_publish():
    """The seam only holds if nothing allocates around it.

    Scans ``RecurrentGDN`` and ``CprGDN`` for ``self.<attr> = <allocation>`` -- a direct assignment of
    a freshly allocated tensor, which would never reach ``on_alloc``. (Assignments of tensors vLLM
    owns, in the native-state branch, are not allocations and are deliberately not published: those
    are vLLM's kv_cache pages, not ours to register.)
    """
    from isoexec.ops.gdn_sm90 import (
        gdn_cpr_state,
        gdn_recurrent_state,
    )

    pattern = re.compile(r"^\s*self\.(\w+)\s*=\s*(torch\.(zeros|empty|full|ones)|_alloc_state)\(", re.M)
    offenders = []
    for mod in (gdn_recurrent_state.RecurrentGDN, gdn_cpr_state.CprGDN):
        for m in pattern.finditer(inspect.getsource(mod)):
            offenders.append(f"{mod.__name__}.{m.group(1)}")
    assert offenders == [], f"allocated outside _publish, so no owner can register them: {offenders}"


def test_publish_is_the_single_seam_and_calls_the_hook():
    from isoexec.ops.gdn_sm90.gdn_recurrent_state import (
        RecurrentGDN,
    )

    src = inspect.getsource(RecurrentGDN._publish)
    assert "setattr(self, name, tensor)" in src
    assert "self._on_alloc(name, tensor)" in src
    # Default None, so the callers that own no module (the bridge path, SGLang) are unchanged.
    assert "on_alloc" in inspect.signature(RecurrentGDN.__init__).parameters
    assert inspect.signature(RecurrentGDN.__init__).parameters["on_alloc"].default is None


def test_a_republished_tensor_re_registers_rather_than_going_stale():
    """``CprGDN`` replaces the two tensors its base class allocated. ``register_buffer`` overwrites an
    existing buffer name, so the second publication wins -- which is the whole reason the hook fires
    on every publication rather than only the first."""
    import torch
    from torch import nn

    m = nn.Module()
    a, b = torch.zeros(2), torch.zeros(2)
    m.register_buffer("x", a, persistent=False)
    m.register_buffer("x", b, persistent=False)
    assert m.x is b
    assert dict(m.named_buffers())["x"] is b


def test_the_pool_is_built_in_init_and_never_on_the_forward_path():
    """Design 00 section 2.5 "Pools": allocated in materialize as a registered buffer, NEVER lazily on
    first forward. ``_state()`` is called from every ``core()``; if it can allocate, the pool is
    outside the weight-memory delta vLLM sizes the KV cache with, and outside sleep/wake."""
    cls = _state_cls()
    init_src = inspect.getsource(cls.__init__)
    assert "self._build_pool()" in init_src

    state_src = inspect.getsource(cls._state)
    for forbidden in ("build_cpr_gdn", "torch.zeros", "torch.empty", "register_buffer", "if self._cc is None"):
        assert forbidden not in state_src, f"_state() must allocate nothing; found {forbidden!r}"
    # ... and it re-checks that the registration still describes the pool, every forward.
    assert "self.assert_pool_buffers_current()" in state_src


def test_the_staleness_check_compares_identity_and_refuses():
    src = inspect.getsource(_state_cls().assert_pool_buffers_current)
    assert " is not self._buffers[buf]" in src
    assert "raise BindingError" in src


def test_get_kv_cache_spec_is_inherited_and_pure():
    """Idempotence is structural: the layer does not override ``get_kv_cache_spec``, and vLLM's
    implementation reads only ``get_state_shape``/``get_state_dtype`` plus cache-config fields.
    Both of ours are pure over ``self.projection`` / ``self.min_pages``."""
    from vllm.model_executor.layers.mamba.abstract import MambaBase

    cls = _state_cls()
    assert "get_kv_cache_spec" not in vars(cls)
    assert cls.get_kv_cache_spec is MambaBase.get_kv_cache_spec
    for name in ("get_state_shape", "get_state_dtype"):
        src = inspect.getsource(getattr(cls, name))
        assert "self._cc" not in src, f"{name} must not read the pool"


def test_the_build_refuses_a_meta_mixer():
    """The pool is sized off the LIVE sharded parameters, so constructing the state layer before
    ``shard()`` has to refuse rather than allocate a pool of the wrong width."""
    src = inspect.getsource(_state_cls()._build_pool)
    assert "is_meta" in src and "shard()" in src
