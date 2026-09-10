"""Registry entries for the ``mlp`` family.

``mlp.act`` is the activation stage of the dense MLP: ``h = act(gate, up)`` between the two
``mm``-region GEMMs. It is the ONE owner of the SwiGLU arithmetic (A37) -- the MoE entries
(``moe.expert_mlp``, ``moe.shared_expert``) pin ``act=silu_mul@1`` naming this reference function
rather than re-declaring the region, so the census never double-sees it.

``swiglu_clamp`` / ``situ_glu`` / ``minimax_ab`` are reserved and deliberately unregistered: an
activation with no registered impl refuses the build instead of guessing.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OpSpec

_SM90 = frozenset({"sm90"})


def register(reg) -> None:
    reg.register_op(OpSpec(name="mlp.act").add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90)))
