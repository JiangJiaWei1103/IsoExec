"""Registry entries for the GatedDeltaNet (GDN) op family. Declarative metadata only.

One twin class, ``gdn.cpr``, spans five impls across four ops: the fused native core, the two
standalone conv forms, the q/k l2norm and the gating. That is the point of the class -- the engine's
``gdn.core`` SUBSUMES the conv, the l2norm and the gating into one kernel while the trainer runs the
conv standalone, so the two tables expand to the same four entries only because
``gate_vllm_gdn.py`` proves the fused and unfused chains bitwise at every length, including the
fp32 state round-trip through the pool.

The core takes one pin -- which scan the host bound (``cpr`` or ``recurrent``). The chunk size and
the state dtype used to be pinned here too; they are model facts now (``GDN.chunk_size``
and the frozen fp32 state of design 00 section 2.7), so they ride the config digest instead of being
restated as a constant the two sides would compare twice.

``gdn.state`` used to be registered here with three impls, and M6.4 deleted it. It was the clearest
case in the registry of a declaration nothing could check: state is HOST-owned (design 00 section
2.5), so it is never a region -- ``OpTable`` refuses the key outright and ``core/region_ids`` folded
it into ``gdn.core`` -- which made it an impl no table could hold and no digest could see. Its one
reader was an attestation the vLLM wrapper wrote into the ledger. The facts it carried are checked
where they are true: the state dtype is frozen fp32 by the config (section 2.7), the chunk size is a
model field, and the pool's identity rides ``gdn.core``'s own pins. Its two debug doors survive in
``debug/install.FOLDED_DOOR_LABELS``, attributed to ``gdn.core``.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
#: The class every kernel of the fused CPR chain belongs to (proof: TWIN_PROOFS["gdn.cpr"]).
CPR = "gdn.cpr"


def register(reg) -> None:
    # gdn.core -- the delta-rule scan. Only the native fused core is shipped: no host binds the
    # standalone `recurrent` / `chunk` / `cpr` scans, and an impl no host binds is a claim with no
    # execution behind it.
    reg.register_op(
        OpSpec(name="gdn.core").add_impl(
            ImplSpec(
                impl_id="native_fused_sigmoid",
                version=1,
                supported_archs=_SM90,
                pins={"kernel": OneOf("recurrent", "cpr")},
                subsumes=("gdn.l2norm", "gdn.gating"),
                twin_class=CPR,
            )
        )
    )
    reg.register_op(
        OpSpec(name="gdn.l2norm").add_impl(
            ImplSpec(impl_id="l2norm_fwd", version=1, supported_archs=_SM90, twin_class=CPR)
        )
    )
    reg.register_op(
        OpSpec(name="gdn.gating").add_impl(ImplSpec(impl_id="eager", version=1, supported_archs=_SM90, twin_class=CPR))
    )
    reg.register_op(
        OpSpec(name="conv.short")
        # Varlen prefill form (trainer + engine chunked prefill).
        .add_impl(ImplSpec(impl_id="causal_conv1d_fn", version=1, supported_archs=_SM90, twin_class=CPR))
        # Single-token decode form. It does NOT agree bitwise with `causal_conv1d_fn` natively; the
        # native composition's exactness rests on split-exactness at any token boundary, which is
        # what the class battery proves.
        .add_impl(
            ImplSpec(
                impl_id="causal_conv1d_update",
                version=1,
                supported_archs=_SM90,
                twin_class=CPR,
            )
        )
        # The analytic bf16 tap sum. A different function from the fused conv, so a class of one.
        .add_impl(ImplSpec(impl_id="elementwise_shifted_sum", version=1, supported_archs=_SM90))
    )
