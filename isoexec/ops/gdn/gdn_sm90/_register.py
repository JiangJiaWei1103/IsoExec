"""Registry declarations for GDN, its conv/preparation seams, and the SM90 core.

``gdn.cpr`` groups the native fused core with its conv, l2norm and gating composition.
``gdn.sm90`` groups the CUDA recurrence with the SM90 conv. Both core implementations
subsume l2norm and gating; the registry's twin proofs establish each composition's
cross-site identity. The analytic shifted-sum conv is separate and claims no twin.
The standalone ``gdn_sm90.core`` declaration also names the CUDA recurrence, without
assigning a twin class to that standalone op.

The native core pins its scan choice (``cpr`` or ``recurrent``). Model configuration
owns chunk size and state dtype. The SM90 recurrence uses the same arithmetic at
decode, prefill, chunked prefill and trainer sites. Its rounding schedule lives in
``csrc/recipe.cuh`` and the README and is identified by the implementation version.
Execution plans are not pins; ``tests/test_sm90_gpu.py`` checks their bitwise
identity, while the registry's GDN proofs cover conv and host composition.
"""


from ....core.registry import ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
#: The class every kernel of the fused CPR chain belongs to (proof: TWIN_PROOFS["gdn.cpr"]).
CPR = "gdn.cpr"
#: The SM90 chain: the token recurrence (which subsumes l2norm and gating) and the conv it is fed by.
#: Trainer and engine bind the same kernels at every site (proof: TWIN_PROOFS["gdn.sm90"]).
GDN_SM90 = "gdn.sm90"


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
        .add_impl(
            ImplSpec(
                impl_id="cuda_recurrence_v1",
                version=1,
                supported_archs=_SM90,
                subsumes=("gdn.l2norm", "gdn.gating"),
                twin_class=GDN_SM90,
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
        # The SM90 conv (ops/conv/conv_sm90): decode, varlen prefill and trainer forward are one impl.
        .add_impl(ImplSpec(impl_id="sm90_cuda_v1", version=1, supported_archs=_SM90, twin_class=GDN_SM90))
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
    reg.register_op(
        OpSpec(name="gdn_sm90.core").add_impl(
            ImplSpec(
                impl_id="cuda_recurrence_v1",
                version=1,
                supported_archs=frozenset({"sm90"}),
                subsumes=("gdn.l2norm", "gdn.gating"),
            )
        )
    )
