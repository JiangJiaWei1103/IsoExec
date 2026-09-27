"""Import-light declarations for GDN fused cores and their convolution/preparation operations.
Each core is declared on every operation it computes; bindings record fused ownership per site.
The gdn.cpr twin class covers only the vendored conv pair, whose composition is checked for split exactness."""


from isoexec.core.registry import ImplSpec

_SM90 = frozenset({"sm90"})
#: The class the two vendored conv forms belong to: varlen prefill and single-token decode do not
#: agree bitwise natively, and the fused chain's exactness rests on split-exactness at any token
#: boundary, which is what TWIN_PROOFS["gdn.cpr"] proves.
CPR = "gdn.cpr"

#: The ops one fused core callable computes. Each is declared under the core's OWN impl id, so a
#: binding that folds them in names that impl id in its `owns` and the digest reads a real entry.
_FUSED_OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")

IMPLS: tuple[ImplSpec, ...] = (
    # Declare each fused core on every op it computes.
    *(ImplSpec(op=op, impl_id="native_fused_sigmoid", version=1, supported_archs=_SM90) for op in _FUSED_OPS),
        # All SM90 sites share this implementation identity.
    *(ImplSpec(op=op, impl_id="cuda_recurrence_v1", version=1, supported_archs=_SM90) for op in _FUSED_OPS),
    # Varlen prefill form (trainer + engine chunked prefill).
    ImplSpec(
        op="conv.short",
        impl_id="causal_conv1d_fn",
        version=1,
        supported_archs=_SM90,
        twin_class=CPR,
    ),
    # Single-token decode form. It does NOT agree bitwise with `causal_conv1d_fn` natively; the
    # native composition's exactness rests on split-exactness at any token boundary, which is
    # what the class battery proves.
    ImplSpec(
        op="conv.short",
        impl_id="causal_conv1d_update",
        version=1,
        supported_archs=_SM90,
        twin_class=CPR,
    ),
    # The analytic bf16 tap sum. A different function from the fused conv, so a class of one.
    ImplSpec(op="conv.short", impl_id="elementwise_shifted_sum", version=1, supported_archs=_SM90),
)
