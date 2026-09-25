"""Registry declarations for GDN, its conv/preparation seams, and the SM90 core.

Each fused core is declared as an ordinary impl of EVERY op it computes, under its own impl id:
``native_fused_sigmoid`` and ``cuda_recurrence_v1`` each appear on ``gdn.core``, ``gdn.l2norm`` and
``gdn.gating``. That is what the kernel is -- one callable producing three ops' bits. WHICH of the
three a given binding computes in-kernel is the binding's ``owns``, settled per site, because the
trainer and the engine fold differently from the same declarations.

``gdn.cpr`` is therefore a twin class of ``conv.short`` impls and nothing else: the varlen prefill
form and the single-token decode form, which do not agree bitwise natively and whose composition's
exactness is what the class battery proves. A class holds impls of ONE op; folding an absorbed op
into its owner is a binding's ``owns``, not a class membership.

Neither core takes an input. The native core's scan choice is ``cpr`` at every site both hosts bind,
so nobody chooses it; model configuration owns chunk size and state dtype. The SM90 recurrence uses
the same arithmetic at decode, prefill, chunked prefill and trainer sites. Its rounding schedule
lives in ``csrc/recipe.cuh`` and the README and is identified by the implementation version.
Execution plans are not inputs; ``tests/test_sm90_gpu.py`` checks their bitwise identity, while the
registry's GDN proofs cover conv and host composition.

This package declares the conv forms it calls -- the two vendored ones and the analytic tap sum --
and NOT the SM90 conv recipe, which ``ops/gdn/conv_sm90/spec.py`` declares beside its own kernel.
``ops/gdn/spec.py`` unions the two, so ``conv.short`` reads the same either way, and no declaration
here names a kernel this package does not own.

No op id here names an architecture. ``_dispatch._assert_proven`` reads the arch this package was
proved on off the family ops below, so a ``gdn_sm90.*`` id would restate ``gdn.core`` under a
second name that no host binds and no digest ever sees.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them. Nothing here
imports a kernel.
"""


from ....core.registry import ImplSpec

_SM90 = frozenset({"sm90"})
#: The class the two vendored conv forms belong to: varlen prefill and single-token decode do not
#: agree bitwise natively, and the fused chain's exactness rests on split-exactness at any token
#: boundary, which is what TWIN_PROOFS["gdn.cpr"] proves.
CPR = "gdn.cpr"

#: The ops one fused core callable computes. Each is declared under the core's OWN impl id, so a
#: binding that folds them in names that impl id in its `owns` and the digest reads a real entry.
_FUSED_OPS = ("gdn.core", "gdn.l2norm", "gdn.gating")

IMPLS: tuple[ImplSpec, ...] = (
    # The delta-rule scan, on each op the one kernel computes. Only the native fused core is
    # shipped: no host binds the standalone `recurrent` / `chunk` / `cpr` scans, and an impl no host
    # binds is a claim with no execution behind it.
    *(ImplSpec(op=op, impl_id="native_fused_sigmoid", version=1, supported_archs=_SM90) for op in _FUSED_OPS),
    # This impl id is never DECLARED by a host, only stamped onto whatever entry `integration.bind`
    # finds -- the trainer's `gdn_core_native_cpr` or the engine's per-layer closure over the cpr
    # state pool. One impl bound at both sites, so it needs no twin class to be compared with
    # itself.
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
