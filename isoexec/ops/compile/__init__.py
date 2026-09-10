"""The compile admission ladder: pin the Inductor config, classify the aten graph fail-closed,
compile, and prove the compiled region bitwise-equal to eager before anything binds it.

Deliberately empty of side effects, like every other ``ops/`` package: importing it must not
compile, register or rebind anything.

``region_gate`` is the gate (config pin -> aten classification -> compile -> bitwise compare),
``safe_ops`` its fail-closed aten classifier, ``cfgpin`` the pinned Inductor configuration,
``decomp`` the bitwise decomposition table, and ``bwd_compile`` the backward-only ``call_region``
entry point that ``ops/gdn`` and ``ops/moe`` call. It lives under ``ops/`` because an admitted
compiled span is an impl like any other (00 section 2.9, audit 2026-09-05 section 5.1): it passes
the same bitwise gate a hand-written fused kernel passes, and it is bound by the same op table.
"""
