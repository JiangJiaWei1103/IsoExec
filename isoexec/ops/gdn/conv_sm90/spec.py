"""Declarations for the SM90 short causal conv, beside the kernel that computes it.

``conv.short:sm90_cuda_v1`` is a class of one (see ``ops.py`` for the arithmetic): its decode
update, varlen prefill (with carried state) and trainer forward kernels are one impl because they
evaluate the same scalar graph per (token, channel) -- proven bitwise by
``tests/test_conv_sm90_gpu.py``. It claims no bitwise equality with the vendored vLLM Triton
``causal_conv1d_fn``/``causal_conv1d_update`` pair, so enabling it is a composition change for BOTH
runtimes (engine and trainer switch together).

The op is ``conv.short`` and nothing else -- no op id here names an architecture. The row
``_dispatch._assert_proven`` scans to learn which arch this kernel was proved on is the declaration
below, taken from the op the kernel actually serves.

The conv is declared here rather than in ``ops/gdn/gdn_sm90/spec.py`` because this is the package
that owns the kernel; ``ops/gdn/spec.py`` unions the two packages' declarations, so the built
registry sees one ``conv.short`` with the vendored forms and this one. ``conv`` is not a family of
its own: its configuration facts are the GDN row's (the engine's ``gdn.core`` binding ``owns`` the
conv), which is why it has no entry in ``registry_build._FAMILIES`` and only a seam row in
``ops/_dispatch.FAMILIES``.

Width 4 is not a configuration and so is not an input: the recipe names ``h3, h2, h1, x0`` and
their four weights in a fixed multiply/add order, in Python and in ``csrc/``. A model with a
different conv width is a different kernel, not this one with a different argument. The kernel
reads it from here, and nothing restates it.

Declarations are flat: each impl names its op, and ``Registry.add`` groups them. Import-light on
purpose: reading op metadata must not build or load the extension.
"""

from ....core.registry import ImplSpec

#: Taps per channel. ``csrc/common.cuh`` states the same number as the ``w0..w3`` / ``h3, h2, h1, x0``
#: chain of ``preact``; the two must agree.
WIDTH = 4

#: The recipe's identity. ``ops.py`` imports it rather than restating it: the version is the only
#: declared signal that a kernel's rounding schedule changed, and two copies of that signal is the
#: drift this package cannot afford.
RECIPE_VERSION = 1

IMPLS: tuple[ImplSpec, ...] = (
    # No inputs. The activation is not a caller's choice at this op: every host binds `conv.short`
    # with the GDN row's SiLU, the vendored forms declare nothing either, and `ops._act` is where
    # the admitted spellings live. A declared domain no binding ever supplies constrains nothing.
    ImplSpec(op="conv.short", impl_id="sm90_cuda_v1", version=RECIPE_VERSION, supported_archs=frozenset({"sm90"})),
)
