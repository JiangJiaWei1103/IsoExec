"""Architecture-neutral declarations for the moe family: the selected package's flat ``IMPLS``.

Reading ``IMPLS`` is what resolves the seam's architecture, and it is deferred to that read;
``_dispatch.family_impls``, which installs this module's ``__getattr__``, says why.

The family's arithmetic sits here as plain module constants. These four are what make an expert
result independent of how experts were placed: the combine sums a token's k contributions over
GLOBAL expert ids, ascending, in an fp32 accumulator with one rounding at the end -- change the
order or narrow the accumulator and the same weights produce different bits at a different EP
layout, which is the divergence the EP proof exists to exclude -- and the router GEMM stays fp32 in
and fp32 out for the same reason (design 00 section 2.7: frozen regions).

NOTHING READS THESE FOUR. No host, no declaration and no gate imports them, so changing a value
here changes no behaviour and refuses nothing. What holds an EP placement to the recipe is twin-class
membership instead: ``runtimes/parallel.validate_placement`` refuses a ``moe.combine`` binding outside
``moe.combine.korder_fp32``, whose claim is proved by the battery ``core/registry.TWIN_PROOFS`` names
for it. These constants are the words that claim is made of -- a class name says "these impls fold the
same way" and nothing else, so the fold itself has to be written down somewhere a reader can hold a
kernel against. They sit at family level because the recipe does, not because a second tier reads
them. Reading them resolves no architecture: they are real module attributes, so the lazy
``__getattr__`` never sees them.
"""

from typing import TYPE_CHECKING

from .._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    from ...core.registry import ImplSpec

    IMPLS: tuple[ImplSpec, ...]

#: Ascending GLOBAL expert id, so an EP split cannot reorder a token's sum.
COMBINE_ORDER = "ascending_expert"

#: The accumulator the k contributions are summed in, with one narrowing at the end. The CUDA side
#: is ``csrc/compact_combine.cuh`` (ascending float ``add.rn``); the trainer's is
#: ``moe_combine_backward.fused_combine``. Each states that arithmetic in its own source and neither
#: reads this name, so nothing here can catch a kernel that stops agreeing with it; what refuses a
#: combine binding that folds differently is its absence from ``moe.combine.korder_fp32``.
COMBINE_ACCUM = "fp32"

#: The router GEMM's operand dtype and its output boundary: never quantized, never narrowed.
ROUTER_DTYPE = "fp32"
ROUTE_BOUNDARY_OUT_DTYPE = "fp32"

__all__ = ("COMBINE_ACCUM", "COMBINE_ORDER", "IMPLS", "ROUTER_DTYPE", "ROUTE_BOUNDARY_OUT_DTYPE")


__getattr__ = family_impls(__name__, "moe")
