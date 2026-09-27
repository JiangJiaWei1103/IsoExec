"""The projection helpers the kinds share (design 06 section 1: ``common/linear.py``).

No math and no state: ``row_parallel_fn`` picks the callable a ROW-parallel site runs, and
``packed_view`` / ``split_columns`` are the fused-projection pair (one GEMM over concatenated
weights, then per-weight column views of its output).

Weights are NEVER cached HERE: a module reads ``param`` (or a packed view of several params) at call
time and hands it to the op (A41 -- DDP may re-map ``param.data`` after wrap). The fused sites take
their operand from ``ops/mm/packed_proj.py`` when a build path installed its hook -- that is an
ALIAS whose bytes are the parameters' own storage, verified before every read and abandoned the
moment it cannot be trusted, not a cache of their values -- and fall back to :func:`packed_view`,
which is this literal ``cat``, whenever it cannot be.
"""

from __future__ import annotations

from typing import Callable

import torch

from isoexec.tests.incumbent.bindings import OpTable

MM = "mm"
ROW_PARALLEL = "collectives.row_parallel"
# The K-reduction ROW_PARALLEL folds its leaf partials with; a contracted region of its own.
TREE_ALL_REDUCE = "collectives.tree_all_reduce"


def row_parallel_fn(table: OpTable) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """The callable a ROW-parallel projection site (o_proj, fc2) runs: ``collectives.row_parallel``,
    and nothing else.

    This used to fall through to ``mm`` when the table bound no ``collectives.row_parallel``. The two
    are DIFFERENT FUNCTIONS -- ``mm`` is one fp32 accumulation over the whole K, the row-parallel
    reduction is the placement's fixed leaf tree with a rounding at every leaf boundary; measured on
    an H100 at the 9B o_proj they disagree in 41.4% of bf16 elements (see
    ``ops/collectives/reference.py::ref_row_parallel``). The fallback therefore substituted one
    function for another with no record anywhere that it had happened, which is exactly the silent arithmetic
    swap this project refuses everywhere else. An unbound op id is a composition that has not been
    stated; it raises ``UnboundOpError`` here rather than being guessed.
    """
    return table[ROW_PARALLEL].fn


#: Re-exported, not defined here: the fused-projection pair moved to ``core/linear.py`` when the
#: component tier stopped importing this package. What stayed is the op-table half -- the op ids a
#: flat table is looked up by, and the lookup itself -- which goes with the Stack.
from isoexec.core.linear import packed_view, split_columns  # noqa: E402

__all__ = ["MM", "ROW_PARALLEL", "TREE_ALL_REDUCE", "row_parallel_fn", "packed_view", "split_columns"]
