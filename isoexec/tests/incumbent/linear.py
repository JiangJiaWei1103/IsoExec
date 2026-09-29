"""Incumbent projection helpers for parity tests. Read current parameter storage on every call
because DDP may remap it; packed aliases are validated before use.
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
    """Require the table’s row-parallel reduction. Falling back to mm would change the accumulation
    and rounding order.
    """
    return table[ROW_PARALLEL].fn


# Share projection arithmetic with core while retaining incumbent table lookup.
from isoexec.core.linear import packed_view, split_columns  # noqa: E402

__all__ = ["MM", "ROW_PARALLEL", "TREE_ALL_REDUCE", "row_parallel_fn", "packed_view", "split_columns"]
