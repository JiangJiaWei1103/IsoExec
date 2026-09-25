"""What a model's TENSORS declare about themselves: how a parameter is split across a
tensor-parallel group (``ShardAxis``), how parameters are tied / packed / renamed by a checkpoint
dialect (``TieDecl``, ``PackingRecipe``, ``DialectMap``), what cache a layer kind needs
(``StateSpec``), and the two statements every one of those makes about a tensor's DTYPE and its
identity: :data:`TORCH_DTYPES` / :func:`torch_dtype`, and :class:`LogicalTensor` -- design 00
sections 2.3 and 2.5.

THE DTYPE NAMES AND THE LOGICAL TENSOR ARE HERE BECAUSE BOTH TIERS NAME THEM. ``StateSpec`` above
already carries a held dtype as one of these strings, and so does every component's ``HELD_DTYPE``;
the mapping from the name to the torch object is one lookup, and it used to live in
``schema/vocabulary.py`` -- which made ``isoexec/nn`` import the package the component tier is
replacing, in eight modules, for a three-line function. A name a schema states is a fact about the
model, so the resolution of that name belongs beside the statement. The import-time rule survives
it: ``torch`` is imported INSIDE :func:`torch_dtype`, so importing this package still needs only the
standard library.

``ShardAxis`` (design 00 section 2.3)

One axis per parameter, declared by the module that owns the parameter and never inferred from its
name. It is what ``shard_meta``, weight sync, the engine state projection, Megatron's
``sharded_state_dict`` and FSDP2's clip-grad all read.

* ``kind`` says which way the tensor is cut: ``col`` along its output rows, ``row`` along its
  contracted dim, ``expert`` along the expert id, ``replicated`` not at all.
* ``units`` is the indivisible granule along ``dim`` -- heads, usually. ``None`` means the dim is
  element-wise divisible. What happens when TP exceeds the unit count is a per-host lowering policy
  (``runtimes/parallel.BELOW_UNITS_POLICY``), not a field.
* ``segments`` covers a packed weight whose slices have different unit counts: the GDN ``conv_w``
  channel axis is ``q | k | v``, where q and k count key heads and v counts value heads, so one
  uniform column split would cut it in the wrong places.
* ``reduce`` declares the gradient reduction the parameter needs BEYOND data parallel.
  ``sum_over_tp`` is for a TP-replicated tensor applied PER SHARDED UNIT -- a per-head q/k norm, the
  GDN gated out-norm over value heads: every rank computes a partial weight gradient over its own
  heads, so the grads must be SUM all-reduced over the TP group. It used to be recovered from a
  suffix table in the Megatron host; it is a property of the parameter, so the parameter states it.

Import-time rule (lint L2): stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SHARD_KINDS = ("replicated", "col", "row", "expert")

#: The held-dtype names a declaration uses, and the ``torch`` attribute each one resolves to.
TORCH_DTYPES = {"bf16": "bfloat16", "fp32": "float32", "fp16": "float16"}


class HeldDtypeError(ValueError):
    """A held-dtype name no declaration in this schema can mean."""


def torch_dtype(name: str):
    """'bf16' | 'fp32' | 'fp16' -> torch.dtype (imported lazily; the table itself is torch-free)."""
    import torch

    try:
        return getattr(torch, TORCH_DTYPES[name])
    except KeyError:
        raise HeldDtypeError(f"unknown held dtype {name!r}") from None


@dataclass(frozen=True)
class ShardAxis:
    """One logical tensor's shard declaration. See the module docstring for each field."""

    kind: Literal["replicated", "col", "row", "expert"]
    dim: int | None = None
    stride: int = 1  # interleaved partition stride (Megatron's strided convention)
    units: int | None = None
    segments: tuple[tuple[int, int | None], ...] | None = None  # (size, units) per segment along dim
    reduce: Literal["none", "sum_over_tp"] = "none"


def col(
    *,
    dim: int = 0,
    stride: int = 1,
    units: int | None = None,
    segments: tuple[tuple[int, int | None], ...] | None = None,
) -> ShardAxis:
    """Split along the output rows (dim 0 by default)."""
    return ShardAxis("col", dim=dim, stride=stride, units=units, segments=segments)


def row(*, dim: int = 1) -> ShardAxis:
    """Split along the contracted dim -- the fc2 / o_proj side of a row-parallel GEMM."""
    return ShardAxis("row", dim=dim)


def replicated(*, reduce: Literal["none", "sum_over_tp"] = "none") -> ShardAxis:
    """Whole on every rank. ``reduce="sum_over_tp"`` when its gradient is per-rank partial."""
    return ShardAxis("replicated", reduce=reduce)


def expert() -> ShardAxis:
    """Partitioned by expert id (and, at ETP > 1, tensor-split inside the expert by role)."""
    return ShardAxis("expert")


@dataclass(frozen=True)
class StateSpec:
    """One engine-side cache a layer kind declares (design 00 section 2.5).

    ``shape`` is CONCRETE, read off the owning row's spec -- there is no symbol namespace and no
    resolver, because a shape a second function has to resolve is a shape two things can disagree
    about. ``reuse`` is vLLM's ``mamba_cache_mode`` vocabulary: ``"all"`` = any prefix is a resume
    point, ``"align"`` = only the chunk boundaries are, ``"none"`` = no resume. A joint resume point
    lies in the INTERSECTION of every declared reuse lattice (hybrid profiles therefore need
    ``block_size_tokens % chunk == 0``).
    ``granularity`` describes whether state is indexed per token or per request. The host determines
    its storage organization.
    """

    name: str  # "kv", "conv_q", "conv_k", "conv_v", "ssm"
    shape: tuple[int, ...]
    dtype: str  # kv/conv: bf16; ssm: fp32 (a region pin of gdn.core, never a knob)
    granularity: Literal["per_token", "per_request"]
    reuse: Literal["none", "align", "all"]
    shard: ShardAxis = ShardAxis("replicated")


@dataclass(frozen=True)
class TieDecl:
    """Two logical names that are ONE tensor: exactly one owner emits it, the aliases are declared
    replicas (design A29). ``lm.embed.weight`` tied to ``lm.head.weight`` is the shipped case."""

    logical: str
    aliases: tuple[str, ...]
    owner: str = "first"


@dataclass(frozen=True)
class PackingRecipe:
    """A BIND-TIME PHYSICAL VIEW over logical parameters (design A16). ``named_parameters()`` are the
    logical sub-tensors; ``shard()`` splits each member per its own ``ShardAxis`` and the recipe only
    says how the members are concatenated back into the checkpoint's packed tensor."""

    physical: str
    members: tuple[str, ...]
    interleave: Literal["concat", "gqa_grouped"] = "concat"


@dataclass(frozen=True)
class DialectMap:
    """A checkpoint dialect: the rename table and the packing recipes that carry a foreign
    checkpoint's names onto the logical ones. Importers are one-way and an unknown
    architecture-relevant key REFUSES."""

    name: str  # "hf_qwen3_5", ...
    renames: tuple[tuple[str, str], ...]
    recipes: tuple[PackingRecipe, ...]


@dataclass(frozen=True)
class LogicalTensor:
    """One logical sub-tensor: FQN, full logical shape, held dtype, shard declaration.

    The unit both tensor walks speak in -- ``schema/vocabulary.py::sub_tensor_table`` folds a config
    into these and ``nn/inspect.py::inventory`` reads them off a constructed tree -- which is why it
    is declared here rather than in either of them: an inventory proof that compares the two is
    comparing one type against itself.
    """

    name: str
    shape: tuple[int, ...]
    dtype: str
    shard: ShardAxis


__all__ = [
    "SHARD_KINDS",
    "TORCH_DTYPES",
    "HeldDtypeError",
    "LogicalTensor",
    "ShardAxis",
    "col",
    "row",
    "replicated",
    "expert",
    "StateSpec",
    "TieDecl",
    "PackingRecipe",
    "DialectMap",
    "torch_dtype",
]
