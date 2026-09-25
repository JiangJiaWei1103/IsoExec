"""``Unexecuted``: a tensor this model LOADS, SHARDS and SYNCS, and that no op ever executes.

Every fleet model has some. Qwen3.5's MTP glue is the shipped case -- ``mtp.{d}.proj`` is
``[H, 2H]`` and nothing anywhere computes ``concat(enorm(embed), hnorm(hidden)) @ proj`` on either
host -- and an eh-projection, an adapter, or a head a deployment does not run are the same shape of
fact. The tensor is real: it is in the checkpoint, it has a logical name, it is sharded by a rule,
it travels on every weight sync, and a checkpoint that lost it would be a different checkpoint.
What it has no part in is arithmetic.

The name is a statement about EXECUTION, not about storage. "Held" would describe where the bytes
are, which is true of every parameter in the tree and therefore says nothing; what distinguishes
this one is that no ``forward`` reaches it.

So this is deliberately NOT a :class:`~isoexec.nn.component.Component`. A component is a thing that
executes: it declares a closed set of op slots, resolves them at ``apply_placement`` and appears in
``resolved_ops`` as a site with kernels behind it. Wrapping an unexecuted tensor in ``RMSNorm`` --
the nearest component with a one-vector parameter -- would claim a resolved ``norms.rms.*`` at a
site that never runs, and force the author to pick one of its three decoder roles for a norm that is
none of them. A peer comparison would then read an op that nothing computes. Declaring the axis and
nothing else is the true statement, and it is all the inspection walk needs: ``inventory`` duck-types
on ``tensor_axes()``, so the sharder, the vocabulary and the loader all see the tensor, and no
kernel is resolved for it.

A SUBTREE of them
=================

One tensor is the small case. The large one is a whole subtree that is loaded, sharded and synced
and that neither host executes -- Qwen3.5's MTP row is again the shipped case: it mirrors the last
decoder row, so it is BUILT from components, and every one of those components would otherwise be
placed, resolved and reported like a row that runs.

That costs more than a wasted resolution, and both costs are peer-visible. A trainer places
``mtp.0.layers.mixer`` and resolves its core; an engine adapter binds ``lm.layers`` and nothing
else, so the same slot stays :class:`~isoexec.nn._slots.Unbound` there -- and the two peers then
report a per-site difference at a site that computes nothing on either of them, plus a
``verify_placed`` entry that waits on an ``attach_core`` no adapter will ever call. The difference
is real in the record and false in the arithmetic, which is the worst shape a comparison can have.

So a subtree says so at its ROOT, by answering :func:`is_unexecuted_subtree` -- duck-typed on the
method, exactly as ``inventory`` duck-types on ``tensor_axes()``, so a model folder declares it
without importing anything. ``place``, ``resolved_ops`` and ``verify_placed`` skip such a subtree
whole: nothing under it is placed, so nothing under it is reported, and the three walks keep
agreeing on one set. ``inventory`` and ``facts()`` deliberately do NOT skip it. The tensors are in
the checkpoint, they have logical names, they are sharded by a rule and they travel on every weight
sync, and a checkpoint that lost them would be a different checkpoint -- which is the same sentence
this module opens with, applied one level up.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NoReturn

import torch
from torch import nn

from ..common.vocabulary import torch_dtype
from ..schema import ShardAxis

#: Family policy across the fleet, as everywhere else in this tier: a held tensor is bf16.
HELD_DTYPE = "bf16"

#: The method a subtree root defines to say that nothing on either host executes it. Named here,
#: beside the single-tensor case, because it is the same statement about a bigger thing.
UNEXECUTED_SUBTREE = "unexecuted_subtree"


def is_unexecuted_subtree(module: nn.Module) -> bool:
    """Does ``module`` declare that NOTHING on either host executes it or anything below it?

    Duck-typed on the method, like every other declaration the inspection walks read: a model
    author's own container answers it without inheriting anything, and a module that has never
    heard of the question answers ``False`` by not having the method -- which is the safe default,
    because the walks then place and report it exactly as they do today.

    A root that answers ``True`` is skipped by ``place``, ``resolved_ops`` and ``verify_placed``,
    and by none of the weight-facing walks. See this module's docstring for why the split falls
    there: the record a peer compares covers what RUNS, and the checkpoint covers what is HELD.
    """
    declares = getattr(module, UNEXECUTED_SUBTREE, None)
    return bool(declares()) if callable(declares) else False


class Unexecuted(nn.Module):
    """One parameter, its shard rule, and no arithmetic.

    Args:
        shape: the GLOBAL shape, registered on ``device`` exactly as a component's would be.
        axis: the ``ShardAxis`` the sharder, the inventory and the loader read.
        dtype: the held dtype name. Defaults to the fleet's ``"bf16"``.
        device: ``"meta"`` by default -- construction allocates no bytes.

    The parameter is registered as ``weight``, so the logical name of an instance at ``mtp.0.proj``
    is ``mtp.0.proj.weight``, which is the checkpoint's own name for it.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        axis: ShardAxis,
        *,
        dtype: str = HELD_DTYPE,
        device: torch.device | str = "meta",
    ) -> None:
        shape = tuple(shape)
        if not shape or any(d < 1 for d in shape):
            raise ValueError(f"Unexecuted: shape must be non-empty with positive dims, got {shape}")
        super().__init__()
        self.axis = axis
        self.dtype_name = dtype
        self.weight = nn.Parameter(torch.empty(shape, dtype=torch_dtype(dtype), device=device))

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """The one declaration this module makes. ``inventory`` duck-types on this method."""
        return {"weight": self.axis}

    def forward(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Refuses. Being unexecuted is what this module IS, so a call is the mistake, by name."""
        del args, kwargs
        raise TypeError(
            f"Unexecuted{tuple(self.weight.shape)} is held and not executed: it is loaded, sharded and "
            f"synced, and no op in this model computes with it. A tensor that should run belongs in a "
            f"component, which resolves the op it runs and reports it in the identity report."
        )

    def extra_repr(self) -> str:
        return f"shape={tuple(self.weight.shape)}, shard={self.axis.kind}, dtype={self.dtype_name}, executed=False"


__all__ = ["HELD_DTYPE", "UNEXECUTED_SUBTREE", "Unexecuted", "is_unexecuted_subtree"]
