"""The walks over a component tree: the one that places it, and the two that read it back.

``place`` is the one resolution walk -- the four lines that reach every component's
``apply_placement`` -- and ``resolved_ops`` and ``verify_placed`` are what it produced, read back.
The three live together because they must agree, module for module, on what a component is; that
agreement is the only thing that makes "every site the walk placed is a site the report covers" a
property rather than a coincidence.

The inspection half: what a meta-built tree DECLARES about its tensors and its resolved ops.

``inventory`` replaces ``common/vocabulary.py::sub_tensor_table``. The rows are identical -- FQN,
full logical shape, held dtype, ``ShardAxis`` -- but they are read off the model instead of folded
out of a config, which removes the second copy: a fold has to be extended for every new kind and can
disagree with the module that registers the parameters, and a walk cannot.

The purity ``destination_plan`` depends on is preserved by changing the INPUT, not the nature:
``shard_plan(inventory, placement)`` is still pure over the inventory, and the inventory is pure over
``(model class, config)`` on meta -- no bytes, no device, no process groups. What is given up is
answering plan questions with no model at all; the cost is one meta construction per process, and a
cached preflight never substitutes for inspecting the model the engine actually constructs.

Three things are read rather than declared, on purpose:

* the SHAPE and the held DTYPE come off the registered parameter. The parameter IS the declaration
  of its own shape; a component that also stated it could state it differently.
* TIES come from parameter IDENTITY. Two names for one ``nn.Parameter`` object is what a tie IS,
  and PyTorch already knows it -- ``named_parameters(remove_duplicate=False)`` yields the alias in
  place, so the owner is simply the first name that reached the object.
* the SITE of a resolved op comes off the component, where ``apply_placement`` recorded it.

A module that holds parameters directly and declares no ``tensor_axes()`` is refused BY NAME. An
un-declared parameter is the failure this walk exists to catch: it would otherwise reach the sharder
with no axis, be planned as whole-on-every-rank, and silently replicate a tensor that should split.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import torch
from torch import nn

from ..common.vocabulary import TORCH_DTYPES, LogicalTensor
from ..schema import Placement, ShardAxis, TieDecl
from ._slots import ResolvedOp
from .component import Component, PlacementError
from .unexecuted import is_unexecuted_subtree

#: ``torch.dtype -> held dtype name``, inverted from the vocabulary's one table.
HELD_DTYPES = {getattr(torch, name): held for held, name in TORCH_DTYPES.items()}

#: The method a module defines to say that WHICH TENSORS IT HOLDS is a function of the placement --
#: ``narrow_held(placement, site=)``, whose one implementation in the fleet is
#: ``moe.py::MoE.narrow_held``. Duck-typed, like every other declaration these walks read
#: (``tensor_axes()``, ``synced_buffers()``, ``unexecuted_subtree()``), so ``place`` reaches a
#: mixture without importing one. Named here rather than in ``unexecuted.py`` because it is
#: :func:`place` that owes the call, and here is where a reader of that walk is standing.
NARROW_HELD = "narrow_held"


class InventoryError(ValueError):
    """A tree the inspection walk refuses."""


@dataclass(frozen=True)
class Inventory(Mapping[str, LogicalTensor]):
    """``{FQN: LogicalTensor}`` in ``named_parameters()`` order, plus what the names alone cannot say.

    It IS the mapping ``sub_tensor_table`` returned, so a consumer that wants the table just uses
    it; ``ties``, ``aliases`` and ``buffers`` hang off the side for the consumers that need them.
    """

    tensors: Mapping[str, LogicalTensor]
    buffers: Mapping[str, LogicalTensor] = field(default_factory=dict)
    ties: tuple[TieDecl, ...] = ()
    aliases: tuple[str, ...] = ()

    def __getitem__(self, name: str) -> LogicalTensor:
        return self.tensors[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.tensors)

    def __len__(self) -> int:
        return len(self.tensors)


def _split_walk(model: nn.Module, *, prefix: str = "") -> Iterator[tuple[str, nn.Module, bool]]:
    """``named_modules()`` with each module marked executed or not -- the ONE statement of the split.

    ``True`` for a module no unexecuted root stands above, ``False`` for such a root itself; the
    descendants of one are not yielded at all, because the root already answered for them. Both
    halves come from one walk so that they cannot become two different opinions about where the
    line falls: :func:`executed_modules` is this filtered one way and :func:`place`'s narrowing
    pass is the other.

    Lazy, and deliberately so. ``place`` relies on ``named_modules()`` being consumed as it goes --
    a mixture drops the experts another rank owns WHILE it is placed -- so this stays a generator
    over the live iterator and filters by path prefix rather than materializing the tree first.
    """
    skip: list[str] = []
    for path, module in model.named_modules(prefix=prefix):
        if any(path == root or path.startswith(f"{root}.") for root in skip):
            continue
        if is_unexecuted_subtree(module):
            skip.append(path)
            yield path, module, False
            continue
        yield path, module, True


def executed_modules(model: nn.Module, *, prefix: str = "") -> Iterator[tuple[str, nn.Module]]:
    """``named_modules()`` minus every subtree whose root declares itself UNEXECUTED.

    The one place the three execution walks agree on what "this model runs" means. ``place``,
    ``resolved_ops`` and ``verify_placed`` all read it, so a subtree that is skipped is skipped by
    all three at once: it is never placed, therefore never reported, therefore never a site whose
    slots one peer filled and the other did not. Splitting that decision across the three walks is
    how they would eventually disagree about which sites exist.

    Lazy, and deliberately so: see :func:`_split_walk`, which is this walk before the filter.

    The weight-facing walks (:func:`inventory`, :func:`declared_axes`) do not use it. An unexecuted
    tensor is still in the checkpoint; see ``unexecuted.py``. Neither does the narrowing pass of
    :func:`place`, for the same reason: an unexecuted mixture holds this rank's experts and no
    others, exactly like one that runs.
    """
    for path, module, executed in _split_walk(model, prefix=prefix):
        if executed:
            yield path, module


def _narrow_held(root: nn.Module, placement: Placement, *, prefix: str) -> None:
    """Narrow every module at or under ``root`` whose HELD tensors are a function of ``placement``.

    The weight-facing half of what :func:`place` owes an unexecuted subtree. It resolves no op,
    claims no site and fills no slot -- it only removes what another rank holds -- so nothing under
    ``root`` becomes placed, reported or comparable by running it.

    Materialized before the first call, because the narrowing DELETES modules and this list is read
    after it. ``place``'s own walk is safe across it for the reason its docstring gives of the
    placed rows: it is suspended at this root, so the deletions land in a ``ModuleList`` its
    generator has not begun to iterate, and it yields nothing further from this subtree anyway.
    """
    for path, module in list(root.named_modules(prefix=prefix)):
        narrow = getattr(module, NARROW_HELD, None)
        if callable(narrow):
            narrow(placement, site=path)


def _held_dtype(tensor: torch.Tensor, name: str) -> str:
    try:
        return HELD_DTYPES[tensor.dtype]
    except KeyError:
        raise InventoryError(f"{name}: held dtype {tensor.dtype} is not one of {sorted(TORCH_DTYPES)}") from None


def declared_axes(model: nn.Module, *, prefix: str = "") -> dict[str, ShardAxis]:
    """``{FQN: ShardAxis}`` over the whole tree, refusing an undeclared parameter by name.

    Refuses in both directions: a module with direct parameters and no ``tensor_axes()``, a
    parameter no axis names, and an axis no parameter answers to. The last one matters as much as
    the first -- an axis for a parameter that was renamed or dropped is a declaration nothing
    checks, and it is how a vocabulary drifts away from the module it describes.
    """
    axes: dict[str, ShardAxis] = {}
    for path, module in model.named_modules(prefix=prefix):
        direct = {name: p for name, p in module._parameters.items() if p is not None}
        # Duck-typed on the METHOD, not on the base class: the walk asks a module what its tensors
        # declare, and a model author's own module that answers is as good as a Component.
        declares = getattr(module, "tensor_axes", None)
        declared = declares() if callable(declares) else None
        if declared is None:
            if direct:
                raise InventoryError(
                    f"{path or '<root>'}: {type(module).__name__} holds parameters "
                    f"{sorted(direct)} and declares no tensor_axes(); every parameter of the tree needs "
                    f"a ShardAxis its owner states, because the sharder plans an undeclared tensor as "
                    f"whole-on-every-rank rather than refusing it"
                )
            continue
        missing = sorted(set(direct) - set(declared))
        extra = sorted(set(declared) - set(direct))
        if missing or extra:
            raise InventoryError(
                f"{path or '<root>'}: tensor_axes() and the registered parameters are not the same set "
                f"(registered with no axis: {missing}; declared with no parameter: {extra})"
            )
        for name, axis in declared.items():
            axes[f"{path}.{name}" if path else name] = axis
    return axes


def inventory(model: nn.Module, *, prefix: str = "") -> Inventory:
    """Every logical tensor of a meta-built tree, in ``named_parameters()`` order.

    ``prefix`` is PyTorch's own: it names where this subtree sits when the tree handed in is a
    component rather than a whole model, so a component's inventory can be compared against the
    vocabulary of the namespace it will occupy.
    """
    axes = declared_axes(model, prefix=prefix)
    tensors: dict[str, LogicalTensor] = {}
    owner_of: dict[int, str] = {}
    alias_of: dict[str, list[str]] = {}
    for name, param in model.named_parameters(prefix=prefix, remove_duplicate=False):
        if id(param) in owner_of:  # two names for ONE Parameter object: that is what a tie IS
            alias_of.setdefault(owner_of[id(param)], []).append(name)
            continue
        owner_of[id(param)] = name
        tensors[name] = LogicalTensor(name, tuple(param.shape), _held_dtype(param, name), axes[name])

    buffers: dict[str, LogicalTensor] = {}
    for path, module in model.named_modules(prefix=prefix):
        declares = getattr(module, "synced_buffers", None)
        for role, axis in (declares() if callable(declares) else {}).items():
            buf = module._buffers.get(role)
            if buf is None:
                raise InventoryError(f"{path or '<root>'}: synced_buffers() names {role!r}, which is not registered")
            fqn = f"{path}.{role}" if path else role
            buffers[fqn] = LogicalTensor(fqn, tuple(buf.shape), _held_dtype(buf, fqn), axis)

    ties = tuple(TieDecl(logical=o, aliases=tuple(a), owner="first") for o, a in alias_of.items())
    aliases = tuple(name for names in alias_of.values() for name in names)
    return Inventory(tensors=tensors, buffers=buffers, ties=ties, aliases=aliases)


def resolved_ops(model: nn.Module) -> dict[str, dict[str, ResolvedOp]]:
    """``{site: {slot: ResolvedOp}}`` for every placed component of ``model``.

    This is what the hand-maintained ``describe()`` methods were for, and it cannot drift from what
    executes because it reads the slots the forward reads. A component ``apply_placement`` never
    reached is refused by its module path rather than skipped: a silently absent site is a site
    whose ops nobody compared.

    The one subtree that IS absent is the one whose root declared itself unexecuted, which
    :func:`executed_modules` drops before the type test -- ``place`` resolved nothing there either
    (it only narrowed what the subtree HOLDS), so there is no unplaced component here to refuse.
    """
    out: dict[str, dict[str, ResolvedOp]] = {}
    for path, module in executed_modules(model):
        if not isinstance(module, Component):
            continue
        if module.site is None:
            raise InventoryError(
                f"{path or '<root>'}: {type(module).__name__} was never placed, so it has no site and no "
                f"resolved ops; apply_placement must reach every component of the tree"
            )
        out[module.site] = module.slots.resolved()
    return out


def place(model: nn.Module, placement: Placement, *, prefix: str = "") -> tuple[str, ...]:
    """Resolve every component of ``model`` for ``placement``. Returns the sites placed, in order.

    This is the ONE tree walk the design gives ``apply_placement`` -- four lines that were being
    written by every caller, which is three more chances than there should be to write them
    differently. It lives beside :func:`verify_placed` and :func:`resolved_ops` because all three
    select the same set: what those two report on is exactly what this one placed, and a walk kept
    in another file is a walk that eventually disagrees about what a component is.

    ``prefix`` is PyTorch's own, and it is the SITE prefix too: ``place(block, p,
    prefix="lm.layers.0")`` places a subtree under the FQN it will occupy. A component handed in as
    the root with no prefix is refused rather than placed at ``""``, because a site is an FQN a
    later refusal has to be readable by, and only the caller knows it.

    Four things it deliberately does NOT do:

    * it does not stop at a non-``Component``. ``nn.ModuleList``, ``nn.Sequential`` and a model
      author's own container are PyTorch's business; the type test chooses what to CALL, never
      where to descend. A walk that pruned by type would leave ``lm.layers.0.mixer`` unplaced in
      every model in the fleet and report it as an ``Unbound`` refusal mid-forward.
    * it does not materialize the tree first. ``named_modules()`` is consumed lazily and a
      component may prune its own subtree while it is placed -- the mixture drops the experts
      another rank owns -- so a module removed at ``apply_placement`` is never visited afterwards,
      which is what keeps "placed" and "held" the same set. (Pruning inside its own subtree is
      safe; a component that restructured its PARENT would invalidate the live iterator.)
    * it does not RESOLVE anything inside a subtree whose root declares itself UNEXECUTED
      (``unexecuted.py``). Qwen3.5's MTP row is built from real components and neither host runs
      one; placing them would resolve kernels nobody calls and leave an engine's cores waiting on
      an ``attach_core`` that never comes, which a peer comparison reads as a per-site difference
      at a site that computes nothing. It does, however, NARROW what such a subtree holds
      (:data:`NARROW_HELD`), because its tensors are loaded, sharded and synced like any other --
      ``inventory`` does not consult this, and neither does the shard plan, which charges an EP
      rank the mixture rows of the MTP row exactly as it charges it the decoder's. A subtree left
      whole here is a subtree that carries every rank's experts against a plan that names one
      rank's, and ``shard_component`` refuses the build on the difference. Nothing is placed by the
      narrowing: no site is claimed, no slot is filled, and the three execution walks still agree
      that this subtree has no sites at all.
    * it does not call :func:`verify_placed` at the end. Unfilled slots after placement are NORMAL
      and expected: an engine's cores wait for the adapter's ``attach_core``, an ungated row's
      ``gate`` waits for nothing at all. A check here could therefore refuse nothing without
      refusing every engine model, and one that ignored the answer would be ceremony. Readiness is
      a question at a later moment -- after the host has attached its stages -- and it belongs to
      whoever knows that moment.
    """
    if isinstance(model, Component) and not prefix:
        raise PlacementError(
            f"place(): {type(model).__name__} was handed in as the root with no prefix, so its site would "
            f"be empty. Pass prefix= the FQN this subtree occupies in the model (the path "
            f"named_modules() would give it), so that every refusal it raises names where it is."
        )
    placed: list[str] = []
    for path, module, executed in _split_walk(model, prefix=prefix):
        if not executed:
            _narrow_held(module, placement, prefix=path)
            continue
        if isinstance(module, Component):
            module.apply_placement(placement, site=path)
            placed.append(path)
    return tuple(placed)


def verify_placed(model: nn.Module) -> dict[str, dict[str, str]]:
    """``{site: {slot: the verb that fills it}}`` -- the slots still waiting, per placed component.

    An empty inner mapping means the component is fully installed. A site with entries is not
    necessarily wrong: an engine's ``core`` waits for ``attach_core``, an ungated row's ``gate`` waits
    for nothing at all, and the verb says which. What it is NOT is silent -- the refusal a caller
    would get mid-forward is named here, before the forward.

    Refuses a component ``apply_placement`` never reached, by module path -- except inside a subtree
    whose root declared itself unexecuted, which ``place`` left unplaced and this skips with it.
    """
    out: dict[str, dict[str, str]] = {}
    for path, module in executed_modules(model):
        if not isinstance(module, Component):
            continue
        if module.site is None:
            raise InventoryError(f"{path or '<root>'}: {type(module).__name__} was never placed")
        out[module.site] = {slot: u.fill_verb for slot, u in module.slots.unfilled().items()}
    return out


__all__ = [
    "HELD_DTYPES",
    "NARROW_HELD",
    "Inventory",
    "InventoryError",
    "declared_axes",
    "executed_modules",
    "inventory",
    "place",
    "resolved_ops",
    "verify_placed",
]
