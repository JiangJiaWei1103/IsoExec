"""What an ENGINE calls on the logical model, stated once per MODEL TIER, for every engine host.

It sits beside ``vllm/`` and ``sglang/`` rather than inside one of them because both read it: it was
first written as ``runtimes/vllm/surface.py`` and moved here when the SGLang host became its second
reader. Nothing in it is vLLM's -- the tier-selection keys each framework takes are that
framework's, and stay in ``vllm/registration.py`` and ``sglang/entry.py``.

``runtimes/megatron/host.py`` introduced ``StageSurface``: a record of the calls ONE host makes on
the logical model, plus the tensor facts the call names alone cannot give, with one adapter per
tier. The stage module then reads one surface and no line of it asks which tier it is on.

This is the engine's half of that, and it is a second RECORD rather than a second design. The two
hosts touch the model at different points -- an engine binds a cache-bearing core per row, takes the
sampler's rows at the head, runs the decoder without the final norm on a non-last pipeline stage and
never runs a backward; a trainer does none of those and embeds, norms and heads in one call -- so a
record shared between them would carry a field for every call the other does not make, and a reader
would have to know which half was live. What IS shared is the shape, and it is shared exactly:

    a frozen record of bound callables and plain facts, two adapters (:func:`stack_surface`,
    :func:`component_surface`), and nothing anywhere else that asks which tier it is on.

WHAT THE TWO TIERS DISAGREE ABOUT
=================================

Very little, and that is the point of the port. ``common.Stack`` and an ``isoexec.nn`` model already
spell ``embed_input_ids``, ``final_norm``, ``head_output`` and ``trim_to_vocab`` identically. The
real differences are four, and each is one adapter line:

* WHERE THE HEAD LIVES -- on the ``Stack`` itself, or on ``lm.head``, the component that owns it.
* HOW A CORE IS INJECTED -- ``mixer.core = fn`` against a placeholder read off the table, or
  ``mixer.attach_core(resolved)``, which takes the resolution WITH its provenance and refuses a
  core that is already filled.
* WHERE THE ROPE ANGLE TABLE IS BUILT -- once in ``Stack.forward`` off ``stack_rope_tables``, or by
  each attention row on first use, through the same ``ensure_rope_freqs`` and the same per-forward
  ``SequenceContext`` field. A host that drives the layer loop itself has to do the first and must
  not do the second.
* WHERE THE COMPOSITION IS READ -- an assembled ``OpTable``, or the placed tree beside the config
  snapshot taken before it was placed. That is ``checks/handshake.state_for``'s own two forms, and
  :attr:`EngineSurface.composition` hands over one of them.

THE TIER IS A DEPLOYMENT DECLARATION, NOT A GUESS
=================================================

The trainer takes the tier as an argument (``component_model=``), because its caller constructs the
model. An engine's caller is the serving framework, which constructs the model from its own config,
so the tier is read from the one place THAT framework lets a deployment state it -- and the two
frameworks spell it differently, so each states its own key beside its own reader:
``runtimes/vllm/registration.py`` (``additional_config["isoexec"]["component_model"]``) and
``runtimes/sglang/entry.py`` (``isoexec_component_model`` on the json model overrides). Both name a
model FOLDER, and :func:`isoexec.models.build_component_model` is the one call that turns that name
into a model, on either host and on the trainer launcher alike.

This file is downstream of all of it: it is handed a model and says what one engine may call on it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..common.vocabulary import LogicalTensor
from ..schema import ModelConfig, SequenceContext, StateSpec
# The one host package this file names, and it names it for an exception class rather than for a
# behaviour: ``BindingError`` is the refusal BOTH engine binding layers raise, and
# ``sglang/bindings.py`` already imports it from here. Moving the class is a change of its own.
from .vllm.bindings import BindingError

#: The two tiers, as the receipt names them.
STACK_TIER = "stack"
COMPONENT_TIER = "component"

#: The row kinds this file distinguishes. ``mla`` exists so the stack tier can keep serving it and
#: so the component tier can refuse it BY KIND rather than by falling through a type test.
ATTN, MLA_KIND, GDN_KIND = "attn", "mla", "gdn"


class SurfaceError(RuntimeError):
    """A tier selection, or a row kind or head call this surface refuses."""


# -- one row, as the binder reads it ------------------------------------------------------------------


@dataclass(frozen=True)
class GdnLive:
    """The live tensors and the LOCAL head geometry one GDN row's cpr pool is sized from.

    ``conv_w``, ``A_log`` and ``dt_bias`` are the same parameter names on both tiers, so they are
    read through the mixer rather than copied onto this record -- the pool rebinds them after every
    weight sync and must see the object the module holds NOW, not the one it held at bind. The head
    counts and widths are values and differ only in the attribute they are spelled under, so the
    adapter reads them once and this record carries them.
    """

    mixer: nn.Module
    key_heads: int
    value_heads: int
    key_head_dim: int
    value_head_dim: int
    chunk_size: int

    def conv_weight(self) -> torch.Tensor:
        """``[D, W]``: the depthwise filters, squeezed out of the ``[D, 1, W]`` held layout."""
        return self.mixer.conv_w.squeeze(1)

    def a_log(self) -> torch.Tensor:
        return self.mixer.A_log

    def dt_bias(self) -> torch.Tensor:
        return self.mixer.dt_bias


@dataclass(frozen=True)
class EngineRow:
    """One decoder row this stage holds, in the terms ``_bind`` speaks.

    ``local_units`` is this rank's ACTIVATION head counts -- ``(q heads, kv heads)`` for a softmax
    row, ``(key heads, value heads)`` for a GDN row -- and it is here because it is the cross-check
    that the cache geometry vLLM sized before any model existed is the geometry the sharded mixer
    ended up with. ``state_specs`` is the tier's own declaration of the same cache, or ``()`` where
    the tier makes no second declaration; a tier that makes one has it compared.
    """

    ns: str
    index: int
    kind: str
    mixer: nn.Module
    attach_core: Callable[[Any], None]
    local_units: tuple[int, int]
    scale: float
    gdn: GdnLive | None = None
    state_specs: tuple[StateSpec, ...] = ()


# -- the surface ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineSurface:
    """What :class:`~isoexec.runtimes.vllm.wrapper.UnifiedModelVLLMWrapper` needs of the logical model."""

    #: ``"stack"`` or ``"component"`` -- report material, and the one field that names the tier.
    tier: str
    #: ``{logical FQN: LogicalTensor}`` at GLOBAL shape, over the WHOLE model (not this stage): the
    #: vocabulary a weight sync addresses and the receipt reports a row count of. It is the one
    #: tensor fact the two tiers answer through different doors -- a ``ModelConfig`` fold on one
    #: side, the modules that registered the parameters on the other -- so it is stated here and
    #: read nowhere else. The model itself, its carrier config and its ties are all reachable from
    #: the wrapper without asking the tier, so the surface does not restate them.
    table: Mapping[str, LogicalTensor]
    #: The decoder rows this stage holds, in order.
    rows: tuple[EngineRow, ...]
    #: ``[T] int64 token ids -> [T, H]``, vocabulary-parallel at TP>1.
    embed_input_ids: Callable[[torch.Tensor], torch.Tensor]
    #: Every held decoder row and nothing else -- no final norm, and the rope angle table prepared
    #: wherever this tier prepares it.
    run_rows: Callable[[torch.Tensor, SequenceContext], torch.Tensor]
    #: The final-norm stage alone, applied on the head stage only.
    final_norm: Callable[[torch.Tensor], torch.Tensor]
    #: ``logprobs.lm_head_slice``: the rows the sampler selected. Read at CALL time, because the
    #: engine fills it after this surface is built.
    lm_head_slice: Callable[[torch.Tensor], torch.Tensor]
    #: The RAW head GEMM in the binding's declared out dtype -- never the trimmed fp32 logits.
    head_output: Callable[..., torch.Tensor]
    #: Drop the head's padding columns.
    trim_to_vocab: Callable[[torch.Tensor], torch.Tensor]
    #: ``logprobs.log_softmax`` over ``logits / T``, before any restriction a sampler applies.
    log_probs: Callable[..., torch.Tensor]
    #: Fill the two head stages the engine owes (the row selection and the vocab-parallel
    #: normalizer), each passed as a THUNK. A no-op on the tier whose table already states them,
    #: which is why they arrive unbuilt: that adapter calls neither.
    attach_head_stages: Callable[[Callable[[], Any], Callable[[], Any]], None]
    #: The ``state_for`` kwargs naming this composition -- ``cfg=/table=`` or ``model=/config=``.
    composition: Callable[[], dict]
    #: The ``(op, impl)`` source the engagement census is keyed on: the ``OpTable``, or the records
    #: walked off the placed tree.
    engagement_source: Callable[[], Any]
    #: ``describe()["table"]``: what this composition bound, for the receipt.
    ops_report: Callable[[], dict]


# -- the two adapters ----------------------------------------------------------------------------------


def stack_surface(model, *, cfg: ModelConfig, table) -> EngineSurface:
    """The engine surface of a ``common.Stack`` -- the incumbent, whose names this surface took."""
    from ..common.rope import ensure_rope_freqs
    from ..common.vocabulary import sub_tensor_table

    def run_rows(h: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        # ``Stack.forward`` builds the per-forward angle table here, before the loop; a host that
        # drives the loop itself owes the same call at the same point.
        if model.rope_tables is not None:
            ensure_rope_freqs(seq, model.rope_tables)
        for layer in model.lm.layers:
            h = layer(h, seq, None)
        return h

    def attach_head_stages(_slice, _log_softmax) -> None:
        """Nothing, and neither thunk is called: ``engine_op_table`` states both stages on this
        tier and the model reads them out of the table it was bound with. Filling them a second
        time here would be a second statement of one composition."""

    return EngineSurface(
        tier=STACK_TIER,
        table=sub_tensor_table(cfg),
        rows=_stack_rows(model, table),
        embed_input_ids=model.embed_input_ids,
        run_rows=run_rows,
        final_norm=model.final_norm,
        lm_head_slice=lambda h: model.lm_head_slice_fn(h),
        head_output=model.head_output,
        trim_to_vocab=model.trim_to_vocab,
        log_probs=model.compute_logprobs,
        attach_head_stages=attach_head_stages,
        composition=lambda: dict(cfg=cfg, table=model.ops),
        engagement_source=lambda: model.ops,
        ops_report=lambda: model.ops.describe(),
    )


def component_surface(model: nn.Module, *, inventory, snapshot) -> EngineSurface:
    """The engine surface of an ``isoexec.nn`` model.

    ``inventory`` and ``snapshot`` are both taken of the WHOLE meta tree, BEFORE ``nn.place`` and
    before the pipeline cut, which is the only moment either describes the model rather than this
    rank's share of it: placement prunes the experts other EP ranks own and the cut drops the other
    stages' rows. The weight sync needs the global picture to say where a local shard sits inside
    it, and ``state_for``'s tree form takes the snapshot by TYPE for exactly this reason.

    The head is reached as ``lm.head.head_output`` and not as the model's ``compute_logits``: the
    latter additionally runs ``lm_head_slice``, casts to fp32 and trims, which is what the wrapper's
    own ``compute_logits`` composes one line further on, under the engine's vocab gather.
    """
    from ..nn import resolved_ops

    def run_rows(h: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        # No rope preparation here, deliberately: each attention row asks ``ensure_rope_freqs`` for
        # the same per-forward ``SequenceContext`` field on first use, so the first row computes the
        # table and the rest read it -- which is the same one-per-forward table, built by the
        # component that owns the rope constants rather than by a host that copies them.
        for block in model.lm.layers:
            h = block(h, seq, None)
        return h

    def head():
        if model.lm.head is None:
            raise SurfaceError("this pipeline stage holds no output head, so it serves no head call")
        return model.lm.head

    def attach_head_stages(slice_stage, log_softmax_stage) -> None:
        """Fill the two slots ``nn/head.py`` leaves unbound on an engine.

        Both are engine facts a component cannot derive -- WHICH rows arrived is the sampler's, and
        the vocab-parallel group is a host handle a component never creates -- so the head declares
        them unbound with the verb ``the engine adapter assigns it``, and this is that adapter. A
        stage that holds no head has neither slot, owes neither, and calls neither thunk.
        """
        if model.lm.head is None:
            return
        model.lm.head.slots.lm_head_slice = slice_stage()
        model.lm.head.slots.log_softmax = log_softmax_stage()

    return EngineSurface(
        tier=COMPONENT_TIER,
        table=dict(inventory.tensors),
        rows=_component_rows(model),
        embed_input_ids=model.embed_input_ids,
        run_rows=run_rows,
        final_norm=model.final_norm,
        lm_head_slice=lambda h: head().slots.lm_head_slice(h),
        head_output=lambda h, **kw: head().head_output(h, **kw),
        trim_to_vocab=lambda logits: head().trim_to_vocab(logits),
        log_probs=model.log_probs,
        attach_head_stages=attach_head_stages,
        composition=lambda: dict(model=model, config=snapshot),
        engagement_source=lambda: _tree_records(model),
        ops_report=lambda: _component_ops_report(resolved_ops(model)),
    )


# -- the rows, per tier ---------------------------------------------------------------------------------


def _stack_rows(model, table) -> tuple[EngineRow, ...]:
    """The ``Stack``'s decoder rows. The core is installed by ASSIGNMENT, against the placeholder the
    engine table bound, so that a second bind is refused rather than silently overwriting the first."""
    from ..common import GDN, Attention
    from ..common.mla import LatentAttention

    rows: list[EngineRow] = []
    for layer in model.lm.layers:
        mixer = layer.mixer
        if isinstance(mixer, LatentAttention):
            kind, units, specs = MLA_KIND, (mixer.num_q_heads, 0), ()
            gdn = None
        elif isinstance(mixer, Attention):
            kind, units, specs = ATTN, (mixer.num_q_heads, mixer.num_kv_heads), ()
            gdn = None
        elif isinstance(mixer, GDN):
            kind, units, specs = GDN_KIND, (mixer.hk, mixer.hv), ()
            gdn = GdnLive(mixer, mixer.hk, mixer.hv, mixer.dk, mixer.dv, int(mixer.chunk_size))
        else:
            raise SurfaceError(f"{layer.ns}: {type(mixer).__name__} is not a mixer this engine binds")
        rows.append(
            EngineRow(
                ns=layer.ns,
                index=int(layer.index),
                kind=kind,
                mixer=mixer,
                attach_core=_stack_core_installer(mixer, table, kind),
                local_units=units,
                scale=float(getattr(mixer, "scale", 0.0)),
                gdn=gdn,
                state_specs=specs,
            )
        )
    return tuple(rows)


#: The table entry whose callable is the unbound placeholder each engine core replaces, per kind.
_STACK_PLACEHOLDER = {ATTN: "attention.core.gqa", MLA_KIND: "attention.core.mla", GDN_KIND: "gdn.core"}


def install_stack_core(mixer, placeholder, twin) -> None:
    """Bind a ``common.Stack`` mixer's engine core once per layer, after sharding.

    The ``Stack`` holds a callable where an ``isoexec.nn`` mixer holds a resolution, so this is the
    Stack tier's whole core-installation step: replace the table's unbound placeholder, once.

    It lives HERE, beside the rest of the Stack adapter, and it used to live in
    ``vllm/wrapper.py`` with ``runtimes/sglang/wrapper.py`` as its second caller -- which is what
    forced the function-local import this closure used to make. Both engines now install a core the
    same way, through :attr:`EngineRow.attach_core`, so the second caller is gone and the one that
    remains is :func:`_stack_core_installer` three lines below. A helper with one caller belongs
    beside it.
    """
    if mixer.core is not placeholder:
        raise BindingError(f"{mixer.ns}: core is already bound ({mixer.core!r}); bind() runs once, after shard()")
    mixer.core = twin


def _stack_core_installer(mixer, table, kind: str) -> Callable[[Any], None]:
    """``mixer.core = resolved.fn``, once, against the placeholder the engine table bound.

    The ``Stack`` holds a callable and not a resolution, so the provenance the engine built travels
    only into the table it assembled; the assignment takes ``resolved.fn``. The component tier's
    ``attach_core`` takes the whole resolution instead -- which is the difference the port exists to
    make, not an inconsistency between two adapters.
    """
    placeholder = table[_STACK_PLACEHOLDER[kind]].fn

    def install(resolved) -> None:
        install_stack_core(mixer, placeholder, resolved.fn)

    return install


def _component_rows(model: nn.Module) -> tuple[EngineRow, ...]:
    """The ``isoexec.nn`` model's decoder rows, named by the SITE ``nn.place`` stamped on each.

    The site is the authority for two reasons at once: it is the string the identity report names a
    per-site difference under, and it is the namespace the logical tensor names are built from. The
    ``ModuleList`` key is the row's ORIGINAL index (``slice_component_stage`` keeps it), so the two
    agree and the cross-check below is the assertion that they do.

    The MTP row is not here and could not be: it declares itself an unexecuted subtree, so
    ``nn.place`` never reached it, its mixer has no site and the engine has no core to attach. That
    is the same set ``resolved_ops`` and ``verify_placed`` report on -- one set, three walks.
    """
    from ..nn import GDN as NnGDN
    from ..nn import Attention as NnAttention

    rows: list[EngineRow] = []
    for key, block in model.lm.layers.named_children():
        index = int(key)
        ns = f"lm.layers.{index}"
        if block.site != ns:
            raise SurfaceError(
                f"decoder row {key!r} was placed at site {block.site!r} and its ModuleList key says {ns!r}; "
                f"the site is what the identity report names a per-site difference under and what the "
                f"logical tensor names are built from, so the two cannot differ"
            )
        mixer = block.mixer
        if isinstance(mixer, NnAttention):
            kind, units, gdn = ATTN, (mixer.heads_local, mixer.kv_heads_local), None
        elif isinstance(mixer, NnGDN):
            kind = GDN_KIND
            units = (mixer.key_heads_local, mixer.value_heads_local)
            gdn = GdnLive(
                mixer,
                mixer.key_heads_local,
                mixer.value_heads_local,
                mixer.key_head_dim,
                mixer.value_head_dim,
                _fla_chunk_size(),
            )
        else:
            raise SurfaceError(
                f"{ns}: {type(mixer).__name__} is not a mixer the component tier serves on this engine. "
                f"``isoexec.nn`` ships Attention and GDN; a latent-attention (MLA) row has no component "
                f"yet, so a checkpoint with one runs on the Stack tier until it does"
            )
        rows.append(
            EngineRow(
                ns=ns,
                index=index,
                kind=kind,
                mixer=mixer,
                attach_core=mixer.attach_core,
                local_units=units,
                scale=float(getattr(mixer, "scale", 0.0)),
                gdn=gdn,
                state_specs=tuple(mixer.state_specs()),
            )
        )
    return tuple(rows)


def _fla_chunk_size() -> int:
    """The cpr kernel's pinned chunk length, read off the kernel that pins it.

    ``isoexec.nn.GDN`` deliberately takes no ``chunk_size``: it is a property of the core's
    ``(impl, version)`` and not a fact about the model, so the component tier holds no second copy
    to hand over. The engine's state pool needs the number, and this is where it comes from --
    ``ops/gdn``'s own facade, which is the same value ``ops/gdn/__init__.py::gdn_core`` refuses a
    model-side copy for differing from.

    Read from THERE and not from vLLM's own ``FLA_CHUNK_SIZE``, although the pool is vLLM's,
    because the state layer already compares what it is given against vLLM's constant. Sourcing it
    from IsoExec's kernel makes that comparison a real cross-check between the two fla packages the
    two sides run; sourcing it from vLLM's would make it compare a value with itself.
    """
    from ..ops.gdn import fla_chunk_size

    return int(fla_chunk_size())


# -- report material ------------------------------------------------------------------------------------


def _tree_records(model: nn.Module) -> Sequence[Any]:
    """The composition records of the placed tree -- what ``state_for`` folded, read the same way."""
    from ..checks.execution import records_from_tree

    return records_from_tree(model)


def _component_ops_report(sites: Mapping[str, Mapping[str, Any]]) -> dict:
    """``{op id: impl id}`` over every placed site, plus the site count.

    Not one entry per site: a receipt is read by a human and sent over a wire an SGLang peer
    truncates, and the per-SITE evidence a comparison actually reads is ``CheckState.per_site``,
    which the handshake already carries. Two sites that resolved one op differently would be refused
    by the execution fold before this is ever printed, so the flat map cannot hide one.
    """
    ops: dict[str, str] = {}
    for slots in sites.values():
        for resolved in slots.values():
            for op, impl in (resolved.owns or {f"{resolved.op}": resolved.impl}).items():
                ops[op] = impl
    return {"sites": len(sites), "ops": dict(sorted(ops.items()))}


__all__ = [
    "ATTN",
    "COMPONENT_TIER",
    "GDN_KIND",
    "MLA_KIND",
    "STACK_TIER",
    "EngineRow",
    "EngineSurface",
    "GdnLive",
    "SurfaceError",
    "component_surface",
    "install_stack_core",
    "stack_surface",
]
