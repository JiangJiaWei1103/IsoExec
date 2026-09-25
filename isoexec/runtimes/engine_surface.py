"""What an ENGINE calls on the logical model, stated once for every engine host.

It sits beside ``vllm/`` and ``sglang/`` rather than inside one of them because both read it: it was
first written as ``runtimes/vllm/surface.py`` and moved here when the SGLang host became its second
reader. Nothing in it is vLLM's -- the model-folder key each framework takes is that framework's,
and stays in ``vllm/registration.py`` and ``sglang/entry.py``.

``runtimes/megatron/host.py`` introduced ``StageSurface``: a record of the calls ONE host makes on
the logical model, plus the tensor facts the call names alone cannot give. The stage module then
reads one surface and never reaches past it into the model.

This is the engine's half of that, and it is a second RECORD rather than a second design. The two
hosts touch the model at different points -- an engine binds a cache-bearing core per row, takes the
sampler's rows at the head, runs the decoder without the final norm on a non-last pipeline stage and
never runs a backward; a trainer does none of those and embeds, norms and heads in one call -- so a
record shared between them would carry a field for every call the other does not make, and a reader
would have to know which half was live. What IS shared is the shape, and it is shared exactly:

    a frozen record of bound callables and plain facts, ONE adapter (:func:`engine_surface`),
    and nothing anywhere else that reaches around it into the model.

WHY THE RECORD OUTLIVED THE PORT IT WAS WRITTEN FOR
===================================================

It was written with two adapters, one per model tier, while ``common.Stack`` and ``isoexec.nn``
both served engines. The Stack arm is gone and this file kept its shape, because the shape was
never about having two of something. Three of its fields are answers only the model can give and
only the engine needs -- the global tensor vocabulary a weight sync addresses, the head reached
WITHOUT the fp32 cast and the trim the wrapper composes one line later, and the decoder rows run
without the final norm -- and a wrapper that asked for them inline would be reaching through
``model.lm.head`` and ``model.lm.layers`` from two host packages. The record names them once.

The adapter WAS ``component_surface``; with one tier the qualifier named a distinction that no
longer exists, so it is :func:`engine_surface` -- the same rename ``megatron/host.py`` made to
``stage_surface`` on the trainer half, and the two halves are meant to be read side by side. It
shares its name with this module, which is the ordinary consequence of a module holding one record
and the one adapter that reads it.

WHAT AN ENGINE STATES THAT A COMPONENT CANNOT
=============================================

Two things, and :meth:`EngineSurface.attach_head_stages` is where they arrive: WHICH rows the
sampler selected, and the vocabulary-parallel group the normalizer sums over. ``nn/head.py``
declares both slots unbound with the verb "the engine adapter assigns it", and this is that
adapter. Everything else a row needs is resolved by ``nn.place`` and recorded on the module that
runs it.

THE MODEL FOLDER IS A DEPLOYMENT DECLARATION, NOT A GUESS
=========================================================

The trainer takes the model as an argument, because its caller constructs it. An engine's caller is
the serving framework, which constructs the model from its own config, so the folder is read from
the one place THAT framework lets a deployment state it -- and the two frameworks spell it
differently, so each states its own key beside its own reader: ``runtimes/vllm/registration.py``
(``additional_config["isoexec"]["component_model"]``) and ``runtimes/sglang/entry.py``
(``isoexec_component_model`` on the json model overrides). Both name a model FOLDER, and
:func:`isoexec.models.build_component_model` is the one call that turns that name into a model, on
either host and on the trainer launcher alike. Neither key CHOOSES the folder any more: all three
doors route it from the checkpoint's own architecture (``models.component_folder_for``), and a key
that names a different one is refused by the host that read it.

This file is downstream of all of it: it is handed a model and says what one engine may call on it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from ..schema import LogicalTensor
from ..schema import SequenceContext, StateSpec
from .engine_ops import (
    SLICE_IMPL,
    BindingError,
    engine_resolution,
    lm_head_slice_sampled_rows,
    log_softmax_rowinv_full,
)

#: The row kinds this file distinguishes, as each mixer's ``facts()["kind"]`` declares them. They
#: are the engine's three cache shapes -- paged KV, paged latent, cpr state -- and :meth:`_bind` on
#: either host is one branch per kind.
ATTN, MLA_KIND, GDN_KIND = "attn", "mla", "gdn"


# -- one row, as the binder reads it ------------------------------------------------------------------


@dataclass(frozen=True)
class GdnLive:
    """The live tensors and the LOCAL head geometry one GDN row's cpr pool is sized from.

    ``conv_w``, ``A_log`` and ``dt_bias`` are read through the mixer rather than copied onto this
    record -- the pool rebinds them after every weight sync and must see the object the module holds
    NOW, not the one it held at bind. The head counts and widths are values, so the adapter reads
    them once and this record carries them.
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
class LatentLive:
    """The two widths one absorbed MLA row's paged LATENT cache is addressed by.

    The cache holds ``[c_kv | k_pe]`` concatenated in one entry per token, so its width is the SUM
    -- which is what :attr:`EngineRow.state_specs` already declares. Both engines need the SPLIT as
    well (vLLM's ``MLAImpl`` checks the two halves against the page width it was given; SGLang's
    ``RadixAttention`` takes the sum as ``head_dim`` and the latent rank alone as ``v_head_dim``),
    and a sum cannot be taken apart, so the adapter reads the two numbers off the mixer once.

    No live tensors, unlike :class:`GdnLive`: the absorbed core reads the up-projection weights out
    of the mixer's own forward, so nothing here is rebound by a weight sync.
    """

    kv_lora_rank: int
    qk_rope_head_dim: int


@dataclass(frozen=True)
class EngineRow:
    """One decoder row this stage holds, in the terms ``_bind`` speaks.

    ``local_units`` is this rank's ACTIVATION head counts -- ``(q heads, kv heads)`` for a softmax
    row, ``(q heads, 0)`` for a latent row whose stream is replicated, ``(key heads, value heads)``
    for a GDN row -- and it is here because it is the cross-check that the cache geometry the engine
    sized before any model existed is the geometry the sharded mixer ended up with. ``state_specs``
    is the component's own declaration of that same cache, which ``_check_state_declarations``
    compares against the config fold the engine sized its pages from.

    ``block`` is the row MODULE, not its mixer: a host that has to observe the row running -- engine
    sequence parallelism reads each row's two pre-norms to prove the decoder ran on this rank's
    token chunk -- observes it through the module tree rather than through a debug seam a component
    would otherwise have to grow. The mixer is reached as ``block.mixer`` and is carried separately
    only where live TENSORS are read off it, which is :class:`GdnLive`.
    """

    ns: str
    index: int
    kind: str
    block: nn.Module
    attach_core: Callable[[Any], None]
    local_units: tuple[int, int]
    scale: float
    gdn: GdnLive | None = None
    latent: LatentLive | None = None
    state_specs: tuple[StateSpec, ...] = ()


# -- the surface ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineSurface:
    """What :class:`~isoexec.runtimes.vllm.wrapper.UnifiedModelVLLMWrapper` needs of the logical model."""

    #: ``{logical FQN: LogicalTensor}`` at GLOBAL shape, over the WHOLE model (not this stage): the
    #: vocabulary a weight sync addresses and the receipt reports a row count of. It is taken of the
    #: meta tree BEFORE placement, which is the only moment it describes the model rather than this
    #: rank's share of it, so it cannot be re-derived later and is carried here. The model itself,
    #: its carrier config and its ties are all reachable from the wrapper, so the surface does not
    #: restate them.
    table: Mapping[str, LogicalTensor]
    #: The decoder rows this stage holds, in order.
    rows: tuple[EngineRow, ...]
    #: ``[T] int64 token ids -> [T, H]``, vocabulary-parallel at TP>1.
    embed_input_ids: Callable[[torch.Tensor], torch.Tensor]
    #: Every held decoder row and nothing else -- no final norm.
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
    #: Fill the two head stages the engine owes, given this host's ``provider`` and this rank's
    #: vocabulary-parallel ``group``. Both hosts owed the same two stages and built them with the
    #: same four lines apiece, so the stages are built HERE and what differs -- which host is
    #: binding, and the group handle a component never creates -- is what the call takes.
    attach_head_stages: Callable[..., None]
    #: The ``state_for`` kwargs naming this composition: the placed tree beside the config snapshot
    #: taken before it was placed.
    composition: Callable[[], dict]
    #: The ``(op, impl)`` source the engagement census is keyed on: the records walked off the
    #: placed tree.
    engagement_source: Callable[[], Any]
    #: ``describe()["table"]``: what this composition resolved, for the receipt.
    ops_report: Callable[[], dict]


# -- the adapter ---------------------------------------------------------------------------------------


def engine_surface(model: nn.Module, *, inventory, snapshot) -> EngineSurface:
    """Read the :class:`EngineSurface` off a placed ``isoexec.nn`` model.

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
        # table and the rest read it -- one table per forward, built by the component that owns the
        # rope constants rather than by a host that copies them.
        for block in model.lm.layers:
            h = block(h, seq, None)
        return h

    def head():
        if model.lm.head is None:
            raise BindingError("this pipeline stage holds no output head, so it serves no head call")
        return model.lm.head

    def attach_head_stages(*, provider: str, group) -> None:
        """Fill the two slots ``nn/head.py`` leaves unbound on an engine.

        Both are engine facts a component cannot derive -- WHICH rows arrived is the sampler's, and
        the vocabulary-parallel group is a host handle a component never creates -- so the head
        declares them unbound with the verb ``the engine adapter assigns it``, and this is that
        adapter. A stage that holds no head has neither slot and owes neither, which is why nothing
        below it is built on that stage: a resolution built for a stage that discards it would be a
        composition nothing consults.

        ``logprobs.lm_head_slice`` is ``sampled_rows`` on either host, because both frameworks
        select the sampler's rows before the head is called; the trainer's ``identity`` is the other
        member of the same ``logprobs.row_select`` twin class, and which rows arrived is what the
        two compare. ``logprobs.log_softmax`` is the family's own recipe under the id read off the
        family facade, with the engine's own callable, because an engine normalizes a FULL row (the
        full-distribution comparison asks for one) over columns it must gather first.

        At TP>1 the vocabulary is column-split, so the normalizer sums over columns this rank does
        not hold. The group is handed over as the same keyword seam, under the same name, that a
        trainer's head is handed (``nn/head.py::SEAM_GROUP``).
        """
        if model.lm.head is None:
            return
        # ``nn`` is reached function-locally, as everywhere in this package: resolving an op
        # imports the arch's kernels, and this module is on the vLLM plugin's import path, whose
        # one rule is that importing it initializes no CUDA.
        from ..nn import bind_seam
        from ..nn import resolve as resolve_op

        slots = model.lm.head.slots
        slots.lm_head_slice = engine_resolution(
            "logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows, provider=provider
        )
        site = "lm.head.log_softmax"
        family = resolve_op("logprobs.log_softmax", site=site)
        stage = engine_resolution(family.op, family.impl, log_softmax_rowinv_full, provider=provider)
        slots.log_softmax = stage if group is None else bind_seam(stage, site=site, group=group)

    return EngineSurface(
        table=dict(inventory.tensors),
        rows=_decoder_rows(model),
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


# -- the rows --------------------------------------------------------------------------------------------


def _decoder_rows(model: nn.Module) -> tuple[EngineRow, ...]:
    """The model's decoder rows, named by the SITE ``nn.place`` stamped on each.

    The site is the authority for two reasons at once: it is the string the identity report names a
    per-site difference under, and it is the namespace the logical tensor names are built from. The
    ``ModuleList`` key is the row's ORIGINAL index (``slice_component_stage`` keeps it), so the two
    agree and the cross-check below is the assertion that they do.

    The kind comes from the mixer's own ``facts()["kind"]`` and NOT from an ``isinstance`` test
    against ``isoexec.nn``. ``Component.facts`` is abstract precisely so every component states its
    effective configuration, and the kind is the first thing it states; reading it is how a mixer
    that ships in a model folder rather than in the tier is served by the same three branches as one
    that ships in ``isoexec/nn``. A type test would have made "which package is this class in" part
    of the engine's binding decision, which it is not -- and the latent row is the standing proof
    that the answer moves: it arrived in ``models/glm4_7_flash_experimental``, it is
    ``isoexec/nn/mla.py`` now, and nothing here changed when it did.

    The MTP row is not here and could not be: it declares itself an unexecuted subtree, so
    ``nn.place`` never reached it, its mixer has no site and the engine has no core to attach. That
    is the same set ``resolved_ops`` and ``verify_placed`` report on -- one set, three walks.
    """
    rows: list[EngineRow] = []
    for key, block in model.lm.layers.named_children():
        index = int(key)
        ns = f"lm.layers.{index}"
        if block.site != ns:
            raise BindingError(
                f"decoder row {key!r} was placed at site {block.site!r} and its ModuleList key says {ns!r}; "
                f"the site is what the identity report names a per-site difference under and what the "
                f"logical tensor names are built from, so the two cannot differ"
            )
        mixer = block.mixer
        kind = _declared_kind(mixer, ns)
        gdn = latent = None
        if kind == ATTN:
            units = (mixer.heads_local, mixer.kv_heads_local)
        elif kind == MLA_KIND:
            # The latent stream is REPLICATED -- every rank's heads score against the same cache --
            # so there is no kv head count to shard and the second unit is 0, which is the same
            # statement ``state_specs`` makes by declaring the entry replicated.
            units = (mixer.heads_local, 0)
            latent = LatentLive(int(mixer.kv_lora_rank), int(mixer.qk_rope_head_dim))
        elif kind == GDN_KIND:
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
            raise BindingError(
                f"{ns}: {type(mixer).__name__} declares kind {kind!r}, and an engine binds a cache-bearing "
                f"core for {ATTN!r} (paged KV), {MLA_KIND!r} (paged latent) and {GDN_KIND!r} (cpr state). A "
                f"mixer of another kind has no engine cache to attach and no row here"
            )
        rows.append(
            EngineRow(
                ns=ns,
                index=index,
                kind=kind,
                block=block,
                attach_core=mixer.attach_core,
                local_units=units,
                scale=float(getattr(mixer, "scale", 0.0)),
                gdn=gdn,
                latent=latent,
                state_specs=tuple(mixer.state_specs()),
            )
        )
    return tuple(rows)


def _declared_kind(mixer: nn.Module, ns: str) -> str:
    """``facts()["kind"]``, refused rather than guessed when the component does not state one."""
    facts = mixer.facts() if hasattr(mixer, "facts") else {}
    kind = facts.get("kind")
    if not isinstance(kind, str):
        raise BindingError(
            f"{ns}: {type(mixer).__name__}.facts() states no 'kind', so this engine cannot say which "
            f"cache the row needs. Every mixer declares its kind -- it is the first thing "
            f"``Component.facts`` is abstract for"
        )
    return kind


def _fla_chunk_size() -> int:
    """The cpr kernel's pinned chunk length, read off the kernel that pins it.

    ``isoexec.nn.GDN`` deliberately takes no ``chunk_size``: it is a property of the core's
    ``(impl, version)`` and not a fact about the model, so the component holds no second copy to
    hand over. The engine's state pool needs the number, and this is where it comes from --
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
    "GDN_KIND",
    "MLA_KIND",
    "EngineRow",
    "EngineSurface",
    "GdnLive",
    "LatentLive",
    "engine_surface",
]
