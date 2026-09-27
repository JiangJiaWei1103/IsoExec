"""Bound calls and tensor metadata shared by engine adapters. The surface exposes decoder rows,
cache geometry and head stages from a placed canonical component model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

from isoexec.schema import LogicalTensor
from isoexec.schema import SequenceContext, StateSpec
from isoexec.runtimes.engine_ops import (
    SLICE_IMPL,
    BindingError,
    engine_resolution,
    gather_vocab,
    lm_head_slice_sampled_rows,
    log_softmax_rowinv_full,
)

#: The row kinds this file distinguishes, as each mixer's ``facts()["kind"]`` declares them. They
#: are the engine's three cache shapes -- paged KV, paged latent, cpr state -- and :meth:`_bind` on
#: either host is one branch per kind.
ATTN, MLA_KIND, GDN_KIND = "attn", "mla", "gdn"




@dataclass(frozen=True)
class GdnLive:
    """Live GDN tensors and local head geometry for pool construction. Read conv_w, A_log and
    dt_bias through the mixer on use so weight updates are visible.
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
    """Latent rank and rotary width for one replicated ``[c_kv | k_pe]`` cache entry per token.
    Up-projection weights remain operands of the mixer forward.
    """

    kv_lora_rank: int
    qk_rope_head_dim: int


@dataclass(frozen=True)
class EngineRow:
    """One held decoder row and its cache contract. ``local_units`` gives query/KV heads for GQA,
    query heads/zero for MLA, or key/value heads for GDN; ``block`` retains the row module for
    host observation.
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




@dataclass(frozen=True)
class EngineSurface:
    """What :class:`~isoexec.runtimes.vllm.wrapper.UnifiedModelVLLMWrapper` needs of the logical model."""

    # Global inventory captured before placement and pipeline slicing for weight synchronization.
    table: Mapping[str, LogicalTensor]
    #: The decoder rows this stage holds, in order.
    rows: tuple[EngineRow, ...]
    #: ``[T] int64 token ids -> [T, H]``, vocabulary-parallel at TP>1.
    embed_input_ids: Callable[[torch.Tensor], torch.Tensor]
    #: Every held decoder row and nothing else -- no final norm.
    run_rows: Callable[[torch.Tensor, SequenceContext], torch.Tensor]
    #: The final-norm stage alone, applied on the head stage only.
    final_norm: Callable[[torch.Tensor], torch.Tensor]
    #: ``logprobs.lm_head_slice``: the rows the sampler selected. Read at call time, because the
    #: engine fills it after this surface is built.
    lm_head_slice: Callable[[torch.Tensor], torch.Tensor]
    #: The raw head GEMM in the binding's declared out dtype -- never the trimmed fp32 logits.
    head_output: Callable[..., torch.Tensor]
    #: Drop the head's padding columns.
    trim_to_vocab: Callable[[torch.Tensor], torch.Tensor]
    #: ``logprobs.log_softmax`` over ``logits / T``, before any restriction a sampler applies.
    log_probs: Callable[..., torch.Tensor]
    # Attach head stages using the engine provider and rank-local vocabulary group.
    attach_head_stages: Callable[..., None]
    #: The ``state_for`` kwargs naming this composition: the placed tree beside the config snapshot
    #: taken before it was placed.
    composition: Callable[[], dict]
    #: The ``(op, impl)`` source the engagement census is keyed on: the records walked off the
    #: placed tree.
    engagement_source: Callable[[], Any]
    #: ``describe()["table"]``: what this composition resolved, for the receipt.
    ops_report: Callable[[], dict]




def engine_surface(model: nn.Module, *, inventory, snapshot) -> EngineSurface:
    """Read an engine surface from a placed model. Supply inventory and snapshot from the whole
    meta tree before placement and pipeline slicing; those global records support shard
    synchronization. The head callable exposes the raw stage before wrapper-owned gathering and
    trimming.
    """
    from isoexec.nn import resolved_ops

    def run_rows(h: torch.Tensor, seq: SequenceContext) -> torch.Tensor:
        # Components share one rotary table per forward through SequenceContext.
        for block in model.lm.layers:
            h = block(h, seq, None)
        return h

    def head():
        if model.lm.head is None:
            raise BindingError("this pipeline stage holds no output head, so it serves no head call")
        return model.lm.head

    def attach_head_stages(*, provider: str, group) -> None:
        """Attach sampled-row selection and family log-softmax to a held head. Pass the engine
        provider and vocabulary group; at TP greater than one, bind the same group seam used by
        trainer heads. Stages without a head require no bindings.
        """
        if model.lm.head is None:
            return
        # ``nn`` is reached function-locally, as everywhere in this package: resolving an op
        # imports the arch's kernels, and this module is on the vLLM plugin's import path, whose
        # one rule is that importing it initializes no CUDA.
        from isoexec.nn import bind_seam

        slots = model.lm.head.slots
        slots.lm_head_slice = engine_resolution(
            "logprobs.lm_head_slice", SLICE_IMPL, lm_head_slice_sampled_rows, provider=provider
        )
        site = "lm.head.log_softmax"
        family = model.lm.head._op_table.bind("logprobs.log_softmax", site=site)
        if model.lm.head._op_table.mode == "reference":
            def reference_log_softmax(logits, targets, temperature=1.0, *, group=None):
                return family.fn(gather_vocab(logits, group), targets, temperature)

            stage = replace(family, fn=reference_log_softmax)
        else:
            stage = replace(family, fn=log_softmax_rowinv_full, provider=provider)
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




def _decoder_rows(model: nn.Module) -> tuple[EngineRow, ...]:
    """Read held decoder rows by their placement sites and declared mixer kinds. Preserve original
    row indices and exclude the unexecuted MTP subtree.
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
            # The latent stream is replicated -- every rank's heads score against the same cache --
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
    """Read the CPR chunk length from the selected IsoExec kernel. State-pool construction
    independently checks it against the engine's constant.
    """
    from isoexec.ops.gdn import fla_chunk_size

    return int(fla_chunk_size())




def _tree_records(model: nn.Module) -> Sequence[Any]:
    """The composition records of the placed tree -- what ``state_for`` folded, read the same way."""
    from isoexec.checks.execution import records_from_tree

    return records_from_tree(model)


def _component_ops_report(sites: Mapping[str, Mapping[str, Any]]) -> dict:
    """Report primary and fused implementation choices at each component site.

    Different sites may select different implementations of the same operation.
    Numerical settings remain in execution validation; this is diagnostic output.
    """
    by_site: dict[str, dict[str, str]] = {}
    for site, slots in sorted(sites.items()):
        ops: dict[str, str] = {}
        for resolved in slots.values():
            for op, impl in {**resolved.owns, resolved.op: resolved.impl}.items():
                if op in ops and ops[op] != impl:
                    raise BindingError(f"{site}: conflicting reported implementations for {op}: {ops[op]!r}, {impl!r}")
                ops[op] = impl
        by_site[site] = dict(sorted(ops.items()))
    return {"sites": len(sites), "ops": by_site}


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
