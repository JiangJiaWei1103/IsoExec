"""``LMHead``: the output projection, the row selection, and the log-softmax.

Three stages, and what each one is a function of is the whole design of this file:

``logprobs.head``
    The GEMM, and the stage every host resolves the same way. Its output boundary is fp32 -- the
    dtype that LEAVES the region -- while the GEMM interior is bf16 and widens exactly at the
    boundary. Nothing in the reference stack runs an fp32 head GEMM, and a binding that declared
    ``bf16 -> fp32`` under the boundary key was describing the interior under the boundary's name.

``logprobs.lm_head_slice``
    WHICH hidden rows reach the head. On a trainer that is every row, so the stage is the identity.
    On an engine it is the rows the sampler asked for -- vLLM's ``logits_indices``, SGLang's
    ``LogitsProcessor`` -- selected by the engine before ``compute_logits`` is ever called. The
    stage exists on both sides and the sides differ in which rows arrived, which is exactly what an
    op id is for.

``logprobs.log_softmax``
    At TP>1 the vocabulary is split, so the normalizer is a sum over columns this rank does not
    hold and the callable has to carry the vocab-parallel process group.

Which side owes the last two
============================

Both used to be left :class:`~isoexec.nn._slots.Unbound` on every placement, "for the adapter".
That is the right statement for an ENGINE and the wrong one for a TRAINER, and the asymmetry is not
a convention -- it is what each stage is a function of.

On an engine the selected rows are the sampler's and the group is the engine's own; neither is
derivable from anything this component holds, so both stay unbound and the adapter fills them. On a
TRAINER the row selection is every row -- a fact about the side, not about the host -- and the only
thing the normalizer needs beyond the arch is ``Placement.tp.group``, which this component is handed
once. Two ordinary resolvable ops, in other words, resolved here through the same public
:func:`~isoexec.nn.resolve` every other stateless stage of this tier goes through, with the
vocab-parallel group handed to the callable as a keyword seam exactly as the mixture hands its
shared expert one.

Leaving them unbound on a trainer had a cost that showed up in the identity report rather than in
the numbers. A production trainer has nothing to install there but bare callables, and ``OpSlots``
records a bare callable as ``provider="test"`` -- correctly, because it cannot tell a production
stage from a substituted one. So every trainer in the fleet reported two ``test`` providers at its
own head, in the record a peer reads, which drains the meaning out of the marker that exists to
make a substituted op visible.

The pair still compares equal across the two sides: ``identity`` and ``sampled_rows`` share the
``logprobs.row_select`` twin class (``ops/logprobs/logprobs_sm90/spec.py``), which is the declaration
that says the two are the same op with different rows arriving. What must NOT happen is a trainer
silently running the engine's stage under the trainer's name, and nothing here defaults: each side
states its own, and a slot no side filled still refuses by name.

The tie
=======

A tied head is ONE ``nn.Parameter`` under two logical names. It is expressed here by handing the
embedding's parameter to ``tied_to``, not by a flag, because the tie is then a fact PyTorch already
knows: ``named_parameters(remove_duplicate=False)`` yields the alias in place, the inspection walk
reads the owner off parameter identity, and nothing has to declare it twice. The vocabulary's
``ties_for(cfg)`` says the same thing from the config side, and the two agree by construction rather
than by review.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from ..schema import Placement, ShardAxis, col, torch_dtype
from . import _resolve, _seams
from .component import Component, PlacementError

#: Family policy, not an argument: the head is held bf16, tied or not.
HELD_DTYPE = "bf16"

#: The keyword-only seam ``logprobs.log_softmax`` exposes for the vocab-parallel process group,
#: named identically to ``runtimes/parallel.py::SEAM_GROUP`` so a reader can put the two side by
#: side. A binding that lacks it at TP>1 is refused by name rather than run over a column shard.
SEAM_GROUP = "group"


class LMHead(Component):
    """The output head: ``hidden [T, H] -> logits [T, vocab]`` in fp32, padding columns trimmed.

    Args:
        vocab: the REAL vocabulary -- how many columns a caller may read. ``compute_logits`` trims
            to it, so a padding column can never win an argmax or enter a denominator.
        hidden: the residual width the head contracts.
        padded_vocab: the head's actual column count, ``vocab`` when not given. Padding exists so
            the column count divides the TP degree.
        tied_to: the embedding's ``weight`` when the checkpoint ties the two. The head then
            registers that same object and the tie is a parameter identity rather than a flag.
        device: ``"meta"`` by default. Construction allocates no bytes.
    """

    SLOT_OPS = MappingProxyType(
        {
            "head": "logprobs.head",
            "lm_head_slice": "logprobs.lm_head_slice",
            "log_softmax": "logprobs.log_softmax",
            "tp_copy": "collectives.tp_copy",
        }
    )
    SLOTS = tuple(SLOT_OPS)

    #: PER TOKEN: the projection, the row slice and the log-softmax each read one token's row, so a
    #: context-parallel cut gives this rank a subset of the rows and scores each one exactly as a
    #: cp=1 peer would. The host reassembles the per-token logprobs over the CP group above this
    #: kind (``integrations/skyrl/scoring.py`` reads the same layout), which is a gather of RESULTS
    #: and not a stage of this component. See ``nn/mlp.py`` for the shape of this statement.
    CONTEXT_PARALLEL = "per token: every stage scores one row, and the cross-rank reassembly is the host's"

    def __init__(
        self,
        *,
        vocab: int,
        hidden: int,
        padded_vocab: int | None = None,
        tied_to: nn.Parameter | None = None,
        device: torch.device | str = "meta",
    ) -> None:
        padded = vocab if padded_vocab is None else padded_vocab
        if min(vocab, hidden) < 1:
            raise ValueError(f"LMHead: vocab and hidden must be >= 1, got {(vocab, hidden)}")
        if padded < vocab:
            raise ValueError(f"LMHead: padded_vocab={padded} is smaller than vocab={vocab}")
        super().__init__()
        self.vocab, self.hidden, self.padded_vocab = vocab, hidden, padded
        self.tied = tied_to is not None
        if tied_to is None:
            self.weight = nn.Parameter(torch.empty(padded, hidden, dtype=torch_dtype(HELD_DTYPE), device=device))
        else:
            if tuple(tied_to.shape) != (padded, hidden):
                raise ValueError(
                    f"LMHead: tied_to has shape {tuple(tied_to.shape)}, not the head's {(padded, hidden)}; a tie "
                    f"is ONE tensor under two names, so a reshape would make it two"
                )
            # The SAME object, deliberately. Two names for one Parameter is what a tie IS.
            self.weight = tied_to

    # -- declarations -----------------------------------------------------------------------------

    def tensor_axes(self) -> Mapping[str, ShardAxis]:
        """Split by vocabulary column -- the head's output rows, the embedding's table rows.

        Declared even when the head is tied. The inspection walk resolves the alias out of the
        inventory by parameter identity, so this entry is never read for a tied head; leaving it out
        would instead make the walk refuse a registered parameter with no axis, which is the
        refusal that exists to catch an UNDECLARED tensor rather than a shared one.
        """
        return {"weight": col()}

    def facts(self) -> Mapping[str, Any]:
        return {
            "kind": "lm_head",
            "vocab": self.vocab,
            "padded_vocab": self.padded_vocab,
            "hidden": self.hidden,
            "tied": self.tied,
            "held_dtype": HELD_DTYPE,
        }

    # -- placement --------------------------------------------------------------------------------

    def _place(self, placement: Placement) -> None:
        tp = placement.tp.size
        if self.padded_vocab % tp:
            raise PlacementError(
                f"{self.site}: the padded vocabulary {self.padded_vocab} does not divide tp={tp}; the "
                f"vocab-parallel log-softmax sums equal column shards"
            )
        # The vocabulary-sharded head needs a fixed-tree sum of its partial input gradients: every
        # rank contracts the full hidden width against its own columns, so each computes a partial
        # dx and no one else sums them. Under SP the same seam's forward is the token all-gather,
        # because the head reads the full stream.
        self.slots.tp_copy = self.seams.tp_copy()
        self.slots.head = _resolve.resolve(
            "logprobs.head", site=f"{self.site}.head", inputs={"tp": tp, "boundary_out_dtype": "fp32"}
        )
        # The two remaining stages, by side. See "Which side owes them" in the module docstring.
        if placement.side == "trainer":
            self._resolve_trainer_stages(placement)
        else:
            self.slots.declare_unbound(
                "lm_head_slice",
                "the engine adapter assigns it: the rows its sampler selected before compute_logits "
                "(vLLM's logits_indices, SGLang's LogitsProcessor)",
            )
            self.slots.declare_unbound(
                "log_softmax",
                "the engine adapter assigns it: it carries the engine's own vocab-parallel group, which "
                "is a host handle a component never creates",
            )

    def _resolve_trainer_stages(self, placement: Placement) -> None:
        """Resolve the row selection and the log-softmax, which on a trainer are ordinary ops.

        Every row reaches a trainer's head, so the selection is the identity -- recorded under
        ``logprobs.lm_head_slice`` with the impl the resolver returns, not as an assumed default,
        because an engine's ``sampled_rows`` is the same op id in the same
        ``logprobs.row_select`` twin class and the comparison between the two sides is the reason
        the stage has an op id at all.

        The log-softmax needs one thing beyond the arch: at TP>1 the vocabulary is column-split, so
        the normalizer sums over columns this rank does not hold and the callable must carry the
        group. That group is ``Placement.tp.group`` -- this rank's own, already in hand -- and it is
        handed over as a keyword seam rather than baked in, which is the same wire
        ``runtimes/parallel.py`` hands the same op id under the same ``group`` name. Recording it as
        a seam is what tells a reader of the identity report that this rank's normalizer is
        vocab-parallel; a binding that exposes no such seam refuses here rather than silently
        normalizing over a fraction of the vocabulary.
        """
        site = self.site
        self.slots.lm_head_slice = _resolve.resolve("logprobs.lm_head_slice", site=f"{site}.lm_head_slice")
        log_softmax = _resolve.resolve("logprobs.log_softmax", site=f"{site}.log_softmax")
        if placement.tp.size > 1:
            log_softmax = _seams.bind_seam(log_softmax, site=f"{site}.log_softmax", **{SEAM_GROUP: placement.tp.group})
        self.slots.log_softmax = log_softmax

    # -- forward ----------------------------------------------------------------------------------

    def head_output(self, hidden: torch.Tensor, *, replicated_tokens: bool = False) -> torch.Tensor:
        """The raw head GEMM. ``replicated_tokens`` skips the input seam when the caller already
        holds the full token set on every rank -- an SP engine's sampler hands it globally selected
        rows, so gathering them again would duplicate them."""
        return self.slots.head(hidden if replicated_tokens else self.slots.tp_copy(hidden), self.weight)

    def trim_to_vocab(self, logits: torch.Tensor) -> torch.Tensor:
        """Drop the head's padding columns: a caller sees ``vocab`` columns, never ``padded_vocab``."""
        return logits if logits.shape[-1] == self.vocab else logits[..., : self.vocab]

    def forward(self, hidden: torch.Tensor, *, replicated_tokens: bool = False) -> torch.Tensor:
        """fp32 logits for the rows ``lm_head_slice`` selects, padding trimmed."""
        h = self.slots.lm_head_slice(hidden)
        return self.trim_to_vocab(self.head_output(h, replicated_tokens=replicated_tokens).to(torch.float32))

    def log_probs(self, logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0):
        """``logprobs.log_softmax`` on ``logits / T``, before any truncation the sampler applies."""
        return self.slots.log_softmax(logits_fp32, targets, temperature)

    def extra_repr(self) -> str:
        return f"vocab={self.vocab}, padded_vocab={self.padded_vocab}, hidden={self.hidden}, tied={self.tied}"


__all__ = ["HELD_DTYPE", "SEAM_GROUP", "LMHead"]
