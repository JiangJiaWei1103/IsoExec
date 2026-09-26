"""Declarative registry entries for the attention family.

``attention.core.gqa`` carries four impls of ONE twin class: ``varlen_custom`` (torch FA3 varlen,
grad-capable, the trainer's binding and the class reference), ``torch_varlen_fa3_ns1_paged`` (the
unified engine binding on both vLLM and SGLang: the same torch kernel run over the host's paged KV
cache), ``vllm_flash_ns1`` (vLLM's own FA3 kernel) and ``sgl_fa3_kvcache_ns1`` (SGLang's FA3
backend, admitted only inside its seam gate's head-dim evidence domain). The seam gates prove all
four bitwise-equal to ``varlen_custom``, which is what lets a trainer and a paged engine digest the
same table.

The core takes NO inputs. ``num_splits=1`` is THE core attention constant (one KV-reduction split
makes each query row independent of the launch geometry, hence bitwise decode==prefill and
trainer==engine at all lengths), FA3 activation is equally load-bearing, and the KV cache dtype
decides what the kernel reads -- but none of the three is a caller's to choose. They are the module
constants below, which the kernels read, and they are implied by ``(op, impl_id, version)``:
declaring them would be a second copy of a value, which is exactly where what is recorded and what
runs part company while both still look right, the failure mode commit 4198611 had to correct for
impl ids. Everything the hosts record beyond that -- the kernel path string, the backend name, the
window tuple, SGLang's ``kv_layout`` -- is report material and stays out of the digest the same way.

``num_splits=1`` IS A COST, AND IT HAS TO GO. It buys determinism the cheap way -- by refusing to
split the KV reduction at all, so there is only one order to reduce in and launch geometry cannot
reach the bits. What it gives up is split-KV parallelism: one CTA per (query row, head) walks the
whole cache, so decode at long context leaves most of the GPU idle, and the cost grows with context
rather than staying flat. A serving path cannot stay here.

The replacement is not "allow more splits" -- that reintroduces exactly the dependence on batch
occupancy this constant exists to refuse. It is a custom kernel that SPLITS AND STILL DETERMINES:
partial reductions merged by a FIXED tree, so a row is a function of (logical position, KV bits,
deployment constants) and of nothing about how the work was scheduled. Two precedents in this
repository already do it -- ``collectives/pik``'s fixed-leaf reduction tree, and ``mla_sm90``'s
balanced segtree over page-sized tiles anchored at key 0 (``mla_sm90/DESIGN.md``, "One program for
every row"). ``mla_sm90`` is the closer model: same problem, same shape of answer, already written
and passing its own conformance suite.

What that costs is honest: a split-KV GQA kernel is a NEW twin class, not a new impl of this one.
The four impls above are bitwise-equal because they are all the same upstream FA3 kernel at
``num_splits=1``; a segtree kernel is a different rounding schedule and would be a class of one
until a trainer-side twin exists for it. So it is a kernel plus a seam proof plus an attestation,
not a flag -- which is why it is recorded here as required future work rather than attempted as
part of a refactor.

MLA is attention, not a family: ``attention.core.mla`` and the absorbed kernels under
``mla_absorbed.py`` / ``mla_fa3.py`` read the constants above rather than restating them, and the
SM90 absorbed kernel under ``mla_sm90/`` is a second recipe for the same op. Rope is attention too:
``rope.apply`` is consumed by the GQA and MLA rows and by nothing else, so ``rope_sm90``'s
declarations are part of THIS family's ``IMPLS`` rather than a family of their own. That is what
keeps the fused q/k-norm-plus-rope kernel's declaration inside one family: it names ``rope.apply``
and ``norms.qk``, both attention-consumed ops, instead of spanning three packages.

``norms.mla`` is NOT declared here. It is ``norms.rms`` at latent width -- a norm's facts, eps and
gamma convention -- so it is declared with the other norms, in ``ops/norms``, and merely bound by
the MLA rows.

Import-light on purpose: this module is what reading op metadata imports, so it names no kernel.
Reading ``IMPLS`` resolves the rope seam's architecture and is deferred to that read
(``_dispatch.family_impls``); the constants below are real module attributes, so reading them
resolves nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...core.registry import ANY, ImplSpec
from .._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    IMPLS: tuple[ImplSpec, ...]

#: One KV-reduction split, so a row's arithmetic does not depend on how the launch was tiled.
NUM_SPLITS = 1

#: The FlashAttention generation the twin-class proofs cover, in the two spellings the call sites
#: use: ``FLASH_IMPL`` is ``torch.nn.attention``'s impl name, ``FA_VERSION`` the FA3 entry point's
#: integer argument. They are one fact.
FLASH_IMPL = "FA3"
FA_VERSION = 3

#: The KV cache format the kernel reads (A36). This refuses every fp8/nvfp4 cache.
KV_DTYPE = "bf16"

_SM90 = frozenset({"sm90"})
_TWIN = "attention.varlen_ns1"

#: The family's own declarations, written here. The rope seam's are appended by ``__getattr__``.
_CORE: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.mla", impl_id="fa3_absorbed_ns1", version=1, supported_archs=_SM90),
    # The SM90 deterministic absorbed kernel under `mla_sm90/`. Declared HERE, with the family, and
    # not in `mla_sm90/spec.py`: a declaration that sits beside the kernel and is reached by nothing
    # is the dead-code shape the pre-refactor `ops/mla/mla_sm90/_register.py` had, where the impl id
    # was written down for a registry no family listed. `mla_sm90/spec.py` keeps the kernel's own
    # numbers (`PAGE`, `HAZARDS`); the registry entry is the family's.
    #
    # NO `twin_class`, deliberately. The SEG-tree program is a DIFFERENT rounding schedule from
    # `fa3_absorbed_ns1`: FA3 gets determinism by serialising the KV reduction (`num_splits=1`),
    # this kernel gets it from a fixed balanced merge tree over page-sized tiles anchored at key 0,
    # so a row is a function of (logical position, KV bits, deployment constants) and not of the
    # split count. The two agree to tolerance, never to bits, and a twin class asserted here would
    # be a claim `TWIN_PROOFS` names no battery for. It is a class of one.
    #
    # `seg_tokens` is the ONE declared input, and it is declared because it CHANGES THE BITS: it is
    # the segment size the merge tree is built over, so the trainer and the engine must supply the
    # same value or their rows differ. Declaring it is what puts it in the execution digest
    # (`checks/execution._digested_inputs` keeps exactly the keys an impl declares), which turns a
    # trainer/engine disagreement into a handshake refusal instead of a silent divergence at step N.
    #
    # Deliberately NOT declared, each for the reason this module already gives for `NUM_SPLITS`:
    # `num_splits` (split/grid/SM-part choices are execution, and the battery's `exec_override`
    # relation proves them free of the bits), `kv_dtype` (the module constant `KV_DTYPE` above, read
    # by the kernel) and `page_size` (`mla_sm90.spec.PAGE`, beside the kernel). The pre-refactor
    # declaration pinned the last two as bare literals; `ImplSpec` now refuses a bare literal
    # outright, for exactly the reason those two are constants and not a caller's to choose.
    ImplSpec(
        op="attention.core.mla",
        impl_id="sm90_absorbed_segtree",
        version=1,
        supported_archs=_SM90,
        inputs={"seg_tokens": ANY},
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="varlen_custom",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="torch_varlen_fa3_ns1_paged",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="vllm_flash_ns1",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    # SGLang's FA3 backend (`runtimes/sglang/bindings.SGLangFA3Binding`). Registered here so a
    # table that binds it can be digested at all: an impl id the registry does not declare
    # refuses in `checks/execution.py`, and an unregistered binding is exactly the kind of
    # kernel nothing can say anything about.
    ImplSpec(
        op="attention.core.gqa",
        impl_id="sgl_fa3_kvcache_ns1",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    # The GDN/attention output gate. The two impls are DIFFERENT functions -- fp32 sigmoid with one
    # round on the product vs the bf16 activation-dtype chain -- so each is a class of one.
    ImplSpec(op="attention.gate", impl_id="compiled_sigmoid_gate_fp32", version=1, supported_archs=_SM90),
    ImplSpec(op="attention.gate", impl_id="eager_swish", version=1, supported_archs=_SM90),
)

__all__ = ("FA_VERSION", "FLASH_IMPL", "IMPLS", "KV_DTYPE", "NUM_SPLITS")


# Declarations are flat: each impl names its op and ``Registry.add`` groups them, so the rope seam
# joining ``norms.qk`` -- an op ``ops/norms`` also declares -- is an ordinary declaration rather
# than a get-or-create against a registry someone must have reached first.
# ``registry_build._FAMILIES`` orders norms ahead of attention, which fixes only the order the two
# impls appear in on that op.
__getattr__ = family_impls(__name__, "rope", own=_CORE)
