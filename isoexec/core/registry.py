"""Register operators, implementations, and numerical compatibility requirements.

A declaration is a FLAT list of :class:`ImplSpec`, each naming the op it serves. ``Registry.add``
groups them; :class:`OpSpec` is the grouping's value type, not something an author writes. That
direction matters because several packages routinely contribute impls to one op id -- ``rope_sm90``
adds its fused recipe to ``norms.qk``, which ``norms_sm90`` also declares -- and a flat list makes
that the ordinary case instead of a get-or-create dance each package repeats.

A declaration states WHAT an impl is, never how to reach it. ``provider`` -- a lazily resolved
``"module:symbol"`` reference meant to lead from a declaration to its callable -- was removed
because the arch seam makes it unfillable: ``integration.bind`` retags an impl id onto an entry
whose callable already dispatches elsewhere, so any reference would name code belonging to a
sibling impl.

A declaration states the impl's INPUTS -- the keys a caller supplies, each with a domain -- and
nothing else. A constant the kernel fixes is implied by ``(op, impl_id, version)`` and is written
once beside the kernel; restating it here would be a second copy of a value, which is the drift
commit ``4198611`` records. That is why a bare literal is not a legal declaration: a literal was
always either a restated constant (which belongs beside the kernel) or a one-value input domain
(which is ``OneOf(x)``), and the syntax hid which of the two an author meant.

A fused kernel is declared as an ordinary :class:`ImplSpec` of EVERY op it computes, under its own
impl id. Ownership -- which of those ops this callable computes at a given site -- is the binding's
statement (``OpBinding.owns``), not the declaration's, because it varies by host: the trainer binds
the conv standalone and the engine folds it into the core, from the same declarations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

# Declare equivalence classes established by numerical checks. A class holds impls of ONE op that
# are proven bitwise-equal to each other -- ``lint`` enforces the single op id, which is the only
# meaning the field has. It never spans ops: "this callable also computes that op" is a binding's
# ``owns``, settled per site, and folding it in here was what let one class name four ops.
#
# TWO KINDS OF ENTRY, and the difference is load-bearing. A repo-relative path is a battery a reader
# can RUN against this tree. A ``DEBUG_PROOF_ROOT`` URL is an immutable permalink into the archived
# debug snapshot -- commit ``34fb53a`` moved ``examples/validation/`` to the ``debug`` branch, so
# those scripts are real and still resolve at the pinned revision (``checks/tests/
# test_twin_classes_cpu.py`` checks exactly that), but they cannot be executed from a checkout of
# this branch. A class whose ONLY entries are permalinks therefore has no evidence any CI run can
# reproduce, which is a different and weaker thing than a class with a local battery. Read them
# apart with ``runnable_batteries``; ``test_twin_classes_cpu.test_every_class_has_a_runnable_battery``
# is where a class that slides from the first kind to the second gets caught.
DEBUG_PROOF_REVISION = "d2c49d5cfcbed55c0d4a3b4e6875ddab0e4f35e6"
DEBUG_PROOF_ROOT = f"https://github.com/zanderjiang/IsoExec/blob/{DEBUG_PROOF_REVISION}/"
TWIN_PROOFS: Dict[str, tuple] = {
    # THE SEAM. This class is the trainer/engine contract itself: the trainer binds ``varlen_custom``
    # and both engines bind ``torch_varlen_fa3_ns1_paged`` over their own paged KV cache, so every
    # bitwise claim the system makes about a rollout rests on these two agreeing. Until
    # ``varlen_paged_seam_biteq_gpu.py`` was written NOTHING in the tree measured that pair: the
    # sibling battery gates ``vllm_flash_ns1``, which is a real member of the class but one that
    # ``checks/tests/test_fleet_resolution_cpu.py`` records as DEAD (no binder resolves it). Proof of
    # a member nothing binds is not proof of the members that are bound, which is why the seam
    # battery leads this tuple. Measured: 56/56 bitwise -- both models, both TP shards, prefill and
    # decode across the page boundary, and every page size from 16 to 512 -- with num_splits=2 and a
    # 1-ulp scale as negative controls, each of which does differ.
    #
    # ``sgl_fa3_kvcache_ns1`` is qualified rather than unconditional: it is admitted only inside
    # ``runtimes/sglang/bindings.sgl_fa3_admissible``'s head-dim domain, and nothing in production
    # binds it at all, because ``runtimes/sglang/wrapper`` pins ``torch_varlen_fa3_ns1_paged``
    # instead. That domain came from the archived SGLang gate, so the rule outlived the only thing
    # that explained it; ``sgl_fa3_kvcache_seam_biteq_gpu.py`` now reproduces it here. It confirms
    # head_dim 128 bitwise at every length, and REQUIRES the recorded head_dim-64 divergence past
    # 128 keys to still be there -- that required divergence is what certifies the reproduction is
    # the call the gate made rather than a lookalike. It also finds head_dim 256, the 35B's shard,
    # bitwise everywhere, which the domain does not yet admit; that is kernel-level evidence and
    # does not by itself license widening the domain, since SGLang's backend is not in the loop.
    "attention.varlen_ns1": (
        "isoexec/ops/attention/tests/varlen_paged_seam_biteq_gpu.py",
        "isoexec/ops/attention/tests/varlen_vllm_flash_ns1_gpu.py",
        "isoexec/ops/attention/tests/sgl_fa3_kvcache_seam_biteq_gpu.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_attention.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_sglang_attention.py",
    ),
    # The fused GDN core includes convolution, Q/K normalization, and gating.
    "gdn.cpr": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_gdn.py",
        "isoexec/ops/gdn/gdn_sm90/tests/gdn_native_kernel_parity_test_gpu.py",
    ),
    # Sorted top-k with the (score desc, index asc) tie rule: the fused O2 router produces the same
    # selection and the same probs as the dense reference.
    "moe.route.sorted_topk": (
        "isoexec/ops/moe/moe_sm90/tests/moe_router_fused_o2_gpu.py",
    ),
    "moe.expert_mlp.sm90_wgmma_v1": (
        "isoexec/ops/moe/moe_sm90/tests/test_sm90.py",
        "isoexec/ops/moe/moe_sm90/tests/test_integration.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_ep.py",
    ),
    # All-reduce returns the full fixed-tree root; SP reduce-scatter retains the rank-owned slice.
    "collectives.row_parallel.pik_tree": (
        "isoexec/ops/collectives/tests/test_tree_reduce_scatter_cpu.py",
        "isoexec/ops/collectives/tests/test_seq_parallel_cpu.py",
    ),
    # k-order fp32 combine over global expert ids, with or without the EP owner fold.
    "moe.combine.korder_fp32": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_ep.py",
        "isoexec/ops/moe/moe_sm90/tests/test_combine_fold_cpu.py",
        "isoexec/ops/moe/moe_sm90/tests/test_owner_combine_unified_cpu.py",
    ),
    # The engine selects sampled hidden rows; the trainer retains every row. Stated as the two
    # members' equality this was empty -- BOTH are ``return h``, and the selection is the host's,
    # applied to the [T, hidden] tensor before either stage is called. The claim with content is the
    # commuting square ``sampled_rows(H[idx]) == identity(H)[idx]``: the engine's row selection is a
    # PURE GATHER of the trainer's rows, so neither stage nor the selection rounds, casts or
    # normalizes a bit pattern, and a shared row reaches the head GEMM as the identical bytes on
    # both sides. The CPU battery proves that square (62 cases: fp32 and bf16, out-of-order,
    # repeated and empty selections, five non-contiguous layouts, signed zeros, infinities and three
    # NaN payloads); the GPU battery carries it through the head GEMM as row-invariance, 1744
    # shared-row comparisons with 0 differing elements, with ``torch.matmul`` as the negative
    # control that does move under split-K.
    "logprobs.row_select": (
        "isoexec/ops/logprobs/tests/test_row_select_biteq_cpu.py",
        "isoexec/ops/logprobs/tests/logprobs_head_biteq_gpu.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_engine.py",
    ),
}


def runnable_batteries(twin_class: str) -> tuple:
    """The batteries for ``twin_class`` that EXIST IN THIS TREE and can therefore be run.

    Separated from the archived permalinks because "a script existed at a pinned revision on another
    branch" and "a battery this checkout can execute" are two different strengths of evidence, and a
    flat tuple spelled them the same way. A class this returns empty for is a claim no run here can
    reproduce -- still a citation, no longer a check.
    """
    return tuple(p for p in TWIN_PROOFS[twin_class] if not p.startswith(DEBUG_PROOF_ROOT))


class RegistryError(ValueError):
    """Raised on any registry-vocabulary violation."""


class _Any:
    """An input whose domain is unconstrained: the caller supplies it and the impl admits any value.

    ``PER_MODEL`` until the pin/input split. The rename is the point: ``tp`` and ``leaves`` are
    placement facts, not model ones, and the old name asserted a provenance the registry never
    checked. What is actually said here is that the VALUE is the caller's and the domain is open.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # appears verbatim in the refusal message
        return "ANY"


ANY = _Any()


class OneOf:
    """An input whose domain is an enumerated set."""

    __slots__ = ("values",)

    def __init__(self, *values) -> None:
        self.values = tuple(values)

    def __contains__(self, value) -> bool:
        return any(input_values_equal(v, value) for v in self.values)

    def __repr__(self) -> str:
        return f"OneOf{self.values!r}"


def input_values_equal(a, b) -> bool:
    """Equality for a declared domain member vs the value a binding supplied."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(input_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(input_values_equal(a[k], b[k]) for k in a)
    return a == b


@dataclass(frozen=True)
class ImplSpec:
    """One implementation of an op, at a pinned version."""

    impl_id: str
    #: The arithmetic's identity. Numerical settings live INSIDE each op rather than being declared
    #: here, which leaves this as the only declared signal that a kernel's rounding schedule
    #: changed; a bump is how a reader learns the bits are not the previous version's.
    version: int
    supported_archs: frozenset
    #: The keys a CALLER supplies, each with the domain this impl admits. A kernel-fixed constant is
    #: not declared at all -- it is implied by ``(op, impl_id, version)`` and written once beside the
    #: kernel -- so every value here is ``ANY`` or ``OneOf(...)`` and nothing else.
    inputs: Dict[str, object] = field(default_factory=dict)
    #: The op this impl serves -- the author writes it, and ``Registry.add`` groups on it. Required
    #: and keyword-only: a flat list carries no other statement of what an entry implements, so a
    #: default would let an impl reach ``Registry.add`` with nothing to group it by. Emptiness is
    #: still judged there rather than here, because that refusal is about the list, not the value.
    op: str = field(kw_only=True)
    #: The impls OF THIS OP proven bitwise-equal to this one; empty is a class of one (design 00
    #: section 2.8). ``Registry.lint`` enforces the single op id.
    twin_class: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if not self.supported_archs:
            raise RegistryError(f"impl {self.impl_id!r} must declare at least one supported arch")
        if self.twin_class and self.twin_class not in TWIN_PROOFS:
            raise RegistryError(
                f"impl {self.impl_id!r} declares twin_class {self.twin_class!r}, which TWIN_PROOFS does "
                f"not name a battery for; a twin claim is a test that passes, not a string "
                f"(declared classes: {sorted(TWIN_PROOFS)})"
            )
        bad = sorted(k for k, v in self.inputs.items() if not _is_legal_declaration(v))
        if bad:
            raise RegistryError(
                f"impl {self.impl_id!r} declares input(s) {bad} with a value that is neither ANY nor "
                f"OneOf(...); an input is a key a caller supplies AND the domain it may supply it in. "
                f"A bare literal states neither: if the value is the kernel's, it is not an input and "
                f"belongs beside the kernel, and if a caller does supply it, write OneOf(value)"
            )


def _is_legal_declaration(value) -> bool:
    """An input declaration is ``ANY`` or ``OneOf(...)``: a key plus the domain it admits.

    A bare literal used to be legal and was two different statements wearing one syntax -- a
    constant the host had to restate (and could drift from) or a one-value domain -- so it is no
    longer a declaration at all.
    """
    return value is ANY or isinstance(value, OneOf)


@dataclass
class OpSpec:
    """A mathematical function with a pinned rounding schedule, packaged as one op.

    A GROUPING of the declared impls that share an op id, and the value type ``Registry.get_op``
    hands back -- not an authoring form. Authors write :class:`ImplSpec` and let ``Registry.add``
    build these.
    """

    name: str
    impls: Dict[str, ImplSpec] = field(default_factory=dict)


class Registry:
    """The op/impl table: which ops exist and which impls each one declares.

    A SITE vocabulary stood here too -- ``TRAINER_SITES``/``ENGINE_SITES``/``register_site`` and a
    per-registry set of admitted site names. It went with the contract build that was the only
    thing that ever read it. A site is now a module path a placed component stamps on itself
    (``nn/_slots.py``, folded by ``checks/execution.py``), which is an open vocabulary no registry
    could have enumerated in advance.
    """

    def __init__(self) -> None:
        self._ops: Dict[str, OpSpec] = {}

    def add(self, *impls: ImplSpec) -> "Registry":
        """Add flat declarations, grouping them by the op each one names.

        The ONLY authoring entry. An op id already present is EXTENDED, not rejected: several packages
        contributing impls to one op is the normal case (``rope_sm90``'s fused recipe joins the
        ``norms.qk`` impls ``norms_sm90`` declares), and grouping on the declared name is what makes
        the per-package get-or-create helpers unnecessary. Only a repeated ``(op, impl_id)`` refuses,
        because two declarations of one impl id are two different claims about the same name.
        """
        for impl in impls:
            if not impl.op:
                raise RegistryError(
                    f"impl {impl.impl_id!r} declares no op; a flat declaration names the op it serves, "
                    f"since nothing else in the list says what this impl implements"
                )
            op = self._ops.get(impl.op)
            if op is None:
                op = self._ops[impl.op] = OpSpec(name=impl.op)
            if impl.impl_id in op.impls:
                raise RegistryError(f"op {op.name!r} already has impl {impl.impl_id!r}")
            op.impls[impl.impl_id] = impl
        return self

    @classmethod
    def from_impls(cls, impls: Iterable[ImplSpec]) -> "Registry":
        """A registry holding exactly ``impls`` -- the whole build, for one package or for a test."""
        return cls().add(*impls)

    def get_op(self, name: str) -> OpSpec:
        if name not in self._ops:
            raise RegistryError(f"unknown op {name!r}")
        return self._ops[name]

    def has_op(self, name: str) -> bool:
        return name in self._ops

    @property
    def ops(self) -> Dict[str, OpSpec]:
        return dict(self._ops)

    def assert_twin_classes_single_op(self) -> None:
        """Every member of a twin class serves ONE op id.

        A twin class is "these impls of this op are proven bitwise-equal", so members spanning two
        ops is not a stronger claim but a different one: it was how ``gdn.cpr`` came to hold impls
        of four ops, so that ``execution_view`` could fold an absorbed op into its owner's class and
        hash equal to the trainer's standalone binding. That fold is now the binding's ``owns``, and
        the class means only what its name says -- which this refuses to let drift again.
        """
        members: dict[str, dict[str, list[str]]] = {}
        for op in self._ops.values():
            for impl in op.impls.values():
                if impl.twin_class:
                    members.setdefault(impl.twin_class, {}).setdefault(op.name, []).append(impl.impl_id)
        for cls, by_op in sorted(members.items()):
            if len(by_op) > 1:
                spread = "; ".join(f"{name}: {sorted(ids)}" for name, ids in sorted(by_op.items()))
                raise RegistryError(
                    f"twin class {cls!r} spans {len(by_op)} op ids ({spread}); a twin class is the set of "
                    f"impls OF ONE OP proven bitwise-equal, and TWIN_PROOFS[{cls!r}] is a battery for that "
                    f"claim. An impl that also computes a neighbouring op says so per site, in the "
                    f"binding's `owns`, not by joining that op into this class"
                )

    def lint(self) -> List[str]:
        """The declaration lint: every twin class holds one op id. Returns human-readable problems;
        empty means clean. Everything else ImplSpec enforces at construction.

        A whole-registry pass rather than an assertion, because the problems it reports are about
        how declarations from different packages fit together -- no single ``ImplSpec`` can see
        them -- and a caller wants all of them at once, not the first.
        """
        problems: List[str] = []
        try:
            self.assert_twin_classes_single_op()
        except RegistryError as exc:
            problems.append(str(exc))
        return problems
