"""Op / impl registration: what a kernel IS, in the only terms a check can compare.

An impl declares five things and nothing else:

* ``impl_id`` and ``version`` -- its identity; a version bump is a rounding change;
* ``supported_archs`` -- where it is proven;
* ``pins`` -- the keys the HOST must set on its binding, each with its legal values. These are
  what enters the execution digest (``checks/execution.py``), so the set is exactly "decisions the
  host makes that change bits", never the kernel's own schedule facts;
* ``invariance`` / ``pinned_alternative`` -- the deterministic-twin mechanism, for the one case
  where a site is not invariant on its own;
* ``twin_class`` -- the class of impls PROVEN bitwise-equal on the shared domain, so a trainer and
  an engine that bound different members still digest the same. The claim is a test:
  :data:`TWIN_PROOFS` names the battery and registration refuses a class without one;
* ``subsumes`` -- the registered ops this impl absorbs.

What is NOT here, and why (design 00 section 2.4, audit section 6): ``capture``, ``hazards``,
``fused_stages``, ``state_invalidation``, the ``capabilities`` dict, and the 31,770 characters of
``documentary`` prose that no digest and no check ever read. Evidence is a passing battery under
``ops/*/tests/``, not a string; the schedules the prose described now live in the docstring of the
module that defines the kernel, where a reader of the kernel finds them.

``route``, ``capabilities``, ``OpSpec.sites`` and ``OpSpec.binding_only`` went in M6.4 with their
one reader, the contract builder. ``route`` sorted impls into "canonical" (a framework reference)
and "protected" (ours), which decided nothing a check compares; ``capabilities["bitwise_equal_to"]``
is what ``twin_class`` says now, and says with a NAMED PROOF instead of a bare edge; ``sites`` and
``binding_only`` existed so a manifest could be keyed by (op, site) and refuse a selection naming a
binding. There is no manifest and no selection: a host binds an ``OpTable`` and the digest compares
it against the other side's.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# The site vocabulary, spelled once. Trainer sites: the checkpointed forward, its activation-
# checkpoint re-execution (a CONTRACTED case of its own, R3), and the no-grad scoring forward.
# Engine sites: eager resumable prefill, capturable decode, MTP verification (contracted) and MTP
# draft (UNCONTRACTED: its bits never reach a returned logprob, A7/A17). Side-neutral: multimodal
# preprocessing (arch "cpu", A22) and the tower+connector forward.
TRAINER_SITES = ("trainer_fwd", "trainer_recompute", "trainer_score")
ENGINE_SITES = ("engine_prefill", "engine_decode", "engine_verify", "engine_draft")
SIDE_NEUTRAL_SITES = ("media_preprocess", "encoder_fwd")
# The LM sites the shipped (bridge-built) composition binds today: every contracted text case.
LM_SITES = ("trainer_fwd", "trainer_recompute", "trainer_score", "engine_prefill", "engine_decode")

# The common site vocabulary; absence of a site means the op has no such site, never a default.
# Open set: ``register_site`` extends it.
_BASE_SITES = frozenset(TRAINER_SITES + ENGINE_SITES + SIDE_NEUTRAL_SITES)

# Determinism declaration (06 section 4.4): ``by_construction`` = fixed grid, composition-invariant,
# nothing to pin; ``variant`` = the site is NOT invariant on its own and names the deterministic twin
# the host binds instead (``pinned_alternative``). Three impls use it; it is the mechanism, not a
# vocabulary to grow.
INVARIANCE = frozenset({"by_construction", "variant"})

# The twin-class vocabulary (design 00 section 2.8, check 2). A twin class is a set of impls PROVEN
# bitwise-equal on the shared domain, so the execution digest can hash the class and let a trainer at
# EP=8 and an engine at EP=1 agree without binding the same callable. Membership is a claim, and the
# claim is a test: this table names the battery or gate that proves each class, and `ImplSpec`
# refuses a twin_class with no entry here. A class of one needs no entry -- it is spelled
# f"{op}:{impl_id}" and claims nothing.
#
# Unit batteries are repository-relative; external gates are pinned to the debug branch snapshot.
DEBUG_PROOF_REVISION = "d2c49d5cfcbed55c0d4a3b4e6875ddab0e4f35e6"
DEBUG_PROOF_ROOT = f"https://github.com/zanderjiang/IsoExec/blob/{DEBUG_PROOF_REVISION}/"
TWIN_PROOFS: Dict[str, tuple] = {
    # The paged twins write into a caller-allocated `out` and read their schedule from page metadata;
    # both seams are proved bitwise against the trainer's varlen kernel at every probed geometry.
    "attention.varlen_ns1": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_attention.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_sglang_attention.py",
        "isoexec/ops/attention/tests/varlen_vllm_flash_ns1_gpu.py",
    ),
    # The fused GDN core absorbs the conv, the q/k l2norm and the gating; the trainer runs the conv
    # standalone. Bitwise at every length, including the fp32 state round-trip through the pool.
    "gdn.cpr": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_gdn.py",
        "isoexec/ops/gdn/gdn_sm90/tests/gdn_native_kernel_parity_test_gpu.py",
    ),
    # The SM90 chain: one conv impl at every site, and a token recurrence the trainer and the engine's
    # state pool evaluate bitwise at different TP degrees (the binding test holds the conv at identity,
    # the conv battery proves its sites one impl).
    "gdn.sm90": (
        "isoexec/ops/gdn/gdn_sm90/tests/test_engine_binding_gpu.py",
        "isoexec/ops/gdn/gdn_sm90/tests/test_sm90_gpu.py",
        "isoexec/ops/conv/conv_sm90/tests/test_conv_sm90_gpu.py",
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
    # Row-parallel fold over the fixed leaf tree, in its two LAYOUTS: the all-reduce form returns the
    # whole root ``[T, N]`` on every rank, the sequence-parallel form returns this rank's equal
    # rank-ordered first-dim chunk ``[T/tp, N]``. Twins UNDER RECONSTRUCTION: the rank-ordered
    # all-gather of the chunks is the whole root bit for bit (same leaves, same tree, elementwise
    # root round). CPU: the transport/slicing algebra and the autograd adjoints on real gloo groups;
    # GPU: the campaign's SP-on trainer against the serial engine's full rows.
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
    # The engine slices the head input to the sampled rows; the trainer keeps every row. The rows
    # both sides return are produced by the same chain, which is what the engine gate compares.
    "logprobs.row_select": (DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_engine.py",),
}


class RegistryError(ValueError):
    """Raised on any registry-vocabulary violation."""


class _PerModel:
    """A declared ``machine_assertable`` key whose value is a model fact supplied by the pin.

    Distinct from omitting the key, which makes ``validate_pins`` refuse the pin outright.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # appears verbatim in the refusal message
        return "PER_MODEL"


PER_MODEL = _PerModel()


class OneOf:
    """A ``machine_assertable`` value constrained to an enumerated set."""

    __slots__ = ("values",)

    def __init__(self, *values) -> None:
        self.values = tuple(values)

    def __contains__(self, value) -> bool:
        return any(pin_values_equal(v, value) for v in self.values)

    def __repr__(self) -> str:
        return f"OneOf{self.values!r}"


def pin_values_equal(a, b) -> bool:
    """Equality for a declared schedule value vs a manifest pin.

    Sequence-insensitive (JSON turns a declared tuple into a list) and bool-strict (``1`` never
    equals ``True``).
    """
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(pin_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(pin_values_equal(a[k], b[k]) for k in a)
    return a == b


@dataclass(frozen=True)
class ImplSpec:
    """One implementation of an op, at a pinned version.

    ``pins`` are the keys the HOST must set on its ``OpBinding``, mapped to their legal values (a
    literal, ``PER_MODEL``, or ``OneOf(...)``). They are the impl's whole machine-checkable surface:
    ``checks/execution.py`` digests exactly these keys and refuses a binding that left one unset, so
    a key belongs here when the host's choice of value changes bits and nowhere else. The kernel's
    own schedule -- accumulation dtype, tile shape, rounding order -- is a property of the kernel,
    documented in its module and proved by its battery, not restated as a constant nobody compares.

    ``twin_class`` is the class of impls proven bitwise-equal on the shared domain; empty means a
    class of one. Registration refuses a class :data:`TWIN_PROOFS` names no battery for.
    """

    impl_id: str
    version: int
    supported_archs: frozenset
    pins: Dict[str, object] = field(default_factory=dict)
    subsumes: Sequence[str] = ()
    #: The op this impl serves. Filled in by ``OpSpec.add_impl``; an explicit value must agree.
    op: str = field(default="", kw_only=True)
    invariance: str = field(default="by_construction", kw_only=True)
    pinned_alternative: Optional[str] = field(default=None, kw_only=True)
    #: The impls proven bitwise-equal to this one; empty is a class of one (design 00 section 2.8).
    twin_class: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if not self.supported_archs:
            raise RegistryError(f"impl {self.impl_id!r} must declare at least one supported arch")
        if self.invariance not in INVARIANCE:
            raise RegistryError(
                f"impl {self.impl_id!r} declares invariance={self.invariance!r}; the vocabulary is "
                f"{sorted(INVARIANCE)}"
            )
        if self.invariance == "variant" and not self.pinned_alternative:
            raise RegistryError(
                f"impl {self.impl_id!r} declares invariance='variant' without a pinned_alternative; a "
                f"variant site must name the deterministic twin the host binds instead (06 section 4.4)"
            )
        if self.invariance == "by_construction" and self.pinned_alternative is not None:
            raise RegistryError(
                f"impl {self.impl_id!r} is invariant by construction yet names pinned_alternative="
                f"{self.pinned_alternative!r}; an invariant site has nothing to pin"
            )
        if self.pinned_alternative == self.impl_id:
            raise RegistryError(f"impl {self.impl_id!r} names ITSELF as its pinned alternative")
        if self.twin_class and self.twin_class not in TWIN_PROOFS:
            raise RegistryError(
                f"impl {self.impl_id!r} declares twin_class {self.twin_class!r}, which TWIN_PROOFS does "
                f"not name a battery for; a twin claim is a test that passes, not a string "
                f"(declared classes: {sorted(TWIN_PROOFS)})"
            )
        bad = sorted(k for k, v in self.pins.items() if not _is_legal_declaration(v))
        if bad:
            raise RegistryError(
                f"impl {self.impl_id!r} declares pin(s) {bad} with a value that is neither a literal, "
                f"PER_MODEL, nor OneOf(...); a pin the host cannot be judged against constrains nothing"
            )

    def check_pin(self, key: str, value) -> Optional[str]:
        """Judge one binding pin against this impl; ``None`` means consistent, else the reason.

        An undeclared key is refused: such a pin hashes and cross-matches while constraining nothing.
        """
        if key not in self.pins:
            return (
                f"the impl declares no such pin (declared: {sorted(str(k) for k in self.pins)}). A pin the "
                f"impl never declared constrains nothing -- declare it (a literal, PER_MODEL, or "
                f"OneOf(...)) or drop the pin."
            )
        declared = self.pins[key]
        if declared is PER_MODEL:
            return None
        if isinstance(declared, OneOf):
            return None if value in declared else f"the impl declares {key}={declared!r}"
        if not pin_values_equal(declared, value):
            return f"the impl declares {key}={declared!r}"
        return None


def _is_legal_declaration(value) -> bool:
    """A pin declaration is a literal, ``PER_MODEL`` or ``OneOf(...)`` -- never a live object."""
    if value is PER_MODEL or isinstance(value, OneOf):
        return True
    if isinstance(value, (bool, int, float, str)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_legal_declaration(v) for v in value)
    if isinstance(value, dict):
        return all(_is_legal_declaration(v) for v in value.values())
    return False


@dataclass
class OpSpec:
    """A mathematical function with a pinned rounding schedule, packaged as one op.

    A name and its impls, and nothing else. ``sites`` (which of the five contracted cases this op
    has) and ``binding_only`` (this op is a binding, never a composition region) went in M6.4: both
    existed so the contract could be keyed by (op, site) and refuse a selection naming a binding.
    The site NAMES survive at the top of this module as a vocabulary -- the gates, the traces and
    the debug doors use them -- they are just not a per-op declaration any more, because nothing
    resolves an op AT a site: a host binds one callable per op and the digest compares the table.
    """

    name: str
    impls: Dict[str, ImplSpec] = field(default_factory=dict)

    def add_impl(self, impl: ImplSpec) -> "OpSpec":
        """Register ``impl`` on this op, stamping its ``op`` field so a spec knows what it serves."""
        if impl.impl_id in self.impls:
            raise RegistryError(f"op {self.name!r} already has impl {impl.impl_id!r}")
        if impl.op and impl.op != self.name:
            raise RegistryError(f"impl {impl.impl_id!r} declares op {impl.op!r} but is registered on {self.name!r}")
        self.impls[impl.impl_id] = dataclasses.replace(impl, op=self.name)
        return self


class Registry:
    """The site vocabulary and the op/impl table the manifest selects from."""

    def __init__(self) -> None:
        self._sites = set(_BASE_SITES)
        self._ops: Dict[str, OpSpec] = {}

    @property
    def sites(self) -> frozenset:
        return frozenset(self._sites)

    def register_site(self, name: str) -> None:
        """Extend the site vocabulary. Idempotent; names must be non-empty identifiers."""
        if not name or not name.replace("_", "").isalnum():
            raise RegistryError(f"invalid site name {name!r}: must be a non-empty identifier")
        self._sites.add(name)

    def register_op(self, op: OpSpec) -> OpSpec:
        if op.name in self._ops:
            raise RegistryError(f"op {op.name!r} already registered")
        self._ops[op.name] = op
        return op

    def get_op(self, name: str) -> OpSpec:
        if name not in self._ops:
            raise RegistryError(f"unknown op {name!r}")
        return self._ops[name]

    def has_op(self, name: str) -> bool:
        return name in self._ops

    @property
    def ops(self) -> Dict[str, OpSpec]:
        return dict(self._ops)

    def assert_subsumption_closed(self) -> None:
        """Every op named in an impl's ``subsumes`` must itself be registered, and be a region."""
        for op in self._ops.values():
            for impl in op.impls.values():
                for sub in impl.subsumes:
                    if sub not in self._ops:
                        raise RegistryError(
                            f"impl {op.name}:{impl.impl_id} subsumes unregistered op {sub!r}; "
                            f"the adapter cannot derive its passthrough"
                        )

    def lint(self) -> List[str]:
        """The declaration lint: every ``variant`` impl names an existing ``by_construction`` sibling,
        and subsumption is closed. Returns human-readable problems; empty means clean. Everything else
        ImplSpec enforces at construction."""
        problems: List[str] = []
        try:
            self.assert_subsumption_closed()
        except RegistryError as exc:
            problems.append(str(exc))
        for op in self._ops.values():
            for impl in op.impls.values():
                if impl.invariance != "variant":
                    continue
                alt = op.impls.get(impl.pinned_alternative or "")
                if alt is None:
                    problems.append(
                        f"{op.name}:{impl.impl_id} names pinned_alternative {impl.pinned_alternative!r}, "
                        f"which is not a registered impl of the op (registered: {sorted(op.impls)})"
                    )
                elif alt.invariance != "by_construction":
                    problems.append(
                        f"{op.name}:{impl.impl_id} names pinned_alternative {impl.pinned_alternative!r}, "
                        f"which is itself a variant; the pinned twin must be invariant by construction"
                    )
        return problems
