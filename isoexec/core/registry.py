"""Register operators, implementations, and numerical compatibility requirements."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# Declare the supported execution sites for each operator family.
TRAINER_SITES = ("trainer_fwd", "trainer_recompute", "trainer_score")
ENGINE_SITES = ("engine_prefill", "engine_decode", "engine_verify", "engine_draft")
SIDE_NEUTRAL_SITES = ("media_preprocess", "encoder_fwd")
# The LM sites the shipped (bridge-built) composition binds today: every contracted text case.
LM_SITES = ("trainer_fwd", "trainer_recompute", "trainer_score", "engine_prefill", "engine_decode")

# The common site vocabulary; absence of a site means the op has no such site, never a default.
# Open set: ``register_site`` extends it.
_BASE_SITES = frozenset(TRAINER_SITES + ENGINE_SITES + SIDE_NEUTRAL_SITES)

# Distinguish inherently deterministic implementations from variants requiring a pinned alternative.
INVARIANCE = frozenset({"by_construction", "variant"})

# Declare equivalence classes established by numerical checks.
DEBUG_PROOF_REVISION = "d2c49d5cfcbed55c0d4a3b4e6875ddab0e4f35e6"
DEBUG_PROOF_ROOT = f"https://github.com/zanderjiang/IsoExec/blob/{DEBUG_PROOF_REVISION}/"
TWIN_PROOFS: Dict[str, tuple] = {
    # Paged attention reuses caller-owned output storage and must match the trainer's varlen results.
    "attention.varlen_ns1": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_attention.py",
        DEBUG_PROOF_ROOT + "examples/validation/gate_sglang_attention.py",
        "isoexec/ops/attention/tests/varlen_vllm_flash_ns1_gpu.py",
    ),
    # The fused GDN core includes convolution, Q/K normalization, and gating.
    "gdn.cpr": (
        DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_gdn.py",
        "isoexec/ops/gdn/gdn_sm90/tests/gdn_native_kernel_parity_test_gpu.py",
    ),
    # Use the same SM90 convolution and recurrence arithmetic across runtime placements.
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
    # The engine selects sampled hidden rows; the trainer retains every row.
    "logprobs.row_select": (DEBUG_PROOF_ROOT + "examples/validation/gate_vllm_engine.py",),
}


class RegistryError(ValueError):
    """Raised on any registry-vocabulary violation."""


class _PerModel:
    """A declared `machine_assertable` key whose value is a model fact supplied by the pin."""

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
    """Equality for a declared schedule value vs a manifest pin."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(pin_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(pin_values_equal(a[k], b[k]) for k in a)
    return a == b


@dataclass(frozen=True)
class ImplSpec:
    """One implementation of an op, at a pinned version."""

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
        """Judge one binding pin against this impl; `None` means consistent, else the reason."""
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
    """A mathematical function with a pinned rounding schedule, packaged as one op."""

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
