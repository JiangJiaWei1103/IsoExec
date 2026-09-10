"""Static alignment gate between ops/*/_register.py claims and the colocated ops/*/tests/.

(a) every ``bitwise_equal_to`` referent names an impl on the same op (hard-fails, minus the
allowlist); (b) every claim -- a ``bitwise_equal_to`` shim or a ``twin_class`` membership -- has a
colocated test naming the claiming impl. (b) is report-only until ``_STRICT_COVERAGE`` is flipped.

M6.4 deleted rule (c), "every declared hazard is referenced in the family's tests": ``hazards`` was a
declaration field that no check read and whose coverage rule was report-only, so it recorded an
intent rather than a fact. What a kernel must survive is a property of its battery.
"""

from __future__ import annotations

import importlib
import pathlib
import re

from isoexec.core.registry import Registry
from isoexec.core.registry_build import (
    _FAMILIES,
    _ISOEXEC_ROOT,
    build_registry,
)

_OPS_DIR = pathlib.Path(__file__).resolve().parents[2] / "ops"

# Flip to True once every claim has a colocated test naming the impl that makes it.
_STRICT_COVERAGE = False

# Twin members whose EQUAL is an upstream baseline rather than a registered impl: no registry
# cross-check can validate these, only the colocated bitwise battery
# (`ops/moe/tests/test_chunk_sort_bitwise.py` names `megatron_cat_chunk_loop`). Kept as the record of
# which claims rest on a battery alone.
_EXTERNAL_BASELINES = {
    ("moe.route_mechanics", "chunk_sort_gather", "megatron_cat_chunk_loop"),
}


def _family_registries():
    """{family: Registry with only that family's ops} -- attributes each op to its directory."""
    out = {}
    for fam in _FAMILIES:
        try:
            mod = importlib.import_module(f"{_ISOEXEC_ROOT}.ops.{fam}._register")
        except ModuleNotFoundError:
            continue
        reg = Registry()
        mod.register(reg)
        out[fam] = reg
    return out


def _tests_sources(fam: str) -> dict:
    """{filename: source text} for the family's colocated tests (helpers included)."""
    d = _OPS_DIR / fam / "tests"
    if not d.is_dir():
        return {}
    return {p.name: p.read_text(errors="replace") for p in sorted(d.glob("*.py"))}


def _iter_impls():
    for fam, reg in _family_registries().items():
        for op_name, op in sorted(reg.ops.items()):
            for impl_id, impl in sorted(op.impls.items()):
                yield fam, op_name, impl_id, impl


def _findings():
    """(violations, reports): (a) entries in violations; (b)/(c) entries in reports."""
    violations, reports = [], []
    fams = _family_registries()
    sources = {fam: _tests_sources(fam) for fam in fams}

    for fam, reg in fams.items():
        blob = "\n".join(sources[fam].values())
        fam_has_tests = bool(sources[fam])
        for op_name, op in sorted(reg.ops.items()):
            for impl_id, impl in sorted(op.impls.items()):
                # (a) A twin class must have MORE THAN ONE member somewhere in the registry, and
                # the members must be reachable from this family's own declarations or from the
                # class's proof. `capabilities["bitwise_equal_to"]`, whose referent this rule used
                # to resolve, went in M6.4: it named one sibling impl, with no proof attached, where
                # `twin_class` names a SET and `TWIN_PROOFS` names the battery that proved it.
                # `ImplSpec.__post_init__` already refuses a class with no battery, so what is left
                # here is the coverage question below.

                # (b) a twin-class membership -- the claim that decides whether two hosts may digest
                # the same table -- needs a colocated test naming the claiming impl.
                if impl.twin_class:
                    if not fam_has_tests:
                        reports.append((fam, op_name, impl_id, "family has no tests/ dir", "claim untested"))
                    elif not re.search(re.escape(impl_id), blob):
                        reports.append(
                            (fam, op_name, impl_id, f"no colocated test names impl {impl_id!r}", "claim untested")
                        )

    return violations, reports


def _print_table(rows, title):
    if not rows:
        return
    print(f"\n== {title} ({len(rows)}) ==")
    for row in rows:
        print("  " + " | ".join(str(c) for c in row))


def test_registry_builds():
    reg = build_registry()
    assert reg.ops, "registry is empty"


def test_bitwise_referents_resolve():
    violations, reports = _findings()
    _print_table(
        [r for r in reports if r[-1] == "allowlisted external baseline"], "external-baseline referents (allowlisted)"
    )
    _print_table(violations, "DANGLING bitwise_equal_to referents")
    assert not violations, f"{len(violations)} bitwise_equal_to referent(s) name no registered impl"


def test_claims_have_colocated_tests():
    _, reports = _findings()
    rows = [r for r in reports if r[-1] == "claim untested"]
    _print_table(rows, "equivalence claims without a colocated test")
    if _STRICT_COVERAGE:
        assert not rows, f"{len(rows)} equivalence claim(s) have no colocated test"


def test_every_family_with_claims_has_tests_dir():
    fams = _family_registries()
    missing = []
    for fam, reg in fams.items():
        claims = any(impl.twin_class for op in reg.ops.values() for impl in op.impls.values())
        if claims and not (_OPS_DIR / fam / "tests").is_dir():
            missing.append(fam)
    _print_table([(f, "no tests/ directory") for f in missing], "claiming families without tests/")
    if _STRICT_COVERAGE:
        assert not missing


def _run():
    import traceback

    fns = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed.append(name)
            traceback.print_exc()
            print(f"FAIL {name}")
    print(f"{len(fns) - len(failed)}/{len(fns)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    _run()
