"""Require every model-storage build path to attach the expert-weight packing hook.
Missing attachment preserves values through torch.stack but loses the optimized path, so both behavior and build-path census are checked."""

from __future__ import annotations

import ast
import pathlib

import pytest

torch = pytest.importorskip("torch")

from isoexec.tests.incumbent import (  # noqa: E402
    MoE,
    build_unified_model,
)
from isoexec.tests.incumbent.bindings import reference_table  # noqa: E402
from isoexec.schema.tests._configs import tiny_configs  # noqa: E402

ISOEXEC = pathlib.Path(__file__).resolve().parents[4]

#: The callee names that install the expert-weight packing hook.
ATTACH_CALLS = frozenset({"attach", "attach_packed_experts", "_attach_packed_experts"})

# Search live runtime materializers and the explicitly included incumbent test transform.
MATERIALIZER_ROOTS = ("runtimes", "tests/incumbent")


def _calls(node: ast.AST) -> set[str]:
    """Every simple callee name in a function body (``f(...)`` and ``x.f(...)``)."""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "")
    return out


def _moe_layers(model) -> list[MoE]:
    return [m for m in model.modules() if isinstance(m, MoE)]


def _assert_all_attached(model, where: str) -> int:
    layers = _moe_layers(model)
    assert layers, f"{where}: the tiny MoE must have mixture layers for this to test anything"
    missing = [m.ns for m in layers if m.expert_views is None]
    assert not missing, (
        f"{where}: {len(missing)} mixture layer(s) built without the packing hook ({missing[:3]}). "
        f"They will fall back to torch.stack on every forward -- the same bits, 2E+2 launches per "
        f"layer. Call ops/moe/moe_sm90/packed_experts.attach(model) once the parameters are final."
    )
    return len(layers)


# ---- behaviour ---------------------------------------------------------------------------------


def test_shard_attaches_every_mixture_layer():
    from isoexec.runtimes.parallel import trivial_placement
    from isoexec.tests.incumbent.shard import shard

    cfg = tiny_configs()["tiny_moe"]
    model = build_unified_model(cfg, reference_table())
    model = shard(model, trivial_placement(), device="cpu", weights=None)
    n = _assert_all_attached(model, "shard()")
    assert model.shard_report["packed_expert_layers"] == n


def test_an_unattached_layer_still_produces_the_same_views():
    """The fallback is EXACT, which is why a missed build path is silent -- and why the census below
    is the real guard rather than a gate verdict."""
    from isoexec.ops.moe.moe_sm90 import packed_experts as P

    cfg = tiny_configs()["tiny_moe"]
    model = build_unified_model(cfg, reference_table())
    model.to_empty(device="cpu")
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g).mul_(0.05).to(p.dtype))
    layer = _moe_layers(model)[0]
    assert layer.expert_views is None
    stacked = layer.expert_weight_views()
    assert P.attach(model) == len(_moe_layers(model))
    packed = layer.expert_weight_views()
    for a, b in zip(stacked, packed):
        assert torch.equal(a, b), "the packed view must be bit-identical to the stack it replaces"


# ---- census: the omission must be impossible to repeat silently ---------------------------------


def _functions(path: pathlib.Path) -> dict[str, ast.AST]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def test_every_materializer_attaches_or_returns_only_through_an_attacher():
    """No function under the materializer roots allocates storage without the packing hook.

    A function that calls ``to_empty`` produces a usable model, so it must attach the hook itself,
    or be an allocation-only helper whose every caller in its module attaches. A new build path
    has to call ``to_empty``, so this catches it at the moment it is written rather than in a
    benchmark six weeks later.
    """
    found = []
    paths = [p for root in MATERIALIZER_ROOTS for p in (ISOEXEC / root).rglob("*.py")]
    for path in paths:
        rel_parts = path.relative_to(ISOEXEC).parts
        # "tests" names the incumbent's own root, so only a nested tests/ dir under it is skipped.
        if path.name.startswith("test_") or "tests" in rel_parts[1:]:
            continue
        functions = _functions(path)
        for name, node in functions.items():
            if "to_empty" not in _calls(node):
                continue
            found.append(f"{path.relative_to(ISOEXEC)}::{name}")
            if ATTACH_CALLS & _calls(node):
                continue
            callers = [c for c, other in functions.items() if c != name and name in _calls(other)]
            assert callers and all(ATTACH_CALLS & _calls(functions[c]) for c in callers), (
                f"{found[-1]} materializes a model's storage but neither it nor every caller in its "
                f"module attaches the expert-weight packing hook ({sorted(callers)}); every mixture "
                f"layer it builds will stack on every forward"
            )
    assert found, f"no materializer under {MATERIALIZER_ROOTS}: the census is vacuous"
