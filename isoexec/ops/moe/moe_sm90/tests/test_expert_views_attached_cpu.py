"""L0 (CPU): EVERY build path attaches the expert-weight packing hook.

``MoE.expert_views`` is installed from the outside (``packed_experts.attach``) rather than imported
by the layer, because ``isoexec/tests/incumbent/`` may not import ``ops/``. The cost of that inversion is that a build
path which forgets to attach is SILENT: the layer falls back to the exact ``torch.stack``, so every
bitwise gate stays green and only the launch count moves. This file is what makes it loud.

Two halves, and the second is the one that matters:

* BEHAVIOUR -- the two functions that materialize a model's storage each attach every mixture layer.
* CENSUS -- those two are the ONLY functions in ``runtimes/`` that materialize storage, and every
  build entry point routes through one of them. A third build path has to call ``to_empty`` to exist,
  so the census catches it, and the message says what to do about it.
"""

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
from isoexec.schema import (  # noqa: E402
    sub_tensor_table,
    torch_dtype,
)
from isoexec.models.qwen3_5_35b_a3b import (  # noqa: E402
    hf_dialect_map,
    tiny_configs,
)

ISOEXEC = pathlib.Path(__file__).resolve().parents[4]

#: The functions that materialize a model's storage (``Stack.to_empty``). Each MUST attach, because
#: after ``to_empty`` the parameters exist and are final -- which is the only moment the packer can
#: take them. Adding a row here is adding a build path; adding one WITHOUT a row fails the census.
MATERIALIZERS: tuple[tuple[str, str], ...] = (
    # The live transform (``isoexec.nn`` models). It is a MATERIALIZER and an ATTACHER at once
    # because it composes what the incumbent's ``shard`` composed -- plan, place, allocate, load --
    # without an intermediate ``materialize`` to route through: ``nn.place`` prunes the experts this
    # rank does not hold, so the allocation has to happen after the walk rather than before it.
    ("runtimes/parallel.py", "shard_component"),
    # The retired incumbent transform, which no host calls. It is censused anyway, and that is the
    # point of a census: four parity proofs still run it against the live one, and a rank whose
    # incumbent arm silently stopped packing would make them compare a packed tree to an unpacked
    # one and report the difference as the component tier's.
    ("tests/incumbent/shard.py", "materialize"),
)

#: The functions that hand a materialized model back to a caller, and therefore MUST have attached
#: the packing hook by the time they return. ``materialize`` itself does not attach: it allocates
#: storage and nothing has been loaded into it yet, so it is not a usable model -- ``shard`` (which
#: composes the three phases) and ``load`` (which fills the storage) are the exits, and both attach.
ATTACHERS: tuple[tuple[str, str], ...] = (
    ("runtimes/parallel.py", "shard_component"),
    ("tests/incumbent/shard.py", "shard"),
    ("tests/incumbent/shard.py", "load"),
)

#: Build entry points that do not materialize storage themselves: each must route through one of the
#: MATERIALIZERS. There is now exactly ONE such path at every placement -- ``shard()`` -- because M4
#: deleted the eager host's second transcription (``materialize_and_load``) and the Megatron host's
#: TP=1/EP=1 branch that called it.
ROUTERS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # Every trainer host builds an ``isoexec.nn`` model and nothing else, so each has ONE exit.
    ("runtimes/eager/host.py", "_build_eager_model", ("shard_component",)),
    ("runtimes/megatron/host.py", "_build_megatron_host_model", ("shard_component",)),
    ("runtimes/fsdp/host.py", "_build_fsdp_model", ("shard_component",)),
    ("runtimes/fsdp2/host.py", "_build_fsdp2_model", ("shard_component",)),
)


def _fn(rel: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((ISOEXEC / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{rel}: no function {name!r}")


def _calls(node: ast.AST) -> set[str]:
    """Every simple callee name in a function body (``f(...)`` and ``x.f(...)``)."""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "")
    return out


def _hf_state(cfg) -> dict:
    """A zero-valued HF state dict that satisfies the loader: every rename target, packed as the
    recipes pack it. The VALUES are irrelevant here -- the hook is what is under test."""
    table = sub_tensor_table(cfg)
    dmap = hf_dialect_map(cfg)
    recipes = {r.physical: r for r in dmap.recipes}
    q_heads = next(m.num_q_heads for m, _ in cfg.layers if hasattr(m, "num_q_heads"))
    out: dict[str, torch.Tensor] = {}
    for name, hf_key in dmap.renames:
        if name.startswith("mtp."):
            continue  # the tiny oracle checkpoints ship no MTP tensors; the loader zero-fills them
        if name not in recipes:
            out[hf_key] = torch.zeros(table[name].shape, dtype=torch_dtype(table[name].dtype))
            continue
        r = recipes[name]
        parts = [torch.zeros(table[m].shape, dtype=torch_dtype(table[m].dtype)) for m in r.members]
        if name.endswith(("gate_up_packed", "down_packed")):
            e = len(r.members) // (2 if name.endswith("gate_up_packed") else 1)
            out[hf_key] = torch.cat(parts, 0).reshape(e, -1, parts[0].shape[-1])
        elif r.interleave == "gqa_grouped":
            out[hf_key] = torch.cat([p.reshape(q_heads, -1, p.shape[-1]) for p in parts], 1).reshape(
                -1, parts[0].shape[-1]
            )
        else:
            out[hf_key] = torch.cat(parts, 0)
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


def test_shard_with_weights_attaches_every_mixture_layer():
    """The WEIGHTS branch of ``shard()`` (``shard.load``), which is the one every host build now
    takes at every placement -- the TP=1/EP=1 special case that used to call the eager host's
    ``materialize_and_load`` is gone. The weights-less branch is covered above."""
    from isoexec.runtimes.parallel import trivial_placement
    from isoexec.tests.incumbent.shard import shard

    cfg = tiny_configs()["tiny_moe"]
    model = build_unified_model(cfg, reference_table())
    model = shard(model, trivial_placement(), device=torch.device("cpu"), weights=_hf_state(cfg))
    n = _assert_all_attached(model, "shard(weights=...)")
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


def test_every_materializer_attaches():
    for rel, name in MATERIALIZERS:
        calls = _calls(_fn(rel, name))
        assert "to_empty" in calls, f"{rel}::{name} is listed as a materializer but never calls to_empty"
    for rel, name in ATTACHERS:
        calls = _calls(_fn(rel, name))
        assert {"attach", "attach_packed_experts", "_attach_packed_experts"} & calls, (
            f"{rel}::{name} returns a materialized model but never attaches the expert-weight "
            f"packing hook; every mixture layer it builds will stack on every forward"
        )


#: Where a materializer may live. ``runtimes/`` is where every live one is; the second root is the
#: retired incumbent transform, which is under ``tests/`` and is therefore skipped by the ordinary
#: "not a test file" rule the walk applies inside each root -- so it is named explicitly rather than
#: dropped, because four parity proofs still run it.
MATERIALIZER_ROOTS = ("runtimes", "tests/incumbent")


def test_the_materializer_census_is_complete():
    """No function under the materializer roots allocates storage except the listed ones.

    A new build path has to call ``to_empty`` to produce a usable model, so this catches it at the
    moment it is written rather than in a benchmark six weeks later.
    """
    found: set[tuple[str, str]] = set()
    paths = [p for root in MATERIALIZER_ROOTS for p in (ISOEXEC / root).rglob("*.py")]
    for path in paths:
        rel_parts = path.relative_to(ISOEXEC).parts
        # "tests" names the incumbent's own root, so only a nested tests/ dir under it is skipped.
        if path.name.startswith("test_") or "tests" in rel_parts[1:]:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "to_empty" in _calls(node):
                found.add((str(path.relative_to(ISOEXEC)), node.name))
    assert found == set(MATERIALIZERS), (
        f"the set of functions that materialize a model's storage changed: {sorted(found)}. "
        f"Every one of them must call ops/moe/moe_sm90/packed_experts.attach(model) and be listed in "
        f"MATERIALIZERS, or the mixture layers it builds silently lose the packed expert views."
    )


@pytest.mark.parametrize("rel,name,expected", ROUTERS, ids=[r[1] for r in ROUTERS])
def test_every_build_entry_point_routes_through_a_materializer(rel, name, expected):
    calls = _calls(_fn(rel, name))
    missing = [e for e in expected if e not in calls]
    assert not missing, (
        f"{rel}::{name} no longer calls {missing}; if it builds a model another way it must attach "
        f"the packing hook itself (ops/moe/moe_sm90/packed_experts.attach)"
    )
