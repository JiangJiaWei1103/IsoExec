"""PROOF (L0, CPU): the weight-sync SENDER ships the same stream from either model tier.

``sync/weights.py`` has two halves. The receiving half -- ``local_weights``, ``load_weights`` --
reads ``shard_plan`` and ``ties_for(model.cfg)``, and both tiers answer those already: the plan is
an attribute of any sharded model and ``tied_head`` is a field of a ``ModelConfig`` and of a model
folder's family config alike. The SENDING half planned its destination by folding ``model.cfg`` as
a ``ModelConfig``, which is the one thing an ``isoexec.nn`` model's ``cfg`` is not, so a
component-tier trainer could receive a resync and never send one.

This file runs both senders over the same checkpoint bytes and subtracts them:

1. ``resharded_metadata`` -- the analytic advertisement a worker makes BEFORE it opens the stream
   (``megatron_worker.get_weight_metadata``), compared name for name, dtype for dtype, LOCAL shape
   for LOCAL shape, over a destination matrix that moves TP, ETP and EP.
2. ``extract_weights`` -- the stream itself, compared as INTEGERS. A destination plan that agreed
   about shapes and disagreed about RANGES would pass (1) and fail here, which is exactly the
   failure mode a resync produces: a model that trains.
3. The advertisement against the stream, per tier. A metadata half that had not been ported would
   agree with nothing.
4. The destination plan after a PIPELINE CUT. It is planned over the WHOLE model on purpose --
   ``sync/pp_gather`` slices names this stage never held -- and a component tier that answered from
   its placed, cut tree would silently stop slicing the other stages' tensors.

The arch is pinned to the reference for the reason every other nn parity file pins it: the tiny
geometry has no sm90 kernel at width 32, and the subject here is the SENDER, which resolves nothing
through either arm's kernels.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.tests.incumbent import build_unified_model
from isoexec.schema import sub_tensor_table, torch_dtype
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.ops.reference import reference_table
from isoexec.runtimes import parallel as P
from isoexec.schema import Axis, Placement, PlacementSpec
from isoexec.sync import weights as S
from isoexec.tests.incumbent import shard as incumbent_shard

#: A handle sentinel. These cases never run a collective; a placement only has to CARRY a group.
GROUP = object()


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """Pin the non-accelerator arch: this file's subject is the REFERENCE composition.

    MODULE scoped, because the two sharded models are built once for the whole file and
    ``nn.place`` reads the arch while they are built.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


def _source_placement() -> Placement:
    """The SOURCE: a whole, unsharded trainer. What varies in this file is the DESTINATION."""
    one = Axis(1, 0, None)
    return Placement(tp=one, ep=one, dp=one, pp=one, etp=one, cp=one, side="trainer", leaves=8)


@pytest.fixture(scope="module")
def cfg():
    return incumbent_import(TINY_MOE_HF)


@pytest.fixture(scope="module")
def weights(cfg):
    return _hf_weights(cfg, seed=11)


def _hf_weights(cfg, *, seed: int) -> dict:
    """An HF-keyed state dict for this checkpoint: every rename target, packed as the recipes pack it.

    Module level and seeded, because the EP cases below regenerate it inside spawned ranks.
    """
    dmap = incumbent_weights.hf_dialect_map(cfg)
    table = sub_tensor_table(cfg)
    gen = torch.Generator().manual_seed(seed)
    recipes = {r.physical: r for r in dmap.recipes}
    out: dict[str, torch.Tensor] = {}
    for name, hf_key in dmap.renames:
        if name not in recipes:
            row = table[name]
            out[hf_key] = (torch.randn(row.shape, generator=gen) * 0.05).to(torch_dtype(row.dtype))
            continue
        recipe = recipes[name]
        parts = [(torch.randn(table[m].shape, generator=gen) * 0.05).to(torch_dtype(table[m].dtype))
                 for m in recipe.members]
        if name.endswith(("gate_up_packed", "down_packed")):
            experts = len(recipe.members) // (2 if name.endswith("gate_up_packed") else 1)
            out[hf_key] = torch.cat(parts, 0).reshape(experts, -1, parts[0].shape[-1])
        elif recipe.interleave == "gqa_grouped":
            groups = next(m.num_q_heads for m, _ in cfg.layers if hasattr(m, "num_q_heads"))
            out[hf_key] = torch.cat(
                [p.reshape(groups, -1, p.shape[-1]) for p in parts], 1
            ).reshape(-1, parts[0].shape[-1])
        else:
            out[hf_key] = torch.cat(parts, 0)
    return out


@pytest.fixture(scope="module")
def senders(cfg, weights):
    """The same checkpoint, loaded once per tier, both at the trivial trainer placement."""
    place = _source_placement()
    stack = incumbent_shard.shard(build_unified_model(cfg, reference_table()), place, device="cpu", weights=weights)
    component = P.shard_component(Model(import_hf(TINY_MOE_HF)), place, device="cpu", weights=weights)
    return stack, component


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern -- ``allclose`` cannot see a signed zero or a NaN."""
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.detach().contiguous().view(view)


#: ``(label, PlacementSpec, dst_rank, dst_ep_rank)``: the destinations a colocated resync cuts for.
DESTINATIONS = [
    ("tp1", PlacementSpec(1, 1, 1, 8, side="engine", etp=1), 0, 0),
    ("tp2r0", PlacementSpec(2, 1, 1, 8, side="engine", etp=2), 0, 0),
    ("tp2r1", PlacementSpec(2, 1, 1, 8, side="engine", etp=2), 1, 0),
    ("tp4r3", PlacementSpec(4, 1, 1, 8, side="engine", etp=4), 3, 0),
    ("ep2r0", PlacementSpec(1, 2, 1, 8, side="engine", etp=1), 0, 0),
    ("ep2r1", PlacementSpec(1, 2, 1, 8, side="engine", etp=1), 0, 1),
    ("tp2ep2", PlacementSpec(2, 2, 1, 8, side="engine", etp=1), 1, 1),
]
IDS = [d[0] for d in DESTINATIONS]


@pytest.mark.parametrize("label,spec,rank,ep_rank", DESTINATIONS, ids=IDS)
def test_the_two_senders_advertise_the_same_stream(senders, label, spec, rank, ep_rank):
    """``resharded_metadata``: the analytic half, which never opens a process group."""
    stack, component = senders
    left = list(S.resharded_metadata(stack, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank))
    right = list(S.resharded_metadata(component, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank))
    assert left, f"{label}: the incumbent sender advertised nothing"
    assert left == right, (
        f"{label}: {sum(1 for a, b in zip(left, right) if a != b)} row(s) differ, e.g. "
        f"{next((f'{a} vs {b}' for a, b in zip(left, right) if a != b), 'length only')} "
        f"({len(left)} vs {len(right)} rows)"
    )


@pytest.mark.parametrize("label,spec,rank,ep_rank", DESTINATIONS, ids=IDS)
def test_the_two_senders_send_the_same_bytes(senders, label, spec, rank, ep_rank):
    """``extract_weights``: the stream itself, in order, compared as integers."""
    stack, component = senders
    left = list(S.extract_weights(stack, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank))
    right = list(S.extract_weights(component, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank))
    assert [n for n, _ in left] == [n for n, _ in right], (
        f"{label}: the two streams name different tensors: only incumbent "
        f"{sorted({n for n, _ in left} - {n for n, _ in right})[:4]}, only component "
        f"{sorted({n for n, _ in right} - {n for n, _ in left})[:4]}"
    )
    assert left, f"{label}: the incumbent sender sent nothing"
    differing = [
        a for (a, x), (_, y) in zip(left, right)
        if x.shape != y.shape or x.dtype != y.dtype or not torch.equal(bits(x), bits(y))
    ]
    assert not differing, f"{label}: {len(differing)}/{len(left)} tensor(s) sent differently: {differing[:5]}"


@pytest.mark.parametrize("label,spec,rank,ep_rank", DESTINATIONS, ids=IDS)
def test_each_sender_sends_what_it_advertised(senders, label, spec, rank, ep_rank):
    """The advertisement is made without the group; the stream is made with it. They must agree."""
    for tier, model in zip(("stack", "component"), senders):
        advertised = list(S.resharded_metadata(model, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank))
        sent = [
            (n, str(t.dtype).split(".")[-1], list(t.shape))
            for n, t in S.extract_weights(model, dst_placement_spec=spec, dst_rank=rank, dst_ep_rank=ep_rank)
        ]
        assert advertised == sent, (
            f"{label}/{tier}: advertised {len(advertised)} rows, sent {len(sent)}; first difference "
            f"{next((f'{a} vs {b}' for a, b in zip(advertised, sent) if a != b), 'length only')}"
        )


def test_the_comparison_is_not_vacuous(senders):
    """A guard on the proof: the matrix really does reshard, and the tiny model really has experts."""
    stack, _ = senders
    whole = dict(S.extract_weights(stack, dst_placement_spec=DESTINATIONS[0][1], dst_rank=0))
    split = dict(S.extract_weights(stack, dst_placement_spec=DESTINATIONS[3][1], dst_rank=3))
    assert any(whole[n].shape != split[n].shape for n in split), "tp=4 changed no destination shape"
    assert any(".mlp.experts." in n for n in whole), "the tiny checkpoint has no expert tensors"
    dropped = set(whole) - set(dict(S.extract_weights(stack, dst_placement_spec=DESTINATIONS[4][1], dst_ep_rank=0)))
    assert dropped, "an EP=2 destination kept every expert"


def test_the_destination_plan_covers_the_whole_model_after_a_pipeline_cut(cfg, weights):
    """The plan is the WHOLE model's, on both tiers, and a pipeline cut must not narrow it.

    ``sync/pp_gather.pipeline_gathered_weights`` broadcasts every stage's tensors through ONE
    destination plan and slices ``if name in dst_plan``: a stage that planned only its own rows
    would hand the receiver whole tensors where it owed shards, silently.
    """
    place = _source_placement()
    rows = P.StageRows(range(0, 1), True, False)  # the first stage alone: no head, no final norm
    spec = PlacementSpec(2, 1, 1, 8, side="engine", etp=2)

    stack = build_unified_model(cfg, reference_table())
    incumbent_shard.slice_stage(stack, rows)  # the incumbent cut is the caller's; shard_component does its own
    stack = incumbent_shard.shard(stack, place, device="cpu", weights=weights, stage_rows=rows)
    component = P.shard_component(
        Model(import_hf(TINY_MOE_HF)), place, device="cpu", weights=weights, stage_rows=rows
    )

    left = S.destination_plan(stack, spec, dst_rank=1)
    right = S.destination_plan(component, spec, dst_rank=1)
    assert set(left) == set(right), (
        f"only incumbent {sorted(set(left) - set(right))[:4]}, only component {sorted(set(right) - set(left))[:4]}"
    )
    assert set(left) > set(component.shard_plan), "the destination plan is this stage's, not the model's"
    assert "lm.head.weight" in right, "the cut stage's destination plan lost the head it does not hold"
    differing = [n for n in left if left[n] != right[n]]
    assert not differing, f"{len(differing)} tensor(s) planned differently, e.g. {differing[:3]}"


def test_a_model_that_never_went_through_shard_is_refused(cfg):
    """No silent fallback: a model with neither door is named, not guessed at."""
    with pytest.raises(P.ShardError, match="plan facts"):
        S.plan_facts_of(build_unified_model(cfg, reference_table()).lm.layers[0])

