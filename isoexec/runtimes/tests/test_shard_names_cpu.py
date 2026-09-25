"""L0 (CPU): ``shard()`` on the meta-constructed tiny MoE -- logical names survive, shapes divide per
ShardAxis (incl. kv-head replication at TP=4 and the segmented conv_w), module dims follow, the
collectives are installed, TP=1 == a plain whole-tensor load bitwise, TP=2/4 shards assemble to the
TP=1 tensors bitwise, the sync round trip is byte-preserving, TieDecl owner rule.

The TP=1 oracle is ``_direct_load`` HERE, not another module: the eager host used to carry a second
transcription of the loader (``materialize_and_load``) and this file compared the two, but the eager
host is ``shard()`` at the trivial placement since M4, so comparing it against itself would prove
nothing. The independent transcription now lives in the test, which is where an oracle belongs."""

import dataclasses

import pytest
import torch

from isoexec.tests.incumbent import build_unified_model
from isoexec.core.bindings import (
    OpBinding,
    OpTable,
    identity,
)
from isoexec.core.bindings import MM, ROW_PARALLEL
from isoexec.ops.reference import reference_table
from isoexec.models.qwen3_5_35b_a3b import (
    sub_tensor_table,
    tiny_configs,
)
from isoexec.models.qwen3_5_35b_a3b.weights import (
    ONES_TO_ZERO_CENTERED,
    hf_dialect_map,
    hf_key_to_logical,
    hf_value_transforms,
)
from isoexec.runtimes import parallel as P
from isoexec.schema import (
    Axis,
    Placement,
    PlacementSpec,
    decoder_rows,
    layer_ns,
)
from isoexec.sync import weights as S
from isoexec.tests.incumbent import shard as incumbent_shard

GROUP = object()  # a handle sentinel: shard() never creates groups and the CPU tests never run a collective


def _table() -> OpTable:
    """The reference table with the three seams shard() fills at TP>1 (the reference math ignores
    them), and the SHIPPED ``moe.combine``, which EP>1 requires by name."""
    from isoexec.ops.moe.eager import combine_fixed_order
    t = reference_table()
    se, em, ls = t["moe.shared_expert"].fn, t["moe.expert_mlp"].fn, t["logprobs.log_softmax"].fn
    return t.with_entries(
        {
            # NOT the reference `ref.k_order_combine`. `validate_placement` admits ep>1 only for an
            # impl declared a member of twin class `moe.combine.korder_fp32` -- EP invariance IS
            # that class's claim -- and the reference combine is a class of one that nothing has
            # proved equal to the kernel whose name it echoes (`test_ep_combine_class_cpu.py`).
            # `make_ep_combine` used to stamp the sharded entry `pik_leaf_tree_ep_owner_fold`
            # whatever it wrapped, which would have put a bitwise claim nobody made into every ep>1
            # model this file builds. It no longer does -- it KEEPS the base impl id and records the
            # EP movement as a pin -- so a reference base would now survive the stamp and be refused
            # by the twin-class rule above instead, which is the refusal that should catch it. The
            # binding below is `runtimes/eager/host.py`'s own, verbatim; no test in this file or the
            # three sync files that import `_meta` executes it.
            "moe.combine": OpBinding(combine_fixed_order, "pik_leaf_tree"),
            # The seams shard() fills at TP>1: the shared-expert fc2 K-reduction and (on a trainer)
            # the fc1 input wire. A binding that lacks either is refused BY NAME rather than run at
            # TP=1 numerics, which is what `test_refusals` checks with the undecorated table.
            "moe.shared_expert": OpBinding(
                lambda x, g, u, d, eg, *, row_parallel=None, tp_copy=None: se(x, g, u, d, eg),
                "ref_shared|seam",
            ),
            "moe.expert_mlp": OpBinding(lambda x, r, gu, d, *, n_leaves=8: em(x, r, gu, d), "ref_experts|seam"),
            "logprobs.log_softmax": OpBinding(lambda lg, tg, T, *, group=None: ls(lg, tg, T), "ref_lsm|seam"),
            # `collectives.row_parallel` is NOT overridden here. It used to be, onto `ref_mm` under
            # the id `ref_row_parallel`, purely to carry the leaves/leaf_dtype pins `validate_placement`
            # compares -- which is the ref.mm-under-the-row-parallel-id substitution the reference
            # table now makes unnecessary: it binds the leaf tree itself, with those pins.
        }
    )


def _meta(cfg, table=None):
    return build_unified_model(cfg, table or _table())


def _placement(tp, rank, ep=1, dp=1, leaves=8, dt="bf16", ep_rank=0, ep_group=GROUP, side="engine", etp=None):
    """A Placement for the CPU tests. ``etp`` defaults to the only legal value for (tp, ep).

    ``side`` defaults to ``"engine"`` -- the below-units REPLICATE branch of decision 1, which is
    what every assertion in this file about kv heads at TP=4 was written against. The trainer branch
    (split + gather) has its own parametrized twins."""
    t = Axis(tp, rank, GROUP if tp > 1 else None)
    one = Axis(1, 0, None)
    e = Axis(ep, ep_rank, ep_group if ep > 1 else None)
    return Placement(
        tp=t,
        ep=e,
        dp=Axis(dp, 0, None),
        pp=one,
        etp=(t if ep == 1 else one) if etp is None else Axis(etp, rank if etp > 1 else 0, GROUP if etp > 1 else None),
        cp=one,
        side=side,
        leaves=leaves,
        leaf_dtype=dt,
    )


def _trivial(side="engine"):
    return P.trivial_placement(side=side)


def _direct_load(cfg, hf, model):
    """The TP=1 ORACLE: whole HF tensors -> logical tensors, transcribed here and nowhere else.

    dialect renames o packing recipes o value transforms o cast, on a materialized model. No
    slicing, no plan, no placement -- which is exactly what makes it an independent check of
    ``shard()`` at the trivial placement."""
    dmap = hf_dialect_map(cfg)
    transforms = hf_value_transforms(cfg)
    table = sub_tensor_table(cfg)
    recipes = {r.physical: r for r in dmap.recipes}
    by_hf = {h: n for n, h in dmap.renames}
    params = dict(model.named_parameters())
    loaded: set[str] = set()
    mixers = {layer_ns(cfg, i): m for i, (m, _) in enumerate(cfg.layers)}
    with torch.no_grad():
        for hf_key, t in hf.items():
            if hf_key_to_logical(hf_key, dmap) is None:
                continue
            name = by_hf[hf_key]
            if name in recipes:
                r = recipes[name]
                shapes = [tuple(table[m].shape) for m in r.members]
                if r.interleave == "concat":
                    flat = t.reshape(-1, *shapes[0][1:]) if t.dim() > len(shapes[0]) else t
                    pieces = dict(zip(r.members, torch.split(flat, [sh[0] for sh in shapes], dim=0)))
                else:
                    groups = mixers[name.rsplit(".mixer.", 1)[0]].num_q_heads
                    per = [sh[0] // groups for sh in shapes]
                    view = t.reshape(groups, sum(per), *t.shape[1:])
                    pieces = {
                        m: v.reshape(sh[0], *t.shape[1:])
                        for m, v, sh in zip(r.members, torch.split(view, per, dim=1), shapes)
                    }
            else:
                pieces = {name: t}
            for lname, piece in pieces.items():
                if transforms.get(lname) == ONES_TO_ZERO_CENTERED:
                    piece = piece.to(torch.float32) - 1.0
                params[lname].copy_(piece.to(params[lname].dtype))
                loaded.add(lname)
    with torch.no_grad():
        for lname, p in params.items():
            if lname not in loaded:
                assert lname.startswith("mtp."), lname
                p.zero_()
    return model


def _random_logical(cfg):
    torch.manual_seed(0)
    out = {}
    for n, t in sub_tensor_table(cfg).items():
        dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[t.dtype]
        if "A_log" in n:
            out[n] = torch.log(torch.rand(t.shape) * 15 + 1).to(dt)
        else:
            out[n] = (torch.randn(t.shape) * (0.05 if len(t.shape) >= 2 else 0.1)).to(dt)
    return out


def _hf_state(cfg, logical):
    """Pack random LOGICAL tensors into the HF dialect (inverse of renames o recipes o transforms)."""
    dmap, recipes, transforms = hf_dialect_map(cfg), {}, hf_value_transforms(cfg)
    for r in dmap.recipes:
        recipes[r.physical] = r
    mixers = {layer_ns(cfg, i): m for i, (m, _) in enumerate(cfg.layers)}
    state = {}
    for name, hf in dmap.renames:
        if name.startswith("mtp."):
            continue  # the tiny oracle checkpoints ship no MTP tensors either
        if name in recipes:
            r = recipes[name]
            members = [logical[m] for m in r.members]
            if r.interleave == "concat":
                t = torch.cat(members, 0)
                if name.endswith("gate_up_packed") or name.endswith("down_packed"):
                    E = len(r.members) // (2 if name.endswith("gate_up_packed") else 1)
                    t = t.reshape(E, -1, t.shape[-1])
            else:
                groups = mixers[name.rsplit(".mixer.", 1)[0]].num_q_heads
                t = torch.cat([m.reshape(groups, -1, m.shape[-1]) for m in members], 1).reshape(
                    -1, members[0].shape[-1]
                )
        else:
            t = logical[name]
            if transforms.get(name) == ONES_TO_ZERO_CENTERED:
                t = t.to(torch.float32) + 1.0
            elif name.endswith("router.weight"):
                t = t.to(torch.bfloat16)
        state[hf] = t.contiguous()
    return state


@pytest.fixture(scope="module")
def tiny():
    cfg = tiny_configs()["tiny_moe"]
    hf = _hf_state(cfg, _random_logical(cfg))
    host = _direct_load(cfg, hf, incumbent_shard.materialize(incumbent_shard.shard_meta(_meta(cfg), _trivial()), "cpu"))
    return cfg, hf, host


def _params(m):
    return {n: p.detach().clone() for n, p in m.named_parameters()}


def test_tp1_shard_is_a_plain_whole_tensor_load_bitwise(tiny):
    cfg, hf, host = tiny
    m = incumbent_shard.shard(_meta(cfg), _trivial(), device="cpu", weights=hf)
    a, b = _params(host), _params(m)
    assert set(a) == set(b) == set(sub_tensor_table(cfg))
    for n in a:
        assert a[n].dtype == b[n].dtype and torch.equal(
            a[n].view(torch.int16 if a[n].dtype == torch.bfloat16 else torch.int32),
            b[n].view(torch.int16 if b[n].dtype == torch.bfloat16 else torch.int32),
        ), n
    assert m.shard_report["rebound"] is False and m.shard_report["unloaded_mtp_zero_filled"] > 0
    # the reference table binds the row-parallel region too, and the TP=1 model runs it
    assert m.lm.layers[3].mixer.row_parallel is m.ops[ROW_PARALLEL].fn


@pytest.mark.parametrize("tp", [2, 4])
def test_tp_shards_keep_names_divide_shapes_and_assemble_bitwise(tiny, tp):
    cfg, hf, host = tiny
    table = sub_tensor_table(cfg)
    ref = _params(host)
    models = [incumbent_shard.shard(_meta(cfg), _placement(tp, r), device="cpu", weights=hf) for r in range(tp)]
    shards = {n: [dict(m.named_parameters())[n].detach() for m in models] for n in table}
    for m in models:
        assert set(dict(m.named_parameters())) == set(table)
        assert m.shard_report["rebound"] is True
    m0 = models[0]
    plan = m0.shard_plan
    # attention (layer 3): 4 q heads, 2 kv heads (replicate at tp=4); GDN (layer 0): hk=4, hv=8
    attn, gdn = m0.lm.layers[3].mixer, m0.lm.layers[0].mixer
    assert (attn.num_q_heads, attn.num_kv_heads) == (4 // tp, max(1, 2 // tp))
    assert (gdn.hk, gdn.hv, gdn.key_dim, gdn.value_dim) == (4 // tp, 8 // tp, 4 // tp * 32, 8 // tp * 32)
    assert tuple(attn.k.shape) == (max(1, 2 // tp) * 64, 256) and tuple(attn.q.shape) == (4 // tp * 64, 256)
    assert tuple(attn.o.shape) == (256, 4 // tp * 64) and plan["lm.layers.3.mixer.o"].dim == 1
    assert (
        tuple(gdn.conv_w.shape) == ((2 * 128 + 256) // tp, 1, 4)
        and plan["lm.layers.0.mixer.conv_w"].segments is not None
    )
    assert tuple(gdn.A_log.shape) == (8 // tp,)
    assert tuple(m0.lm.embed.weight.shape) == (2048 // tp, 256) and tuple(m0.lm.head.weight.shape) == (2048 // tp, 256)
    assert tuple(m0.lm.layers[0].mlp.router.weight.shape) == (8, 256)  # replicated
    assert tuple(m0.lm.layers[0].mlp.experts[0].gate.shape) == (128 // tp, 256)  # ETP == TP: fc1 colwise
    assert tuple(m0.lm.layers[0].mlp.experts[0].down.shape) == (256, 128 // tp)  # fc2 rowwise
    assert tuple(m0.lm.layers[0].mlp.shared.down.shape) == (256, 128 // tp)
    # collectives installed
    assert attn.row_parallel is m0.ops[ROW_PARALLEL].fn and gdn.row_parallel is m0.ops[ROW_PARALLEL].fn
    assert attn.mm is m0.ops[MM].fn and m0.ops[ROW_PARALLEL].impl_id == "pik_tree"
    # The sharded bindings keep the REGISTERED impl id and record the placement as PINS. A
    # decorated id ("eager|vocab_parallel_select", "cuda_wgmma_v1+pik_tree_etp") names no registered
    # impl, so the FIRST_FORWARD fingerprint compare -- string equality against a manifest that can
    # only name registered impls -- could never match it on any TP>1 deployment. What the
    # decoration was distinguishing is still distinguished, in the field the comparator reads.
    base = host.ops
    emb = m0.ops["embed.lookup"]
    assert emb.impl_id == base["embed.lookup"].impl_id and emb.pins["tp"] == tp
    assert emb.pins["vocab_parallel"] == "select_masked_then_tree_all_reduce"
    experts = m0.ops["moe.expert_mlp"]
    assert experts.impl_id == base["moe.expert_mlp"].impl_id
    assert experts.pins["etp"] == tp and experts.pins["fc2_leaves_local"] == 8 // tp
    # state dims divided per unit
    st = incumbent_shard.sharded_state_shapes(m0)
    assert st["lm.layers.0"]["conv_q"] == (4 // tp, 32, 4) and st["lm.layers.0"]["ssm"] == (8 // tp, 32, 32)
    assert st["lm.layers.3"]["kv"] == (max(1, 2 // tp), 64)
    # every shard assembles to the TP=1 tensor bitwise
    for n, spec in plan.items():
        full = P.assemble_full(shards[n], spec, spec.tp)
        assert full.dtype == ref[n].dtype and torch.equal(
            full.view(torch.int16 if full.dtype == torch.bfloat16 else torch.int32),
            ref[n].view(torch.int16 if full.dtype == torch.bfloat16 else torch.int32),
        ), n
    if tp == 4:  # ENGINE side: kv heads replicate, so ranks 0,1 hold head 0 and are identical
        assert torch.equal(shards["lm.layers.3.mixer.k"][0], shards["lm.layers.3.mixer.k"][1])
        assert not torch.equal(shards["lm.layers.3.mixer.k"][0], shards["lm.layers.3.mixer.k"][2])


@pytest.mark.parametrize("tp", [2, 4])
def test_trainer_splits_below_units_instead_of_replicating(tiny, tp):
    """DECISION 1, the trainer branch: no parameter is held by a proper subgroup of the TP group.

    The tiny row has 2 kv heads of 64 columns. At TP=4 an ENGINE gives ranks 0 and 1 the same whole
    head; a TRAINER gives every rank its own 32-column block of the ordinary grid, and the head's
    ACTIVATION is put back together by ``Attention.kv_gather`` over the two ranks that share it. The
    module's ``num_kv_heads`` is the activation count on BOTH sides -- what the attention core
    consumes is whole heads either way."""
    cfg, hf, host = tiny
    models = [incumbent_shard.shard(_meta(cfg), _placement(tp, r, side="trainer"), device="cpu", weights=hf) for r in range(tp)]
    plan = models[0].shard_plan
    ref = _params(host)
    k = "lm.layers.3.mixer.k"
    spec = plan[k]
    assert spec.policy == ("split" if tp > 2 else None)
    # the k/v parameter is the ordinary grid: 128 rows over tp ranks, disjoint on every rank
    assert tuple(models[0].lm.layers[3].mixer.k.shape) == (128 // tp, 256)
    for r in range(1, tp):
        assert not torch.equal(dict(models[r].named_parameters())[k], dict(models[0].named_parameters())[k])
    # the ACTIVATION count is still whole heads
    assert models[0].lm.layers[3].mixer.num_kv_heads == max(1, 2 // tp)
    # the blocks the ranks sharing head 0 hold concatenate to the head's rows of the full tensor
    step = max(1, tp // 2)
    got = torch.cat([dict(models[r].named_parameters())[k] for r in range(step)], dim=0)
    assert torch.equal(got, ref[k][: 128 // 2 if tp > 2 else 128 // tp * step])
    # and no parameter anywhere is planned as REPLICATE on a trainer -- shard_meta asserts it too
    assert not [n for n, s in plan.items() if s.policy == "replicate"]
    # kv_gather is installed exactly on the rows that need it
    rows = models[0].shard_report.get("kv_gather_rows", [])
    assert bool(rows) == (tp > 2)
    for layer in models[0].lm.layers:
        if hasattr(layer.mixer, "kv_gather"):
            has = layer.mixer.kv_gather is not identity
            assert has == (layer.ns in rows)


def test_sync_round_trip_is_byte_preserving(tiny):
    cfg, hf, host = tiny
    ref = _params(host)
    tp2 = [incumbent_shard.shard(_meta(cfg), _placement(2, r), device="cpu", weights=hf) for r in range(2)]
    loc = {n: [dict(m.named_parameters())[n].detach() for m in tp2] for n in ref}

    def provider(name, local, spec):  # the collective-free stand-in for the TP-group all-gather
        return P.assemble_full(loc[name], spec, 2)

    # TP=2 -> TP=1: every tensor equals a direct TP=1 load, bytewise
    out = dict(
        S.extract_weights(
            tp2[0], dst_placement_spec=PlacementSpec(1, 1, 1, 8, side="engine", etp=1), full_provider=provider
        )
    )
    assert set(out) == set(ref)
    for n in ref:
        assert (
            out[n].dtype == ref[n].dtype and torch.equal(out[n], ref[n]) and tuple(out[n].shape) == tuple(ref[n].shape)
        ), n
    fresh = incumbent_shard.shard(_meta(cfg), _trivial(), device="cpu")
    loaded = S.load_weights(fresh, out.items())
    assert loaded == set(ref)
    for n, p in fresh.named_parameters():
        assert torch.equal(p.detach(), ref[n]), n
    # TP=2 -> TP=4 rank 3 == the direct TP=4 rank-3 load; metadata matches what is sent
    direct = dict(incumbent_shard.shard(_meta(cfg), _placement(4, 3), device="cpu", weights=hf).named_parameters())
    out4 = dict(
        S.extract_weights(
            tp2[1],
            dst_placement_spec=PlacementSpec(4, 1, 1, 8, side="engine", etp=4),
            dst_rank=3,
            full_provider=provider,
        )
    )
    meta = {
        n: (dt, tuple(shape))
        for n, dt, shape in S.resharded_metadata(
            tp2[1], dst_placement_spec=PlacementSpec(4, 1, 1, 8, side="engine", etp=4), dst_rank=3
        )
    }
    for n in ref:
        assert torch.equal(out4[n], direct[n].detach()), n
        assert meta[n] == (str(direct[n].dtype).split(".")[-1], tuple(direct[n].shape)), n
    # the gather decision is RANK-INDEPENDENT: both source ranks gather exactly the same tensor set for any
    # destination rank (a collective sequence that differs per rank deadlocks the TP group)
    calls = {}
    for r in range(2):
        seen = []
        list(
            S.extract_weights(
                tp2[r],
                dst_placement_spec=PlacementSpec(4, 1, 1, 8, side="engine", etp=4),
                dst_rank=r,
                full_provider=lambda n, l, s: (seen.append(n), provider(n, l, s))[1],
            )
        )
        calls[r] = seen
    assert calls[0] == calls[1] and "lm.layers.3.mixer.k" in calls[0]
    with pytest.raises(P.ShardError, match="matched-TP"):
        list(S.extract_weights(tp2[0], dst_placement_spec=PlacementSpec(2, 1, 1, 8, side="engine", etp=2), dst_rank=1))
    # matched TP: the local tensor itself, no copy, no gather
    same = dict(
        S.extract_weights(
            tp2[1], dst_placement_spec=PlacementSpec(2, 1, 1, 8, side="engine", etp=2), dst_rank=1, full_provider=None
        )
    )
    assert all(
        same[n] is dict(tp2[1].named_parameters())[n].detach()
        or torch.equal(same[n], dict(tp2[1].named_parameters())[n])
        for n in ref
    )
    assert all(same[n].data_ptr() == dict(tp2[1].named_parameters())[n].data_ptr() for n in ref)
    # dtype/shape refusals
    with pytest.raises(P.ShardError, match="byte-preserving"):
        S.load_weights(fresh, [("lm.final_norm.weight", ref["lm.final_norm.weight"].float())], strict=False)
    with pytest.raises(P.ShardError, match="local"):
        S.load_weights(fresh, [("lm.embed.weight", ref["lm.embed.weight"][:8])], strict=False)


def test_tiedecl_owner_emits_once_and_aliases_refuse(tiny):
    cfg, hf, host = tiny
    m = incumbent_shard.shard(_meta(cfg), _trivial(), device="cpu", weights=hf)
    m.cfg = dataclasses.replace(cfg, tied_head=True)
    names = [n for n, _ in S.extract_weights(m, dst_placement_spec=PlacementSpec(1, 1, 1, 8, side="engine", etp=1))]
    assert "lm.embed.weight" in names and "lm.head.weight" not in names and len(names) == len(set(names))
    with pytest.raises(P.ShardError, match="tied alias"):
        S.load_weights(m, [("lm.head.weight", m.lm.head.weight.detach())], strict=False)
    # strict load does not demand the alias
    stream = [(n, t) for n, t in m.named_parameters() if n != "lm.head.weight"]
    assert "lm.head.weight" not in S.load_weights(m, [(n, t.detach()) for n, t in stream])


def test_refusals(tiny):
    cfg, hf, host = tiny
    # EP>1 is implemented, but the EP process group is HOST-owned: shard() never creates one
    with pytest.raises(P.ShardError, match="ep>1 needs Placement.ep.group"):
        incumbent_shard.shard(_meta(cfg), _placement(2, 0, ep=2, dp=2, ep_group=None), device="cpu")
    with pytest.raises(P.ShardError, match="do not divide over ep"):
        incumbent_shard.shard(_meta(cfg), _placement(1, 0, ep=3, dp=3), device="cpu")
    with pytest.raises(P.ShardError):  # 4 q heads do not split 8 ways (q declares no units)
        incumbent_shard.shard(_meta(cfg), _placement(8, 0), device="cpu")
    with pytest.raises(P.ShardError, match="disagrees"):
        incumbent_shard.shard(_meta(cfg), _placement(2, 0, leaves=4), device="cpu")
    m = incumbent_shard.shard(_meta(cfg), _trivial(), device="cpu")
    with pytest.raises(P.ShardError, match="already sharded"):
        incumbent_shard.shard(m, _trivial(), device="cpu")
    # a host binding without the seam is refused by name, never run at TP=1 numerics
    bare = _meta(cfg, reference_table())
    with pytest.raises(P.ShardError, match="seam"):
        incumbent_shard.shard(bare, _placement(2, 0), device="cpu")
    with pytest.raises(P.ShardError, match="not loaded"):
        incumbent_shard.shard(
            _meta(cfg),
            _trivial(),
            device="cpu",
            weights={k: v for k, v in hf.items() if "layers.1." not in k},
        )
    with pytest.raises(P.ShardError, match="needs a model that went through shard"):
        list(S.extract_weights(_meta(cfg), dst_placement_spec=PlacementSpec(1, 1, 1, 8, side="engine", etp=1)))


def test_expert_parallel_plan_and_weights(tiny):
    """EP>1: contiguous global-id ranges, the non-held experts UNREGISTERED (a memory partition, not
    only a load filter -- and the audit-B5 precondition ``overlap_grad_reduce`` needs), the held ones
    bitwise equal to the EP=1 model's, and the EP combine installed."""
    cfg, hf, host = tiny
    i0 = next(i for i, (_, mlp) in enumerate(decoder_rows(cfg)) if mlp.is_moe)
    ns0 = layer_ns(cfg, i0)
    n_exp = decoder_rows(cfg)[i0][1].num_experts
    full = incumbent_shard.shard(_meta(cfg), _trivial(), device="cpu", weights=hf)
    fp = dict(full.named_parameters())
    held_seen: set[int] = set()
    for ep in (2, 4):
        for r in range(ep):
            m = incumbent_shard.shard(_meta(cfg), _placement(1, 0, ep=ep, dp=ep, ep_rank=r), device="cpu", weights=hf)
            lo, hi = n_exp * r // ep, n_exp * (r + 1) // ep
            assert m.shard_report["expert_ranges"][ns0] == [lo, hi]
            for layer in m.lm.layers:
                if hasattr(layer.mlp, "ep_range") and layer.mlp.ep_range is not None:
                    assert layer.mlp.ep_range == (lo, hi)
                    assert layer.mlp.gate_up_view().shape[0] == hi - lo
                    assert layer.mlp.down_view().shape[0] == hi - lo
            live = dict(m.named_parameters())
            for name, spec in m.shard_plan.items():
                eid = P._expert_id(name)
                if eid is None:
                    assert name in live, name
                    continue
                e, _role = eid
                if lo <= e < hi:
                    assert spec.ep_local and torch.equal(live[name], fp[name]), name
                    if ep == 2:
                        held_seen.add(e)
                else:
                    # the PLAN still carries the row (the sync reads it); the MODULE does not
                    assert not spec.ep_local, name
                    assert name not in live, f"{name} is still registered at ep={ep} rank={r}"
            assert m.shard_report["placement"]["ep"] == ep
            assert m.ops["moe.expert_mlp"].pins["ep"] == ep
            assert m.ops["moe.expert_mlp"].pins["combine_wire_dtype"] == "fp32"
    assert held_seen == set(range(n_exp))  # the EP=2 ranks partition the experts exactly


def test_expert_parallel_sync_is_ep_local(tiny):
    """The sync layer keys off ``ep_local``: a rank emits and requires only the experts it holds."""
    cfg, hf, _host = tiny
    spec = PlacementSpec(1, 2, 2, 8, "bf16", side="engine", etp=1)
    src = incumbent_shard.shard(_meta(cfg), _placement(1, 0, ep=2, dp=2, ep_rank=0), device="cpu", weights=hf)
    sent = dict(S.extract_weights(src, dst_placement_spec=spec, dst_rank=0, dst_ep_rank=0))
    assert not any("experts.4." in k or "experts.7." in k for k in sent)
    dst = incumbent_shard.shard(_meta(cfg), _placement(1, 0, ep=2, dp=2, ep_rank=0), device="cpu", weights=None)
    loaded = S.load_weights(dst, sent.items())
    assert loaded == set(sent)
    for n, p in dst.named_parameters():
        if dst.shard_plan[n].ep_local:
            assert torch.equal(p, dict(src.named_parameters())[n]), n


def test_expert_parallel_refuses_etp(tiny):
    """EP>1 with ETP>1 is a 2-D expert grid (a dispatched row must reach every ETP rank holding a
    slice of its expert) and ``Placement`` carries no handle for it -- refused, not guessed.

    The refusal moved INTO ``Placement.__post_init__`` in M4: the grid used to be derived from
    ``tp*dp/ep`` inside ``shard()``, so it could only be refused once a model was being sharded.
    Now such a placement cannot be constructed at all, which is also what stops a host from building
    one and handing it to the sync layer."""
    with pytest.raises(ValueError, match="2-D grid"):
        _placement(2, 1, ep=2, dp=2, ep_rank=1, etp=2)
    assert P.expert_parallel(_placement(2, 1, ep=2, dp=2, ep_rank=1)).etp == 1
    assert P.expert_parallel(_placement(2, 1)).etp == 2


def test_token_shard_partitions_exactly(tiny):
    """The dispatch shard is contiguous, remainder-tolerant and a partition -- which is what lets
    every rank size the restore all-gather analytically, with no collective."""
    for n in (0, 1, 7, 230, 3584):
        for ds in (1, 2, 3, 4, 8):
            ext = [P.token_shard(n, ds, r) for r in range(ds)]
            assert ext[0][0] == 0 and ext[-1][1] == n
            assert all(ext[r][1] == ext[r + 1][0] for r in range(ds - 1))
            assert sum(b - a for a, b in ext) == n
