"""The placement transform over a ``Stack``: ``shard()`` and the six steps it performed.

RETIRED. ``runtimes/parallel.py::shard_component`` is the live transform, and its header states the
split this module is the other half of: of the six things ``shard()`` did to a ``Stack`` -- plan
local shapes, derive activation geometry, install the placement's seams, drop what another rank
owns, allocate, load -- the middle three now belong to the components, because each of them is a
fact a component already knows about itself.

WHY IT IS STILL HERE
====================

Because that sentence is a CLAIM, and four files prove it by running both sides:
``runtimes/tests/test_nn_placement_parity_cpu.py`` (``_set_local_dims`` + ``_install_kv_gather``
against ``nn.Attention.apply_placement``), ``test_nn_gdn_placement_parity_cpu.py``,
``test_nn_moe_placement_parity_cpu.py`` (``_set_expert_ranges`` + ``_prune_unheld_experts``), and
``test_nn_shard_component_placement_parity_cpu.py`` (the whole transform, both tiers, one
checkpoint). Delete this and those four stop comparing two derivations and start comparing one to
itself -- which is the one thing a parity proof must never become.

WHAT IT SHARES WITH THE LIVE PATH, AND WHAT IT DOES NOT
=======================================================

The arithmetic both tiers agree on is imported from ``runtimes/parallel.py`` and not copied here:
``shard_plan``/``plan_tensors`` (one ``LocalSpec`` per logical tensor), ``_localize_parameters``,
``load_sharded_weights``, ``_validate_leaf_plan``, and the two packed-fusion attachments. A copy of
any of those would let the two sides drift and the parity proofs go quietly green.

What IS here is what only a ``Stack`` has: an ``OpTable`` to validate a placement against and to
rebind (:func:`validate_placement`, ``table.py``), kind modules whose head counts are divided in
place (:func:`_set_local_dims`), a ``ModuleList`` of rows to cut (:func:`slice_stage`), and a
``cfg`` that is a ``ModelConfig`` rather than a model folder's family config.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn

from isoexec.core.bindings import ALL_GATHER, CP_GATHER, MM, ROW_PARALLEL, TP_COPY, TREE_ALL_REDUCE
from isoexec.core.bindings import OpTable
from isoexec.runtimes.parallel import (
    LocalSpec,
    ShardError,
    StageRows,
    _attach_packed_experts,
    _attach_packed_proj,
    _localize_parameters,
    _validate_leaf_plan,
    colwise_ranges,
    expert_parallel,
    expert_range,
    load_sharded_weights,
    local_state_shape,
    ranges_extent,
    COMBINE,
    COMBINE_TWIN_CLASS,
    combine_twin_members,
    shard_plan,
    stage_names,
)
from isoexec.schema import GDN as GdnSpec
from isoexec.schema import (
    Attn,
    DialectMap,
    ModelConfig,
    Placement,
    layer_ns,
    sub_tensor_table,
)
from isoexec.tests.incumbent import Attention, GDN, MoE, Stack
from isoexec.tests.incumbent.table import sharded_op_table


def _binding_pins(table: OpTable, op_id: str) -> Mapping[str, Any]:
    b = table.get(op_id)
    return dict(b.pins) if b is not None and b.pins else {}


def validate_placement(placement: Placement, table: OpTable) -> dict[str, Any]:
    """Refuse a Placement whose leaf plan disagrees with the composition entry's pins (the host's
    ``collectives.row_parallel`` / ``moe.expert_mlp`` bindings carry ``leaves`` / ``leaf_dtype``),
    or whose TP is not expressible under the plan. Returns the resolved plan facts."""
    g = int(placement.leaves)
    epins = _binding_pins(table, "moe.expert_mlp")
    facts, leaf_problems = _validate_leaf_plan(placement, fc2_leaves=int(epins.get("leaves", g)))
    pins = _binding_pins(table, ROW_PARALLEL)
    problems = []
    if "leaves" in pins and int(pins["leaves"]) != g:
        problems.append(f"leaves: composition pins {pins['leaves']}, Placement carries {g}")
    if "leaf_dtype" in pins and str(pins["leaf_dtype"]) != placement.leaf_dtype:
        problems.append(
            f"leaf_dtype: composition pins {pins['leaf_dtype']!r}, Placement carries {placement.leaf_dtype!r}"
        )
    xp = expert_parallel(placement)
    problems += leaf_problems
    if xp.ep > 1:
        # The 2-D expert grid refusal (ep>1 together with etp>1) now lives in
        # ``Placement.__post_init__``: a Placement that exists cannot express it.
        if placement.ep.group is None:
            problems.append("ep>1 needs Placement.ep.group (shard() never creates groups: host-owned handles)")
        if COMBINE in table:
            # The CLASS, not a restated literal. A k-order fp32 combine is what makes an expert
            # result independent of how experts were placed, and membership of
            # ``COMBINE_TWIN_CLASS`` is precisely that claim, proved by the battery
            # ``core/registry.TWIN_PROOFS`` names for it. The pin comparison that stood here read
            # values no host writes and no impl declares, so both of its refusals were dead.
            impl = table[COMBINE].impl_id
            members = combine_twin_members()
            if impl not in members:
                problems.append(
                    f"moe.combine is bound to {impl!r}, which is not a member of twin class "
                    f"{COMBINE_TWIN_CLASS!r} (members: {sorted(members)}); EP invariance IS that "
                    f"class's claim -- a token's k contributions folded over ascending GLOBAL "
                    f"expert ids in an fp32 accumulator, one narrowing at the end -- and an impl "
                    f"outside it may fold a different order at a different EP layout"
                )
    if problems:
        raise ShardError(
            "shard() refuses a Placement whose reduction plan disagrees with the composition entry (a host "
            "cannot change reduction order without rotating numerical_policy): " + "; ".join(problems)
        )
    return facts


def _set_local_dims(model: Stack, placement: Placement) -> None:
    """Divide the kind modules' head/dim counts per their declared units, in place."""
    from isoexec.tests.incumbent.mla import LatentAttention
    tp, rank = placement.tp.size, placement.tp.rank
    for layer in model.blocks():
        ns = layer.ns
        m = layer.mixer
        if isinstance(m, LatentAttention):
            heads = m.spec.num_q_heads
            if heads % tp:
                raise ShardError(f"{ns}: MLA query heads {heads} must divide TP {tp}")
            m.num_q_heads = heads // tp
        elif isinstance(m, Attention):
            p: Attn = m.spec
            hq = ranges_extent(colwise_ranges(p.num_q_heads, tp, rank))
            # Count complete activation units, including units whose weights are replicated.
            hk_act = ranges_extent(
                colwise_ranges(p.num_kv_heads, tp, rank, units=p.num_kv_heads, below_units="replicate")
            )
            if hq % hk_act != 0:
                raise ShardError(f"{ns}: local q heads {hq} not a multiple of local kv heads {hk_act}")
            m.num_q_heads, m.num_kv_heads = hq, hk_act
        elif isinstance(m, GDN):
            s: GdnSpec = m.spec
            # GDN has no gather seam, so a trainer plan below the granule was already REFUSED in
            # ``shard_plan``; here the replicate arithmetic is simply the head count either side has.
            hk = ranges_extent(
                colwise_ranges(s.num_key_heads, tp, rank, units=s.num_key_heads, below_units="replicate")
            )
            hv = ranges_extent(
                colwise_ranges(s.num_value_heads, tp, rank, units=s.num_value_heads, below_units="replicate")
            )
            if hv % hk != 0:
                raise ShardError(f"{ns}: local value heads {hv} not a multiple of local key heads {hk}")
            m.hk, m.hv = hk, hv
            m.key_dim, m.value_dim = hk * m.dk, hv * m.dv


def _set_expert_ranges(model: Stack, placement: Placement) -> dict[str, list[int]]:
    """Assign each MoE layer the contiguous global expert range owned by this rank."""
    xp = expert_parallel(placement)
    out: dict[str, list[int]] = {}
    for layer in model.blocks():
        mlp = layer.mlp
        if not isinstance(mlp, MoE):
            continue
        if xp.ep == 1:
            mlp.ep_range = None
            continue
        lo, hi = expert_range(mlp.spec.num_experts, xp.ep, xp.ep_rank)
        mlp.ep_range = (lo, hi)
        out[layer.ns] = [lo, hi]
    return out


def slice_stage(model: Stack, stage_rows: StageRows) -> None:
    """Keep only one pipeline stage's modules before sharding the meta model."""
    layers = list(model.lm.layers)
    rows = stage_rows.rows
    if rows.step != 1 or rows.start < 0 or rows.stop > len(layers) or rows.start > rows.stop:
        raise ShardError(f"stage rows [{rows.start}, {rows.stop}) exceed the table ({len(layers)} rows)")
    local = nn.ModuleList()
    for layer in layers[rows.start : rows.stop]:
        local._modules[str(layer.index)] = layer
    model.lm.layers = local
    if not stage_rows.pre:
        model.lm.embed = None
    if not stage_rows.post:
        model.lm.final_norm = None
        model.lm.head = None
        model.mtp = nn.ModuleList()


def _prune_unheld_experts(model: Stack, plan: Mapping[str, LocalSpec]) -> int:
    """Unregister experts owned by other ranks and return the removal count."""
    removed = 0
    for layer in model.blocks():
        mlp = layer.mlp
        if not isinstance(mlp, MoE):
            continue
        for key in list(mlp.experts._modules):
            spec = plan.get(f"{layer.ns}.mlp.experts.{key}.gate")
            if spec is not None and not spec.ep_local:
                del mlp.experts._modules[key]
                removed += 1
    return removed


def _install_kv_gather(model: Stack, placement: Placement) -> list[str]:
    """Install KV-head gathering where the trainer splits heads across TP ranks."""
    tp = placement.tp.size
    if tp == 1 or placement.side != "trainer":
        return []
    from isoexec.ops.collectives.tp_bytes import make_kv_gather

    out: list[str] = []
    for layer in model.blocks():
        m = layer.mixer
        if not isinstance(m, Attention):
            continue
        hk = m.spec.num_kv_heads
        if hk >= tp:
            continue
        m.kv_gather = make_kv_gather(placement, hk)
        out.append(layer.ns)
    return out


def _install_sp_block_seams(model: Stack, placement: Placement) -> list[str]:
    """Install sequence gathering and scattering for blocks with replicated input consumers."""
    if not getattr(placement, "sp", False):
        return []
    from isoexec.tests.incumbent.mla import LatentAttention
    from isoexec.ops.collectives.tp_bytes import make_seq_all_gather_replicated, make_seq_scatter

    out: list[str] = []
    for layer in model.blocks():
        if isinstance(layer.mixer, LatentAttention):
            raise ShardError(f"{layer.ns}: sequence parallelism does not cover MLA rows (unclassified consumers)")
        mlp = layer.mlp
        if hasattr(mlp, "sp_gather") and hasattr(mlp, "sp_scatter"):
            mlp.sp_gather = make_seq_all_gather_replicated(placement)
            mlp.sp_scatter = make_seq_scatter(placement)
            out.append(layer.ns)
    return out


def _refuse_context_parallel_rows(cfg: ModelConfig, placement: Placement) -> None:
    """Reject context-parallel rows whose state or communication has not been qualified."""
    if placement.cp.size == 1:
        return
    problems = []
    for index, (mixer, mlp) in enumerate(cfg.layers):
        if isinstance(mixer, GdnSpec):
            problems.append(f"row {index} is GDN (recurrent state and conv halo cross the CP cut)")
        elif not isinstance(mixer, Attn):
            problems.append(f"row {index} is {type(mixer).__name__} (only attention.core.gqa is wrapped)")
        if int(getattr(mlp, "num_experts", 0) or 0) > 0:
            problems.append(f"row {index} is MoE (expert dispatch under a CP-cut token set is unqualified)")
    if problems:
        raise ShardError(
            f"context parallelism (cp={placement.cp.size}) is admitted for dense softmax-attention models only: "
            + "; ".join(problems[:4])
            + (f"; and {len(problems) - 4} more" if len(problems) > 4 else "")
        )


def shard_meta(model: Stack, placement: Placement, *, stage_rows: StageRows | None = None) -> Stack:
    """Plan local shapes and bind placement-specific operations on the meta model."""
    if not isinstance(model, Stack):
        raise TypeError("shard_meta() takes a Stack built by build_unified_model")
    if getattr(model, "placement", None) is not None:
        raise ShardError("the model is already sharded (the shard transform is applied once, to the meta model)")
    table = model.ops
    facts = validate_placement(placement, table)
    _refuse_context_parallel_rows(model.cfg, placement)
    logical = sub_tensor_table(model.cfg)
    if stage_rows is not None:
        keep = stage_names(model.cfg, stage_rows)
        logical = {n: t for n, t in logical.items() if n in keep}
    plan = shard_plan(model.cfg, placement, logical)
    have = {n for n, _ in model.named_parameters()}
    if have != set(plan):
        missing, extra = sorted(set(plan) - have), sorted(have - set(plan))
        raise ShardError(
            "the model's parameters and the shard plan are not the same set (design 03 section 2.3: one "
            f"LocalSpec per logical tensor of this stage). In the plan but not on the model: {missing[:4]}; "
            f"on the model but not in the plan: {extra[:4]}"
            + ("" if stage_rows is None else f" (stage_rows={stage_rows})")
        )
    held = {n: spec for n, spec in plan.items() if spec.ep_local}
    _prune_unheld_experts(model, plan)
    _localize_parameters(model, held)
    _set_local_dims(model, placement)
    ep_ranges = _set_expert_ranges(model, placement)
    kv_gathers = _install_kv_gather(model, placement)
    sp_blocks = _install_sp_block_seams(model, placement)
    report: dict[str, Any] = {
        "placement": {
            "tp": placement.tp.size,
            "ep": placement.ep.size,
            "dp": placement.dp.size,
            "pp": placement.pp.size,
            "cp": placement.cp.size,
            "side": placement.side,
            "sp": bool(getattr(placement, "sp", False)),
            **facts,
        }
    }
    if sp_blocks:
        report["sp_gathered_moe_rows"] = sp_blocks
    if stage_rows is not None:
        report["stage_rows"] = {
            "rows": [stage_rows.rows.start, stage_rows.rows.stop],
            "pre": stage_rows.pre,
            "post": stage_rows.post,
        }
    if ep_ranges:
        report["expert_ranges"] = ep_ranges
    if kv_gathers:
        report["kv_gather_rows"] = kv_gathers
    new_table = sharded_op_table(table, placement, facts)
    if new_table is not table:
        # Every module re-resolves its op attributes from the new table; head counts are read at
        # call time, so nothing else needs rebuilding.
        model.bind(new_table)
    report["rebound"] = new_table is not table
    if placement.side == "trainer":
        # Reject trainer parameters replicated over only a proper subset of TP ranks.
        replicated = sorted(n for n, s in plan.items() if s.policy == "replicate")
        if replicated:
            raise ShardError(
                f"{len(replicated)} parameter(s) planned as below-units REPLICATE on a trainer, e.g. "
                f"{replicated[:3]}: tp // units ranks would hold the same bytes and each compute a "
                "different partial gradient for them, with no reduction over that subgroup anywhere. "
                "Decision 1 splits instead; this is unreachable by construction and is asserted so."
            )
    got = {n: tuple(p.shape) for n, p in model.named_parameters()}
    if set(got) != set(held):
        raise ShardError("logical parameter names changed under shard_meta()")
    for n, shp in got.items():
        if shp != held[n].local_shape:
            raise ShardError(f"{n}: localized {shp} != planned {held[n].local_shape}")
    model.placement = placement
    model.shard_plan = plan
    model.shard_report = report
    return model


def materialize(model: Stack, device, *, pack_experts_at_allocation: bool = False) -> Stack:
    """SHARDED META MODEL -> real (uninitialized) storage on ``device``. ``shard_meta`` runs first."""
    if getattr(model, "shard_plan", None) is None:
        raise ShardError("materialize() takes a model that went through shard_meta()")
    if pack_experts_at_allocation:
        if model.placement.side != 'engine':
            raise ShardError('direct packed expert allocation is an engine storage policy')
        from isoexec.ops.moe import materialize_meta_experts

        count = materialize_meta_experts(model, device)
        model._apply(lambda tensor: torch.empty_like(tensor, device=device) if tensor.is_meta else tensor)
        model.shard_report['experts_packed_at_allocation'] = count
    else:
        model.to_empty(device=device)
    return model


def load(
    model: Stack,
    weights: str | Mapping[str, torch.Tensor],
    *,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Load this rank's weights into the materialized model and record the load report."""
    plan = getattr(model, "shard_plan", None)
    if plan is None:
        raise ShardError("load() takes a model that went through shard_meta() and materialize()")
    report = load_sharded_weights(model, model.cfg, plan, weights, dialect=dialect, value_transforms=value_transforms)
    report["packed_expert_layers"] = _attach_packed_experts(model)
    report["packed_proj_sites"] = _attach_packed_proj(model)
    model.shard_report.update(report)
    return report


def shard(
    model: Stack,
    placement: Placement,
    *,
    device,
    weights: str | Mapping[str, torch.Tensor] | None = None,
    dialect: DialectMap | None = None,
    value_transforms: Mapping[str, str] | None = None,
    stage_rows: StageRows | None = None,
    pack_experts_at_allocation: bool = False,
) -> Stack:
    """Plan, materialize, and load the model at the requested placement."""
    shard_meta(model, placement, stage_rows=stage_rows)
    materialize(model, device, pack_experts_at_allocation=pack_experts_at_allocation)
    if weights is not None:
        load(model, weights, dialect=dialect, value_transforms=value_transforms)
    else:
        model.shard_report["loaded"] = 0
        model.shard_report["packed_expert_layers"] = _attach_packed_experts(model)
        model.shard_report["packed_proj_sites"] = _attach_packed_proj(model)
    return model


def sharded_state_shapes(model: Stack) -> dict[str, dict[str, tuple[int, ...]]]:
    """``{layer ns: {state name: LOCAL shape}}`` -- each declared ``StateSpec`` divided per this
    rank's units."""
    from isoexec.schema import state_specs

    placement = getattr(model, "placement", None)
    if placement is None:
        raise ShardError("model is not sharded")
    tp, rank = placement.tp.size, placement.tp.rank
    return {ns: {s.name: local_state_shape(s, tp, rank) for s in specs} for ns, specs in state_specs(model.cfg).items()}
