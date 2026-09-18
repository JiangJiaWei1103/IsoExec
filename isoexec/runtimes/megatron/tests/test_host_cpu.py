"""CPU tests for the Megatron stage-module host (M6): the config pin table, the qk_layernorm
name-collision lint, the attribute protocol stamped from ShardAxis, replica_id derivation, the
declaration-driven sharded_state_dict (keep_vars identity on meta params), PP slicing through mcore's
free functions, the stage-module ABI surface, and the A26 compat inventory count."""

from __future__ import annotations

import inspect

import pytest
import torch

from isoexec.common import build_unified_model
from isoexec.common.reference import reference_table
from isoexec.common.vocabulary import LogicalTensor, ties_for
from isoexec.models.qwen3_5_35b_a3b import tiny_configs
from isoexec.runtimes.megatron import (
    compat as compat,
)
from isoexec.runtimes.megatron.checkpoint import (
    HostTopology,
    build_sharded_state_dict,
    check_keep_vars_identity,
    param_attributes,
    replica_id,
    stamp_param_attributes,
    tie_roles,
    tp_rank_offsets,
)
from isoexec.schema import (
    ShardAxis,
    TieDecl,
    col,
    decoder_rows,
    expert,
    replicated,
    row,
)

H = pytest.importorskip("isoexec.runtimes.megatron.host")  # needs megatron-core


@pytest.fixture(scope="module")
def tiny():
    return tiny_configs()


def _meta_host(cfg, topo=HostTopology(), **kw):
    unified = build_unified_model(cfg, reference_table())
    tcfg = H.make_transformer_config(cfg, topo)
    return H.IsoExecModel(tcfg, unified, topo=topo, pre_process=True, post_process=True, **kw)


# ---- pin table ---------------------------------------------------------------------------------------


def test_pin_table_materializes_and_is_verified(tiny):
    cfg = tiny["tiny_moe"]
    tcfg = H.make_transformer_config(cfg, HostTopology())
    seen = H.check_pins(tcfg)
    assert seen["qk_layernorm"] is False
    assert seen["defer_embedding_wgrad_compute"] is False
    assert seen["distribute_saved_activations"] is False
    assert seen["sequence_parallel"] is False
    assert seen["variable_seq_lengths"] is True
    assert seen["moe_router_enable_expert_bias"] is False
    assert seen["gradient_accumulation_fusion"] is False
    assert tcfg.bf16 and tcfg.params_dtype is torch.bfloat16 and tcfg.pipeline_dtype is torch.bfloat16
    assert tcfg.num_layers == len(decoder_rows(cfg)) and tcfg.hidden_size == cfg.hidden
    assert tcfg.num_moe_experts == 8 and tcfg.virtual_pipeline_model_parallel_size is None


def test_the_set_is_first_microbatch_predicate_is_pinned_by_construction(tiny):
    """audit A5: fp8 / fp4 / mtp_num_layers / overlap_moe_expert_parallel_comm used to be asserted
    against mcore's DEFAULTS -- the pin held by luck. They are written by the constructor now, so a
    default change in a future mcore raises at ``check_pins`` instead of silently changing the
    schedule (overlap_moe_expert_parallel_comm=True REPLACES the schedule with combined_1f1b) or the
    fp8 autocast. The dataclass field is asserted to be the value the CONSTRUCTOR passed."""
    import dataclasses

    from megatron.core.transformer.transformer_config import TransformerConfig

    written = ("fp8", "fp4", "mtp_num_layers", "overlap_moe_expert_parallel_comm")
    tcfg = H.make_transformer_config(tiny["tiny_moe"], HostTopology())
    seen = H.check_pins(tcfg)
    assert seen["fp8"] is None and seen["fp4"] is None and seen["mtp_num_layers"] is None
    assert seen["overlap_moe_expert_parallel_comm"] is False
    # every one is a real ``init=True`` dataclass field, i.e. the constructor call is not a silent
    # attribute-on-instance write that a __post_init__ could overwrite
    fields = {f.name: f for f in dataclasses.fields(TransformerConfig)}
    for n in written:
        assert n in fields and fields[n].init, n
    # ...and the pin is now stated in the constructor, not only in the table
    src = inspect.getsource(H.make_transformer_config)
    for n in written:
        assert f"{n}=" in src, f"{n} is pinned by mcore's default again"
    for n in ("defer_embedding_wgrad_compute", "distribute_saved_activations"):
        assert f"{n}=False" in src, n
        assert seen[n] is False


def test_schedule_read_config_fields_are_present_on_the_host_config(tiny):
    """audit A5 "plain-attribute reads": mcore's schedules read these with no getattr default, so a
    missing one is an AttributeError frames deep inside mcore rather than a refusal here."""
    tcfg = H.make_transformer_config(tiny["tiny_moe"], HostTopology())
    for name in compat.SCHEDULE_READ_CONFIG_FIELDS:
        assert hasattr(tcfg, name), name
    assert tcfg.hidden_size == tiny["tiny_moe"].hidden
    # ``timers`` is written by the loop (wrap_ddp_and_optimizer sets it to None); the other four are
    # mcore's own defaults and the host writes none of them -- they are read, not pinned.
    assert "timers" in compat.LOOP_WRITTEN_CALLBACKS
    assert not set(compat.SCHEDULE_READ_CONFIG_FIELDS) & set(compat.PINNED_CONFIG_FIELDS) - {"hidden_size"}


def test_overlap_grad_reduce_is_on_at_ep1_and_off_but_allowed_above(tiny):
    """M-9 / audit B5, as amended by M4. At EP=1 overlap_grad_reduce is bitwise-neutral (measured:
    167/167 main_grads bit-identical over two steps) and is the default.

    At EP>1 it was REFUSED, because the model carried zero-extent non-owned expert parameters whose
    backward post-hook never fires, so an overlapped bucket's grad-ready count could never reach its
    golden value. ``shard_meta`` unregisters those parameters now, so the refusal is gone: EP>1
    still DEFAULTS to off (no gate has run an EP>1 step with it on) but an explicit request is
    honoured rather than raised on."""
    assert H.default_ddp_config().overlap_grad_reduce is True
    assert H.default_ddp_config(ep_size=1).overlap_grad_reduce is True
    assert H.default_ddp_config(ep_size=8).overlap_grad_reduce is False
    assert H.default_ddp_config(overlap_grad_reduce=False).overlap_grad_reduce is False
    assert H.default_ddp_config(ep_size=2, overlap_grad_reduce=True).overlap_grad_reduce is True


def test_pin_violation_is_loud(tiny):
    tcfg = H.make_transformer_config(tiny["tiny_dense"], HostTopology())
    tcfg.qk_layernorm = True
    with pytest.raises(H.HostInstallError, match="qk_layernorm"):
        H.check_pins(tcfg)


def test_every_pinned_field_exists_on_installed_transformer_config():
    assert compat.missing_pinned_fields() == []


def test_fp32_carrier_variant_keeps_the_dtype_pins_consistent(tiny):
    tcfg = H.make_transformer_config(tiny["tiny_dense"], HostTopology(), carrier_dtype=torch.float32)
    assert not tcfg.bf16 and tcfg.params_dtype is torch.float32 and tcfg.pipeline_dtype is torch.float32
    H.check_pins(tcfg, carrier_dtype=torch.float32)


# ---- name-collision lint -----------------------------------------------------------------------------------


def test_name_collision_lint():
    H.lint_parameter_names(["lm.layers.3.mixer.q_norm", "lm.layers.3.mixer.k_norm"])
    with pytest.raises(H.HostInstallError):
        H.lint_parameter_names(["decoder.layers.0.self_attention.q_layernorm.weight"])
    with pytest.raises(H.HostInstallError):
        H.lint_parameter_names(["x.k_layernorm"])


def test_unified_model_names_pass_the_lint(tiny):
    for cfg in tiny.values():
        m = _meta_host(cfg)
        H.lint_parameter_names(n for n, _ in m.named_parameters())


# ---- attribute protocol --------------------------------------------------------------------------------------


def _lt(name, kind, dim=None, units=None, stride=1, reduce="none"):
    return LogicalTensor(name, (8, 4), "bf16", ShardAxis(kind, dim=dim, stride=stride, units=units, reduce=reduce))


def test_sequence_parallelism_marks_the_stream_norms_for_the_tp_grad_sum():
    """Under ``Placement.sp`` a replicated norm applied ON the sequence-sharded residual stream sees
    only this rank's tokens, so its gradient is a partial sum and joins the TP SUM in finalize; the
    norms that run AFTER the gather (q/k, the GDN out-norm) keep their own reason, and nothing else
    that is replicated is touched."""
    off, on = HostTopology(tp_size=2), HostTopology(tp_size=2, sp=True)
    for name in ("lm.layers.3.pre_attn_norm.weight", "lm.layers.3.pre_mlp_norm.weight", "lm.final_norm.weight"):
        assert param_attributes(_lt(name, "replicated"), off)["reduce_grad_over_tp"] is False, name
        assert param_attributes(_lt(name, "replicated"), on)["reduce_grad_over_tp"] is True, name
    qn = _lt("lm.layers.0.mixer.q_norm", "replicated", reduce="sum_over_tp")
    assert param_attributes(qn, off)["reduce_grad_over_tp"] is True
    assert param_attributes(qn, on)["reduce_grad_over_tp"] is True
    other = _lt("lm.layers.0.mlp.router.weight", "replicated")
    assert param_attributes(other, on)["reduce_grad_over_tp"] is False  # the MoE block runs on the gathered stream
    assert param_attributes(_lt("w", "col", 0), on)["reduce_grad_over_tp"] is False


def test_attributes_from_shard_axis_follow_mcore_conventions():
    topo = HostTopology()
    colw = param_attributes(_lt("w", "col", 0), topo)
    assert colw == {
        "tensor_model_parallel": True,
        "partition_dim": 0,
        "partition_stride": 1,
        "allreduce": True,
        "shared": False,
        "is_embedding_or_output_parameter": False,
        # per-unit replicated norms are the only replicated tensors whose grads TP-all-reduce
        "reduce_grad_over_tp": False,
        "isoexec_tp_replicated": False,
    }
    roww = param_attributes(_lt("w", "row", 1), topo)
    assert roww["tensor_model_parallel"] and roww["partition_dim"] == 1
    rep = param_attributes(_lt("w", "replicated"), topo)
    assert not rep["tensor_model_parallel"] and rep["partition_dim"] == -1 and rep["partition_stride"] == 1
    # the TP grad SUM is the PARAMETER's declaration (ShardAxis.reduce), not a name suffix
    assert rep["reduce_grad_over_tp"] is False
    summed = param_attributes(_lt("lm.layers.0.mixer.q_norm", "replicated", reduce="sum_over_tp"), topo)
    assert summed["reduce_grad_over_tp"] is True and summed["isoexec_tp_replicated"] is True
    # expert params route to DDP's expert buffers only under EP>1 (mcore's own convention)
    assert param_attributes(_lt("e", "expert"), topo)["allreduce"] is True
    assert param_attributes(_lt("e", "expert"), HostTopology(ep_size=2, ep_rank=1))["allreduce"] is False
    # ... and `allreduce` is therefore NOT the "is this TP-replicated?" bit: at EP=1 it reads True
    # for an expert tensor that ETP=TP has split across the very TP group. `isoexec_tp_replicated`
    # is that bit, and it is False for an expert tensor at EVERY placement.
    assert rep["isoexec_tp_replicated"] is True
    assert param_attributes(_lt("e", "expert"), topo)["isoexec_tp_replicated"] is False
    assert param_attributes(_lt("e", "expert"), HostTopology(ep_size=2, ep_rank=1))["isoexec_tp_replicated"] is False
    emb = param_attributes(_lt("lm.embed.weight", "col", 0), topo, is_embedding_or_output=True)
    assert emb["is_embedding_or_output_parameter"] is True and "shared_embedding" not in emb
    # `shared` is the tie-replica bit and is PP-independent; `shared_embedding` is not (below).
    tied = param_attributes(_lt("lm.head.weight", "col", 0), topo, tie_role="replica")
    assert tied["shared"] is True
    owner = param_attributes(_lt("lm.embed.weight", "col", 0), topo, tie_role="owner")
    assert owner["shared"] is False


# ---- M-2: the two attributes mcore's own stamping rules narrow -------------------------------------------------


def test_shared_embedding_is_stamped_only_at_pp_gt_1(tiny):
    """audit A3 + language_module.py:242-273. ``shared_embedding`` selects a DistOpt bucket
    (distrib_optimizer.py:508 ``_does_param_require_new_bucket``); mcore stamps it ONLY at PP>1,
    on the pp-first owner (:259) and on the head/MTP replica (:273). At PP=1 it returns early
    (:246-250) and stamps nothing. We used to stamp every TieDecl-named tensor at every PP size."""
    pp1 = HostTopology()
    pp2_first = HostTopology(pp_rank=0, pp_size=2)
    pp2_last = HostTopology(pp_rank=1, pp_size=2)
    for role in ("owner", "replica"):
        assert "shared_embedding" not in param_attributes(_lt("lm.embed.weight", "col", 0), pp1, tie_role=role)
    assert param_attributes(_lt("lm.embed.weight", "col", 0), pp2_first, tie_role="owner")["shared_embedding"]
    assert param_attributes(_lt("lm.head.weight", "col", 0), pp2_last, tie_role="replica")["shared_embedding"]
    # an untied tensor is never stamped, at any PP size
    for topo in (pp1, pp2_first, pp2_last):
        assert "shared_embedding" not in param_attributes(_lt("lm.layers.0.mixer.q", "col", 0), topo)


def test_grad_norm_group_is_stamped_on_trained_mtp_rows_only(tiny):
    """audit A3 (``multi_token_prediction.py:1689``): MTP-row parameters carry
    ``grad_norm_group='mtp'`` so the optimizer clips their gradients under their own norm. Frozen
    rows are not stamped -- they have no gradient, and the group would be advertised empty."""
    from isoexec.runtimes.megatron.checkpoint import (
        MTP_GRAD_NORM_GROUP,
    )

    topo = HostTopology()
    trained = param_attributes(_lt("mtp.0.mixer.q", "col", 0), topo, is_trained_mtp=True)
    assert trained["grad_norm_group"] == MTP_GRAD_NORM_GROUP == "mtp"
    assert "grad_norm_group" not in param_attributes(_lt("mtp.0.mixer.q", "col", 0), topo)
    assert "grad_norm_group" not in param_attributes(_lt("lm.layers.0.mixer.q", "col", 0), topo)
    # ...and stamp_param_attributes derives the bit from requires_grad, not from the name alone
    cfg = tiny["tiny_moe"]
    m = _meta_host(cfg)
    params = dict(m.named_parameters())
    mtp_names = [n for n in params if n.startswith("mtp.")]
    assert mtp_names, "the tiny config must carry MTP rows for this test to mean anything"
    for n in mtp_names:
        params[n].requires_grad_(False)
    frozen = stamp_param_attributes(params, m.table, topo, ties=ties_for(cfg))
    assert not any("grad_norm_group" in a for a in frozen.values())
    for n in mtp_names:
        params[n].requires_grad_(True)
    thawed = stamp_param_attributes(params, m.table, topo, ties=ties_for(cfg))
    assert {n for n, a in thawed.items() if a.get("grad_norm_group") == "mtp"} == set(mtp_names)
    assert all(getattr(params[n], "grad_norm_group", None) == "mtp" for n in mtp_names)


def test_grad_norm_group_matches_whichever_megatron_is_installed():
    """VERSION DRIFT (M7-M-2). The Megatron-LM source checkout and the installed wheel both call
    themselves 0.19.0; only the source has ``grad_norm_group``. If the installed mcore has the
    machinery, our value must be one it accepts (``_validate_grad_norm_group`` raises otherwise);
    if it does not, the stamp is inert and this test records that -- so a wheel bump that ADDS the
    machinery with a different vocabulary fails here instead of silently mis-clipping."""
    from megatron.core.optimizer import optimizer as mcore_optimizer

    from isoexec.runtimes.megatron.checkpoint import (
        MTP_GRAD_NORM_GROUP,
    )

    groups = getattr(mcore_optimizer, "SEPARATE_GRAD_NORM_GROUPS", None)
    if groups is None:
        # the pinned wheel: no GRAD_NORM_GROUP_ATTR, no filter, MTP never stamps it
        assert not hasattr(mcore_optimizer, "GRAD_NORM_GROUP_ATTR")
        assert MTP_GRAD_NORM_GROUP == "mtp"  # the source tree's value, kept for the day it lands
    else:
        assert MTP_GRAD_NORM_GROUP in groups
        assert mcore_optimizer.GRAD_NORM_GROUP_ATTR == "grad_norm_group"


def test_stamping_covers_every_parameter_and_refuses_unknown_names(tiny):
    cfg = tiny["tiny_moe"]
    m = _meta_host(cfg)
    params = dict(m.named_parameters())
    attrs = stamp_param_attributes(params, m.table, HostTopology(), ties=ties_for(cfg))
    assert set(attrs) == set(params)
    p = params["lm.layers.0.mixer.q"]
    assert p.tensor_model_parallel is True and p.partition_dim == 0 and p.allreduce is True and p.shared is False
    assert params["lm.embed.weight"].is_embedding_or_output_parameter is True
    assert params["lm.head.weight"].is_embedding_or_output_parameter is True
    assert params["lm.layers.0.mlp.router.weight"].tensor_model_parallel is False
    assert params["lm.layers.0.mixer.o"].partition_dim == 1
    with pytest.raises(KeyError):
        stamp_param_attributes({"not.a.name": torch.nn.Parameter(torch.empty(1))}, m.table, HostTopology())


def test_stage_rows_pp2_tp2_meta_plan(tiny):
    """PP=2 x TP=2, on META: the four (pp_rank, tp_rank) stages plan over THEIR OWN rows.

    The combination the host refused outright until M4 ("shard() plans over the full layer table").
    It does not any more: ``shard_meta`` takes the stage's ``StageRows``, filters the logical table
    by the same rule ``_slice_stage`` applies to the module tree, and ASSERTS the bijection between
    the two -- so a stage that sliced its modules one way and planned another cannot exist.

    Meta only: no storage, no groups, no collectives. What is being checked is the PLAN, and the
    plan is a pure function of (cfg, placement, stage_rows).
    """
    import torch.nn as nn

    from isoexec.common import build_unified_model
    from isoexec.common.bindings import OpBinding
    from isoexec.common.linear import MM, ROW_PARALLEL
    from isoexec.common.vocabulary import sub_tensor_table
    from isoexec.runtimes.parallel import (
        StageRows,
        shard_meta,
    )
    from isoexec.schema import Axis, Placement

    cfg = tiny["tiny_moe"]
    # The reference table plus the four keyword-only SEAMS shard() fills at TP>1 (the reference math
    # ignores every one of them; what is under test here is the PLAN, not the arithmetic). A binding
    # without a seam is refused BY NAME, which is the behaviour ``test_refusals`` pins -- so the
    # seams have to be added here rather than the refusal relaxed.
    _t = reference_table()
    _se, _em, _ls = _t["moe.shared_expert"].fn, _t["moe.expert_mlp"].fn, _t["logprobs.log_softmax"].fn
    table = _t.with_entries(
        {
            "moe.shared_expert": OpBinding(
                lambda x, g, u, d, eg, *, row_parallel=None, tp_copy=None: _se(x, g, u, d, eg), "ref_shared|seam"
            ),
            "moe.expert_mlp": OpBinding(lambda x, r, gu, d, *, n_leaves=8: _em(x, r, gu, d), "ref_experts|seam"),
            "logprobs.log_softmax": OpBinding(lambda lg, tg, T, *, group=None: _ls(lg, tg, T), "ref_lsm|seam"),
            ROW_PARALLEL: OpBinding(_t[MM].fn, "ref_row_parallel", pins={"leaves": 8, "leaf_dtype": "bf16"}),
        }
    )
    _GROUP = object()
    union: set = set()
    for pp_rank in (0, 1):
        for tp_rank in (0, 1):
            topo = HostTopology(tp_rank=tp_rank, tp_size=2, pp_rank=pp_rank, pp_size=2)
            tcfg = H.make_transformer_config(cfg, topo)
            offset, count = H.stage_rows(tcfg, topo)
            pre, post = pp_rank == 0, pp_rank == 1
            u = build_unified_model(cfg, table)
            H._slice_stage(u, offset, count, pre, post)
            # A handle SENTINEL, not None: ``sharded_op_table`` BUILDS the placement's collectives
            # at TP>1 and every one of them refuses a null group by name (shard() never creates
            # groups). Nothing is called on a meta model, so the object only has to exist.
            t, one = Axis(2, tp_rank, _GROUP), Axis(1, 0, None)
            pl = Placement(
                tp=t,
                ep=one,
                dp=one,
                pp=Axis(2, pp_rank, None),
                etp=t,
                cp=one,
                side="trainer",
                leaves=8,
                leaf_dtype="bf16",
            )
            shard_meta(u, pl, stage_rows=StageRows(range(offset, offset + count), pre, post))
            names = {n for n, _ in u.named_parameters()}
            rows = {".".join(n.split(".")[:3]) for n in names if n.startswith("lm.layers.")}
            if pp_rank == 0:
                assert "lm.embed.weight" in names
                assert rows == {"lm.layers.0", "lm.layers.1"}, rows
                assert not [n for n in names if n.startswith(("lm.head", "lm.final_norm", "mtp."))]
            else:
                assert "lm.embed.weight" not in names
                assert rows == {"lm.layers.2", "lm.layers.3"}, rows
                assert {"lm.head.weight", "lm.final_norm.weight"} <= names
                assert any(n.startswith("mtp.") for n in names)
            # every held parameter at its TP-LOCAL shape, per the plan the stage built
            for n, p in u.named_parameters():
                assert tuple(p.shape) == u.shard_plan[n].local_shape, n
            assert u.shard_report["stage_rows"] == {"rows": [offset, offset + count], "pre": pre, "post": post}
            assert u.shard_report["placement"]["pp"] == 2
            union |= set(u.shard_plan)
            # the stage module still constructs (the tied-head refusal is a separate rule)
            m = H.IsoExecModel(tcfg, u, topo=topo, pre_process=pre, post_process=post)
            assert isinstance(m.lm.layers, nn.ModuleList)
    # the two stages' plans PARTITION the full logical table -- nothing is planned twice or dropped
    assert union == set(sub_tensor_table(cfg))


def test_tie_roles():
    roles = tie_roles((TieDecl(logical="lm.embed.weight", aliases=("lm.head.weight",), owner="first"),))
    assert roles == {"lm.embed.weight": "owner", "lm.head.weight": "replica"}
    assert tie_roles(()) == {}
    with pytest.raises(ValueError):
        tie_roles((TieDecl(logical="a", aliases=("b",), owner="c"),))


# ---- replica ids / offsets ---------------------------------------------------------------------------------------


def test_replica_id_convention():
    topo = HostTopology(tp_rank=1, tp_size=2, dp_rank=3, dp_size=4)
    assert replica_id(col(), topo) == (0, 0, 3)
    assert replica_id(row(), topo) == (0, 0, 3)
    assert replica_id(replicated(), topo) == (0, 1, 3)
    assert replica_id(col(), topo, tie_role="replica") == (1, 0, 3)
    assert replica_id(expert(), HostTopology(expt_dp_rank=2)) == (0, 0, 2)


def test_tp_rank_offsets():
    topo = HostTopology(tp_rank=1, tp_size=2)
    assert tp_rank_offsets(col(), topo) == ((0, 1, 2),)
    assert tp_rank_offsets(row(), topo, prepend_axis_num=1) == ((2, 1, 2),)
    assert tp_rank_offsets(replicated(), topo) == ()
    assert tp_rank_offsets(col(units=2), HostTopology(tp_size=2, tp_rank=0)) == ((0, 0, 2),)
    # units < tp: the ENGINE policy replicates the unit over tp//units ranks and has no rank-offset
    # spelling at all; the TRAINER policy splits the dim into tp equal pieces, which IS the ordinary
    # grid, so the ordinary offsets describe it (decision 1).
    with pytest.raises(NotImplementedError):
        tp_rank_offsets(col(units=2), HostTopology(tp_size=4, tp_rank=0))
    with pytest.raises(NotImplementedError):
        tp_rank_offsets(col(units=2), HostTopology(tp_size=4, tp_rank=0), policy="replicate")
    assert tp_rank_offsets(col(units=2), HostTopology(tp_size=4, tp_rank=3), policy="split") == ((0, 3, 4),)


def test_topology_validation():
    with pytest.raises(ValueError):
        HostTopology(tp_rank=2, tp_size=2)


# ---- sharded_state_dict from declarations ------------------------------------------------------------------------


def test_sharded_state_dict_keep_vars_identity_and_metadata(tiny):
    cfg = tiny["tiny_moe"]
    m = _meta_host(cfg)
    params = dict(m.named_parameters())
    sd = m.sharded_state_dict(prefix="")
    assert set(sd) == set(params)
    assert check_keep_vars_identity(sd, params) == len(params)
    st = sd["lm.layers.0.mixer.q"]
    assert st.data is params["lm.layers.0.mixer.q"]
    assert (
        st.replica_id == (0, 0, 0)
        and st.axis_fragmentations == (1, 1)
        and tuple(st.global_shape) == tuple(st.data.shape)
    )
    assert sd["lm.layers.0.mlp.router.weight"].replica_id == (0, 0, 0)
    assert sd["lm.layers.0.mlp.experts.0.gate"].replica_id == (0, 0, 0)
    # prefix + PP-style prepended offsets ride through exactly as mcore modules pass them
    sd2 = build_sharded_state_dict(params, m.table, HostTopology(), prefix="module.", sharded_offsets=((0, 1, 4),))
    st2 = sd2["module.lm.layers.0.mixer.q"]
    assert (
        st2.prepend_axis_num == 1
        and tuple(st2.global_shape) == (4,) + tuple(st.data.shape)
        and st2.global_offset[0] == 1
    )


def test_sharded_state_dict_tp2_offsets(tiny):
    cfg = tiny["tiny_dense"]
    topo = HostTopology(tp_rank=1, tp_size=2)
    m = _meta_host(cfg, topo=topo)
    sd = m.sharded_state_dict()
    q = sd["lm.layers.0.mixer.q"]  # col dim 0 -> fragmented along 0, this rank's chunk
    assert q.axis_fragmentations == (2, 1) and q.global_offset[0] == q.local_shape[0] and q.replica_id == (0, 0, 0)
    o = sd["lm.layers.0.mixer.o"]  # row dim 1
    assert o.axis_fragmentations == (1, 2) and o.replica_id == (0, 0, 0)
    assert sd["lm.final_norm.weight"].replica_id == (0, 1, 0)


# ---- the stage module ABI ---------------------------------------------------------------------------------------


def test_abi_surface(tiny):
    from megatron.core.enums import ModelType
    from megatron.core.transformer.module import MegatronModule
    from megatron.core.transformer.transformer_config import TransformerConfig

    m = _meta_host(tiny["tiny_moe"])
    assert isinstance(m, MegatronModule) and isinstance(m.config, TransformerConfig)
    for attr in compat.ABI_ATTRIBUTES:
        assert hasattr(m, attr), attr
    assert m.model_type is ModelType.encoder_or_decoder
    assert m.pre_process and m.post_process and m.vp_stage is None and m.pg_collection is None
    assert m.share_embeddings_and_output_weights is False and m.shared_embedding_or_output_weight() is None
    for cb in compat.LOOP_WRITTEN_CALLBACKS:
        assert hasattr(m.config, cb), cb
        setattr(m.config, cb, None)  # the loop writes into it
    m.set_input_tensor([None])
    assert m.input_tensor is None
    with pytest.raises(ValueError):
        m.set_input_tensor([torch.zeros(1), torch.zeros(1)])
    # nothing of mcore inside: the registered submodules are OUR stack's
    assert all(type(c).__module__.startswith("isoexec.") or isinstance(c, torch.nn.ModuleList) for c in m.children())


def test_refusals(tiny):
    cfg = tiny["tiny_dense"]
    table = reference_table()
    tcfg = H.make_transformer_config(cfg, HostTopology())
    with pytest.raises(H.HostInstallError, match="A43"):
        H.IsoExecModel(
            tcfg, build_unified_model(cfg, table), topo=HostTopology(), pre_process=True, post_process=True, vp_stage=0
        )
    m = _meta_host(cfg)
    with pytest.raises(NotImplementedError, match="A39"):
        m(torch.zeros(1, 4, dtype=torch.long), labels=torch.zeros(1, 4, dtype=torch.long), packed_seq_params=object())
    with pytest.raises(ValueError, match="packed"):
        m(torch.zeros(1, 4, dtype=torch.long))
    with pytest.raises(ValueError, match="first stage takes \\[1, T\\] packed token ids"):
        m(torch.zeros(2, 4, dtype=torch.long), packed_seq_params=object())


def test_tied_head_across_stages_is_refused(tiny):
    import dataclasses

    cfg = tiny["tiny_dense"]
    tied = dataclasses.replace(cfg, tied_head=True)
    assert ties_for(tied) == (TieDecl(logical="lm.embed.weight", aliases=("lm.head.weight",), owner="first"),)
    table = reference_table()
    unified = build_unified_model(tied, table)
    assert unified.lm.head is None
    tcfg = H.make_transformer_config(tied, HostTopology())
    m = H.IsoExecModel(tcfg, unified, topo=HostTopology(), pre_process=True, post_process=True)
    assert m.share_embeddings_and_output_weights and m.shared_embedding_or_output_weight() is unified.lm.embed.weight
    topo2 = HostTopology(pp_rank=1, pp_size=2)
    with pytest.raises(H.HostInstallError, match="A40"):
        H.IsoExecModel(
            H.make_transformer_config(tied, topo2),
            build_unified_model(tied, table),
            topo=topo2,
            pre_process=False,
            post_process=True,
        )


# ---- PP slicing via mcore's free functions ---------------------------------------------------------------------


def test_stage_rows_pp2(tiny):
    cfg = tiny["tiny_moe"]  # 4 decoder rows
    assert H.stage_rows(H.make_transformer_config(cfg, HostTopology()), HostTopology()) == (0, 4)
    t0, t1 = HostTopology(pp_rank=0, pp_size=2), HostTopology(pp_rank=1, pp_size=2)
    assert H.stage_rows(H.make_transformer_config(cfg, t0), t0) == (0, 2)
    assert H.stage_rows(H.make_transformer_config(cfg, t1), t1) == (2, 2)


def test_stage_slice_keeps_only_local_rows(tiny):
    cfg = tiny["tiny_moe"]
    table = reference_table()
    u = build_unified_model(cfg, table)
    H._slice_stage(u, 2, 2, pre_process=False, post_process=True)
    assert [layer.index for layer in u.lm.layers] == [2, 3]
    assert u.lm.embed is None and u.lm.head is not None and u.lm.final_norm is not None
    names = {n for n, _ in u.named_parameters()}
    assert "lm.embed.weight" not in names and "lm.layers.1.mixer.q" not in names and "lm.layers.3.mixer.q" in names
    u2 = build_unified_model(cfg, table)
    H._slice_stage(u2, 0, 2, pre_process=True, post_process=False)
    assert u2.lm.head is None and u2.lm.final_norm is None and len(u2.mtp) == 0 and u2.lm.embed is not None


def test_a_non_first_stage_takes_the_packed_length_from_cu_seqlens_not_from_the_unpacked_ids(tiny):
    """C1-a03. Behind the first pipeline stage SkyRL hands the model its UNPACKED ``[b, s]`` ids
    (``preprocess_packed_seqs(pre_process=False)`` returns the input untouched: mcore never reads
    ids there), so their width is the padded batch width. The packed length is the cu_seqlens end."""
    import types

    cfg = tiny["tiny_moe"]
    unified = build_unified_model(cfg, reference_table())
    topo = HostTopology(pp_rank=1, pp_size=2)
    H._slice_stage(unified, 2, 2, pre_process=False, post_process=True)
    stage = H.IsoExecModel(H.make_transformer_config(cfg, topo), unified, topo=topo, pre_process=False, post_process=True)
    cu = torch.tensor([0, 20, 36], dtype=torch.int32)
    psp = types.SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=cu, cu_seqlens_q=cu)
    padded_ids = torch.zeros((1, 60), dtype=torch.long)  # the batch width, NOT the 36 packed tokens
    seq, T = stage._sequence_context(padded_ids, psp)
    assert T == 36 and seq.input_ids is None and seq.max_q == 20
    assert seq.cu_seqlens.tolist() == [0, 20, 36]
    # ... and with more than one sample per microbatch those unread ids are [b, s], b > 1.
    seq, T = stage._sequence_context(torch.zeros((2, 60), dtype=torch.long), psp)
    assert T == 36 and seq.input_ids is None

    # The first stage still holds the two to each other: there the ids ARE the packed stream.
    first = _meta_host(cfg)
    with pytest.raises(ValueError, match="cu_seqlens end 36 != packed length 60"):
        first._sequence_context(padded_ids, psp)
    with pytest.raises(ValueError, match="first stage takes \\[1, T\\] packed token ids"):
        first._sequence_context(torch.zeros((2, 18), dtype=torch.long), psp)
    seq, T = first._sequence_context(torch.zeros((1, 36), dtype=torch.long), psp)
    assert T == 36 and seq.input_ids is not None and int(seq.input_ids.numel()) == 36


def test_context_parallel_sequence_context_keeps_global_boundaries_and_local_positions(tiny):
    """CP=2: the model sees this rank's zigzag tokens and the GLOBAL padded boundaries. The token count
    is local, the positions are the global positions of the local tokens, the boundaries (what the
    attention seam calls the unchanged core with) stay global, and the layout is registered on them."""
    import types

    from isoexec.ops.collectives.cp_gather import layout_for
    from isoexec.ops.collectives.cp_layout import local_positions

    cfg = tiny["tiny_dense"]
    cu = torch.tensor([0, 8, 20], dtype=torch.int32)
    psp = types.SimpleNamespace(qkv_format="thd", cu_seqlens_q_padded=cu, cu_seqlens_q=cu)
    for rank in (0, 1):
        stage = _meta_host(cfg)
        stage.unified.placement = types.SimpleNamespace(
            cp=types.SimpleNamespace(size=2, rank=rank, group=object()), sp=False, tp=types.SimpleNamespace(size=1, rank=0)
        )
        seq, T = stage._sequence_context(torch.zeros((1, 10), dtype=torch.long), psp)
        assert T == 10 and seq.cu_seqlens is cu and seq.max_q == 12
        assert seq.positions.tolist() == local_positions([0, 8, 20], 2, rank)
        assert layout_for(cu, 2, rank).local == 10
        with pytest.raises(ValueError, match="over cp=2 is 10 local tokens != packed length 20"):
            stage._sequence_context(torch.zeros((1, 20), dtype=torch.long), psp)


def test_a_context_parallel_rank_is_one_more_checkpoint_replica():
    topo = HostTopology(dp_rank=1, dp_size=2, cp_rank=1, cp_size=2)
    assert topo.replica_rank == 3 and HostTopology(dp_rank=1, dp_size=2).replica_rank == 1
    with pytest.raises(ValueError, match="cp_rank=2 out of range"):
        HostTopology(cp_rank=2, cp_size=2)


# ---- optimizer param groups ---------------------------------------------------------------------------------------


def test_dtype_uniform_param_group_overrides():
    from megatron.core.optimizer import OptimizerConfig

    cfg = OptimizerConfig(
        optimizer="adam", lr=1e-5, bf16=True, params_dtype=torch.bfloat16, use_distributed_optimizer=True
    )
    overrides = H.dtype_uniform_param_group_overrides(cfg)
    fp32 = torch.nn.Parameter(torch.empty(8, 4, dtype=torch.float32))
    bf16 = torch.nn.Parameter(torch.empty(8, 4, dtype=torch.bfloat16))
    hits32 = [k for k in overrides if k.matches(fp32, "lm.layers.0.mlp.router.weight")]
    hits16 = [k for k in overrides if k.matches(bf16, "lm.layers.0.mixer.q")]
    assert len(hits32) == 1 and overrides[hits32[0]] == {"lr_mult": 1.0}  # own group, default hyperparameters
    assert hits16 == []  # bf16 matrices stay in the default group
    assert len(overrides) == 2  # standard no-weight-decay key + the fp32 key


# ---- compat inventory (A26) -------------------------------------------------------------------------------------


def test_compat_inventory_count_within_a26_ceiling():
    assert compat.count_symbols() <= compat.A26_CEILING
    assert compat.count_symbols() == 15


def test_compat_inventory_resolves_on_installed_mcore():
    resolved = compat.resolve_inventory()
    assert set(resolved) == {s.name for s in compat.INVENTORY}
    assert compat.installed_mcore_version() == compat.MCORE_VERSION_VERIFIED


# ---- M7-M-4: sharded_state_dict is a REGULAR GRID on every parameter kind ---------------------------------------


def _grid_shardings(cfg, ranks, *, stage_rows_of=None):
    """Run ``build_sharded_state_dict`` for every rank of a placement grid and return
    ``{checkpoint key: [(rank, ShardedTensor)]}`` plus ``{kind: n keys}``.

    ``ranks`` is a list of ``(tp_size, tp_rank, ep_size, ep_rank, dp_size, dp_rank, expt_dp_rank)``
    mirroring mcore's OWN rank layout (order ``tp-cp-ep-dp-pp``, ``expert_tensor_parallel_size=1``:
    ``tp_rank = r % tp``, ``dp_rank = r // tp``, and for the expert grid ``ep_rank = r % ep``,
    ``expt_dp_rank = r // ep``). Getting that layout wrong is not a detail -- it is what decides
    which ranks are replicas of each other. The
    parameters are FAKE: one empty CPU tensor per ``LocalSpec.local_shape``, which is exactly what
    ``shard()`` would materialize -- the point of the test is the METADATA, and building five real
    models per case would only add mcore's constructor to the blast radius.
    """
    from megatron.core.dist_checkpointing.mapping import apply_factories

    from isoexec.common.vocabulary import (
        sub_tensor_table,
        torch_dtype,
    )
    from isoexec.runtimes.parallel import shard_plan
    from isoexec.schema import Axis, Placement

    table = sub_tensor_table(cfg)
    by_key: dict[str, list] = {}
    kinds: dict[str, set[str]] = {}
    for rank, (tp, tpr, ep, epr, dp, dpr, edpr) in enumerate(ranks):
        etp = tp if ep == 1 else 1
        placement = Placement(
            tp=Axis(tp, tpr, None),
            ep=Axis(ep, epr, None),
            dp=Axis(dp, dpr, None),
            pp=Axis(1, 0, None),
            etp=Axis(etp, tpr if etp > 1 else 0, None),
            cp=Axis(1, 0, None),
            side="trainer",
            leaves=8,
            leaf_dtype="bf16",
        )
        topo = HostTopology.from_placement(placement, expt_dp_rank=edpr)
        plan = shard_plan(cfg, placement, table)
        names = set(table) if stage_rows_of is None else stage_rows_of(rank, set(table))
        params = {
            n: torch.nn.Parameter(
                torch.empty(plan[n].local_shape, dtype=torch_dtype(plan[n].dtype)), requires_grad=False
            )
            for n in table
            if n in names and plan[n].ep_local
        }
        sd = build_sharded_state_dict(params, table, topo, ties=ties_for(cfg), shard_plan=plan)
        for n in params:
            kinds.setdefault("segments" if table[n].shard.segments is not None else table[n].shard.kind, set()).add(n)
        apply_factories(sd)
        for v in sd.values():
            for st in v if isinstance(v, list) else [v]:
                by_key.setdefault(st.key, []).append((rank, st))
    return by_key, {k: len(v) for k, v in kinds.items()}


def _assert_regular_grid(by_key):
    """mcore's OWN integrity check, run without a process group: every shard of a key is on the same
    regular grid (``validation.py:412-450``), ``global_offset % local_shape == 0``
    (``mapping.py:168``), and exactly one MAIN replica writes each chunk."""
    from megatron.core.dist_checkpointing.validation import _validate_sharding_for_key

    for key, shardings in by_key.items():
        for _, st in shardings:
            assert st.has_regular_grid, key
            for off, sh in zip(st.global_offset[st.prepend_axis_num :], st.local_shape):
                assert off % sh == 0, f"{key}: global_offset {off} % local_shape {sh}"
            st.local_chunk_offset_in_global()
        errors = _validate_sharding_for_key(shardings)
        assert not errors, f"{key}: {[str(e) for e in errors]}"


@pytest.mark.parametrize(
    "case,ranks",
    [
        # (tp, tp_rank, ep, ep_rank, dp, dp_rank, expt_dp_rank) per rank, in mcore's rank order
        ("tp2", [(2, r, 1, 0, 1, 0, 0) for r in range(2)]),
        # tp=4 puts the attention kv projections (2 kv heads) BELOW the TP degree: decision 1 splits
        # them into contiguous sub-head slices on a trainer, which is the ordinary grid.
        ("tp4", [(4, r, 1, 0, 1, 0, 0) for r in range(4)]),
        ("tp1ep2", [(1, 0, 2, r, 2, r, 0) for r in range(2)]),
        ("tp1ep4", [(1, 0, 4, r, 4, r, 0) for r in range(4)]),
        # tp x ep, the 2-D grid on 4 ranks: mcore varies `ep` ACROSS the TP group, so TP peers hold
        # DISJOINT experts and the expert-DP replicas are the two dp rows.
        ("tp2ep2", [(2, r % 2, 2, r % 2, 2, r // 2, r // 2) for r in range(4)]),
        ("dp2", [(1, 0, 1, 0, 2, d, d) for d in range(2)]),
    ],
)
def test_sharded_state_dict_is_a_regular_grid_on_every_kind(tiny, case, ranks):
    by_key, kinds = _grid_shardings(tiny["tiny_moe"], ranks)
    _assert_regular_grid(by_key)
    # every parameter kind the tiny MoE declares is actually present in what was checked
    assert set(kinds) == {"col", "row", "replicated", "expert", "segments"}, kinds
    # the expert key carries no expert index and the conv_w key was split into three segment keys
    assert "lm.layers.0.mlp.experts.gate" in by_key and "lm.layers.0.mlp.experts.0.gate" not in by_key
    assert {f"lm.layers.0.mixer.conv_w_seg{i}" for i in range(3)} <= set(by_key)
    assert "lm.layers.0.mixer.conv_w" not in by_key
    assert not any(k.endswith("_extra_state") for k in by_key)


def test_expert_key_and_offsets_follow_mcores_own_expert_idiom(tiny):
    """``moe/experts.py:1274-1298``: the expert index leaves the KEY and becomes a prepended offset
    ``(len(sharded_offsets), global_expert_id, num_global_experts)``; the third replica-id slot is
    the EXPERT data-parallel rank. Owned experts only -- M4 unregisters the rest."""
    from isoexec.common.vocabulary import sub_tensor_table
    from isoexec.runtimes.megatron.checkpoint import (
        expert_checkpoint_key,
        expert_counts,
        expert_rank_offsets,
    )

    assert expert_checkpoint_key("lm.layers.0.mlp.experts.3.gate") == ("lm.layers.0.mlp.experts.gate", 3)
    assert expert_checkpoint_key("lm.layers.0.mlp.shared.gate") is None
    counts = expert_counts(sub_tensor_table(tiny["tiny_moe"]))
    assert counts["lm.layers.0.mlp.experts.gate"] == 8 and counts["mtp.0.layers.mlp.experts.down"] == 8

    # EP>1, ETP=1: whole experts, keyed by the GLOBAL id; the TP group holds the same bytes and is a
    # genuine replica set, so the TP slot carries the rank.
    topo = HostTopology(tp_rank=1, tp_size=2, ep_rank=1, ep_size=2, expt_dp_rank=0)
    key, offs, prep, split = expert_rank_offsets(
        "lm.layers.0.mlp.experts.5.gate", topo, num_global_experts=8, prepend_axis_num=0
    )
    assert (key, offs, prep, split) == ("lm.layers.0.mlp.experts.gate", ((0, 5, 8),), 1, False)
    assert replica_id(expert(), topo, expert_tp_split=split) == (0, 0, 0)

    # EP=1, ETP=TP: the expert is ALSO split along the role's axis -- M4 R11's missing offset. With
    # it the TP slot is 0, because the offsets now carry the split.
    topo = HostTopology(tp_rank=1, tp_size=2, expt_tp_rank=1, expt_tp_size=2, dp_rank=3, dp_size=4, expt_dp_rank=3)
    spec = type("S", (), {"dim": 0})()
    key, offs, prep, split = expert_rank_offsets(
        "lm.layers.0.mlp.experts.5.gate", topo, num_global_experts=8, prepend_axis_num=0, spec=spec
    )
    assert (key, offs, prep, split) == ("lm.layers.0.mlp.experts.gate", ((0, 5, 8), (1, 1, 2)), 1, True)
    assert replica_id(expert(), topo, expert_tp_split=split) == (0, 0, 3)  # the DP rank, not mcore's expert-DP
    with pytest.raises(NotImplementedError):  # no plan -> no role axis to split along
        expert_rank_offsets("lm.layers.0.mlp.experts.5.gate", topo, num_global_experts=8, prepend_axis_num=0)


def test_conv_w_segment_factory_round_trips_through_mcores_merge(tiny):
    """The GDN ``conv_w`` factory: one regular grid per segment on save, ``torch.cat`` on load."""
    from megatron.core.dist_checkpointing.mapping import ShardedTensorFactory

    from isoexec.common.vocabulary import sub_tensor_table
    from isoexec.runtimes.parallel import shard_plan
    from isoexec.schema import Axis, Placement

    cfg = tiny["tiny_moe"]
    table = sub_tensor_table(cfg)
    name = "lm.layers.0.mixer.conv_w"
    full = torch.arange(512 * 4, dtype=torch.bfloat16).reshape(512, 1, 4)
    pieces = {}
    for tp, rank in ((1, 0), (2, 0), (2, 1)):
        placement = Placement(
            tp=Axis(tp, rank, None),
            ep=Axis(1, 0, None),
            dp=Axis(1, 0, None),
            pp=Axis(1, 0, None),
            etp=Axis(tp, rank, None),
            cp=Axis(1, 0, None),
            side="trainer",
            leaves=8,
            leaf_dtype="bf16",
        )
        plan = shard_plan(cfg, placement, table)
        local = plan[name].slice(full)
        sd = build_sharded_state_dict(
            {name: torch.nn.Parameter(local, requires_grad=False)},
            table,
            HostTopology.from_placement(placement),
            shard_plan=plan,
        )
        fac = sd[name]
        assert isinstance(fac, ShardedTensorFactory) and fac.data is sd[name].data
        built = fac.build_fn(fac.key, fac.data, fac.replica_id, None)
        assert [st.key for st in built] == [f"{name}_seg{i}" for i in range(3)]
        # the merge is the inverse of the split, on this rank's own bytes
        assert torch.equal(fac.merge_fn([st.data for st in built]), local)
        pieces[(tp, rank)] = built
    # the TP=2 halves of each segment reassemble into the TP=1 whole -- the reshard the keys promise
    for i in range(3):
        whole = pieces[(1, 0)][i].data
        halves = torch.cat([pieces[(2, 0)][i].data, pieces[(2, 1)][i].data], dim=0)
        assert torch.equal(whole, halves)


def test_the_expert_and_segment_keys_describe_the_SAME_global_tensor_at_every_degree(tiny):
    """The reshard claim the keying exists for: a checkpoint written at EP=2 / TP=2 is the same set
    of global tensors as one written at EP=1 / TP=1, so it loads at the other degree.

    This is the metadata half (key set + global shapes + exactly-once coverage); the byte half is
    the multi-process `gate_megatron --tp 2` / `--ep 2` round trip."""
    cfg = tiny["tiny_moe"]
    grids = {
        "tp1ep1": [(1, 0, 1, 0, 1, 0, 0)],
        "tp2ep1": [(2, r, 1, 0, 1, 0, 0) for r in range(2)],
        "tp1ep2": [(1, 0, 2, r, 2, r, 0) for r in range(2)],
        "tp2ep2": [(2, r % 2, 2, r % 2, 2, r // 2, r // 2) for r in range(4)],
    }
    shapes = {}
    for name, ranks in grids.items():
        by_key, _ = _grid_shardings(cfg, ranks)
        _assert_regular_grid(by_key)
        shapes[name] = {k: tuple(v[0][1].global_shape) for k, v in by_key.items()}
    ref = shapes["tp1ep1"]
    for name, got in shapes.items():
        assert got == ref, {
            k: (ref.get(k), got.get(k)) for k in set(ref) ^ set(got) or set(ref) if ref.get(k) != got.get(k)
        }
    # the expert axis IS the prepended one, and it counts GLOBAL experts at every EP degree
    assert ref["lm.layers.0.mlp.experts.gate"] == (8, 128, 256)
    assert ref["lm.layers.0.mixer.conv_w_seg2"] == (256, 1, 4)


# ---- M7-M-1: the process-group collection ------------------------------------------------------------------------


def test_pg_collection_names_all_exist_on_the_installed_mcore_dataclass():
    """The twelve fields are mcore's, not ours: every name must be a real
    ``ProcessGroupCollection`` field on the INSTALLED wheel, and every consumer line the table
    records must be a field mcore actually reads. A wheel bump that renames one fails here rather
    than routing a reduction onto a default communicator."""
    import dataclasses

    from megatron.core.process_groups_config import ProcessGroupCollection

    fields = {f.name for f in dataclasses.fields(ProcessGroupCollection)}
    assert set(H.PG_COLLECTION_FIELDS) <= fields, sorted(set(H.PG_COLLECTION_FIELDS) - fields)
    assert len(H.PG_COLLECTION_FIELDS) == 12
    # the audit-A2 set (the schedule + finalize) and the DDP/optimizer set, spelled out so a silent
    # deletion is a test failure and not a missing all-reduce
    assert set(H.PG_COLLECTION_FIELDS) == {
        "tp",
        "pp",
        "cp",
        "embd",
        "pos_embd",
        "dp_cp",
        "dp",
        "mp",
        "ep",
        "expt_dp",
        "tp_ep_pp",
        "intra_dist_opt",
    }
    # every field mcore's own `use_mpu_process_groups` can build (it asserts on an unknown name)
    assert set(H.PG_COLLECTION_FIELDS) <= fields


def test_pg_collection_report_is_present_or_none_for_every_field():
    """``mpu_process_groups`` needs a live mesh, so the CPU test asserts the CONTRACT on a
    hand-built collection: present-or-None for all twelve, and a MISSING field refused loudly here
    rather than as an ``AttributeError`` frames deep inside DDP (mcore distinguishes the two --
    ``process_groups_config.py:361-366`` says "Please explicitly set it to None if you don't need
    it")."""
    from megatron.core.process_groups_config import ProcessGroupCollection

    pgc = ProcessGroupCollection(**{name: None for name in H.PG_COLLECTION_FIELDS})
    rep = H.pg_collection_report(pgc)
    assert set(rep) == set(H.PG_COLLECTION_FIELDS) and set(rep.values()) == {None}

    # Newer 0.19 builds default optional dataclass fields to None. Construct a
    # genuinely missing field instead of relying on that upstream default.
    from types import SimpleNamespace

    partial = SimpleNamespace(**{name: None for name in list(H.PG_COLLECTION_FIELDS)[:-1]})
    with pytest.raises(H.HostInstallError) as e:
        H.pg_collection_report(partial)
    assert "intra_dist_opt" in str(e.value)


def test_the_pg_collection_is_threaded_to_both_consumers():
    """``pg_collection`` reaches the stage module AND the DDP/optimizer wrap. Asserted on the
    SIGNATURES plus the worker's call sites, because the failure mode of a dropped argument is
    mcore silently falling back to the ``parallel_state`` globals -- same values today, and no
    error ever."""
    import inspect

    assert "pg_collection" in inspect.signature(H.IsoExecModel.__init__).parameters
    assert "pg_collection" in inspect.signature(H._build_megatron_host_model).parameters
    assert "pg_collection" in inspect.signature(H.wrap_ddp_and_optimizer).parameters


# ---- M7-M-7: the PP lift, and what stays refused -------------------------------------------------------------


def test_a_custom_pipeline_layout_is_refused_not_merely_defaulted(tiny):
    """audit B2. With `pipeline_model_parallel_layout` set, `get_num_layers_to_build`
    (`transformer_block.py:84-87`) IGNORES the `pp_rank` the host passes and delegates to
    `PipelineParallelLayerLayout`, which reads the `parallel_state` globals
    (`pipeline_parallel_layer_layout.py:159-160`) -- so the stage slice would stop being a function
    of `HostTopology`. Pinned to None by construction AND refused on a config from any caller."""
    cfg = tiny["tiny_moe"]
    tcfg = H.make_transformer_config(cfg, HostTopology())
    assert tcfg.pipeline_model_parallel_layout is None
    assert compat.PINNED_CONFIG_FIELDS["pipeline_model_parallel_layout"][0] is None
    assert H.check_pins(tcfg)["pipeline_model_parallel_layout"] is None
    src = inspect.getsource(H.make_transformer_config)
    assert "pipeline_model_parallel_layout=None" in src  # written, not left to mcore's default

    unified = build_unified_model(cfg, reference_table())
    tcfg.pipeline_model_parallel_layout = ["decoder"] * len(decoder_rows(cfg))
    with pytest.raises(H.HostInstallError) as e:
        H.IsoExecModel(tcfg, unified, topo=HostTopology(), pre_process=True, post_process=True)
    assert "pipeline_model_parallel_layout" in str(e.value)


def test_vpp_is_still_refused_on_both_doors(tiny):
    """A43. The PP lift does not lift VPP: an interleaved schedule needs `vp_stage`-aware slicing
    and a second model chunk per rank, neither of which exists here."""
    cfg = tiny["tiny_moe"]
    tcfg = H.make_transformer_config(cfg, HostTopology())
    assert tcfg.virtual_pipeline_model_parallel_size is None
    unified = build_unified_model(cfg, reference_table())
    with pytest.raises(H.HostInstallError):
        H.IsoExecModel(tcfg, unified, topo=HostTopology(), pre_process=True, post_process=True, vp_stage=0)
    assert "vp_stage" in inspect.signature(H._build_megatron_host_model).parameters


class _Ax:
    def __init__(self, size=1, rank=0):
        self.size, self.rank, self.group = size, rank, None


_AXES_2 = {"tp": _Ax(2, 0), "pp": _Ax(), "dp": _Ax(), "ep": _Ax(), "etp": _Ax(2, 0), "cp": _Ax()}


def test_the_host_refuses_a_topology_whose_sequence_parallel_flag_disagrees_with_the_placement():
    """The forward reads ``placement.sp`` and the gradient stamping reads ``topo.sp``; an explicit
    topology that disagrees would shard the stream and silently skip the stream norms' TP SUM (or sum
    complete gradients tp times). The builder states the agreement next to its TP/PP checks."""
    host = inspect.getsource(H._build_megatron_host_model)
    assert 'bool(getattr(placement, "sp", False)) != bool(topo.sp)' in host
    assert host.index("disagrees with HostTopology.sp") < host.index("_slice_stage(")  # before any sharding
    assert HostTopology.from_placement(type("P", (), {"sp": True, **_AXES_2})()).sp is True


def test_the_host_admits_joint_tensor_and_pipeline_parallelism():
    host = inspect.getsource(H._build_megatron_host_model)
    assert "TP>1 together with PP>1" not in host


# ---- M7-M-8: the MTP embedding replica at PP>1 -----------------------------------------------------------------


def test_the_mtp_embedding_replica_is_required_by_mtp_not_by_a_tie(tiny):
    """mcore allocates the head-stage embedding copy whenever `mtp_num_layers > 0`, TIED OR NOT
    (`language_module.py:242-244`: the early return is skipped for
    `share_embeddings_and_output_weights` OR `mtp_num_layers`), because the MTP rows embed their
    shifted tokens with the word embedding and live on the last stage. The tiny checkpoints are
    untied, so a rule keyed on `TieDecl`s alone would allocate nothing."""
    import dataclasses

    cfg = tiny["tiny_moe"]
    assert cfg.mtp is not None and not cfg.tied_head  # untied AND MTP-carrying: the case that matters
    assert H.needs_mtp_embedding_replica(cfg, pp_size=2, pre_process=False)
    assert not H.needs_mtp_embedding_replica(cfg, pp_size=2, pre_process=True)  # the OWNER stage
    assert not H.needs_mtp_embedding_replica(cfg, pp_size=1, pre_process=False)  # mcore returns early
    assert not H.needs_mtp_embedding_replica(dataclasses.replace(cfg, mtp=None), pp_size=2, pre_process=False)


def _pp2_head_stage_with_replica(cfg, table, *, tp: int = 1, tp_rank: int = 0, trainable: bool = False):
    """The PP=2 head stage on meta + the replica installed the way `_build_megatron_host_model` does."""
    from isoexec.runtimes.parallel import (
        StageRows,
        shard_meta,
    )
    from isoexec.schema import Axis, Placement

    topo = HostTopology(tp_rank=tp_rank, tp_size=tp, pp_rank=1, pp_size=2)
    tcfg = H.make_transformer_config(cfg, topo)
    offset, count = H.stage_rows(tcfg, topo)
    u = build_unified_model(cfg, table)
    H._slice_stage(u, offset, count, False, True)
    t, one = Axis(tp, tp_rank, None), Axis(1, 0, None)
    pl = Placement(tp=t, ep=one, dp=one, pp=Axis(2, 1, None), etp=t, cp=one, side="trainer", leaves=8)
    shard_meta(u, pl, stage_rows=StageRows(range(offset, offset + count), False, True))
    w = H.install_mtp_embedding_replica(u, pl, "meta", trainable=trainable)
    u.mtp_embed_replica = {"installed": True, "trainable": trainable, "init_all_reduced": False}
    return topo, tcfg, u, w


def test_the_replica_is_zero_stamped_shared_and_never_the_checkpoint_writer(tiny):
    """Zero-initialized, `shared` + `shared_embedding` (mcore's `language_module.py:271-273`, its
    only `shared = True` site), and `replica_id == (1, 0, dp)` -- which `is_main_replica` rejects,
    so the head stage READS the embedding on load and never writes it."""
    from megatron.core.dist_checkpointing.core import (
        CheckpointingException,  # noqa: F401  (import sanity)
    )
    from megatron.core.dist_checkpointing.mapping import is_main_replica

    from isoexec.common.vocabulary import sub_tensor_table

    cfg = tiny["tiny_moe"]
    table = reference_table()
    topo, tcfg, u, w = _pp2_head_stage_with_replica(cfg, table)
    full = sub_tensor_table(cfg)["lm.embed.weight"].shape
    assert tuple(w.shape) == tuple(full)  # tp=1: the owner's local shape IS the full shape
    assert w.device.type == "meta"  # allocated on the device the caller named
    assert not w.requires_grad  # freeze_mtp: no MTP forward -> no gradient -> not a DDP participant

    m = H.IsoExecModel(tcfg, u, topo=topo, pre_process=False, post_process=True)
    assert m.mtp_embed_replica is not None
    assert m.shared_embedding_or_output_weight() is m.lm.embed.weight  # NOT lm.head.weight
    attrs = param_attributes(
        full_t := sub_tensor_table(cfg)["lm.embed.weight"], topo, tie_role="replica", is_embedding_or_output=True
    )
    assert attrs["shared"] is True and attrs["shared_embedding"] is True
    del full_t
    # ...and via the host's own stamping path, with `extra_replicas`
    stamped = stamp_param_attributes(
        {"lm.embed.weight": w},
        {"lm.embed.weight": sub_tensor_table(cfg)["lm.embed.weight"]},
        topo,
        ties=(),
        extra_replicas=(H.MTP_EMBED_REPLICA,),
    )
    assert stamped["lm.embed.weight"]["shared"] is True
    assert stamped["lm.embed.weight"]["shared_embedding"] is True

    rid = replica_id(sub_tensor_table(cfg)["lm.embed.weight"].shard, topo, tie_role="replica")
    assert rid == (1, 0, 0) and not is_main_replica(rid)
    owner = HostTopology(pp_rank=0, pp_size=2)
    assert is_main_replica(replica_id(sub_tensor_table(cfg)["lm.embed.weight"].shard, owner))


def test_the_replica_matches_the_owners_tp_local_shape(tiny):
    """At TP>1 the replica must be the vocab SHARD its TP peer on the first stage holds, or the
    init all-reduce over the embedding group would not typecheck."""
    from isoexec.common.vocabulary import sub_tensor_table

    cfg = tiny["tiny_moe"]
    v, h = sub_tensor_table(cfg)["lm.embed.weight"].shape
    from isoexec.runtimes.parallel import shard_plan
    from isoexec.schema import Axis, Placement

    # `install_mtp_embedding_replica` reads the OWNER's row out of a plan over the FULL table, so
    # the shape claim is testable without building the TP>1 stage (which needs live group handles).
    for tp_rank in (0, 1):
        t, one = Axis(2, tp_rank, None), Axis(1, 0, None)
        pl = Placement(tp=t, ep=one, dp=one, pp=Axis(2, 1, None), etp=t, cp=one, side="trainer", leaves=8)
        assert shard_plan(cfg, pl)["lm.embed.weight"].local_shape == (v // 2, h)
    _, _, _, w = _pp2_head_stage_with_replica(cfg, reference_table())
    assert tuple(w.shape) == (v, h)  # tp=1: the whole thing


def test_weights_emits_the_embedding_exactly_once_across_the_pp_group(tiny):
    """The section-2.3 exemption: the replica is never weight-synced. `extract_weights` iterates the
    shard PLAN, and the plan on the head stage has no `lm.embed.weight` row at all -- so across the
    PP group the embedding leaves the trainer exactly once, from its owner."""
    from isoexec.runtimes.parallel import (
        StageRows,
        shard_meta,
    )
    from isoexec.schema import Axis, Placement

    cfg = tiny["tiny_moe"]
    table = reference_table()
    emitting = []
    for pp_rank in (0, 1):
        topo = HostTopology(pp_rank=pp_rank, pp_size=2)
        tcfg = H.make_transformer_config(cfg, topo)
        offset, count = H.stage_rows(tcfg, topo)
        pre, post = pp_rank == 0, pp_rank == 1
        u = build_unified_model(cfg, table)
        H._slice_stage(u, offset, count, pre, post)
        one = Axis(1, 0, None)
        pl = Placement(tp=one, ep=one, dp=one, pp=Axis(2, pp_rank, None), etp=one, cp=one, side="trainer", leaves=8)
        shard_meta(u, pl, stage_rows=StageRows(range(offset, offset + count), pre, post))
        if not pre:
            H.install_mtp_embedding_replica(u, pl, "meta", trainable=False)
            # the module is there, so `named_parameters()` HAS it...
            assert "lm.embed.weight" in {n for n, _ in u.named_parameters()}
        # ...but the PLAN, which is what the sync walks, does not
        if H.MTP_EMBED_REPLICA in u.shard_plan:
            emitting.append(pp_rank)
    assert emitting == [0], emitting


def test_the_shard_plan_entry_is_required_where_the_shape_depends_on_it(tiny):
    """`plan_needs` / `plan_entry`: the plan row is READ as a `LocalSpec`, and a name whose shape
    depends on it and has no row is refused. The three shapes are the expert axis at ETP>1, a
    col/row axis with fewer units than TP ranks (decision 1), and a segmented axis with a segment
    below TP; everything else is describable from the declaration alone and admits no plan."""
    from isoexec.runtimes.megatron.checkpoint import (
        plan_entry,
        plan_needs,
    )
    from isoexec.schema import expert as expert_axis

    conv = ShardAxis("col", dim=0, segments=((128, 4), (128, 4), (256, 8)))
    # nothing needed at TP=1 / EP=1
    assert plan_needs(col(), HostTopology()) is None
    assert plan_needs(col(units=4), HostTopology(tp_size=2, tp_rank=0)) is None
    assert plan_needs(conv, HostTopology(tp_size=2, tp_rank=1)) is None
    assert plan_needs(expert_axis(), HostTopology()) is None
    assert plan_needs(replicated(), HostTopology(tp_size=4, tp_rank=3)) is None
    # ...and needed exactly where the shape stops being a function of the declaration
    assert "expert-TP" in plan_needs(expert_axis(), HostTopology(expt_tp_size=2, expt_tp_rank=1))
    assert "below-units" in plan_needs(col(units=2), HostTopology(tp_size=4, tp_rank=0))
    assert "segment" in plan_needs(conv, HostTopology(tp_size=8, tp_rank=0))

    topo = HostTopology(tp_size=4, tp_rank=0)
    assert plan_entry("x", col(), topo, None) is None  # no plan, none needed
    with pytest.raises(ValueError) as e:
        plan_entry("lm.layers.3.mixer.k", col(units=2), topo, None)
    assert "LocalSpec" in str(e.value) and "was not supplied" in str(e.value)
    with pytest.raises(ValueError) as e:
        plan_entry("lm.layers.3.mixer.k", col(units=2), topo, {})
    assert "has no row for it" in str(e.value)

    # the real thing: a plan row IS a LocalSpec, and its `policy` / `dim` are attributes
    from isoexec.runtimes.parallel import (
        LocalSpec,
        shard_plan,
    )
    from isoexec.schema import Axis, Placement

    t = Axis(4, 0, None)
    pl = Placement(
        tp=t,
        ep=Axis(1, 0, None),
        dp=Axis(1, 0, None),
        pp=Axis(1, 0, None),
        etp=t,
        cp=Axis(1, 0, None),
        side="trainer",
        leaves=8,
    )
    plan = shard_plan(tiny["tiny_moe"], pl)
    spec = plan_entry("lm.layers.3.mixer.k", col(units=2), topo, plan)
    assert isinstance(spec, LocalSpec) and spec.policy == "split" and spec.dim == 0


def test_precision_aware_optimizer_supports_steps_but_refuses_unqualified_checkpoint():
    from isoexec.checks import Refusal

    config = H.default_optimizer_config()
    # Exercise our admission boundary without requiring TE's CUDA optimizer in the CPU test venv.
    config.use_precision_aware_optimizer = True
    H.check_optimizer_config(config)
    with pytest.raises(Refusal, match="optimizer.use_precision_aware_optimizer"):
        H.check_optimizer_config(config, checkpoint=True)


def test_cpu_offload_is_supported_for_steps_but_refuses_broken_checkpoint_path():
    from isoexec.checks import Refusal

    config = H.default_optimizer_config(optimizer_cpu_offload=True)
    H.check_optimizer_config(config)
    with pytest.raises(Refusal, match="optimizer.optimizer_cpu_offload"):
        H.check_optimizer_config(config, checkpoint=True)
