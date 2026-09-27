"""Exercise the Megatron stage adapter over a tiny reference-pinned component model. Check
embedding, row-loop, final-norm and raw-head boundaries; production execution-digest admission
is covered by real-kernel tests.
"""

from __future__ import annotations
from isoexec.ops.table import OpTable as ImplementationTable

import pytest
import torch

from isoexec.schema import sub_tensor_table
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as carrier_import
from isoexec.models.qwen3_5_35b_a3b import Model
from isoexec.models.qwen3_5_35b_a3b.component_config import import_hf

from isoexec.runtimes.megatron.tests._weights import hf_weights

H = pytest.importorskip("isoexec.runtimes.megatron.host")  # needs megatron-core
PSP = pytest.importorskip("megatron.core.packed_seq_params")

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing is the engine's prefill.
LENGTHS = (4, 5)


# This file's subject is the reference composition, and the stage is built once for the whole
# file, so the pin has to outlive a function scope.
from isoexec.ops.tests._arch_pin import _reference_composition_module as _reference_composition  # noqa: F401  (autouse here)


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern.

    ``allclose`` reports ``+0.0`` and ``-0.0`` equal and two identical NaNs unequal, and both are
    differences a changed rounding schedule produces. An equality that cannot see them cannot
    police them.
    """
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.detach().contiguous().view(view)


def _batch(vocab: int):
    gen = torch.Generator().manual_seed(17)
    ids = torch.cat([torch.randint(0, vocab, (n,), generator=gen) for n in LENGTHS]).unsqueeze(0)
    cu = torch.tensor([0, *torch.tensor(LENGTHS).cumsum(0).tolist()], dtype=torch.int32)
    packed = PSP.PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
        max_seqlen_q=max(LENGTHS), max_seqlen_kv=max(LENGTHS),
    )
    return ids, packed


@pytest.fixture(scope="module")
def cfg():
    return carrier_import(TINY_MOE_HF)


@pytest.fixture(scope="module")
def weights(cfg):
    return hf_weights(cfg, seed=4)


@pytest.fixture(scope="module")
def stage(cfg, weights):
    return H._build_megatron_host_model(
        cfg, weights=weights, device="cpu", component_model=Model(import_hf(TINY_MOE_HF)), checks=False, op_table=ImplementationTable(mode='reference')
    )




def test_the_stage_holds_the_folders_own_model_and_resolved_its_ops(stage):
    """No table anywhere: ``nn.place`` resolved every slot on the tree itself."""
    assert type(stage.unified) is Model
    assert not hasattr(stage.unified, "ops")
    assert stage.unified.lm.layers[0].slots.resolved(), "the stage resolved no ops"


def test_the_host_takes_no_operator_table(cfg, weights):
    """``table=`` is gone rather than ignored: a second composition nothing consults is worse than
    an argument that does not exist."""
    from inspect import signature

    assert "table" not in signature(H._build_megatron_host_model).parameters
    with pytest.raises(TypeError, match="table"):
        H._build_megatron_host_model(
            cfg, weights=weights, device="cpu", table={}, component_model=Model(import_hf(TINY_MOE_HF)), op_table=ImplementationTable(mode='reference')
        )


def test_the_stage_surface_has_one_adapter(stage, cfg):
    """:class:`StageSurface` answers all seven places the stage module touches the model, and it is
    built by the one adapter -- there is no second tier for a second one to exist for, which is
    also why the adapter is ``stage_surface`` and not ``component_surface`` any more."""
    assert not hasattr(H, "stack_surface") and not hasattr(H, "component_surface")
    assert callable(H.stage_surface)
    assert stage.surface.cfg is cfg  # the CARRIER config, not the folder's family config
    assert stage.surface.cfg is not stage.unified.cfg
    for call in ("embed_input_ids", "final_norm", "head_output", "log_probs"):
        assert callable(getattr(stage.surface, call)), call


# Pipeline slicing must reject absent rows and propagate sharder errors as host refusals.


@pytest.mark.parametrize("rows", [range(3, 5), range(-1, 2), range(0, 4, 2)])
def test_the_pipeline_cut_refuses_rows_outside_the_tree(rows):
    """The component twin of ``test_stage_names_cpu.test_slice_stage_refuses_rows_outside_the_table``.

    A cut that silently kept fewer rows than it was asked for would give this stage a decoder the
    pipeline schedule does not believe it has, and the first PP send would be the symptom.
    """
    from isoexec.runtimes.parallel import ShardError, StageRows, slice_component_stage

    with pytest.raises(ShardError, match="exceed the tree"):
        slice_component_stage(Model(import_hf(TINY_MOE_HF)), StageRows(rows, True, True))


def test_a_sharder_refusal_reaches_the_caller_as_a_host_refusal(cfg, weights, monkeypatch):
    """One refusal type at this host's door. ``shard_component`` refuses in ``ShardError`` -- the
    cut, the placement validation, the plan/tree disagreement -- and a caller of the host should not
    have to catch two exception types to hear one answer."""
    from isoexec.runtimes import parallel

    def refuse(*_a, **_kw):
        raise parallel.ShardError("the sharder said no")

    monkeypatch.setattr(parallel, "shard_component", refuse)
    with pytest.raises(H.HostInstallError, match="the sharder said no"):
        H._build_megatron_host_model(
            cfg, weights=weights, device="cpu", component_model=Model(import_hf(TINY_MOE_HF)), checks=False, op_table=ImplementationTable(mode='reference')
        )




def test_the_stage_returns_fp32_logits_over_the_packed_batch(stage, cfg):
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        out = stage(ids, packed_seq_params=packed)
    assert out.dtype is torch.float32
    # ``[1, T, V]``: the stage keeps mcore's leading microbatch dimension (pinned to 1 by the
    # ``[s, b, h] <-> [T, h]`` free-view condition), and callers index it off.
    assert out.shape == (1, sum(LENGTHS), cfg.vocab)
    assert torch.isfinite(out).all()


def test_the_layer_loop_and_the_three_surface_calls_each_run(stage, cfg):
    """The head is reached as the raw head GEMM, which is what makes the stage's shape its own: it
    is not the model's ``compute_logits`` (that selects rows, casts to fp32 and trims padding)."""
    ids, packed = _batch(cfg.vocab)
    seq, _T = stage._sequence_context(ids, packed)
    with torch.no_grad():
        embeds = stage.surface.embed_input_ids(seq.input_ids)
        hidden = stage.run_layers(embeds, seq, {})
        normed = stage.surface.final_norm(hidden)
        head = stage.surface.head_output(normed)
    assert embeds.shape == (sum(LENGTHS), cfg.hidden)
    assert hidden.shape == embeds.shape
    assert not torch.equal(bits(hidden), bits(embeds)), "the layer loop was a no-op"
    assert head.shape == (sum(LENGTHS), cfg.vocab)
    assert head.dtype is not torch.float32, "head_output is the raw GEMM dtype, not the trimmed fp32 logits"


def test_the_log_softmax_stage_runs_at_every_temperature(stage, cfg):
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        logits = stage(ids, packed_seq_params=packed)[0]
        targets = torch.randint(0, cfg.vocab, (logits.shape[0],), generator=torch.Generator().manual_seed(5))
        cold = stage.compute_logprobs(logits, targets, 1.0)
        warm = stage.compute_logprobs(logits, targets, 0.7)
    assert cold.shape == targets.shape and torch.isfinite(cold).all()
    assert not torch.equal(bits(cold), bits(warm)), "temperature did not reach the log_softmax"




def test_the_inventory_is_the_checkpoint_vocabulary_row_for_row(stage, cfg, capsys):
    """Compare component inventory with the independent schema vocabulary in order."""
    reference = sub_tensor_table(cfg)
    assert set(stage.table) == set(reference), (
        f"only inventory {sorted(set(stage.table) - set(reference))[:4]}, "
        f"only vocabulary {sorted(set(reference) - set(stage.table))[:4]}"
    )
    differing = [n for n in reference if stage.table[n] != reference[n]]
    with capsys.disabled():
        print(f"\n  inventory rows {len(stage.table)} == sub_tensor_table rows {len(reference)}, "
              f"{len(differing)} differing")
    assert not differing, differing[:5]


def test_every_parameter_the_stage_holds_was_loaded_from_the_checkpoint(stage):
    held = dict(stage.named_parameters())
    assert held and stage.load_report["loaded"] == len(held)
    assert not stage.load_report.get("missing"), stage.load_report.get("missing")
    assert all(torch.isfinite(p).all() for p in held.values())




def test_the_build_attaches_both_fusions(stage, capsys):
    """``ops.mm.packed_proj.attach`` and ``ops.moe.attach`` must take.

    Both fall back to bit-identical unfused code when they do not, so a missed attach is invisible
    to every other case in this file and shows up only as launches.
    """
    report = stage.load_report
    with capsys.disabled():
        print(f"\n  packed_proj sites {report['packed_proj_sites']}, "
              f"packed expert layers {report['packed_expert_layers']}")
    assert report["packed_proj_sites"] > 0
    assert report["packed_expert_layers"] > 0


def test_the_unexecuted_mtp_row_is_not_packed(stage):
    """``nn.place`` never reaches an unexecuted subtree, so the MTP row's projection roles are never
    derived and there is nothing to pack -- one fewer multi-MiB buffer for a row that computes
    nothing. Stated as its own case so it cannot be mistaken for a missed attach above."""
    from isoexec.ops.mm.packed_proj import packed_weight

    mtp = [mod for path, mod in stage.unified.named_modules()
           if path.startswith("mtp.") and hasattr(mod, "packed_proj")]
    assert all(packed_weight(mod) is None for mod in mtp)


def test_the_packed_projection_alias_is_live(stage, cfg):
    """Not just attached: the hook returns a real packed buffer the first forward reads."""
    from isoexec.ops.mm.packed_proj import packed_weight

    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        stage(ids, packed_seq_params=packed)
    packable = [
        mod for _p, mod in stage.unified.named_modules()
        if hasattr(mod, "packed_proj") and len(tuple(getattr(mod, "packed_proj_roles", tuple)())) >= 2
    ]
    assert packable, "no packable projection site on the stage"
    assert any(packed_weight(mod) is not None for mod in packable), (
        "every packable site gave up on packing; the fused projection path never ran"
    )




def test_an_accelerator_build_without_the_installs_is_refused(cfg, weights, monkeypatch):
    """Without it the build succeeds, the checkpoint is resident, the optimizer is built, and
    ``conv.short`` refuses MID-forward -- ``ops/gdn/trainer._refuse_uninstalled_conv``, whose own
    message names ``install_trainer_kernels`` as the verb nobody ran.

    Both halves of the condition are forced here: the accelerator arch (the module fixture pins the
    non-accelerator one for the rest of the file) and an empty install record.
    """
    from isoexec.ops import _dispatch
    from isoexec.runtimes import trainer_installs as eager_host

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setattr(eager_host, "_INSTALLED", {})
    with pytest.raises(H.HostInstallError, match="install_trainer_kernels"):
        H._build_megatron_host_model(
            cfg, weights=weights, device="cpu", component_model=Model(import_hf(TINY_MOE_HF)), checks=False, op_table=ImplementationTable(mode='reference')
        )


def test_the_non_accelerator_arch_owes_no_installs():
    """The reference composition resolves no kernel package, rebinds nothing, and
    ``install_trainer_kernels`` itself refuses on a host with no CUDA -- so it owes nothing. This is
    what lets every case above build."""
    from isoexec.runtimes import trainer_installs as eager_host

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(eager_host, "_INSTALLED", {})
        H.require_trainer_kernel_installs()  # the module fixture has pinned the non-accelerator arch


def test_the_installs_satisfy_the_requirement(monkeypatch):
    """A non-empty install record is what the refusal is looking for, on any arch."""
    from isoexec.ops import _dispatch
    from isoexec.runtimes import trainer_installs as eager_host

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setattr(eager_host, "_INSTALLED", {"env": {}})
    H.require_trainer_kernel_installs()
