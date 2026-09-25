"""PROOF (L0, CPU): the Megatron stage module returns the same BITS from either model tier.

``_build_megatron_host_model(..., component_model=model)`` builds the stage out of an
``isoexec.nn`` model instead of a ``common.Stack``. This file runs the REAL host both ways -- the
same ``TransformerConfig``, the same pipeline cut, the same packed batch, the same checkpoint bytes
-- and compares what came out as INTEGERS.

Why through the host and not through the two models directly: the models are already compared in
``models/qwen3_5_35b_experimental/tests/test_forward_parity_cpu.py``, and that comparison cannot
see the boundary this port actually moved. The stage module embeds its own tokens, runs its own
layer loop, applies the final norm itself and calls the RAW head GEMM -- not the model's
``compute_logits``, which additionally selects rows, casts and trims. A port that reached for the
wrong head call would agree everywhere the model-level proof looks and return a differently shaped
tensor here; one that reached for ``forward`` instead of the layer loop would apply the final norm
twice on the head stage. Both are boundary mistakes, and this is the boundary.

The arch is pinned to the reference for the same reason every other nn parity file pins it: the
tiny geometry has no sm90 kernel at width 32, so on the 8xH100 node this guards, an unpinned run
would compare kernels against plain torch and fail for a reason that is not the subject. The
SHIPPED-geometry, real-kernel arm of this comparison is not a unit test -- it needs a 19 GiB
checkpoint and a GPU -- and is run separately.

``checks=False`` on both arms, and that is not a gap: the reference composition is deliberately
refused by ``checks/execution.py`` (``provider="reference"`` impls have no registry entry), so a
digest taken here would be a digest of a composition no deployment may run. The execution-digest
half of the proof belongs to the kernel arm.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.common.vocabulary import sub_tensor_table, torch_dtype
from isoexec.models.qwen3_5_35b_a3b import weights as incumbent_weights
from isoexec.models.qwen3_5_35b_a3b.config import TINY_MOE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as incumbent_import
from isoexec.models.qwen3_5_35b_experimental import Model, import_hf
from isoexec.ops.reference import reference_table

H = pytest.importorskip("isoexec.runtimes.megatron.host")  # needs megatron-core
PSP = pytest.importorskip("megatron.core.packed_seq_params")

#: Two packed sequences of 4 and 5 tokens -- the trainer's packing IS the engine's prefill.
LENGTHS = (4, 5)


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """Pin the non-accelerator arch: this file's subject is the REFERENCE composition.

    The same pin, for the same reason and through the same seam, as ``isoexec/nn/tests/conftest.py``
    and ``runtimes/tests/conftest.py``. It states which arm of the comparison this is; it does not
    hide the accelerator.

    MODULE scoped, because the two stages are built once for the whole file and ``nn.place`` reads
    the arch while they are built. A function-scoped pin would be undone before the module-scoped
    fixture that needs it ever ran, which is not a pin.
    """
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


def bits(t: torch.Tensor) -> torch.Tensor:
    """The integer view of a tensor's bit pattern.

    ``allclose`` reports ``+0.0`` and ``-0.0`` equal and two identical NaNs unequal, and both are
    differences a changed rounding schedule produces. An equality that cannot see them cannot
    police them.
    """
    view = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[t.dtype]
    return t.detach().contiguous().view(view)


def _hf_weights(cfg, *, seed: int) -> dict:
    """An HF-keyed state dict for this checkpoint: every rename target, packed as the recipes pack it."""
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
            out[hf_key] = torch.cat([p.reshape(groups, -1, p.shape[-1]) for p in parts], 1).reshape(
                -1, parts[0].shape[-1]
            )
        else:
            out[hf_key] = torch.cat(parts, 0)
    return out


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
    return incumbent_import(TINY_MOE_HF)


@pytest.fixture(scope="module")
def weights(cfg):
    return _hf_weights(cfg, seed=4)


def _stack_arm(cfg, weights):
    return H._build_megatron_host_model(
        cfg, weights=weights, device="cpu", table=reference_table(), checks=False
    )


def _component_arm(cfg, weights):
    return H._build_megatron_host_model(
        cfg, weights=weights, device="cpu", component_model=Model(import_hf(TINY_MOE_HF)), checks=False
    )


@pytest.fixture(scope="module")
def arms(cfg, weights):
    return _stack_arm(cfg, weights), _component_arm(cfg, weights)


# ---- the forward --------------------------------------------------------------------------------


def test_the_stage_returns_bit_identical_logits(arms, cfg, capsys):
    stack, component = arms
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        left, right = stack(ids, packed_seq_params=packed), component(ids, packed_seq_params=packed)
    assert left.shape == right.shape, f"{tuple(left.shape)} vs {tuple(right.shape)}"
    assert left.dtype == right.dtype is torch.float32
    lo, ro = bits(left), bits(right)
    with capsys.disabled():
        print(
            f"\n  megatron stage logits {tuple(left.shape)}: {int((lo != ro).sum())}/{left.numel()} "
            f"lanes differ between common.Stack and isoexec.nn"
        )
    assert torch.equal(lo, ro)


def test_the_hidden_stream_is_bit_identical_too(arms, cfg):
    """A head-only agreement would hide a decoder difference: the layer loop is compared on its own."""
    stack, component = arms
    ids, packed = _batch(cfg.vocab)
    outs = []
    for stage in (stack, component):
        seq, _T = stage._sequence_context(ids, packed)
        with torch.no_grad():
            outs.append(stage.run_layers(stage.surface.embed_input_ids(seq.input_ids), seq, {}))
    assert torch.equal(bits(outs[0]), bits(outs[1]))


def test_the_embedding_and_final_norm_stages_agree(arms, cfg):
    """The two surface calls the layer loop does not cover, each on its own."""
    stack, component = arms
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        embeds = [s.surface.embed_input_ids(ids[0]) for s in (stack, component)]
        assert torch.equal(bits(embeds[0]), bits(embeds[1]))
        normed = [s.surface.final_norm(e) for s, e in zip((stack, component), embeds)]
        assert torch.equal(bits(normed[0]), bits(normed[1]))
        heads = [s.surface.head_output(n) for s, n in zip((stack, component), normed)]
        assert torch.equal(bits(heads[0]), bits(heads[1]))


def test_the_log_softmax_stage_agrees(arms, cfg):
    stack, component = arms
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        logits = stack(ids, packed_seq_params=packed)[0]
        targets = torch.randint(0, cfg.vocab, (logits.shape[0],), generator=torch.Generator().manual_seed(5))
        for temperature in (1.0, 0.7):
            left = stack.compute_logprobs(logits, targets, temperature)
            right = component.compute_logprobs(logits, targets, temperature)
            assert torch.equal(bits(left), bits(right)), f"T={temperature}"


# ---- the declarations ---------------------------------------------------------------------------


def test_the_component_inventory_is_the_vocabulary_row_for_row(arms, cfg, capsys):
    """``nn.inventory`` replaces ``sub_tensor_table``; the stage reads it, so it is compared here."""
    _stack, component = arms
    reference = sub_tensor_table(cfg)
    assert set(component.table) == set(reference), (
        f"only inventory {sorted(set(component.table) - set(reference))[:4]}, "
        f"only vocabulary {sorted(set(reference) - set(component.table))[:4]}"
    )
    differing = [n for n in reference if component.table[n] != reference[n]]
    with capsys.disabled():
        print(f"\n  inventory rows {len(component.table)} == sub_tensor_table rows {len(reference)}, "
              f"{len(differing)} differing")
    assert not differing, differing[:5]


def test_both_arms_stamp_the_same_parameter_attributes(arms):
    """What mcore's DDP, clip-grad and distributed optimizer read off every parameter."""
    stack, component = arms
    assert set(stack.param_attributes) == set(component.param_attributes)
    differing = [n for n, a in stack.param_attributes.items() if component.param_attributes[n] != a]
    assert not differing, differing[:5]


def test_both_arms_loaded_the_same_bytes(arms):
    stack, component = arms
    left, right = dict(stack.named_parameters()), dict(component.named_parameters())
    assert set(left) == set(right), sorted(set(left) ^ set(right))[:8]
    differing = [n for n in left if not torch.equal(bits(left[n]), bits(right[n]))]
    assert not differing, f"{len(differing)}/{len(left)} parameters differ: {differing[:5]}"
    assert stack.load_report["loaded"] == component.load_report["loaded"] > 0
    assert stack.load_report["value_transforms"] == component.load_report["value_transforms"]


# ---- the host-installed fusions -----------------------------------------------------------------


def test_the_component_arm_attaches_both_fusions(arms, capsys):
    """``ops.mm.packed_proj.attach`` and ``ops.moe.attach`` must take on the component arm.

    Both fall back to bit-identical unfused code when they do not, so a missed attach is invisible
    to every other case in this file and shows up only as launches.

    The packed-projection counts differ by exactly ONE site and that is correct rather than
    tolerated: the incumbent packs the MTP row's projections too, and neither host executes the MTP
    row. ``nn.place`` never reaches an unexecuted subtree, so its projection roles are never
    derived, so there is nothing to pack -- one fewer multi-MiB buffer for a row that computes
    nothing. The assertion below states exactly that difference, so a second one could not hide
    inside it.
    """
    stack, component = arms
    unexecuted = [
        path for path, mod in stack.unified.named_modules()
        if path.startswith("mtp.") and hasattr(mod, "packed_proj_roles") and len(tuple(mod.packed_proj_roles())) >= 2
    ]
    left, right = stack.load_report, component.load_report
    with capsys.disabled():
        print(f"\n  packed_proj sites: Stack {left['packed_proj_sites']}, nn {right['packed_proj_sites']} "
              f"(unexecuted MTP sites the Stack packs: {len(unexecuted)}); "
              f"packed expert layers: Stack {left['packed_expert_layers']}, nn {right['packed_expert_layers']}")
    assert right["packed_proj_sites"] > 0
    assert right["packed_proj_sites"] == left["packed_proj_sites"] - len(unexecuted)
    assert right["packed_expert_layers"] == left["packed_expert_layers"] > 0


def test_the_packed_projection_alias_is_live_on_the_component_arm(arms, cfg):
    """Not just attached: the hook returns a real packed buffer the first forward reads."""
    from isoexec.ops.mm.packed_proj import packed_weight

    _stack, component = arms
    ids, packed = _batch(cfg.vocab)
    with torch.no_grad():
        component(ids, packed_seq_params=packed)
    packable = [
        mod for _p, mod in component.unified.named_modules()
        if hasattr(mod, "packed_proj") and len(tuple(getattr(mod, "packed_proj_roles", tuple)())) >= 2
    ]
    assert packable, "no packable projection site on the component arm"
    assert any(packed_weight(mod) is not None for mod in packable), (
        "every packable site gave up on packing; the fused projection path never ran"
    )


# ---- the port itself ----------------------------------------------------------------------------


def test_the_two_arms_really_are_two_tiers(arms):
    """A guard on the proof: neither arm is silently the other."""
    from isoexec.common.stack import Stack

    stack, component = arms
    assert type(stack.unified) is Stack
    assert type(component.unified) is Model
    assert hasattr(stack.unified, "ops") and not hasattr(component.unified, "ops")
    assert component.unified.lm.layers[0].slots.resolved(), "the component arm resolved no ops"


def test_a_table_beside_a_component_model_is_refused(cfg, weights):
    """Two compositions named in one call: the OpTable would be ignored, so it refuses instead."""
    with pytest.raises(H.HostInstallError, match="two compositions"):
        H._build_megatron_host_model(
            cfg,
            weights=weights,
            device="cpu",
            table=reference_table(),
            component_model=Model(import_hf(TINY_MOE_HF)),
            checks=False,
        )


# ---- the process-wide kernel installs the component tier owes ------------------------------------


def test_an_accelerator_build_without_the_installs_is_refused(cfg, weights, monkeypatch):
    """The incumbent tier gets this refusal from ``megatron_trainer_op_table``; this is the
    component tier's, which builds no table.

    Without it the build succeeds, the checkpoint is resident, the optimizer is built, and
    ``conv.short`` refuses MID-FORWARD -- ``ops/gdn/trainer._refuse_uninstalled_conv``, whose own
    message names ``install_trainer_kernels`` as the verb nobody ran.

    Both halves of the condition are forced here: the accelerator arch (the module fixture pins the
    non-accelerator one for the rest of the file) and an empty install record.
    """
    from isoexec.ops import _dispatch
    from isoexec.runtimes.eager import host as eager_host

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setattr(eager_host, "_INSTALLED", {})
    with pytest.raises(H.HostInstallError, match="install_trainer_kernels"):
        H._build_megatron_host_model(
            cfg, weights=weights, device="cpu", component_model=Model(import_hf(TINY_MOE_HF)), checks=False
        )


def test_the_non_accelerator_arch_owes_no_installs():
    """The reference composition resolves no kernel package, rebinds nothing, and
    ``install_trainer_kernels`` itself refuses on a host with no CUDA -- so it owes nothing, exactly
    as the incumbent tier's ``table=reference_table()`` owes nothing. This is what lets every arm
    above build."""
    from isoexec.runtimes.eager import host as eager_host

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(eager_host, "_INSTALLED", {})
        H.require_trainer_kernel_installs()  # the module fixture has pinned the non-accelerator arch


def test_the_installs_satisfy_the_requirement(monkeypatch):
    """A non-empty install record is what the refusal is looking for, on any arch."""
    from isoexec.ops import _dispatch
    from isoexec.runtimes.eager import host as eager_host

    monkeypatch.setattr(_dispatch, "ARCH", "sm90")
    monkeypatch.setattr(eager_host, "_INSTALLED", {"env": {}})
    H.require_trainer_kernel_installs()
