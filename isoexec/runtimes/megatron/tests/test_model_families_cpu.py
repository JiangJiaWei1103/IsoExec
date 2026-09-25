"""CENSUS (L0, CPU): every model family this build supports builds and runs on THIS host.

The Megatron host takes one model now -- an ``isoexec.nn`` tree a model folder ships -- so "which
checkpoints can the trainer build?" stopped being a question about an ``OpTable`` and became a
question about the folders. Nothing asked it. Every other CPU file here uses the Qwen3.5 fixtures,
and the GPU proofs use one real checkpoint, so a host assumption that happened to hold for Qwen
held for the whole gate while a qualified family quietly stopped building.

That is not hypothetical: ``IsoExecModel`` read ``unified.mtp`` unconditionally, which every
Qwen3.5 tree has and the GLM-4.7-Flash tree does not, and no test went red. This file is the guard.

One case per row of ``models.COMPONENT_FOLDERS``, driven through the SAME two doors production
uses -- ``models.component_folder_for`` for the routing and ``models.build_component_model`` for
the tree -- so a family that is added without a working trainer build fails here rather than in a
run. The tiny synthetic checkpoints are the families' own test fixtures; what is under test is the
HOST, not the arithmetic, which each folder's own parity file owns.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from isoexec.models import COMPONENT_FOLDERS, _folder_for, build_component_model, component_folder_for
from isoexec.models.mimo_7b_experimental.tests._fixtures import TINY_MIMO_HF
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF, TINY_MOE_HF
from isoexec.models.qwen3_6_27b_experimental.tests._fixtures import TINY_27B_HF
from isoexec.models.tests.test_glm4_7_flash import HF as TINY_GLM_HF

from ._weights import hf_weights

H = pytest.importorskip("isoexec.runtimes.megatron.host")  # needs megatron-core
PSP = pytest.importorskip("megatron.core.packed_seq_params")

#: ``{case name: the family's tiny checkpoint config.json}``, one per row of COMPONENT_FOLDERS.
#: Every distinct MIXER, MLP and output-gate this build ships is represented: GDN+GQA hybrid with a
#: mixture (qwen3.5 moe) and dense (qwen3.5 dense), the same dense stack with a swish output gate
#: (qwen3.6 27b), MLA with a mixture (glm4.7-flash), and plain GQA (mimo-7b).
CHECKPOINTS = {
    "qwen3_5_moe": TINY_MOE_HF,
    "qwen3_5_dense": TINY_DENSE_HF,
    "qwen3_6_27b_swish_gate": TINY_27B_HF,
    "glm4_7_flash_mla": TINY_GLM_HF,
    "mimo_7b": TINY_MIMO_HF,
}


@pytest.fixture(scope="module", autouse=True)
def _reference_composition():
    """The non-accelerator arch: this file is about the host admitting each family, not about which
    kernel an arch selects for it."""
    from isoexec.core.arch import NON_ACCELERATOR_ARCH
    from isoexec.ops import _dispatch

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_dispatch, "ARCH", NON_ACCELERATOR_ARCH)
        yield


def _carrier(raw):
    """The carrier ``ModelConfig``, through the folder that IMPORTS this checkpoint."""
    return importlib.import_module(f"isoexec.models.{_folder_for(raw)}").config_from_hf(raw)


def test_every_supported_family_is_covered_by_a_case():
    """A folder added to ``COMPONENT_FOLDERS`` without a case here would leave this census green
    while saying nothing about the family it added."""
    assert {_folder_for(raw) for raw in CHECKPOINTS.values()} == set(COMPONENT_FOLDERS)


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_the_host_builds_and_runs_every_family(name):
    cfg = _carrier(raw := CHECKPOINTS[name])
    stage = H._build_megatron_host_model(
        cfg,
        weights=hf_weights(cfg),
        device="cpu",
        component_model=build_component_model(component_folder_for(raw), raw),
        checks=False,
    )
    assert stage.load_report["loaded"] == len(dict(stage.named_parameters()))

    n = 6
    ids = (torch.arange(n, dtype=torch.long) % cfg.vocab).unsqueeze(0)
    cu = torch.tensor([0, n], dtype=torch.int32)
    packed = PSP.PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=n, max_seqlen_kv=n
    )
    with torch.no_grad():
        logits = stage(ids, packed_seq_params=packed)
    assert logits.shape == (1, n, cfg.vocab) and logits.dtype is torch.float32
    assert torch.isfinite(logits).all(), f"{name}: the stage forward produced non-finite logits"


@pytest.mark.parametrize("name", sorted(CHECKPOINTS))
def test_the_mtp_rows_the_config_declares_are_the_rows_the_tree_holds(name):
    """The assumption that broke. The carrier config and the model folder are two independent
    statements of whether this family has MTP rows, and the stage module registers those rows for
    the checkpoint writer and the optimizer to walk -- so a disagreement is a refusal, and a host
    that read one of them alone would build a stage whose parameters are not the model's."""
    cfg = _carrier(raw := CHECKPOINTS[name])
    tree = build_component_model(component_folder_for(raw), raw)
    assert bool(cfg.mtp) == hasattr(tree, "mtp")


def _head_stage(cfg, tree):
    from isoexec.nn import inventory

    return H.IsoExecModel(
        H.make_transformer_config(cfg, H.HostTopology()),
        tree,
        surface=H.stage_surface(tree, cfg=cfg, inventory=inventory(tree)),
        topo=H.HostTopology(),
        pre_process=True,
        post_process=True,
    )


def test_a_config_and_a_tree_that_disagree_about_mtp_are_refused():
    """...and the refusal is live in BOTH directions, not merely implied by the agreement above.

    An empty ``mtp`` beside a config that declares none is NOT a disagreement: every Qwen3.5 tree
    carries the attribute and a checkpoint may set ``mtp_num_hidden_layers`` to zero. What the two
    have to agree on is whether the head stage HOLDS rows.
    """
    glm_raw, qwen_raw = TINY_GLM_HF, TINY_MOE_HF

    # a tree holding rows the config does not declare
    tree = build_component_model(component_folder_for(glm_raw), glm_raw)
    cfg = _carrier(glm_raw)
    assert not cfg.mtp
    _head_stage(cfg, tree)  # an EMPTY mtp beside a config declaring none is admitted
    tree.mtp = torch.nn.ModuleList([torch.nn.Identity()])  # a row, and no undeclared tensors
    with pytest.raises(H.HostInstallError, match="two different models"):
        _head_stage(cfg, tree)

    # ...and a config declaring rows the head stage does not hold
    tree = build_component_model(component_folder_for(qwen_raw), qwen_raw)
    cfg = _carrier(qwen_raw)
    assert cfg.mtp and len(tree.mtp) > 0
    tree.mtp = torch.nn.ModuleList()
    with pytest.raises(H.HostInstallError, match="two different models"):
        _head_stage(cfg, tree)
