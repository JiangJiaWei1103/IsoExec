"""L0 (CPU): the decode CUDA-graph capture surface --- the persistent buffers and the refusals.

M7-S1 part 3. A captured graph records the POINTERS its kernels were given, so the whole correctness
of capture on this host rests on three claims that need no GPU to state and no GPU to break:

1. **The geometry buffers are allocated once and refilled in place.** Two fills of
   :class:`DecodeCaptureBuffers` must leave the storage at the same address and the values equal to
   what the eager per-step build (``page_table_for`` / ``cu_seqlens_for`` / ``seq_lens.to(int32)``)
   would have produced. Equal VALUES is what makes capture-on bitwise; the same ADDRESS is what makes
   a replay read this step's geometry rather than the capture step's.
2. **``cu_q`` is never refilled.** A decode step is one query token per request, so its offsets are
   ``arange(B + 1)`` at every step of a given batch size. The buffer is filled at allocation; if a
   fill ever touched it, a captured graph and an eager step could disagree about a tensor nobody
   thought was dynamic.
3. **The refusals name values, not defaults.** SGLang's prefill graph default on CUDA is
   ``breakable``, so ``disable_cuda_graph=False`` alone turns on a capture posture this host has no
   evidence for. Every admitted value is stated, and the probes below flip each one.

Nothing here imports sglang.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang import install as sgl_install
from isoexec.runtimes.sglang.bindings import (
    BindingError,
    DecodeCaptureBuffers,
    cu_seqlens_for,
    page_table_for,
    sequence_context,
    step_facts,
)
from isoexec.schema import PlacementSpec, RunConfig

MAX_PAGES = 64


def _fb(mode="DECODE", seq_lens=(7, 11, 3), slots=(2, 0, 5), lens=None):
    """A namespace shaped like SGLang's ``ForwardBatch`` for the fields ``step_facts`` reads."""
    B = len(seq_lens)
    T = B if mode == "DECODE" else sum(lens)
    return SimpleNamespace(
        forward_mode=SimpleNamespace(name=mode),
        batch_size=B,
        input_ids=torch.arange(T),
        req_pool_indices=torch.tensor(slots, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        out_cache_loc=torch.arange(T),
        positions=torch.arange(T, dtype=torch.int64),
        extend_seq_lens_cpu=None if mode == "DECODE" else list(lens),
        extend_prefix_lens_cpu=None if mode == "DECODE" else [0] * B,
    )


def _req_to_token(rows=8, width=MAX_PAGES):
    return torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)


def _buffers(max_bs=4, page_size=1):
    return DecodeCaptureBuffers(max_bs=max_bs, max_pages=MAX_PAGES, page_size=page_size, device=torch.device("cpu"))


# ------------------------------------------------------------------------------------------------------
# the buffers
# ------------------------------------------------------------------------------------------------------


def test_allocation_names_dtype_device_and_the_static_bound():
    b = _buffers()
    assert b.page_table.shape == (4, MAX_PAGES) and b.page_table.dtype == torch.int32
    assert b.cu_q.shape == (5,) and b.cu_q.dtype == torch.int32
    assert b.seqused_k.shape == (4,) and b.seqused_k.dtype == torch.int32
    assert b.max_seqlen_k == MAX_PAGES  # page_size 1
    assert DecodeCaptureBuffers(max_bs=4, max_pages=8, page_size=16, device=torch.device("cpu")).max_seqlen_k == 128
    assert b.bytes() == sum(t.numel() * t.element_size() for t in (b.page_table, b.cu_q, b.seqused_k))


def test_capture_buffers_are_exported_by_the_owning_model():
    wrapper = torch.nn.Module()
    wrapper.capture_buffers = _buffers()
    exported = dict(wrapper.named_buffers())
    assert set(exported) == {f"capture_buffers.{n}" for n in ("page_table", "cu_q", "seqused_k")}
    assert exported["capture_buffers.page_table"] is wrapper.capture_buffers.page_table
    assert not wrapper.state_dict(), "capture geometry is runtime state, not checkpoint state"


def test_a_degenerate_geometry_is_refused_rather_than_allocated():
    for kw in ({"max_bs": 0}, {"max_pages": 0}, {"page_size": 0}):
        with pytest.raises(BindingError):
            DecodeCaptureBuffers(
                **{"max_bs": 4, "max_pages": 8, "page_size": 1, **kw},
                device=torch.device("cpu"),
            )


def test_fill_reproduces_the_eager_geometry_exactly():
    """The claim that makes capture-on bitwise: same values as the per-step build it replaces."""
    b, r2t = _buffers(), _req_to_token()
    facts = step_facts(_fb())
    b.fill(facts, r2t)
    pt, cu, sk = b.views(facts.batch_size)
    want_pt = page_table_for(r2t, facts.req_pool_indices, facts.max_seq_len, 1)
    n = want_pt.shape[1]
    assert torch.equal(pt[:, :n], want_pt)
    assert torch.equal(cu, cu_seqlens_for(facts, torch.device("cpu")))
    assert torch.equal(sk, facts.seq_lens.to(torch.int32))


def test_the_addresses_survive_a_refill_and_the_values_follow_the_step():
    """A captured kernel holds these pointers; a refill that reallocated would replay stale geometry."""
    b, r2t = _buffers(), _req_to_token()
    ptrs = (b.page_table.data_ptr(), b.cu_q.data_ptr(), b.seqused_k.data_ptr())
    b.fill(step_facts(_fb(seq_lens=(7, 11, 3))), r2t)
    first = b.page_table.clone()
    facts2 = step_facts(_fb(seq_lens=(8, 12, 4), slots=(1, 3, 6)))
    b.fill(facts2, r2t)
    assert (b.page_table.data_ptr(), b.cu_q.data_ptr(), b.seqused_k.data_ptr()) == ptrs
    assert not torch.equal(b.page_table, first), "the refill must move the values, not only the pointers"
    n = (facts2.max_seq_len + 0) // 1
    assert torch.equal(b.page_table[:3, :n], page_table_for(r2t, facts2.req_pool_indices, facts2.max_seq_len, 1))
    assert torch.equal(b.seqused_k[:3], facts2.seq_lens.to(torch.int32))


def test_cu_q_is_a_constant_and_no_fill_touches_it():
    b, r2t = _buffers(), _req_to_token()
    before = b.cu_q.clone()
    assert torch.equal(before, torch.arange(0, 5, dtype=torch.int32))
    b.fill(step_facts(_fb()), r2t)
    b.fill(step_facts(_fb(seq_lens=(1, 1, 1))), r2t)
    assert torch.equal(b.cu_q, before), "cu_q is arange(bs+1) for EVERY decode step; a fill must not rewrite it"
    assert b.fills == 2


def test_the_columns_past_this_step_are_left_alone_and_never_read():
    """Only ``ceil(seqused_k / page_size)`` entries of a row are read, so the tail may be stale."""
    b, r2t = _buffers(), _req_to_token()
    b.page_table.fill_(-7)
    facts = step_facts(_fb(seq_lens=(5, 5, 5)))
    b.fill(facts, r2t)
    assert (b.page_table[:3, 5:] == -7).all(), "the fill must be narrowed to this step's page count"
    assert (b.page_table[:3, :5] != -7).all()


def test_fill_refuses_an_extend_step_an_oversized_batch_and_an_oversized_sequence():
    b, r2t = _buffers(max_bs=2), _req_to_token()
    with pytest.raises(BindingError, match="'extend' step"):
        b.fill(step_facts(_fb(mode="EXTEND", seq_lens=(3, 4), slots=(0, 1), lens=(3, 4))), r2t)
    with pytest.raises(BindingError, match="exceeds the captured maximum"):
        b.fill(step_facts(_fb(seq_lens=(1, 2, 3))), r2t)
    tall = DecodeCaptureBuffers(max_bs=2, max_pages=4, page_size=1, device=torch.device("cpu"))
    with pytest.raises(BindingError, match="past its context length"):
        tall.fill(step_facts(_fb(seq_lens=(9, 2), slots=(0, 1))), r2t)


def test_page_size_gt_1_samples_the_same_page_ids_as_the_eager_builder():
    b = DecodeCaptureBuffers(max_bs=4, max_pages=MAX_PAGES, page_size=4, device=torch.device("cpu"))
    r2t = _req_to_token(width=MAX_PAGES * 4)
    facts = step_facts(_fb(seq_lens=(9, 17, 5)))
    b.fill(facts, r2t)
    want = page_table_for(r2t, facts.req_pool_indices, facts.max_seq_len, 4)
    assert torch.equal(b.page_table[:3, : want.shape[1]], want)


def test_describe_is_the_capture_census_material():
    b = _buffers()
    d = b.describe()
    assert d["max_bs"] == 4 and d["max_pages"] == MAX_PAGES and d["page_size"] == 1
    assert d["max_seqlen_k"] == MAX_PAGES and d["fills"] == 0 and d["bytes"] > 0


# ------------------------------------------------------------------------------------------------------
# the model's SequenceContext reads the same offsets
# ------------------------------------------------------------------------------------------------------


def test_sequence_context_accepts_the_persistent_offsets_and_they_are_the_same_numbers():
    b, r2t = _buffers(), _req_to_token()
    facts = step_facts(_fb())
    b.fill(facts, r2t)
    cu = b.views(facts.batch_size)[1]
    seq = sequence_context(facts, facts.positions, cu)
    assert seq.cu_seqlens is cu, "the supplied tensor must be the one carried, not a copy"
    assert torch.equal(seq.cu_seqlens, sequence_context(facts, facts.positions).cu_seqlens)


def test_sequence_context_refuses_offsets_that_do_not_fit_this_step():
    facts = step_facts(_fb())
    with pytest.raises(BindingError, match="cu_seqlens"):
        sequence_context(facts, facts.positions, torch.zeros(9, dtype=torch.int32))
    with pytest.raises(BindingError, match="cu_seqlens"):
        sequence_context(facts, facts.positions, torch.zeros(4, dtype=torch.int64))


# ------------------------------------------------------------------------------------------------------
# the refusals
# ------------------------------------------------------------------------------------------------------


def _sa(**over):
    """A namespace with every ``ServerArgs`` field ``install_refusals`` reads, in the admitted posture."""
    base = dict(
        enable_deterministic_inference=True,
        rl_on_policy_target=None,
        attention_backend="isoexec",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        sampling_backend="pytorch",
        bf16_gemm_backend="torch",
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        enable_hierarchical_cache=False,
        max_running_requests=8,
        enable_lora=False,
        lora_paths=None,
        speculative_algorithm=None,
        enable_custom_logit_processor=False,
        grammar_backend=None,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        enable_dp_attention=False,
        enable_two_batch_overlap=False,
        moe_a2a_backend="none",
        dtype="bfloat16",
        kv_cache_dtype="auto",
        quantization=None,
        disable_cuda_graph=True,
        enable_torch_compile=False,
        disable_cuda_graph_padding=True,
        cuda_graph_backend_prefill=None,
        cuda_graph_backend_decode=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def _rc(capture_regime="none"):
    return RunConfig(
        profile_variant=sgl_install.PROFILE_VARIANT,
        precision_variant="bf16_cublaslt",
        host=sgl_install.HOST,
        placement=PlacementSpec(tp=1, ep=1, dp=1, leaves=1, leaf_dtype="bf16", side="engine", etp=1),
        backward_tier="none",
        capture_regime=capture_regime,
    )


def _capturing_sa(**over):
    posture = {
        "disable_cuda_graph": False,
        "cuda_graph_backend_decode": sgl_install.CAPTURE_DECODE_BACKEND,
        "cuda_graph_backend_prefill": sgl_install.CAPTURE_PREFILL_BACKEND,
    }
    posture.update(over)
    return _sa(**posture)


def _attention_only_cfg():
    """A canonical ``ModelConfig`` with NO GDN rows -- the one capture is admitted for."""
    import dataclasses

    from isoexec.models.qwen3_5_35b_a3b import tiny_configs
    from isoexec.models.qwen3_5_35b_a3b.profile import (
        decoder_rows,
    )

    cfg = tiny_configs()["tiny_moe"]
    attn = next(m for m, _ in decoder_rows(cfg) if type(m).__name__ == "Attn")
    return dataclasses.replace(cfg, layers=tuple((attn, mlp) for _, mlp in cfg.layers))


def _hybrid_cfg():
    from isoexec.models.qwen3_5_35b_a3b import tiny_configs

    return tiny_configs()["tiny_moe"]


def test_capture_off_is_admitted_and_capture_on_with_the_pinned_posture_is_admitted():
    attn = _attention_only_cfg()
    assert sgl_install.install_refusals(_sa(), _rc("none"), attn) == []
    assert sgl_install.install_refusals(_capturing_sa(), _rc("full"), attn) == []


def test_the_capture_regime_must_agree_with_the_deployment_on_both_sides():
    attn = _attention_only_cfg()
    assert any("disagrees" in r for r in sgl_install.install_refusals(_capturing_sa(), _rc("none"), attn))
    assert any("disagrees" in r for r in sgl_install.install_refusals(_sa(), _rc("full"), attn))
    assert any("piecewise" in r for r in sgl_install.install_refusals(_sa(), _rc("piecewise"), attn))


def test_turning_capture_on_without_pinning_the_per_phase_backends_is_refused():
    """SGLang's prefill default on CUDA is 'breakable': the boolean alone is not a posture."""
    got = sgl_install.install_refusals(_sa(disable_cuda_graph=False), _rc("full"), _attention_only_cfg())
    assert any("cuda_graph_backend_decode" in r for r in got)
    assert any("cuda_graph_backend_prefill" in r for r in got)


@pytest.mark.parametrize("backend", ["breakable", "tc_piecewise", "disabled"])
def test_only_full_decode_graphs_are_admitted(backend):
    got = sgl_install.install_refusals(
        _capturing_sa(cuda_graph_backend_decode=backend), _rc("full"), _attention_only_cfg()
    )
    assert any("cuda_graph_backend_decode" in r for r in got), backend


@pytest.mark.parametrize("backend", ["breakable", "full", "tc_piecewise"])
def test_any_prefill_graph_capture_is_refused(backend):
    got = sgl_install.install_refusals(
        _capturing_sa(cuda_graph_backend_prefill=backend), _rc("full"), _attention_only_cfg()
    )
    assert any("cuda_graph_backend_prefill" in r or "piecewise" in r for r in got), backend


def test_the_metadata_glue_graph_env_is_refused_only_while_capturing():
    env = {sgl_install.METADATA_GLUE_ENV: "1"}
    attn = _attention_only_cfg()
    got = sgl_install.install_refusals(_capturing_sa(), _rc("full"), attn, environ=env)
    assert any(sgl_install.METADATA_GLUE_ENV in r for r in got)
    assert sgl_install.install_refusals(_sa(), _rc("none"), attn, environ=env) == []


def test_cuda_graph_padding_stays_refused_on_both_postures():
    for sa, rc in (
        (_sa(disable_cuda_graph_padding=False), _rc("none")),
        (_capturing_sa(disable_cuda_graph_padding=False), _rc("full")),
    ):
        assert any("cuda-graph batch padding" in r for r in sgl_install.install_refusals(sa, rc))


def test_two_batch_overlap_and_the_a2a_moe_dispatch_are_refused_by_name():
    """Conformance audit 2026-09-07 section 3.2: both were caught only transitively, and A2A sets
    ep_size = tp_size upstream -- so at tp=1 nothing caught it at all."""
    assert any(
        "enable_two_batch_overlap" in r for r in sgl_install.install_refusals(_sa(enable_two_batch_overlap=True), _rc())
    )
    for backend in ("deepep", "mooncake", "pplx", "deepep_v2"):
        got = sgl_install.install_refusals(_sa(moe_a2a_backend=backend), _rc())
        assert any("moe_a2a_backend" in r for r in got), backend
    assert sgl_install.install_refusals(_sa(moe_a2a_backend="none"), _rc()) == []


def test_capture_is_admitted_for_both_shapes_and_refused_when_the_model_is_unknown():
    """The GDN rows decide whether the boundary driver is needed; they no longer decide WHETHER.

    Step 1 admitted capture for an attention-only config only, because the cpr GDN decode read its
    boundary-crossing mask back to the host. Step 2's ``gdn_driver.CprBoundaryDriver`` moves that
    decision pre-forward, so a hybrid captures too. ``None`` still refuses: an install that does not
    know the model cannot know whether the driver has to exist.
    """
    for cfg in (_attention_only_cfg(), _hybrid_cfg()):
        assert sgl_install.install_refusals(_capturing_sa(), _rc("full"), cfg) == [], cfg
    got = sgl_install.install_refusals(_capturing_sa(), _rc("full"), None)
    assert any("GDN rows" in r and "no" in r for r in got), got


def test_the_wrapper_turns_lazy_resync_on_from_the_capture_regime_and_nowhere_else():
    """No env read decides where the boundary resync runs -- the deployment's posture does."""
    import inspect

    from isoexec.runtimes.sglang import (
        wrapper as sgl_wrapper,
    )

    src = inspect.getsource(sgl_wrapper.UnifiedModelSGLangWrapper._bind)
    assert 'lazy_resync = self.run_config.capture_regime != "none"' in src
    assert "lazy_resync=lazy_resync" in src
    assert "CprBoundaryDriver(self.state_layers)" in src
    step = inspect.getsource(sgl_wrapper.UnifiedModelSGLangWrapper.on_step_begin)
    assert "self.cpr_driver.service(facts)" in step, "the resync must be serviced BEFORE the forward"


def test_the_admitted_capture_regimes_are_stated_not_inferred():
    assert sgl_install.ADMITTED_CAPTURE_REGIMES == ("none", "full")
    assert sgl_install.CAPTURE_DECODE_BACKEND == "full"
    assert sgl_install.CAPTURE_PREFILL_BACKEND == "disabled"
    assert sgl_install.capture_regime_from_server_args(_capturing_sa()) == "full"
    assert sgl_install.capture_regime_from_server_args(_sa()) == "none"
    assert sgl_install.capture_regime_from_server_args(_capturing_sa(cuda_graph_backend_prefill="tc_piecewise")) == (
        "piecewise"
    )


def test_entry_pins_the_whole_posture_when_the_caller_turns_capture_on():
    import inspect

    from isoexec.runtimes.sglang import entry as sgl_entry

    src = inspect.getsource(sgl_entry._engine_kwargs_for_model)
    assert 'kwargs.setdefault("disable_cuda_graph", True)' in src, "capture must be off by DEFAULT, not by refusal"
    assert 'kwargs["cuda_graph_backend_decode"] = sgl_install.CAPTURE_DECODE_BACKEND' in src
    assert 'kwargs["cuda_graph_backend_prefill"] = sgl_install.CAPTURE_PREFILL_BACKEND' in src


# ------------------------------------------------------------------------------------------------------
# the capture census: what the engine ACTUALLY captured, for checks/toolchain and the handshake
# ------------------------------------------------------------------------------------------------------


def test_the_backend_publishes_a_capture_census_and_the_wrapper_carries_it():
    """`describe()` must say which regime ran AND what the backend was handed.

    The regime alone is a statement about the deployment. `can_run_graph` returning False for every
    batch is not an error anywhere in SGLang, so an engine whose graphs were built and never used
    would report `regime='full'` and be indistinguishable from one that replayed every step. The
    census adds the buffer geometry, the static bound, the shapes captured and the replays PER BATCH
    SIZE, which is the fact a capture claim actually rests on.
    """
    import inspect

    from isoexec.runtimes.sglang import attn_backend as AB
    from isoexec.runtimes.sglang import (
        wrapper as sgl_wrapper,
    )

    src = inspect.getsource(AB.backend_class)
    for field in ("regime", "buffers", "captures", "replay_preps", "replays_by_bs", "static_max_seqlen_k"):
        assert f'"{field}"' in src, field
    assert '"capture": self.capture_facts(),' in src, "describe() must carry the census"
    assert '"cpr_driver": (self.cpr_driver.describe()' in inspect.getsource(
        sgl_wrapper.UnifiedModelSGLangWrapper.describe
    )
