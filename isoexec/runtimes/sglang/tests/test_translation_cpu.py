"""L0 (CPU): the SGLang host's ``ForwardBatch`` -> ``StepFacts`` -> ``SequenceContext`` translation, the
paged-KV geometry over SGLang's token pool, and the seam-gated admissibility of the SGLang-FA3 rider.

Nothing here imports sglang: the translations are pure attribute reads over a namespace-shaped batch,
which is the point -- they are the part of the host that must be provable without a GPU or an engine.
"""

from types import SimpleNamespace

import pytest
import torch

from isoexec.runtimes.sglang.bindings import (
    SGL_FA3_BITWISE_HEAD_DIMS,
    SGL_FA3_RED_HEAD_DIMS,
    BindingError,
    SGLangFA3Binding,
    TorchVarlenOverSGLangKV,
    cu_seqlens_for,
    forward_mode_name,
    page_table_for,
    paged_kv_view,
    sequence_context,
    sgl_fa3_admissible,
    step_facts,
)


def _fb(mode="EXTEND", lens=(3, 5), prefix=None, **over):
    """A namespace shaped like SGLang's ``ForwardBatch`` for the fields ``step_facts`` reads."""
    B = len(lens)
    T = sum(lens) if mode == "EXTEND" else B
    seq_lens = list(lens) if mode == "EXTEND" else list(lens)
    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(name=mode),
        batch_size=B,
        input_ids=torch.arange(T),
        req_pool_indices=torch.arange(B),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        out_cache_loc=torch.arange(T),
        positions=torch.arange(T, dtype=torch.int64),
        extend_seq_lens_cpu=list(lens) if mode == "EXTEND" else None,
        extend_prefix_lens_cpu=list(prefix) if prefix is not None else ([0] * B if mode == "EXTEND" else None),
    )
    for k, v in over.items():
        setattr(fb, k, v)
    return fb


# ------------------------------------------------------------------------------------------------------
# step_facts
# ------------------------------------------------------------------------------------------------------


def test_forward_mode_name_accepts_enum_like_and_str():
    assert forward_mode_name(SimpleNamespace(name="decode")) == "DECODE"
    assert forward_mode_name("ForwardMode.EXTEND") == "EXTEND"


def test_extend_facts():
    f = step_facts(_fb("EXTEND", (3, 5)))
    assert f.mode == "extend"
    assert (f.num_tokens, f.batch_size) == (8, 2)
    assert f.query_lens == (3, 5)
    assert f.cu_seqlens_list == [0, 3, 8]
    assert (f.max_query_len, f.max_seq_len) == (5, 5)
    assert f.req_pool_indices_cpu == (0, 1)


def test_cu_seqlens_is_zero_plus_the_cumsum_of_extend_seq_lens():
    """S6 (verify, no change): the varlen kernel's ``cu_seqlens`` is exactly
    ``[0] + cumsum(extend_seq_lens)`` on an extend step and ``[0] + cumsum([1] * B)`` on a decode step --
    NOT a cumsum over ``seq_lens`` (which include the cached prefix). ``StepFacts.cu_seqlens_list`` reads
    ``query_lens``, which is ``extend_seq_lens_cpu`` in extend mode, so the property holds by
    construction; this pins it so a future edit to ``query_lens`` cannot quietly change the kernel's
    row boundaries."""
    import itertools

    for lens in ((3, 5), (1, 1, 1), (7,), (2, 9, 4, 1)):
        f = step_facts(_fb("EXTEND", lens))
        assert f.cu_seqlens_list == [0] + list(itertools.accumulate(lens))
        assert f.cu_seqlens_list[-1] == f.num_tokens
    f = step_facts(_fb("DECODE", (7, 9, 11)))
    assert f.cu_seqlens_list == [0, 1, 2, 3]


def test_decode_facts_are_one_token_per_request():
    f = step_facts(_fb("DECODE", (7, 9)))
    assert f.mode == "decode"
    assert f.query_lens == (1, 1)
    assert f.cu_seqlens_list == [0, 1, 2]
    assert f.max_seq_len == 9


@pytest.mark.parametrize("mode", ["MIXED", "IDLE", "TARGET_VERIFY", "DRAFT_EXTEND"])
def test_unserved_forward_modes_refuse(mode):
    with pytest.raises(BindingError, match="not served"):
        step_facts(_fb(mode, (3,)))


def test_cached_prefix_refuses():
    with pytest.raises(BindingError, match="prefix caching"):
        step_facts(_fb("EXTEND", (3, 5), prefix=(2, 0)))


def test_extend_lengths_must_sum_to_num_tokens():
    fb = _fb("EXTEND", (3, 5))
    fb.extend_seq_lens_cpu = [3, 4]
    with pytest.raises(BindingError, match="sum to"):
        step_facts(fb)


def test_decode_must_carry_one_token_per_request():
    fb = _fb("DECODE", (7, 9))
    fb.input_ids = torch.arange(3)
    fb.positions = torch.arange(3, dtype=torch.int64)
    with pytest.raises(BindingError, match="one token per request"):
        step_facts(fb)


def test_positions_length_is_checked():
    fb = _fb("EXTEND", (3, 5))
    fb.positions = torch.arange(4, dtype=torch.int64)
    with pytest.raises(BindingError, match="positions must be"):
        step_facts(fb)


# ------------------------------------------------------------------------------------------------------
# SequenceContext
# ------------------------------------------------------------------------------------------------------


def test_sequence_context_prefill():
    f = step_facts(_fb("EXTEND", (3, 5)))
    seq = sequence_context(f, f.forward_batch.input_ids)
    assert cu_seqlens_for(f, torch.device("cpu")).tolist() == [0, 3, 8]
    assert seq.cu_seqlens.tolist() == [0, 3, 8]
    assert (seq.max_q, seq.max_kv) == (5, 5)
    # the request slot ids ride StepFacts, not the SequenceContext
    assert f.req_pool_indices.tolist() == [0, 1]


def test_sequence_context_decode_bounds():
    f = step_facts(_fb("DECODE", (7, 9)))
    seq = sequence_context(f, f.forward_batch.input_ids)
    assert seq.cu_seqlens.tolist() == [0, 1, 2]
    assert (seq.max_q, seq.max_kv) == (1, 9)


# ------------------------------------------------------------------------------------------------------
# paged geometry over SGLang's token pool
# ------------------------------------------------------------------------------------------------------


def test_page_table_page_size_one_is_the_token_rows():
    req_to_token = torch.arange(4 * 8, dtype=torch.int32).reshape(4, 8)
    bt = page_table_for(req_to_token, torch.tensor([2, 0]), max_seq_len=5, page_size=1)
    assert bt.shape == (2, 5)
    assert bt[0].tolist() == [16, 17, 18, 19, 20]
    assert bt[1].tolist() == [0, 1, 2, 3, 4]


def test_page_table_page_size_gt_one_samples_page_ids():
    # rows are page-aligned: request 0 owns rows 0..7, so pages 0 and 1 at page_size 4.
    req_to_token = torch.arange(2 * 8, dtype=torch.int32).reshape(2, 8)
    bt = page_table_for(req_to_token, torch.tensor([0]), max_seq_len=6, page_size=4)
    assert bt.tolist() == [[0, 1]]


def test_page_table_refuses_page_size_zero():
    with pytest.raises(BindingError):
        page_table_for(torch.zeros(1, 1, dtype=torch.int32), torch.tensor([0]), 1, 0)


def test_paged_kv_view_shapes():
    buf = torch.zeros(8, 2, 4)
    assert tuple(paged_kv_view(buf, 1, 2, 4).shape) == (8, 1, 2, 4)
    assert tuple(paged_kv_view(buf, 4, 2, 4).shape) == (2, 4, 2, 4)
    with pytest.raises(BindingError, match="not a multiple"):
        paged_kv_view(torch.zeros(7, 2, 4), 4, 2, 4)


# ------------------------------------------------------------------------------------------------------
# the attention seam: what the M7 seam gate licenses
# ------------------------------------------------------------------------------------------------------


def test_pinned_binding_is_the_trainer_kernel():
    pins = TorchVarlenOverSGLangKV.pins
    assert TorchVarlenOverSGLangKV.impl_id == "torch_varlen_fa3_ns1_paged"
    assert pins["kernel"] == "torch.nn.attention.varlen.varlen_attn_out"
    # num_splits and the FA3 generation are the kernel's, written once in ops/attention/spec.py; the
    # binding records only what the digest does not read.
    assert not {"num_splits", "flash_impl", "kv_dtype"} & set(pins)
    assert pins["bitwise_equal_to"] == "varlen_custom"


def test_sgl_fa3_rider_is_refused_at_the_red_head_dim():
    """The M7 seam gate measured sgl-kernel FA3 decode-shaped attention NOT bitwise with the trainer
    kernel at head_dim 64 beyond 128 keys. The rider must refuse that geometry, not ride it."""
    for d in SGL_FA3_RED_HEAD_DIMS:
        reason = sgl_fa3_admissible(d)
        assert reason and "not bitwise" in reason.lower()
        with pytest.raises(BindingError, match="NOT bitwise"):
            SGLangFA3Binding().bind("lm.layers.3", SimpleNamespace(qk_head_dim=d))
    for d in SGL_FA3_BITWISE_HEAD_DIMS:
        assert sgl_fa3_admissible(d) is None
    assert "no seam evidence" in sgl_fa3_admissible(96)


def test_binding_refuses_a_call_outside_a_step():
    b = TorchVarlenOverSGLangKV()
    with pytest.raises(BindingError, match="no attention bound"):
        b.layer("lm.layers.3")
    b.bind("lm.layers.3", SimpleNamespace(qk_head_dim=64))
    with pytest.raises(BindingError, match="already bound"):
        b.bind("lm.layers.3", SimpleNamespace(qk_head_dim=64))
