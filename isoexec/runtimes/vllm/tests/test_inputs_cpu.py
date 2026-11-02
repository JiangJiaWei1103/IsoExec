"""Native decode lengths use host metadata without reading device tensor values."""

from types import SimpleNamespace

import torch

from isoexec.runtimes.vllm._inputs import engine_sequence_context


def test_gdn_decode_builds_context_without_request_boundary_values():
    ids = torch.empty(2, dtype=torch.int64, device="meta")
    positions = torch.empty(2, dtype=torch.int64, device="meta")
    cu = torch.empty(3, dtype=torch.int32, device="meta")
    metadata = SimpleNamespace(non_spec_query_start_loc=cu, num_decodes=2, num_prefills=0)

    seq = engine_sequence_context(ids, positions, metadata, max_model_len=128, mrope=True)

    assert seq.max_q == 1 and seq.max_kv == 128
    assert seq.cu_seqlens is cu and seq.positions.shape == (3, 2)


def test_nonfirst_stage_derives_one_request_from_positions():
    positions = torch.arange(5, dtype=torch.int64)

    seq = engine_sequence_context(None, positions, None, max_model_len=128, mrope=False)

    assert seq.input_ids is None and seq.max_q == seq.max_kv == 5
    assert seq.cu_seqlens.tolist() == [0, 5] and torch.equal(seq.positions, positions)
