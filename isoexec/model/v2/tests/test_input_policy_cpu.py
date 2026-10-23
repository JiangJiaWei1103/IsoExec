"""Token normalization precedes dtype-specialized capture and exact guards."""

from dataclasses import replace

import pytest
import torch

import isoexec.nn as inn
from isoexec.model.v2.input_policy import _normalize_token_ids
from isoexec.model.v2.capture import capture
from isoexec.model.v2.partition import partition
from isoexec.model.v2.tests.test_capture_cpu import example_inputs
from isoexec.model.v2.tests.partition_helpers import compose_stages
from isoexec.model.v2.tests.test_partition_cpu import Model
from isoexec.ops.table import OpTable
from isoexec.runtimes.parallel import trivial_placement


class TokenModel(Model):
    def forward(self, input_ids, seq, residual, *, factor=0.5):
        factor = factor if input_ids.dtype == torch.int64 else factor * 2
        return super().forward(input_ids, seq, residual, factor=factor)


def test_default_token_dtype_normalizes_before_capture_and_partition_guards():
    model = TokenModel()
    generator = torch.Generator().manual_seed(47)
    with torch.no_grad():
        for value in model.parameters():
            value.copy_(torch.randn(value.shape, generator=generator) * 0.05)
    ids64, seq64 = example_inputs()
    ids32 = ids64.to(torch.int32)
    seq32 = replace(seq64, input_ids=ids32)
    residual = torch.zeros((4, 16), dtype=torch.bfloat16)
    captured = capture(model, (ids32, seq32, residual))
    stages = partition(captured, ((0, 2), (2, 4)))
    composition = compose_stages(captured, stages)
    inn.place(model, trivial_placement(side="trainer"), op_table=OpTable(mode="reference"))
    expected = model(ids64, seq64, residual)
    assert not torch.equal(expected, model(ids32, seq32, residual))
    for forward in (captured.program, composition):
        for ids, seq in ((ids32, seq32), (ids64, seq64)):
            assert torch.equal(expected, forward(input_ids=ids, seq=seq, residual=residual))
        with pytest.raises(ValueError, match="dtype"):
            forward(ids32, seq32, residual.float())
    assert ids32.dtype == torch.int32 and seq32.input_ids is ids32


def test_default_token_dtype_preserves_aliases_and_rejects_unsupported_inputs():
    ids, seq = example_inputs()
    ids = ids.to(torch.int32)
    seq = replace(seq, input_ids=ids)
    shared = [ids]
    untouched = {"positions": seq.positions}
    values = {"input_ids": ids, "seq": seq, "shared": (shared, shared), "untouched": untouched}
    normalized = _normalize_token_ids(values)
    assert normalized["input_ids"].dtype == torch.int64
    assert normalized["seq"].input_ids is normalized["input_ids"] is normalized["shared"][0][0]
    assert normalized["shared"][0] is normalized["shared"][1]
    assert normalized["untouched"] is untouched and normalized["seq"].positions is seq.positions
    assert seq.input_ids is ids and ids.dtype == torch.int32
    assert _normalize_token_ids(normalized)["seq"] is normalized["seq"]
    for invalid in (ids.float(), ids.bool(), None):
        with pytest.raises(ValueError, match="input_ids.*int32 or int64"):
            _normalize_token_ids({"input_ids": invalid})
    with pytest.raises(ValueError, match="storage aliases"):
        _normalize_token_ids({"input_ids": ids, "view": ids.view_as(ids)})
    hidden = torch.ones((4, 16), dtype=torch.bfloat16)
    assert _normalize_token_ids({"hidden": hidden})["hidden"] is hidden
