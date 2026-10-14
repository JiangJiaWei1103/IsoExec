"""The packed rollout batch preserves the exact response-row bits and owns its storage."""

import warnings

import numpy as np
import pytest
import torch

from isoexec.integrations.skyrl.full_distribution import attach_rollout_rows


def test_attached_rows_are_left_padded_bitwise_and_independent_of_sources():
    short = np.array([[-0.0, -1.0, 2.0]], dtype=np.float32)
    short.setflags(write=False)
    long = np.array([[-3.0, -4.0, 5.0], [-6.0, 7.0, -8.0]], dtype=np.float32)
    empty = np.empty((0, 3), dtype=np.float32)
    sources = [short, long, empty]
    generated = {"rollout_full_logprobs": sources, "other": 7}
    training = {}

    # PyTorch warns when wrapping a read-only array even if it is only read.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        attach_rollout_rows(training, generated, [list(range(len(row))) for row in sources], response_width=3)

    expected = np.zeros((3, 3, 3), dtype=np.float32)
    expected[0, 2] = short[0]
    expected[1, 1:] = long
    actual = training["rollout_full_logprobs"]
    assert actual.dtype == torch.float32
    np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected.view(np.uint32))
    assert training["sample_indices"].tolist() == [0, 1, 2]
    assert generated == {"other": 7}

    long[0, 0] = -99.0
    assert actual[1, 1, 0].item() == -3.0
    actual[1, 2, 0] = 99.0
    assert long[1, 0] == -6.0


def test_rows_exceeding_response_width_refuse():
    rows = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
    generated = {"rollout_full_logprobs": [rows]}
    training = {}

    with pytest.raises(ValueError, match=r"exceed response_width=3"):
        attach_rollout_rows(training, generated, [[10, 11, 12, 13]], response_width=3)

    assert training == {}
    assert generated["rollout_full_logprobs"][0] is rows


def test_attached_rows_accept_negative_stride_views():
    base = np.array(
        [[-0.0, -1.0, 2.0], [-3.0, 4.0, -5.0]],
        dtype=np.float32,
    )
    reversed_rows = base[::-1, ::-1]
    assert all(stride < 0 for stride in reversed_rows.strides)
    generated = {"rollout_full_logprobs": [reversed_rows]}
    training = {}

    attach_rollout_rows(training, generated, [[10, 11]], response_width=3)

    expected = np.zeros((1, 3, 3), dtype=np.float32)
    expected[0, 1:] = reversed_rows
    actual = training["rollout_full_logprobs"]
    np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected.view(np.uint32))
    base.fill(99.0)
    np.testing.assert_array_equal(actual.numpy().view(np.uint32), expected.view(np.uint32))
