"""Full-row codec tests independent of the training and serving frameworks."""

import base64
from dataclasses import dataclass

import numpy as np
import pytest

from isoexec.integrations import full_distribution as wire
from isoexec.integrations.full_distribution import decode_packed_full_logprobs, pack_full_logprobs


@dataclass
class _Logprob:
    logprob: float


def test_packed_full_logprobs_round_trip_float32():
    rows = [
        {token_id: _Logprob(-0.25 * (token_id + 1)) for token_id in range(3)},
        {token_id: _Logprob(-1.5 - token_id) for token_id in range(3)},
    ]

    payload = pack_full_logprobs([1, 2], rows, vocab_size=3)
    decoded = decode_packed_full_logprobs(payload)

    assert payload["dtype"] == "float32"
    assert decoded.dtype == np.dtype("<f4")
    assert decoded.flags.c_contiguous
    np.testing.assert_array_equal(
        decoded,
        np.array([[-0.25, -0.5, -0.75], [-1.5, -2.5, -3.5]], dtype=np.float32),
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"data": "", "shape": [0, 3]},
        {"data": "", "shape": [0, 3], "dtype": "float64"},
        {"data": "!", "shape": [1, 1], "dtype": "float32"},
        {"data": "AAAAAAAA", "shape": [1, 1], "dtype": "float32"},
        {"data": "AAAAAA==", "shape": [True, 1], "dtype": "float32"},
        {"data": "AAAAAA==", "shape": [1, 0], "dtype": "float32"},
    ],
)
def test_decode_rejects_malformed_full_logprobs(payload):
    with pytest.raises(ValueError):
        decode_packed_full_logprobs(payload)


def test_pack_rejects_incomplete_or_nonfinite_full_logprobs():
    with pytest.raises(ValueError, match="every vocabulary token"):
        pack_full_logprobs([1], [{0: _Logprob(-1.0), 1: _Logprob(-2.0)}], vocab_size=3)

    row = {0: _Logprob(-1.0), 1: _Logprob(float("nan")), 2: _Logprob(-3.0)}
    with pytest.raises(ValueError, match="finite"):
        pack_full_logprobs([1], [row], vocab_size=3)


@pytest.mark.parametrize("stdlib", [False, True])
def test_codec_preserves_bits_and_returns_writable_rows(monkeypatch, stdlib):
    if stdlib:
        monkeypatch.setattr(wire, "_base64", base64)
    original = np.array([0x80000000, 0, 1, 0xBF800001], dtype=np.uint32).view(np.float32)
    rows = [{index: _Logprob(float(value)) for index, value in enumerate(original)}]
    payload = pack_full_logprobs([1], rows, vocab_size=len(original))
    decoded = decode_packed_full_logprobs(payload)
    np.testing.assert_array_equal(decoded.view(np.uint32)[0], original.view(np.uint32))
    assert decoded.flags.writeable
    decoded.view(np.uint32)[0, 2] ^= np.uint32(1)
    assert decoded.view(np.uint32)[0, 2] == 0


@pytest.mark.parametrize("stdlib", [False, True])
def test_empty_response_rows_keep_the_declared_vocabulary(monkeypatch, stdlib):
    if stdlib:
        monkeypatch.setattr(wire, "_base64", base64)
    payload = pack_full_logprobs([], [], vocab_size=3)
    assert payload == {"data": "", "shape": [0, 3], "dtype": "float32"}
    assert decode_packed_full_logprobs(payload).shape == (0, 3)
