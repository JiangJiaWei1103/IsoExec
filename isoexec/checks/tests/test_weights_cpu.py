"""L0 (CPU) -- check 4: the weight-bytes digest.

The properties that make it usable on the real sync path: order independence (the emitter buckets by
dtype, so arrival order is not emission order), content sensitivity down to one bit, identity
sensitivity (name, dtype and shape are part of the leaf), and a version that must move forward.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.checks import Refusal
from isoexec.checks.weights import (
    SENTINEL_DIGEST,
    SENTINEL_VERSION,
    WeightDigest,
    WeightDigestMismatch,
    digest_of,
    digest_received,
    digest_stream,
    is_newer,
    split_payload,
    tensor_digest,
    verify,
)


def _payload():
    return [
        ("lm.layers.0.mixer.q", torch.arange(24, dtype=torch.bfloat16).reshape(4, 6)),
        ("lm.layers.0.mlp.fc1", torch.ones(7, dtype=torch.float32)),
        ("lm.embed", torch.zeros(5, dtype=torch.uint8)),
    ]


def test_the_digest_is_order_independent():
    p = _payload()
    assert digest_of(p) == digest_of(list(reversed(p)))
    assert digest_of(p) == digest_of([p[1], p[2], p[0]])


def test_one_flipped_bit_changes_the_digest():
    p = _payload()
    q = [(n, t.clone()) for n, t in p]
    q[0][1].view(torch.uint8)[0] ^= 1
    assert digest_of(p) != digest_of(q)


def test_a_permutation_of_one_tensors_own_words_changes_the_digest():
    a = [("w", torch.arange(64, dtype=torch.int64))]
    b = [("w", torch.arange(64, dtype=torch.int64).flip(0))]
    assert digest_of(a) != digest_of(b)


def test_name_dtype_and_shape_are_part_of_the_leaf():
    t = torch.arange(12, dtype=torch.bfloat16)
    assert tensor_digest(t, "a") != tensor_digest(t, "b")
    assert digest_of([("a", t.reshape(3, 4))]) != digest_of([("a", t.reshape(4, 3))])
    assert digest_of([("a", t)]) != digest_of([("a", t.view(torch.float16))])


def test_an_empty_tensor_still_hashes_by_name():
    assert tensor_digest(torch.empty(0), "a") != tensor_digest(torch.empty(0), "b")


def test_a_repeated_name_refuses():
    d = WeightDigest()
    d.update("a", torch.ones(2))
    with pytest.raises(WeightDigestMismatch, match="appeared twice"):
        d.update("a", torch.ones(2))


def test_the_stream_yields_the_payload_then_the_two_sentinels_last():
    items = list(digest_stream(_payload(), weight_version="run-7:12"))
    assert [n for n, _ in items[:-2]] == [n for n, _ in _payload()]
    assert [n for n, _ in items[-2:]] == [SENTINEL_VERSION, SENTINEL_DIGEST]
    payload, version, digest = split_payload(items)
    assert version == "run-7:12"
    assert digest == digest_of(_payload())
    assert [n for n, _ in payload] == [n for n, _ in _payload()]


def test_the_receiver_accepts_a_shuffled_arrival_order():
    items = list(digest_stream(_payload(), weight_version="run-7:12"))
    shuffled = [items[2], items[0], items[1], items[3], items[4]]
    received, version, digest = digest_received(shuffled)
    assert verify(received, digest=digest, version=version, last_version="run-7:11") == "run-7:12"


def test_a_flipped_byte_between_sender_and_receiver_refuses():
    items = list(digest_stream(_payload(), weight_version="run-7:12"))
    tampered = [(items[0][0], items[0][1] + 1), *items[1:]]
    received, version, digest = digest_received(tampered)
    with pytest.raises(WeightDigestMismatch, match="digests.weights"):
        verify(received, digest=digest, version=version, last_version=None)


def test_a_missing_sentinel_refuses():
    received, version, digest = digest_received(_payload())
    with pytest.raises(WeightDigestMismatch, match="no '__isoexec__/weights_digest'"):
        verify(received, digest=digest, version=version, last_version=None)
    items = list(digest_stream(_payload(), weight_version="run-7:12"))
    received, _, digest = digest_received([i for i in items if i[0] != SENTINEL_VERSION])
    with pytest.raises(WeightDigestMismatch, match="no '__isoexec__/weight_version'"):
        verify(received, digest=digest, version=None, last_version=None)


def test_an_unknown_sentinel_refuses():
    with pytest.raises(WeightDigestMismatch, match="unknown sentinel"):
        split_payload([("__isoexec__/nope", torch.zeros(1, dtype=torch.uint8))])


def test_a_version_that_is_not_newer_refuses():
    items = list(digest_stream(_payload(), weight_version="run-7:12"))
    received, version, digest = digest_received(items)
    with pytest.raises(Refusal, match="weight_version"):
        verify(received, digest=digest, version=version, last_version="run-7:12")
    with pytest.raises(Refusal, match="weight_version"):
        verify(received, digest=digest, version=version, last_version="run-7:13")
    assert verify(received, digest=digest, version=version, last_version="run-6:99") == "run-7:12"


def test_is_newer_is_per_run():
    assert is_newer("r:2", "r:1")
    assert not is_newer("r:1", "r:2")
    assert not is_newer("r:1", "r:1")
    assert is_newer("r2:0", "r1:99")
