"""L0 (CPU) -- check 4: the weight-bytes digest.

The properties that make it usable on the real sync path: order independence (the emitter buckets by
dtype, so arrival order is not emission order), content sensitivity down to one bit, identity
sensitivity (name, dtype and shape are part of the leaf), and a version that must move forward.
"""

from __future__ import annotations

import hashlib
import json
import sys

import pytest
import torch

from isoexec.checks import weights as W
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


def _sha256_oracle(tensor: torch.Tensor, name: str) -> bytes:
    """Independent, deliberately unbounded oracle for these small CPU inputs."""
    metadata = json.dumps({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape),
                           "nbytes": tensor.numel() * tensor.element_size(), "order": "C",
                           "byteorder": sys.byteorder}, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode()
    raw = tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(b"isoexec/tensor-bytes/2\0" + len(metadata).to_bytes(8, "big") + metadata + raw).digest()


@pytest.mark.parametrize("dtype,indices", [(torch.bfloat16, (3, 11)), (torch.float32, (1, 5))])
def test_two_sign_bit_changes_cannot_collide_with_the_original_weight(dtype: torch.dtype,
                                                                   indices: tuple[int, int]) -> None:
    original = torch.arange(1, 17, dtype=dtype)
    changed = original.clone()
    changed[list(indices)] *= -1
    assert not torch.equal(original, changed)
    assert tensor_digest(original, "w") == _sha256_oracle(original, "w")
    assert tensor_digest(changed, "w") == _sha256_oracle(changed, "w")
    assert tensor_digest(original, "w") != tensor_digest(changed, "w")
    assert digest_of([("w", original)]) != digest_of([("w", changed)])


def test_hashing_noncontiguous_views_is_bounded_and_chunk_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    original = torch.arange(17 * 23 * 5, dtype=torch.float32).reshape(17, 23, 5)
    value = original[1::2, :, 1::2]
    name = "weight|雪\n"
    expected = _sha256_oracle(value, name)
    assert tensor_digest(value, name) == expected
    monkeypatch.setattr(W, "_HASH_BLOCK_BYTES", 97)
    contiguous, cpu = torch.Tensor.contiguous, torch.Tensor.cpu
    copied = []

    def bounded_contiguous(tensor: torch.Tensor, *args, **kwargs):
        assert tensor.numel() * tensor.element_size() <= 97
        return contiguous(tensor, *args, **kwargs)

    def bounded_cpu(tensor: torch.Tensor, *args, **kwargs):
        copied.append(tensor.numel() * tensor.element_size())
        assert copied[-1] <= 97
        return cpu(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "contiguous", bounded_contiguous)
    monkeypatch.setattr(torch.Tensor, "cpu", bounded_cpu)
    assert tensor_digest(value, name) == expected
    assert len(copied) > 1 and sum(copied) == value.numel() * value.element_size()


def test_direct_copy_attestation_compares_bits_and_old_checksum_schema_refuses() -> None:
    value = torch.tensor([0, 0x7FC00001], dtype=torch.int32).view(torch.float32)
    W.require_tensor_bytes_equal(value, value.clone(), name="w")  # Same NaN bits are valid.
    changed = value.clone()
    changed.view(torch.int32)[0] = -(2**31)  # +0 -> -0; numerical equality cannot attest it.
    with pytest.raises(WeightDigestMismatch, match="copied tensor"):
        W.require_tensor_bytes_equal(value, changed, name="w")
    assert tensor_digest(value, "w") != tensor_digest(changed, "w")
    received = WeightDigest()
    received.update("w", torch.arange(1, 17, dtype=torch.bfloat16))
    legacy = "557f45d02354cdcb9faf35c52ba04d6c7b79d7bd5d15edc52fffd0db03527f65"
    with pytest.raises(WeightDigestMismatch, match="required isoexec/weights/2"):
        verify(received, digest=legacy, version="r:1", last_version=None)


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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("layout", ["stride2", "expanded", "empty", "one_row_column"])
def test_singleton_and_empty_strides_preserve_logical_bytes(dtype, layout):
    from isoexec.sync.optimizer_binding import same_model_image

    value = {
        "stride2": lambda: torch.arange(4, dtype=dtype)[::2][1:],
        "expanded": lambda: torch.tensor(0.5, dtype=dtype).expand(1),
        "empty": lambda: torch.empty_strided((0,), (2,), dtype=dtype),
        "one_row_column": lambda: torch.arange(4, dtype=dtype).reshape(1, 4)[:, 1:2],
    }[layout]()
    dense = value.clone(memory_format=torch.contiguous_format)
    assert tensor_digest(value, "w") == tensor_digest(dense, "w")
    W.require_tensor_bytes_equal(value, dense, name="w")
    assert same_model_image(value, dense)
    if value.numel():
        changed = dense.clone()
        changed.reshape(-1)[0] += 1
        assert not same_model_image(value, changed)
        with pytest.raises(WeightDigestMismatch, match="differs from source bytes"):
            W.require_tensor_bytes_equal(value, changed, name="w")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_default_four_mib_strided_singleton_tail_remains_bounded(dtype, monkeypatch):
    limit = W._HASH_BLOCK_BYTES // torch.empty((), dtype=dtype).element_size()
    value = torch.arange((limit + 1) * 2, dtype=torch.float32).to(dtype)[::2]
    dense = value.clone(memory_format=torch.contiguous_format)
    expected = tensor_digest(dense, "w")
    original = torch.Tensor.clone
    copied = []

    def bounded_clone(tensor, *args, **kwargs):
        copied.append(tensor.numel() * tensor.element_size())
        assert copied[-1] <= W._HASH_BLOCK_BYTES
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", bounded_clone)
    assert tensor_digest(value, "w") == expected
    W.require_tensor_bytes_equal(value, dense, name="w")
    assert copied and min(copied) == value.element_size()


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
