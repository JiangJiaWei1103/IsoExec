"""L1 (GPU) -- check 4's load-bearing property: the leaf is the same on every device.

The sender hashes what it emits on the trainer's GPU; the receiver hashes what arrives, which may be
a CUDA IPC view, a CPU tensor in SGLang's loader, or a non-contiguous slice of a shard. The digest
is only a check if all of those agree, so the integer fold must be device-independent, reduction-
block independent (which is what "integer addition is associative" buys), and blind to layout.

Skips without CUDA; on a CUDA node it runs, and a skip here is a gap in check 4, not a pass.
"""

from __future__ import annotations

import pytest
import torch

from isoexec.checks import weights as W

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: torch.randn(1024, 517, dtype=torch.float32), id="fp32_2d"),
        pytest.param(lambda: torch.randn(7, 5).to(torch.bfloat16), id="bf16_ragged"),
        pytest.param(lambda: torch.arange(13, dtype=torch.uint8), id="odd_byte_count"),
        pytest.param(lambda: torch.randn(64, 64)[3:19, 5:37], id="non_contiguous_slice"),
    ],
)
def test_the_leaf_is_the_same_on_cpu_and_cuda(make):
    t = make()
    assert W.tensor_digest(t, "w") == W.tensor_digest(t.cuda(), "w")


def test_the_leaf_does_not_depend_on_the_reduction_block(monkeypatch):
    """Blocking bounds the temporary; it must not touch the bits, on either device."""
    t = torch.randn(4096, 97, dtype=torch.float32)
    reference = W.tensor_digest(t, "w")
    monkeypatch.setattr(W, "_BLOCK", 97)
    assert W.tensor_digest(t, "w") == reference
    assert W.tensor_digest(t.cuda(), "w") == reference


def test_a_slice_hashes_as_its_own_contiguous_copy():
    """A resharded receiver hands us a view; the sender emitted the bytes. Same shard, same leaf."""
    sliced = torch.randn(64, 64)[3:19, 5:37]
    assert W.tensor_digest(sliced, "z") == W.tensor_digest(sliced.contiguous().cuda(), "z")


def test_a_sync_hashed_on_the_gpu_verifies_against_one_hashed_on_the_cpu():
    payload = [("a", torch.randn(512, 129).cuda()), ("b", torch.arange(37, dtype=torch.uint8).cuda())]
    items = list(W.digest_stream(payload, weight_version="run-1:5"))
    arrived = [(n, t.cpu()) for n, t in items]
    received, version, digest = W.digest_received(arrived)
    assert W.verify(received, digest=digest, version=version, last_version="run-1:4") == "run-1:5"
