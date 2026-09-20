"""GPU parity and low-bit controls for the diagnostic fingerprint, outside model execution."""

import time

import pytest
import torch

from isoexec.debug.refusal.weights import CHUNK_BYTES, compare_hashes, hash_tensors

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_gpu_hash_matches_cpu_for_offsets_chunks_and_dtypes():
    torch.manual_seed(5)
    tensors = {
        "unaligned": torch.arange(1030, dtype=torch.int32).view(torch.uint8)[1:1027],
        "bf16": torch.randn(CHUNK_BYTES + 11).bfloat16(),
        "fp32": torch.randn(800, 51).t(),
        "empty": torch.empty(0),
        "bool": torch.tensor([True, False, True]),
        "scalar": torch.tensor(3.0),
    }
    expected = hash_tensors(tensors.items())
    resident = {name: tensor.cuda() for name, tensor in tensors.items()}
    assert hash_tensors(resident.items()) == expected
    resident["bf16"].view(torch.uint8)[CHUNK_BYTES + 3] ^= 1
    assert compare_hashes(expected, hash_tensors(resident.items())) == {"bf16": {"chunks": [1]}}


def test_hash_overhead_256mib(capsys):
    tensor = torch.zeros(1 << 27, dtype=torch.bfloat16, device="cuda")
    hash_tensors([("weight", tensor)])
    start = time.perf_counter()
    for _ in range(5):
        hash_tensors([("weight", tensor)])
    elapsed = (time.perf_counter() - start) / 5
    with capsys.disabled():
        print(f"resident_hash_256mib_seconds={elapsed:.6f}")
