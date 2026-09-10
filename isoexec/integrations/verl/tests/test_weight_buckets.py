import asyncio
import pytest
import torch
from isoexec.integrations.verl.weight_buckets import BorrowedWeightBuffer


def test_borrowed_source_is_copied_before_next_group_and_dtype_aligned():
    async def run():
        arena = torch.arange(8, dtype=torch.float32, device="cpu")
        def source():
            yield "control", torch.tensor([1], dtype=torch.uint8, device="cpu")
            yield "first", arena[:2]
            arena.fill_(99)  # model the source reshard/reuse before next yield
            yield "second", arena[2:4]
        packer = BorrowedWeightBuffer(32)
        captured = []
        async for bucket in packer.buckets(source()):
            captured.extend((name, value.clone()) for name, value in bucket)
        assert captured[1][1].tolist() == [0, 1]
        assert captured[2][1].tolist() == [99, 99]
        assert packer.copied_bytes == 17
        assert list(packer.named_buffers())[0][0] == "storage"
    asyncio.run(run())


def test_oversized_source_is_dispatched_before_iterator_advances():
    async def run():
        value = torch.arange(16, dtype=torch.float32, device="cpu")
        def source():
            yield "large", value
            value.fill_(-1)
        packer = BorrowedWeightBuffer(8)
        async for bucket in packer.buckets(source()):
            assert bucket[0][1].data_ptr() == value.data_ptr()
            assert bucket[0][1][-1].item() == 15
        assert packer.copied_bytes == 0
    asyncio.run(run())


def test_invalid_bucket_budget_refuses():
    with pytest.raises(ValueError, match="bucket_bytes"):
        BorrowedWeightBuffer(0)


def test_status_device_uses_mesh_not_cpu_begin_envelope(monkeypatch):
    from types import SimpleNamespace
    from isoexec.integrations.verl.weight_buckets import status_device
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    cpu_envelope = torch.tensor([1], dtype=torch.uint8, device="cpu")
    device = status_device(SimpleNamespace(device_type="cuda"))
    assert device == torch.device("cuda", 3)
    assert device != cpu_envelope.device
    assert status_device(SimpleNamespace(device_type="cpu")) == torch.device("cpu")


def test_empty_sgl_envelope_preserves_explicit_transport_device(monkeypatch):
    from isoexec.runtimes.sglang import weights
    seen = {}
    def stamp(payload, version, *, device, handshake):
        seen.update(payload=payload, version=version, device=device, handshake=handshake)
        return []
    monkeypatch.setattr(weights, "stamp", stamp)
    weights.stamp_update_chunk([], "1", phase="begin", handshake={}, device=torch.device("cuda", 3))
    assert seen["device"] == torch.device("cuda", 3)
    assert seen["payload"] == []
