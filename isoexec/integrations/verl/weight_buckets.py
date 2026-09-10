"""Own borrowed FSDP bytes until the SGLang IPC receiver has consumed them."""
from collections.abc import AsyncIterator, Iterator

import torch
from torch import nn

from .config import IntegrationError


class BorrowedWeightBuffer(nn.Module):
    def __init__(self, capacity_bytes: int):
        super().__init__()
        if capacity_bytes <= 0:
            raise IntegrationError("weight_sync.bucket_bytes must be positive")
        self.capacity_bytes = capacity_bytes
        self.register_buffer("storage", None, persistent=False)
        self.copied_bytes = 0

    async def buckets(self, weights: Iterator[tuple[str, torch.Tensor]]) -> AsyncIterator[list[tuple[str, torch.Tensor]]]:
        """Pause at each yield until the caller has awaited receiver completion."""
        self.copied_bytes = 0
        payload = []
        used = 0
        for name, tensor in weights:
            if self.storage is None:
                self.storage = torch.empty((self.capacity_bytes,), dtype=torch.uint8, device=tensor.device)
            if tensor.device != self.storage.device:
                raise IntegrationError(f"weight_sync.{name}: all source tensors must share the packing-buffer device")
            size = tensor.numel() * tensor.element_size()
            offset = (used + tensor.element_size() - 1) // tensor.element_size() * tensor.element_size()
            if payload and offset + size > self.capacity_bytes:
                if self.storage.is_cuda:
                    torch.cuda.current_stream(self.storage.device).synchronize()
                yield payload
                payload = []
                used = offset = 0
            if size > self.capacity_bytes:
                # A single large parameter is already a complete bucket. Dispatch
                # it before advancing the source to preserve borrowed storage.
                if tensor.is_cuda:
                    torch.cuda.current_stream(tensor.device).synchronize()
                yield [(name, tensor)]
                continue
            held = self.storage.narrow(0, offset, size).view(tensor.dtype).view(tensor.shape)
            held.copy_(tensor)
            if tensor.is_cuda:
                # Reshard may free the allocation on FSDP's all-gather stream.
                # Keep it alive until the consumer-stream copy has completed.
                tensor.record_stream(torch.cuda.current_stream(tensor.device))
            payload.append((name, held))
            used = offset + size
            self.copied_bytes += size
        if payload:
            if self.storage.is_cuda:
                torch.cuda.current_stream(self.storage.device).synchronize()
            yield payload


class WeightUpdateStatus(nn.Module):
    """One scalar collective fences IPC source reuse after every rank succeeds."""
    def __init__(self, device):
        super().__init__()
        self.register_buffer("ready", torch.empty((1,), dtype=torch.int32, device=device), persistent=False)

    def all_succeeded(self, succeeded: bool, group) -> bool:
        import torch.distributed as dist
        self.ready.fill_(int(succeeded))
        dist.all_reduce(self.ready, op=dist.ReduceOp.MIN, group=group)
        return bool(self.ready.item())


def status_device(mesh) -> torch.device:
    """Control envelopes may be CPU tensors even when the TP group uses NCCL."""
    if mesh.device_type == "cpu":
        return torch.device("cpu")
    if mesh.device_type == "cuda":
        return torch.device("cuda", torch.cuda.current_device())
    raise IntegrationError(f"weight_sync.device_mesh.device_type={mesh.device_type!r}: unsupported status device")
