"""A bounded logical stream with a sender handshake and verified applied bytes."""
from collections.abc import Iterator

import torch
from isoexec import api
from isoexec.checks.handshake import record_weights, state_of
from isoexec.checks.weights import (SENTINEL_DIGEST, SENTINEL_HANDSHAKE, SENTINEL_PREFIX,
                                   SENTINEL_VERSION, WeightDigest, decode_json, encode_json, sentinel_bytes)
from isoexec.schema import PlacementSpec

from isoexec.integrations.verl.config import IntegrationError


class LogicalWeightStream(Iterator[tuple[str, torch.Tensor]]):
    """A logical export with explicit borrowed-storage lifetime for its consumer."""
    def __init__(self, model, *, borrowed_storage: bool):
        self.borrowed_storage = borrowed_storage
        self._iterator = _full_weights(model)

    def __iter__(self):
        return self

    def __next__(self) -> tuple[str, torch.Tensor]:
        return next(self._iterator)

    def close(self) -> None:
        self._iterator.close()


def close_weights(weights):
    if isinstance(weights, LogicalWeightStream):
        weights.close()


def full_weights(model) -> LogicalWeightStream:
    from isoexec.runtimes.host_protocol import StorageWeightHost
    borrowed = isinstance(model, StorageWeightHost) and model.borrowed_weight_storage
    return LogicalWeightStream(model, borrowed_storage=borrowed)


def _full_weights(model):
    from isoexec.runtimes.host_protocol import logical_model
    placement = logical_model(model).placement
    dst = api.destination(PlacementSpec(tp=1, ep=1, etp=1, dp=1,
                                        side="engine", leaves=placement.leaves,
                                        leaf_dtype=placement.leaf_dtype))
    version = str(int(state_of(model).weight_version) + 1)
    message = api.handshake(model)
    message["weight_version"] = version
    device = torch.device("cuda", torch.cuda.current_device())
    yield SENTINEL_HANDSHAKE, encode_json(message, device=device)
    yield SENTINEL_VERSION, torch.tensor(list(version.encode()), dtype=torch.uint8, device=device)
    digest = WeightDigest()
    stream = api.weights(model, dst=dst)
    try:
        for name, tensor in stream:
            digest.update(name, tensor)
            yield name, tensor
    finally:
        stream.close()
    value = digest.hexdigest()
    yield SENTINEL_DIGEST, torch.tensor(list(bytes.fromhex(value)), dtype=torch.uint8, device=device)
    record_weights(model, digest=value, version=version)


class StreamHeader:
    """Parse control tensors across arbitrary bucket boundaries; retain metadata only."""
    def __init__(self):
        self.handshake = None
        self.version = None
        self.digest = None
        self.seen = set()

    def unpack(self, weights):
        payload = []
        for name, tensor in weights:
            if not name.startswith(SENTINEL_PREFIX):
                if self.handshake is None or self.version is None or self.digest is not None:
                    raise IntegrationError("weight_sync: payload must follow handshake/version and precede digest")
                payload.append((name, tensor))
                continue
            if name in self.seen:
                raise IntegrationError(f"weight_sync: duplicate control field {name}")
            self.seen.add(name)
            if name == SENTINEL_HANDSHAKE:
                self.handshake = decode_json(tensor)
            elif name == SENTINEL_VERSION:
                self.version = sentinel_bytes(name, tensor).decode()
            elif name == SENTINEL_DIGEST:
                self.digest = sentinel_bytes(name, tensor).hex()
            else:
                raise IntegrationError(f"weight_sync: unknown control field {name}")
        return payload

    def finish(self):
        if self.handshake is None or self.version is None or self.digest is None:
            raise IntegrationError("weight_sync: incomplete handshake/version/digest envelope")


class AppliedReceiver:
    def __init__(self, model):
        self.model = model
        self.header = StreamHeader()
        self.update = None

    def apply(self, weights, *, is_last):
        from isoexec.sync.receiver import WeightUpdate
        from isoexec.checks.weights import is_newer
        payload = self.header.unpack(weights)
        if self.header.handshake is not None and self.header.version is not None and self.update is None:
            api.check(self.model, self.header.handshake)
            if not is_newer(self.header.version, state_of(self.model).weight_version):
                raise IntegrationError("weight_sync.weight_version: must be strictly newer")
            self.update = WeightUpdate(self.model.core_model, version=self.header.version, layout="full")
        if payload:
            self.update.apply(payload)
        if is_last:
            self.header.finish()
            if self.update is None:
                raise IntegrationError("weight_sync: no verified receiver session")
            receipt = self.update.finish(self.header.digest, refresh=False)
            record_weights(self.model, digest=self.header.digest, version=self.header.version)
            self.model._isoexec_applied_weights = receipt
