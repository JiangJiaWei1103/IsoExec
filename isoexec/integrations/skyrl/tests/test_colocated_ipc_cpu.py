"""CPU checks of SkyRL's per-GPU IPC envelope (no optional training stack imports)."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest


def skyrl_checkout() -> Path:
    """The SkyRL source tree these tests read lightweight modules from, BY PATH (importing ``skyrl`` would
    pull the GPU training stack, and under pytest's rootdir insertion the name can even resolve to
    ``isoexec/integrations/skyrl``). Looked for next to the IsoExec checkout, in ``SKYRL_SRC``, then on
    ``sys.path`` (how the cluster container ships it); skipped when none has the weight-sync sources."""
    marker = "skyrl/backends/skyrl_train/weight_sync/base.py"
    candidates = [Path(__file__).resolve().parents[5] / "SkyRL"]
    candidates += [Path(p) for p in os.environ.get("SKYRL_SRC", "").split(os.pathsep) if p]
    candidates += [Path(p) for p in sys.path if p]
    for candidate in candidates:
        if (candidate / marker).is_file():
            return candidate
    pytest.skip("SkyRL sources not found next to IsoExec, in SKYRL_SRC, or on sys.path")


@pytest.fixture(scope="module")
def ipc():
    path = skyrl_checkout() / "skyrl/backends/skyrl_train/weight_sync/ipc_metadata.py"
    spec = importlib.util.spec_from_file_location("skyrl_ipc_metadata_cpu", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metadata(name, size):
    return {"names": [name], "dtype_names": ["uint8"], "shapes": [[size]], "sizes": [size]}


def test_ipc_keeps_each_gpus_expert_names_and_header_length(ipc):
    first = _metadata("lm.layers.0.mlp.experts.0.gate", 4)
    second = _metadata("lm.layers.0.mlp.experts.1.gate", 4)
    handles, metadata = ipc.merge_ipc_metadata([("gpu-b", "handle-b", second), ("gpu-a", "handle-a", first)])
    assert handles == {"gpu-b": "handle-b", "gpu-a": "handle-a"}
    request = {**first, "metadata_by_gpu": metadata}
    assert ipc.ipc_chunk_metadata(request, "gpu-b") == second
    # Header JSON length changes with destination ranks; rank 0's size cannot decode every buffer.
    metadata["gpu-b"] = _metadata("__isoexec__/handshake", 173)
    assert ipc.ipc_chunk_metadata(request, "gpu-b")["sizes"] == [173]


def test_ipc_duplicate_uuid_and_missing_metadata_refuse(ipc):
    meta = _metadata("a", 4)
    with pytest.raises(ValueError, match="weight_sync.ipc.*duplicate"):
        ipc.merge_ipc_metadata([("same", "a", meta), ("same", "b", meta)])
    with pytest.raises(ValueError, match="weight_sync.ipc.*missing"):
        ipc.ipc_chunk_metadata({**meta, "metadata_by_gpu": {"other": meta}}, "mine")


def test_legacy_ipc_metadata_remains_readable(ipc):
    meta = _metadata("a", 4)
    assert ipc.ipc_chunk_metadata(meta, "gpu-a") == meta


@pytest.mark.parametrize(
    "field,value", [("sizes", [3]), ("sizes", []), ("shapes", [[-4]]), ("dtype_names", []), ("names", [])]
)
def test_inconsistent_ipc_metadata_refuses_before_unpack(ipc, field, value):
    meta = {**_metadata("a", 4), field: value}
    with pytest.raises(ValueError, match="weight_sync.ipc"):
        ipc.ipc_chunk_metadata({"metadata_by_gpu": {"gpu": meta}}, "gpu")
