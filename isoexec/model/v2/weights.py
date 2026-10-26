"""Author checkpoint mappings and canonical, local-shard loading."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import cast

import torch
from torch import nn

from isoexec.nn.inspect import Inventory
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import torch_dtype
from isoexec.storage import CheckpointStore

from .partition import TensorBinding
from .source import ModelSource, ModelSourceError
from .weight_recipes import WeightRecipe, materialize_recipe, validate_source_dtypes


@dataclass(frozen=True)
class WeightRef:
    """One source tensor, optionally transformed from an owned full input.

    The legacy unary transform receives a private CPU copy so in-place/view
    writes cannot contaminate another destination sharing this checkpoint key.
    This fallback copies the full input before the destination shard is sliced.
    """
    key: str
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None


@dataclass(frozen=True)
class WeightMap:
    """Canonical owners to source keys, full transforms or local-shard recipes."""

    tensors: Mapping[str, str | WeightRef | WeightRecipe]
    ignored_keys: tuple[str, ...] = ()
    ignored_prefixes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        refs: dict[str, WeightRef | WeightRecipe] = {}
        for name, value in self.tensors.items():
            ref = WeightRef(value) if isinstance(value, str) else value
            if not isinstance(name, str) or not name or not isinstance(ref, (WeightRef, WeightRecipe)):
                raise ValueError("WeightMap requires nonempty logical names and WeightRef or WeightRecipe values")
            if isinstance(ref, WeightRef) and (not isinstance(ref.key, str) or not ref.key
                    or (ref.transform is not None and not callable(ref.transform))):
                raise ValueError(f"{name}: invalid WeightRef key or transform")
            refs[name] = ref
        if any(not isinstance(key, str) or not key for key in (*self.ignored_keys, *self.ignored_prefixes)):
            raise ValueError("Ignored checkpoint keys and prefixes must be nonempty strings")
        if any(self.ignores(key) for ref in refs.values() for key in source_keys(ref)):
            raise ValueError("A mapped checkpoint key cannot also be ignored")
        object.__setattr__(self, "tensors", MappingProxyType(refs))

    def ignores(self, key: str) -> bool:
        return key in self.ignored_keys or key.startswith(self.ignored_prefixes)


def source_keys(reference: WeightRef | WeightRecipe) -> tuple[str, ...]:
    """All declared dependencies, independent of this rank's projected reads."""
    return reference.sources if isinstance(reference, WeightRecipe) else (reference.key,)


@dataclass(frozen=True)
class WeightLoad:
    source: str
    loaded: tuple[str, ...]
    ignored: tuple[str, ...]
    stage_filtered: tuple[str, ...]
    transformed: tuple[str, ...] = field(default_factory=tuple)
    checkpoint_sha256: str | None = None


def _checkpoint_identity(source: Path) -> tuple[str, dict[Path, tuple[int, int, int]]]:
    """Hash immutable safetensors artifacts with bounded memory, excluding paths."""
    files = sorted(source.glob("*.safetensors")) if source.is_dir() else [source]
    manifest, stamps = [], {}
    for path in files:
        before = path.stat()
        stamp = before.st_size, before.st_mtime_ns, before.st_ino
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        after = path.stat()
        if stamp != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError(f"Checkpoint changed during fingerprinting: {path}")
        stamps[path] = stamp
        manifest.append([path.name, digest.hexdigest()])
    return hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest(), stamps


def resolve_weight_map(source: ModelSource, model: nn.Module, inventory: Inventory) -> WeightMap:
    """Resolve weight.py once against the complete, unplaced model inventory."""
    factory = getattr(source.weight_module(), "weight_map", None)
    if not callable(factory):
        raise ModelSourceError(f"{source.package}.weight must define weight_map(model) -> WeightMap")
    result = factory(model)
    if not isinstance(result, WeightMap):
        raise ModelSourceError(f"{source.package}.weight.weight_map(model) must return WeightMap")
    expected = set(inventory.tensors) | set(inventory.buffers)
    if set(result.tensors) != expected:
        raise ModelSourceError(
            "weight_map must cover canonical parameter owners and synchronized buffers exactly; "
            f"missing={sorted(expected - set(result.tensors))}, extra={sorted(set(result.tensors) - expected)}"
        )
    return result


def local_checkpoint_path(checkpoint: str | Path) -> Path:
    """Canonicalize the directory, preserving an exact file's metadata selection.

    A selected safetensors symlink can point outside its config/tokenizer
    directory. Readers follow that link for bytes; resolving the final filename
    would instead discard the directory the caller selected for metadata.
    """
    path = Path(checkpoint).expanduser()
    return path.parent.resolve() / path.name if path.is_file() else path.resolve()


def resolve_checkpoint(checkpoint: str | Path, *, revision: str | None = None) -> Path:
    """Resolve an existing safetensors path or an HF repository to the same reader."""
    path = Path(checkpoint).expanduser()
    if path.exists():
        if path.is_dir() or path.suffix == ".safetensors":
            return local_checkpoint_path(path)
        raise ValueError(f"Checkpoint file must use safetensors: {path}")
    if isinstance(checkpoint, Path) or path.is_absolute() or str(checkpoint).startswith((".", "~")):
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint}")
    if str(checkpoint).endswith((".safetensors", ".bin", ".pt")):
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint}")
    try:
        hub = import_module("huggingface_hub")
    except ModuleNotFoundError as exc:
        if exc.name != "huggingface_hub":
            raise
        raise ImportError("HF checkpoint resolution requires huggingface_hub; local safetensors paths do not") from exc
    resolved = Path(hub.snapshot_download(
        repo_id=str(checkpoint), revision=revision, allow_patterns=["*.safetensors", "*.safetensors.index.json"],
    ))
    if not resolved.is_dir():
        raise FileNotFoundError(f"HF checkpoint snapshot is not a directory: {resolved}")
    return resolved.resolve()


def _destinations(
    model: nn.Module, specs: Mapping[str, LocalSpec], bindings: Sequence[TensorBinding],
) -> dict[str, torch.Tensor]:
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    destinations: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    objects: dict[int, str] = {}
    for binding in bindings:
        if binding.kind == "buffer" and not binding.synced:
            continue
        name, canonical = binding.local_name, binding.canonical_name
        if name in seen or canonical not in specs:
            raise ValueError(f"{name}: duplicate tensor binding or no local specification for {canonical}")
        seen.add(name)
        tensors = parameters if binding.kind == "parameter" else buffers
        if name not in tensors:
            raise ValueError(f"{name}: declared {binding.kind} is absent from the materialized stage")
        tensor, spec = tensors[name], specs[canonical]
        if tensor.is_meta or not spec.ep_local:
            raise ValueError(f"{name}: checkpoint destination must be materialized and owned by this rank")
        if tuple(tensor.shape) != spec.local_shape or tensor.dtype != torch_dtype(spec.dtype):
            raise ValueError(f"{name}: destination shape/dtype does not match its local specification")
        if canonical in destinations and destinations[canonical] is not tensor:
            raise ValueError(f"{canonical}: local tied aliases no longer share the same tensor")
        if id(tensor) in objects and objects[id(tensor)] != canonical:
            raise ValueError(f"{name}: one tensor is assigned to multiple canonical owners")
        objects[id(tensor)] = canonical
        destinations[canonical] = tensor
    if set(parameters) - seen:
        raise ValueError(f"Parameters without checkpoint bindings: {sorted(set(parameters) - seen)}")
    expected = {name for name, spec in specs.items() if spec.ep_local}
    if set(destinations) != expected:
        raise ValueError(f"Local specifications without destinations: {sorted(expected - set(destinations))}")
    return destinations


def load_checkpoint(
    model: nn.Module,
    specs: Mapping[str, LocalSpec],
    bindings: Sequence[TensorBinding],
    mapping: WeightMap,
    checkpoint: str | Path,
    *,
    revision: str | None = None,
) -> WeightLoad:
    """Load held shards; failed stages must be discarded rather than executed partially loaded."""
    destinations = _destinations(model, specs, bindings)
    refs = cast(Mapping[str, WeightRef | WeightRecipe], mapping.tensors)
    if set(destinations) - set(refs):
        raise ValueError(f"No checkpoint mapping for {sorted(set(destinations) - set(refs))}")
    source = resolve_checkpoint(checkpoint, revision=revision)
    checkpoint_identity, stamps = _checkpoint_identity(source)
    store = CheckpointStore(str(source))
    loaded: list[str] = []
    transformed: list[str] = []
    try:
        keys = set(store.keys())
        required = {key for ref in refs.values() for key in source_keys(ref)}
        missing = required - keys
        unknown = {key for key in keys - required if not mapping.ignores(key)}
        if missing or unknown:
            raise ValueError(f"Checkpoint key mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
        validate_source_dtypes(store, tuple(sorted(required)))
        # Safetensors tensor factories inherit a surrounding native loader's
        # default device. All V2 source reads/transforms retain their CPU ABI;
        # dtype conversion also stays on CPU, before copying into held storage.
        with torch.no_grad(), torch.device("cpu"):
            for name, destination in destinations.items():
                ref, spec = refs[name], specs[name]
                if isinstance(ref, WeightRecipe):
                    try:
                        value = materialize_recipe(ref, store, spec)
                    except ValueError as error:
                        raise ValueError(f"{name}: {error}") from error
                    transformed.append(name)
                else:
                    reader = store.reader(ref.key)
                    shape = store.shape(ref.key)
                    if ref.transform is not None:
                        # Safetensors slices can share an mmap-backed source view.
                        # Each transform owns its input, including .data/view writes;
                        # version checks alone cannot isolate those aliases.
                        full = reader[(slice(None),) * len(shape)].clone()
                        reader = ref.transform(full)
                        if not isinstance(reader, torch.Tensor):
                            raise ValueError(f"{name}: WeightRef.transform must return a Tensor")
                        if reader.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
                            raise ValueError(f"{name}: WeightRef.transform must return ordinary floating storage")
                        shape = tuple(reader.shape)
                        transformed.append(name)
                    if shape != spec.full_shape:
                        raise ValueError(f"{name}: checkpoint shape {shape} != full logical shape {spec.full_shape}")
                    value = spec.slice(reader)
                if tuple(value.shape) != spec.local_shape:
                    raise ValueError(f"{name}: checkpoint slice {tuple(value.shape)} != local shape {spec.local_shape}")
                # Avoid a second device allocation for every checkpoint shard.
                # Native sleepable pools can retain those transient allocations
                # until their loading context exits. A contiguous, same-dtype
                # host source copies directly into the existing destination.
                destination.copy_(value.to(dtype=destination.dtype, device="cpu").contiguous())
                loaded.append(name)
        used_keys = {key for name in destinations for key in source_keys(refs[name])}
        for path, stamp in stamps.items():
            current = path.stat()
            if stamp != (current.st_size, current.st_mtime_ns, current.st_ino):
                raise ValueError(f"Checkpoint changed during loading: {path}")
        return WeightLoad(
            str(source), tuple(loaded), tuple(sorted(key for key in keys if mapping.ignores(key))),
            tuple(sorted(required - used_keys)), tuple(transformed), checkpoint_identity,
        )
    finally:
        store.close()
