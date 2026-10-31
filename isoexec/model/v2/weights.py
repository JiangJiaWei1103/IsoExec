"""Hugging Face checkpoint conversions followed by IsoExec local-shard loading."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from isoexec.nn.inspect import Inventory
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import LogicalTensor, torch_dtype
from isoexec.storage import CheckpointStore

from .partition import TensorBinding
from .source import ModelSource, ModelSourceError

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from transformers.core_model_loading import WeightConverter, WeightRenaming

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
_FLOAT_SOURCE_DTYPES = (*_FLOAT_DTYPES, "BF16", "F16", "F32", "F64")


@dataclass(frozen=True)
class CheckpointMapping:
    """A model's Hugging Face rename/convert rules, plus the model's full list of tensors."""

    transforms: tuple[WeightRenaming | WeightConverter, ...]
    inventory: Inventory
    config: PretrainedConfig | None = None
    ignored_patterns: tuple[str, ...] = ()

    def logical_names(self) -> set[str]:
        return set(self.inventory.tensors) | set(self.inventory.buffers)

    def canonical_name(self, name: str) -> str:
        aliases = {alias: tie.logical for tie in self.inventory.ties for alias in tie.aliases}
        return aliases.get(name, name)

    def logical_tensor(self, name: str) -> LogicalTensor:
        name = self.canonical_name(name)
        return self.inventory.tensors.get(name) or self.inventory.buffers[name]

    def is_ignored(self, name: str) -> bool:
        return any(re.search(pattern, name) for pattern in self.ignored_patterns)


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


def resolve_checkpoint_conversion_mapping(
    source: ModelSource,
    config: PretrainedConfig,
    model: nn.Module,
    inventory: Inventory,
) -> CheckpointMapping:
    from transformers.core_model_loading import WeightConverter, WeightRenaming

    factory = getattr(source.weight_module(), "checkpoint_conversion_mapping", None)
    if not callable(factory):
        raise ModelSourceError(f"{source.package}.weight must define checkpoint_conversion_mapping(config)")
    transforms = factory(config)
    if not isinstance(transforms, (list, tuple)) or not all(
        isinstance(item, (WeightRenaming, WeightConverter)) for item in transforms
    ):
        raise ModelSourceError(
            "checkpoint_conversion_mapping(config) must return HF WeightRenaming/WeightConverter entries"
        )
    ignored = getattr(model, "_keys_to_ignore_on_load_unexpected", None) or ()
    if not isinstance(ignored, (tuple, list, set)) or not all(isinstance(item, str) and item for item in ignored):
        raise ModelSourceError("_keys_to_ignore_on_load_unexpected must contain nonempty regex strings")
    for pattern in ignored:
        re.compile(pattern)
    return CheckpointMapping(
        transforms=tuple(transforms), inventory=inventory, config=config, ignored_patterns=tuple(sorted(ignored))
    )


@dataclass
class _Conversion:
    """Checkpoint keys that make `targets`, by one HF converter or (if `converter` is None) by a plain rename."""

    first_target: str
    converter: WeightConverter | None
    targets: tuple[str, ...]
    keys_by_pattern: dict[str, list[str]] = field(default_factory=dict)

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(key for keys in self.keys_by_pattern.values() for key in keys)


def _target_names(first_target: str, converter: WeightConverter, config: PretrainedConfig | None) -> tuple[str, ...]:
    """All target names of one converter, e.g. "layers.3.mixer.q" -> ("layers.3.mixer.q", "layers.3.mixer.gate")."""
    from transformers.core_model_loading import Chunk

    patterns = converter.target_patterns
    for operation in converter.operations:
        if isinstance(operation, Chunk) and operation.num_shards_attribute is not None:
            patterns = operation.get_target_patterns(patterns, config=config)
    first = first_target.replace("*.", "0.")
    matched = next((pattern for pattern in patterns if pattern in first), None)
    if matched is None:
        targets = tuple(patterns)
    else:
        prefix, _, suffix = first.partition(matched)
        targets = tuple(prefix + pattern + suffix for pattern in patterns)
    if any("*" in name or "\\1" in name for name in targets):
        raise ValueError(f"Unresolved HF conversion target patterns: {targets}")
    return targets


def _plan_conversions(
    mapping: CheckpointMapping,
    keys: Sequence[str],
) -> tuple[tuple[_Conversion, ...], tuple[str, ...]]:
    groups, ignored, unknown = _group_checkpoint_keys(mapping, keys)
    _check_coverage(groups, mapping, unknown)
    return groups, ignored


def _group_checkpoint_keys(
    mapping: CheckpointMapping,
    keys: Sequence[str],
) -> tuple[tuple[_Conversion, ...], tuple[str, ...], list[str]]:
    from transformers.core_model_loading import WeightConverter, WeightRenaming, dot_natural_key, rename_source_key

    # HF transforms remember what they matched, so each load works on fresh copies.
    transforms = deepcopy(mapping.transforms)
    renamings = [item for item in transforms if isinstance(item, WeightRenaming)]
    converters = [item for item in transforms if isinstance(item, WeightConverter)]
    converter_by_pattern = _converter_by_source_pattern(converters)
    logical_names = mapping.logical_names()

    groups: dict[str, _Conversion] = {}
    key_of_renamed: dict[str, str] = {}
    ignored: list[str] = []
    unknown: list[str] = []
    for key in sorted(keys, key=dot_natural_key):
        renamed, _ = rename_source_key(key, renamings, [])
        first_target, pattern = rename_source_key(renamed, [], converters)
        converter = None if pattern is None else converter_by_pattern[pattern]
        targets = (first_target,) if converter is None else _target_names(first_target, converter, mapping.config)

        if not any(mapping.canonical_name(name) in logical_names for name in targets):
            unexpected = [name for name in targets if not mapping.is_ignored(name)]
            if unexpected:
                unknown.extend(unexpected)
            else:
                ignored.append(key)
            continue

        # Many keys may feed one converter (experts.0, experts.1, ...), but two keys must not rename to the same name.
        first_key = key_of_renamed.setdefault(renamed, key)
        if first_key != key:
            raise ValueError(f"Multiple checkpoint tensors rename to {renamed}: {first_key}, {key}")

        group = groups.setdefault(first_target, _Conversion(first_target, converter, targets))
        if group.converter is not converter or (converter is None and group.keys_by_pattern):
            raise ValueError(f"Multiple checkpoint tensors/converters target {first_target}")
        group.keys_by_pattern.setdefault(key if pattern is None else pattern, []).append(key)
    return tuple(groups.values()), tuple(sorted(ignored)), unknown


def _converter_by_source_pattern(converters: Sequence[WeightConverter]) -> dict[str, WeightConverter]:
    by_pattern: dict[str, WeightConverter] = {}
    for converter in converters:
        for pattern in converter.source_patterns:
            if pattern in by_pattern:
                raise ValueError(f"Duplicate HF converter source pattern: {pattern}")
            by_pattern[pattern] = converter
    return by_pattern


def _check_coverage(
    groups: Iterable[_Conversion],
    mapping: CheckpointMapping,
    unknown_targets: Sequence[str],
) -> None:
    logical_names = mapping.logical_names()
    unknown = list(unknown_targets)
    produced: set[str] = set()
    for group in groups:
        if group.converter is not None:
            missing_sources = set(group.converter.source_patterns) - set(group.keys_by_pattern)
            if missing_sources:
                raise ValueError(
                    f"Checkpoint key mismatch: missing converter sources={sorted(missing_sources)} "
                    f"for {group.first_target}"
                )
        for target in group.targets:
            canonical = mapping.canonical_name(target)
            if canonical not in logical_names:
                unknown.append(target)
            if canonical in produced:
                raise ValueError(f"Multiple checkpoint outputs target canonical tensor {canonical}")
            produced.add(canonical)
    missing = logical_names - produced
    if missing or unknown:
        raise ValueError(f"Checkpoint key mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")


def _full_shape_model(targets: Iterable[str], mapping: CheckpointMapping) -> nn.Module:
    """HF Split reads each target's shape from a model.

    The real stage may hold only a slice of a target, or none of it, so build a
    stand-in whose parameters have full shapes but no storage (meta device).
    """
    model = nn.Module()
    for name in targets:
        logical = mapping.logical_tensor(name)
        *parents, leaf = name.split(".")
        owner = model
        for part in parents:
            if not hasattr(owner, part):
                owner.add_module(part, nn.Module())
            owner = owner.get_submodule(part)
        empty = torch.empty(logical.shape, dtype=torch_dtype(logical.dtype), device="meta")
        owner.register_parameter(leaf, nn.Parameter(empty, requires_grad=False))
    return model


def _convert_group(group: _Conversion, store: CheckpointStore, mapping: CheckpointMapping) -> dict[str, Any]:
    assert group.converter is not None
    # Use private copies: HF ops may keep state or change their inputs in place.
    converter = deepcopy(group.converter)
    for pattern, keys in group.keys_by_pattern.items():
        converter.collected_tensors[pattern] = [
            store.reader(key)[(slice(None),) * len(store.shape(key))].clone() for key in keys
        ]
    model = _full_shape_model(group.targets, mapping)
    values = converter.convert(group.first_target, model=model, config=mapping.config)
    if set(values) != set(group.targets):
        raise ValueError(
            f"{group.first_target}: HF converter outputs {sorted(values)} != declared targets {group.targets}"
        )
    # Validate the whole conversion group before writing any output.
    for target, tensor in values.items():
        name = mapping.canonical_name(target)
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu" or tensor.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"{name}: HF converter must return an ordinary CPU floating Tensor")
        expected = mapping.logical_tensor(name).shape
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{name}: converted shape {tuple(tensor.shape)} != full logical shape {expected}")
    return values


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
    resolved = Path(
        hub.snapshot_download(
            repo_id=str(checkpoint),
            revision=revision,
            allow_patterns=["*.safetensors", "*.safetensors.index.json"],
        )
    )
    if not resolved.is_dir():
        raise FileNotFoundError(f"HF checkpoint snapshot is not a directory: {resolved}")
    return resolved.resolve()


def _destinations(
    model: nn.Module,
    specs: Mapping[str, LocalSpec],
    bindings: Sequence[TensorBinding],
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
    mapping: CheckpointMapping,
    checkpoint: str | Path,
    *,
    revision: str | None = None,
) -> WeightLoad:
    """Check the whole checkpoint first, then copy only the shards this rank holds."""
    destinations = _destinations(model, specs, bindings)
    source = resolve_checkpoint(checkpoint, revision=revision)
    checkpoint_identity, stamps = _checkpoint_identity(source)
    store = CheckpointStore(str(source))
    loaded: list[str] = []
    transformed: list[str] = []
    filtered: list[str] = []
    try:
        groups, ignored = _plan_conversions(mapping, store.keys())
        unmapped = set(destinations) - mapping.logical_names()
        if unmapped:
            raise ValueError(f"No checkpoint mapping for {sorted(unmapped)}")
        _check_source_headers(groups, store, mapping)
        with torch.no_grad(), torch.device("cpu"):
            for group in groups:
                held = [target for target in group.targets if mapping.canonical_name(target) in destinations]
                if not held:
                    filtered.extend(group.sources)
                    continue
                names = _copy_group(group, held, store, mapping, specs, destinations)
                loaded.extend(names)
                if group.converter is not None:
                    transformed.extend(names)
        for path, stamp in stamps.items():
            current = path.stat()
            if stamp != (current.st_size, current.st_mtime_ns, current.st_ino):
                raise ValueError(f"Checkpoint changed during loading: {path}")
        return WeightLoad(
            source=str(source),
            loaded=tuple(loaded),
            ignored=ignored,
            stage_filtered=tuple(sorted(filtered)),
            transformed=tuple(transformed),
            checkpoint_sha256=checkpoint_identity,
        )
    finally:
        store.close()


def _check_source_headers(groups: Iterable[_Conversion], store: CheckpointStore, mapping: CheckpointMapping) -> None:
    """Check dtypes and shapes from file headers for every group, before anything is written."""
    for group in groups:
        for key in group.sources:
            dtype = store.dtype(key)
            if dtype not in _FLOAT_SOURCE_DTYPES:
                raise ValueError(
                    f"{key}: checkpoint encoded storage {dtype} is unsupported; V2 requires ordinary "
                    "floating sources and does not admit raw quantized codes"
                )
        if group.converter is None:
            name = mapping.canonical_name(group.first_target)
            shape, expected = store.shape(group.sources[0]), mapping.logical_tensor(name).shape
            if shape != expected:
                raise ValueError(f"{name}: checkpoint shape {shape} != full logical shape {expected}")


def _copy_group(
    group: _Conversion,
    held: Sequence[str],
    store: CheckpointStore,
    mapping: CheckpointMapping,
    specs: Mapping[str, LocalSpec],
    destinations: Mapping[str, torch.Tensor],
) -> list[str]:
    if group.converter is None:
        values = {group.first_target: store.reader(group.sources[0])}
    else:
        values = _convert_group(group, store, mapping)
    names: list[str] = []
    for target in held:
        name = mapping.canonical_name(target)
        spec, destination = specs[name], destinations[name]
        if spec.full_shape != mapping.logical_tensor(name).shape:
            raise ValueError(f"{name}: local specification disagrees with full logical shape")
        value = spec.slice(values[target])
        if tuple(value.shape) != spec.local_shape:
            raise ValueError(f"{name}: checkpoint slice {tuple(value.shape)} != local shape {spec.local_shape}")
        # Cast on CPU, then copy into the existing tensor, so no extra GPU memory is used.
        destination.copy_(value.to(dtype=destination.dtype, device="cpu").contiguous())
        names.append(name)
    return names
