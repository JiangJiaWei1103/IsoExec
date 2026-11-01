"""Primitives for converting and loading HF weights."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from importlib import import_module
from itertools import chain
from types import ModuleType
from typing import TYPE_CHECKING

import torch
from torch import nn
from transformers.core_model_loading import WeightConverter, WeightRenaming, rename_source_key

if TYPE_CHECKING:
    from transformers import PretrainedConfig

VALID_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def weight_module(hf_config: PretrainedConfig) -> ModuleType:
    """Return the built-in weight module for an HF model configuration."""
    modules = {
        "qwen3_5": "isoexec.models.v2.qwen3_5.weight",
        "qwen2_moe": "isoexec.models.v2.qwen2_moe.weight",
    }
    try:
        module = modules[hf_config.model_type]
    except KeyError as error:
        raise ValueError(f"No weight module for HF model_type={hf_config.model_type!r}") from error
    return import_module(module)


def ignored_patterns(hf_config: PretrainedConfig) -> tuple[str, ...]:
    """Return unexpected weight names excluded from native loading."""
    # Match the existing Qwen3_5ForConditionalGeneration declarations during migration.
    # TODO(jiangjiawei1103): Better handling for ignored patterns.
    if hf_config.model_type == "qwen3_5":
        patterns = (r"^model\.visual\.", r"^mtp\.")
        if hf_config.tie_word_embeddings:
            patterns += (r"^lm_head\.weight$",)
        return patterns
    return ()


def _named_tensors(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return all parameters and buffers of ``module``.
    
    Tensors are keyed by fully qualified name. Shared tensors are kept under
    every name they appear at, e.g., ``embed.weight`` and ``lm_head.weight``.
    """
    params = module.named_parameters(remove_duplicate=False)
    buffers = module.named_buffers(remove_duplicate=False)
    return dict(chain(params, buffers))


def _is_allocated_floating(tensor: object) -> bool:
    return isinstance(tensor, torch.Tensor) and not tensor.is_meta and tensor.dtype in VALID_DTYPES


def _conversion_mapping(hf_config: PretrainedConfig) -> tuple[list[WeightRenaming], list[WeightConverter]]:
    """Return the renamings and converters of ``checkpoint_conversion_mapping``."""
    renamings, converters = [], []
    for transform in weight_module(hf_config).checkpoint_conversion_mapping(hf_config):
        if isinstance(transform, WeightConverter):
            if len(transform.source_patterns) != 1:
                raise ValueError("Weight loading currently requires one source pattern per converter")
            converters.append(transform)
        elif isinstance(transform, WeightRenaming):
            renamings.append(transform)
        else:
            raise TypeError("checkpoint_conversion_mapping must return HF WeightRenaming/WeightConverter entries")
    return renamings, converters


def _find_mapping(
    hf_weight_name: str,
    renamings: list[WeightRenaming],
    converters: list[WeightConverter],
) -> tuple[WeightConverter | None, str | None, tuple[str, ...]]:
    """Return the matched converter, its source pattern, and the logical names.

    As in HF ``rename_source_key``, every renaming applies, then at most one
    converter. A converter renames the key to its first target pattern; the
    other logical names share that prefix and suffix, as in
    ``WeightConverter.convert``.
    """
    renamed_key, _ = rename_source_key(hf_weight_name, renamings, [])
    for converter in converters:
        logical_name, source_pattern = converter.rename_source_key(renamed_key)
        if source_pattern is None:
            continue
        first_pattern = converter.target_patterns[0]
        prefix, found, suffix = logical_name.partition(first_pattern)
        if not found:
            raise ValueError(f"{hf_weight_name}: renamed key {logical_name!r} lacks target pattern {first_pattern!r}")
        return converter, source_pattern, tuple(prefix + target + suffix for target in converter.target_patterns)
    return None, None, (renamed_key,)


def _write(
    dst: torch.Tensor,
    src: torch.Tensor,
    logical_name: str,
    loaded: defaultdict[torch.Tensor, set[str]],
) -> None:
    """Copy ``src`` into the registered ``dst`` and record ``logical_name``.

    A shared tensor is copied once; later logical names must match it bitwise.
    Note that ``loaded`` has side effect.
    """
    if not _is_allocated_floating(dst):
        raise ValueError(f"{logical_name}: expected an allocated floating registered tensor")
    if not _is_allocated_floating(src):
        raise ValueError(f"{logical_name}: conversion must return an allocated floating tensor")
    if src.shape != dst.shape:
        raise ValueError(f"{logical_name}: loaded shape {tuple(src.shape)} != registered shape {tuple(dst.shape)}")
    if dst in loaded:
        # Bitwise parity for shared tensor; make byte views valid for strided inputs.
        src = src.to(dtype=dst.dtype).contiguous()
        current = dst.detach().to(device=src.device).contiguous()
        if not torch.equal(current.reshape(-1).view(torch.uint8), src.reshape(-1).view(torch.uint8)):
            raise ValueError(f"{logical_name}: conflicting values for a shared tensor in one load_weights call")
    else:
        # Like vLLM's default_weight_loader, copy_ casts to dst.dtype automatically.
        # https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/model_executor/model_loader/weight_utils.py#L1244-L1258
        dst.copy_(src)
    loaded[dst].add(logical_name)


@torch.no_grad()
def load_weights(
    module: nn.Module,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    hf_config: PretrainedConfig,
) -> set[str]:
    """Load HF weights and return the loaded logical names.

    An HF weight name is a checkpoint key. A logical name is the fully qualified
    name of a parameter or buffer registered in ``module``; a shared tensor has
    several, e.g., ``embed.weight`` and ``head.weight``. Each HF weight is mapped
    to its logical names, converted, and written into the registered tensors.
    Copies completed before an error are not rolled back.
    """
    # TODO(jiangjiawei1103): Add tests.
    renamings, converters = _conversion_mapping(hf_config)
    ignored = ignored_patterns(hf_config)

    registered = _named_tensors(module)
    loaded: defaultdict[torch.Tensor, set[str]] = defaultdict(set)
    for hf_weight_name, tensor in weights:
        # TODO(jiangjiawei1103): Refactor find mapping.
        converter, source_pattern, logical_names = _find_mapping(hf_weight_name, renamings, converters)
        missing = [name for name in logical_names if name not in registered]
        if len(missing) == len(logical_names) and all(any(re.search(p, name) for p in ignored) for name in missing):
            continue
        if missing:
            if logical_names == (hf_weight_name,):
                raise ValueError(f"Unknown HF weight name: {hf_weight_name}")
            raise ValueError(f"{hf_weight_name}: mapped logical name is not registered: {missing}")
        if not _is_allocated_floating(tensor):
            raise ValueError(f"{hf_weight_name}: expected an allocated floating tensor")

        converted = {logical_names[0]: tensor}
        if converter is not None:
            # Clone so an in-place ConversionOps cannot modify the supplied tensor.
            converter.collected_tensors[source_pattern] = [tensor.clone()]
            converted = converter.convert(logical_names[0], model=module, config=hf_config)
            if set(converted) != set(logical_names):
                raise ValueError(f"{hf_weight_name}: converted logical names do not match {logical_names}")
        # TODO(jiangjiawei1103): Handle parallelism here.
        for logical_name, src in converted.items():
            dst = registered[logical_name]
            _write(dst, src, logical_name, loaded)
    return set().union(*loaded.values())
