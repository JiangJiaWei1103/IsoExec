"""Independent Transformers checkpoint fixtures and real local-shard loading."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import Qwen3_5Config, Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from isoexec.model.v2.partition import TensorBinding
from isoexec.model.v2.weights import CheckpointMapping, load_checkpoint
from isoexec.runtimes.parallel import LocalSpec
from isoexec.schema import torch_dtype


def checkpoint_shapes(raw: Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    """Use upstream model registration, not IsoExec's map, as the source-name oracle."""
    config = Qwen3_5Config.from_dict(dict(raw))
    text = config.get_text_config()
    assert isinstance(text, Qwen3_5TextConfig)
    with torch.device("meta"):
        reference = Qwen3_5TextModel(text)
    shapes = {"model.language_model." + name: tuple(tensor.shape) for name, tensor in reference.state_dict().items()}
    if not config.tie_word_embeddings:
        shapes["lm_head.weight"] = (text.vocab_size, text.hidden_size)
    return shapes


def checkpoint_tensors(raw: Mapping[str, Any], *, seed: int = 91) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {
        name: (
            torch.full(shape, 1.25, dtype=torch.float32)
            if "norm.weight" in name
            else (torch.randn(shape, generator=generator) * 0.04).bfloat16()
        )
        for name, shape in checkpoint_shapes(raw).items()
    }


def load_shards(
    mapping: CheckpointMapping, specs: Mapping[str, LocalSpec], checkpoint: Path
) -> dict[str, torch.Tensor]:
    """Read actual safetensors through the production loader under supplied rank metadata."""
    model = nn.Module()
    for name, spec in specs.items():
        parent, _, leaf = name.rpartition(".")
        owner = model
        for part in parent.split(".") if parent else ():
            if not hasattr(owner, part):
                owner.add_module(part, nn.Module())
            owner = owner.get_submodule(part)
        owner.register_parameter(leaf, nn.Parameter(torch.empty(spec.local_shape, dtype=torch_dtype(spec.dtype))))
    load_checkpoint(model, specs, tuple(TensorBinding(name, name, "parameter") for name in specs), mapping, checkpoint)
    return dict(model.named_parameters())
