# How to support a new model?

Provide a Hugging Face `config.json`, an architecture-named `nn.Module`, and the
Hugging Face checkpoint conversion API. See [Qwen3.5](../isoexec/models/v2/qwen3_5/model.py).

Install `isoexec` in the worker environment. Transformers `>=5.20.2,<6` is installed
by default.

## Package layout

```text
isoexec/models/v2/
  qwen3_5/                 # architecture package
    model.py
    weight.py
  qwen2_moe/
    model.py
    weight.py
```

- Architecture package: named by architecture (`qwen3_5`, `qwen2_moe`); owns `model.py` and `weight.py`.
- Runtime config and weights: read from the selected local/private directory or pinned Hugging Face snapshot.

## `config.json`

Same format as Hugging Face:

- `model_type` — selects the Transformers config class
- `architectures` — class names; IsoExec uses the first matching `nn.Module` in
  your `model.py`

Private checkpoints use the same file locally. For an unknown `model_type`,
register it on each worker before construction:

```python
from transformers import AutoConfig

AutoConfig.register("my_model_type", MyConfig)
```

## `model.py`

```python
class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self, config: Qwen3_5Config, *, device="meta") -> None: ...

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return self.head(self.norm(hidden))
```

- Class name must appear in `architectures`.
- Constructor takes the HF config object from `config.json`.
- Build layers with `isoexec.nn`, and read sizes from that config
  (for example `hidden_size`, `num_hidden_layers`, `layer_types`).
- `forward` takes `input_ids` and returns logits by calling those submodules.

## `weight.py`

Import `WeightRenaming` and `WeightConverter` directly from Transformers. Return
checkpoint-to-model rules from `checkpoint_conversion_mapping(config)`:

```python
from transformers.core_model_loading import Split, WeightConverter, WeightRenaming


def checkpoint_conversion_mapping(config):
    return [
        WeightRenaming(r"^model\.language_model\.", ""),
        WeightRenaming(r"^embed_tokens\.weight$", "embed.weight"),
        # Preserve layers.N as the prefix; do not put layers.* in targets.
        WeightConverter(
            source_patterns=r"\.linear_attn\.in_proj_qkv\.weight$",
            target_patterns=[".mixer.q", ".mixer.k", ".mixer.v"],
            operations=[Split(dim=0)],
        ),
        # Continue for every parameter and synchronized buffer.
    ]
```

- `WeightRenaming`: checkpoint name -> registered model name. All renamings run
  in order, followed by at most one matching converter, as in Transformers.
- `WeightConverter`: one-to-many, many-to-one, or supported many-to-many tensor
  conversion using HF `ConversionOps`. Use upstream `Split` for sizes read from
  target parameter shapes, `Chunk` for
  equal chunks, and `Concatenate` / `Transpose` where applicable. IsoExec supplies
  `Deinterleave` for grouped layouts and `AddScalar` for scalar offsets.
- Names come from `nn.Module` registration, for example `self.layers[0].mixer.q`
  becomes `layers.0.mixer.q`. Only one checkpoint output may supply each canonical
  owner; tied aliases share that owner.
- Explicitly allow unused checkpoint namespaces using the HF model attribute
  `_keys_to_ignore_on_load_unexpected` (regex patterns matched against renamed
  names and expanded converter targets, as in HF). Missing model tensors,
  other unknown keys, duplicate renamed source names, and duplicate targets fail
  loading. Distinct indexed sources may share a converter pattern for list
  aggregation, including custom HF `ConversionOps`.
- Use the same mapping for a private/local `.safetensors` file or directory and
  a Hugging Face Hub ID with an optional pinned `revision`.

IsoExec validates checkpoint keys before writes. HF conversions see a temporary
meta module with full target shapes, never TP-local parameter shapes. Rename-only
weights read local slices directly. Converters receive private full CPU inputs for one conversion
group at a time; IsoExec selects TP/EP/PP-local storage and copies into existing
parameters. Operations receive checkpoint dtypes; destination dtype conversion
happens after the operations. Arithmetic operations should select their compute
dtype explicitly when needed. Use the same pinned Transformers version in all
workers; this path has been validated with 5.20.2.
Authors do not write `LocalSpec`, allocate GPU weights, or manage
runtime process groups. A converter's temporary CPU memory scales with its
conversion group. Quantized/encoded checkpoints are not supported by this path.

See the complete [Qwen3.5 mapping](../isoexec/models/v2/qwen3_5/weight.py) and
[HF conversion implementation](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/core_model_loading.py).
There is no legacy mapping fallback.
