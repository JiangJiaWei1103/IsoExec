# How to support a new model?

Provide a Hugging Face `config.json`, an architecture-named `nn.Module`, and the
existing `weight_map` API. See [Qwen3.5](../isoexec/models/v2/qwen3_5/model.py).

Install `isoexec[model-v2]` in the worker environment (Transformers 5.16.1+).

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
TODO: figure out a way to let user implement weight mapping more easier.

```python
def weight_map(model) -> WeightMap: ...
```

Map each registered parameter FQN (for example `layers.0.mixer.q`) to a
checkpoint key, `WeightRef`, or `WeightRecipe`.
