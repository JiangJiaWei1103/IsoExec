# Using `isoexec.nn` components

Use `isoexec.nn` components inside an ordinary PyTorch `nn.Module`. Put the
model computation in `forward()`, and use the framework integration to build,
load, and run the model.

For new V2 models, use Hugging Face configuration and checkpoint conversions:

| File | What you write |
|---|---|
| `config.json` | HF `model_type`, `architectures`, dimensions and layer configuration |
| `model.py` | The architecture-named `nn.Module` and its `forward()` dataflow |
| `weight.py` | `checkpoint_conversion_mapping(config)` returns HF `WeightRenaming` / `WeightConverter` rules |

The package must be importable on every worker. See
[How to support new model?](support-new-model.md) for the complete interface and
Qwen3.5 example.

## Compose the model

Available components include `Attention`, `GDN`, `LatentAttention`, `MoE`,
`MLP`, `RMSNorm`, `Embedding`, `LMHead`, and `DecoderBlock`.

We recommend grouping the computation for one logical decoder layer in an
ordinary `nn.Module`, such as `Block(nn.Module)`, and storing repeated layers
in an `nn.ModuleList`. You do not have to define a custom Block class if
existing modules already represent your layers. `nn.ModuleList` is also a
recommendation rather than a required container.

This MLP-only example shows the recommended structure. It illustrates model
authoring; framework setup and checkpoint loading are separate.

```python
from torch import nn
import isoexec.nn as inn


class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm = inn.RMSNorm(hidden=hidden)
        self.mlp = inn.MLP(hidden=hidden, intermediate=2 * hidden)

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class Model(nn.Module):
    def __init__(self, hidden=16, vocab=32, num_layers=4):
        super().__init__()
        self.embed = inn.Embedding(vocab=vocab, hidden=hidden)
        self.blocks = nn.ModuleList(Block(hidden) for _ in range(num_layers))
        self.norm = inn.RMSNorm(hidden=hidden, role="final")
        self.head = inn.LMHead(vocab=vocab, hidden=hidden)

    def forward(self, input_ids):
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x)
        x = x * 0.5
        return self.head(self.norm(x))
```

Keep `forward()` as the model's computation. The framework integration handles
placement, checkpoint loading, and runtime setup.

For text models, write `forward(self, input_ids)` and call blocks as `block(x)`,
as in the example above. `input_ids` may be `torch.int32` or `torch.int64`.
Build and run the model through the framework integration, which supplies
sequence metadata such as token positions and sequence boundaries. You do not
need to pass `seq` through the model. Return the terminal `isoexec.nn.LMHead`
logits directly.

Existing models with `forward(self, input_ids, seq)` are still supported.
Keep passing `seq` to their components.

<a id="pipeline-layer-mapping"></a>

## Let IsoExec infer the PP layers

**By default, you do not need to write `pipeline_layers()`.** IsoExec looks at
the model's `nn.ModuleList` containers and the actual `forward()` dataflow. If
it can identify one unambiguous ordered layer sequence, it uses that sequence
for pipeline parallelism (PP).

A **logical layer** is a unit such as one decoder block. A **stage** is the
portion assigned to one PP rank and may contain several logical layers.

In the example above, the mapping is:

```text
self.blocks[0] -> logical layer 0
self.blocks[1] -> logical layer 1
self.blocks[2] -> logical layer 2
self.blocks[3] -> logical layer 3
```

Set PP in the framework's runtime configuration. You do not write stage
definitions in `model.py` or assign the embedding, norm, and head to ranks.

An `nn.ModuleList` does not guarantee that inference succeeds. Nested lists,
independent branches, or a model without a suitable list may leave the intended
layers unclear. In that case, IsoExec raises `PP_LAYERS_REQUIRED` and asks you
to add the method below.

## Provide pipeline_layers() when needed

Add `pipeline_layers()` to the same Model class in `model.py`. It tells
IsoExec which existing modules represent logical layers 0, 1, 2, and so on.

To select the blocks in an existing list:

```python
def pipeline_layers(self):
    return self.blocks
```

This is useful when nested lists make the intended layer level ambiguous.

If your layers are stored as separate attributes, return an ordered list or
tuple instead:

```python
def pipeline_layers(self):
    return [self.foo, self.bar, self.baz]
```

Here, `foo`, `bar`, and `baz` must already exist as registered modules and
must appear in their actual forward invocation order.

Follow these rules:

1. Return a nonempty `nn.ModuleList`, list, or tuple of existing `nn.Module`
   instances.
2. Each entry represents one whole logical layer. If Attention and MLP together
   form one layer, wrap them in a Block and return that Block.
3. Return module objects, not string paths or newly constructed modules.
   Nested groups such as `[(self.attn0, self.mlp0)]` are not supported.
4. Keep the method free of setup work or mutations. It should only return the
   ordered references.

You may provide this method proactively. If it exists, IsoExec validates and
uses it instead of automatic inference. An invalid mapping raises
`PP_LAYERS_INVALID`; it is not ignored.

This method defines logical layers, not PP stages. It does not contain PP size,
rank numbers, stage inputs/outputs, or deployment settings.

## Keep forward() within the supported authoring rules

- Use fixed dataflow. Configuration-dependent structure is allowed; Python
  branches that depend on runtime tensor values are not.
- Invoke each stateful component once per root `forward()`. Weight tying is
  allowed.
- Return the terminal `LMHead` output without further computation after it.
- Supported activation mutations such as `+=` are allowed. Do not mutate
  model inputs, parameters, or persistent buffers inside `forward()`.
- Authored random draws and active dropout are currently unsupported. A
  `pipeline_layers()` method cannot make them supported.
- Avoid custom `autograd.Function`, hooks, instance `forward` replacements,
  and authored grad/inference/autocast mode changes.

See the [capture limits](../isoexec/frontend/DESIGN.md#capture-mutation-and-refusal-boundaries)
for the complete contract.

<a id="pipeline-explicit-component-extensions"></a>

## Optional: extend a Component

For ordinary composition, use `Block(nn.Module)`; no capture registration is
needed for that Block.

If you subclass an `isoexec.nn.Component`, register the exact class at import
time in `model.py` so every worker sees the definition:

```python
from isoexec.frontend.capture.component_capture import register_capture_component


class ScaledMLP(inn.MLP):
    def __init__(self, *, output_scale, **kwargs):
        super().__init__(**kwargs)
        self.output_scale = output_scale

    def facts(self):
        return {**super().facts(), "output_scale": self.output_scale}

    def forward(self, x, seq=None, aux=None):
        return super().forward(x, seq, aux=aux) * self.output_scale


register_capture_component(ScaledMLP, sequence_context=True)
```

Each subclass needs its own registration. With `sequence_context=True`,
IsoExec supplies `seq` when a model written as `forward(self, input_ids)` calls
the component without it, for example `self.mlp(x)`. Keep the `seq` parameter
in the component's own `forward()`. An explicitly passed `seq` value, including
`None`, is used unchanged.

Keep the registered `forward()` definition unchanged. If you change the
component's shape, dtype, state, layout, or numerical behavior, update its
contracts as well. See
[Component extension requirements](../isoexec/frontend/DESIGN.md#capture-component-registration).

## Inspect a model during setup

The framework integration performs placement and completes runtime setup.
These helpers are useful when inspecting the constructed model:

| Helper | Use |
|---|---|
| `inn.inventory(model)` | Inspect logical tensors, buffers, and tied weights |
| `inn.resolved_ops(model)` | Inspect operation bindings after placement |
| `inn.verify_placed(model, required_only=True)` | Inspect required bindings that are still unfilled after placement |

`resolved_ops()` and `verify_placed()` reject components that have not been
placed. The setup and binding lifecycle is described in
[component placement](../isoexec/frontend/DESIGN.md#preparation-component-binding).

## Fix a reported error

Read the error's `location`, `reason`, and `action`. Apply the correction and
build the model again.

| Error | What to do |
|---|---|
| `PP_LAYERS_REQUIRED` | Add `pipeline_layers()` with ordered existing modules |
| `PP_LAYERS_INVALID` | Correct the named module reference, order, alias, or layer grouping |
| `PP_CAPTURE_UNSUPPORTED` | Fix the named unsupported operation or effect; adding a layer list will not fix capture |
| `PP_STATEFUL_INVOCATION` | Remove repeated calls or aliases of the named stateful component |
| `PP_ASSIGNMENT_INVALID` | Correct the runtime PP configuration or layer assignment |
| `PP_BOUNDARY_UNSUPPORTED` | Follow the named partition/backend correction; a layer list does not add missing runtime capabilities |

For example, `PP_LAYERS_INVALID` may tell you to return `self.blocks[1]`
instead of the string `"blocks.1"`. When `PP_LAYERS_REQUIRED` reports
multiple candidate layer levels, choose the level intended by your model and
return those modules through `pipeline_layers()`.

Internal validation, error fields, and worker failure handling are documented
in [pipeline diagnostics](../isoexec/frontend/DESIGN.md#partition-diagnostics-and-failure-handling).
