# State

`sema.build_model_contract()` builds an `isoexec.model.contract.ModelContract`
whose current fields are state-only, from an
`nn.Module`, registered op IDs, and a mapping of stateful op IDs to inference
functions.

```python
from isoexec.core.registry_build import build_registry
from isoexec.state.inference import STATE_SPECS_BY_OP
from isoexec.state.sema import build_model_contract

op_registry = build_registry()
contract = build_model_contract(
    model,
    op_ids=op_registry.ops.keys(),
    inference_registry=STATE_SPECS_BY_OP,
)
```

- `contract.py`: portable `StateSpec`, `StateDecl`, and `StateRef`; it re-exports
  the model-owned `ModelContract` for compatibility.
- `../model/contract.py`: the one canonical `ModelContract` definition.
- `sema.py`: module traversal, inference dispatch, and contract materialization.
- `validation.py`: state field and model-wide identity/reference checks.
- `inference.py`: the mapping to op-owned rules, pending registry integration.

GQA and MLA inference live in `isoexec/ops/attention/state.py`. GQA produces
separate `k` and `v` entries with shape `(num_kv_heads, head_dim)` and `col(dim=0)`.
MLA produces a replicated `kv_latent` entry with shape
`(kv_lora_rank + qk_rope_head_dim,)`. All three entries use logical `bf16`,
`per_token`, `tokens_per_entry=1`, and `retention="full_history"`.

`isoexec/ops/gdn/conv_state.py` derives `conv_q`, `conv_k`, and `conv_v` from the
existing `GDN` metadata, carrying `conv_kernel - 1` inputs in logical bf16.
`isoexec/ops/gdn/state.py` derives only the fp32 `ssm` matrix, with shape
`(num_value_heads, key_head_dim, value_head_dim)`. These entries are `per_request`
with `col(dim=0)`; convolution width and chunk size do not change the `ssm` shape.

The GDN component is represented by separate stateful children:

```text
GDN parent
  conv: stateful_op_id="conv.short" -> conv_q / conv_k / conv_v
  core: stateful_op_id="gdn.core"   -> ssm
```

Both children expose the same canonical `GDN` metadata as `spec`; each rule
reads the fields it needs. Each child gets its own `module_path` and a `state_id`
derived from that path. The parent has no stateful declaration. A runtime
binding that subsumes convolution still has to account for both declarations;
fusion does not merge or duplicate their portable state requirements.

Components declare state with one `stateful_op_id` and canonical metadata in
`spec`. Sema uses that ID for inference and `StateRef.op_id`; an ordinary `op_id`
attribute does not declare state. Metadata is passed unchanged to inference.
Sema derives `state_id` from the module path; the root uses `"<root>"`.
Components do not provide `state_id`, and an explicit value is rejected.

`op_ids` comes from the op registry and includes both stateless and stateful ops.
`inference_registry` supplies state inference functions; adding an entry there
does not register an op. An unknown op, or a stateful invocation with missing or
non-callable inference, is an error. An invalid `stateful_op_id` is rejected,
including `None`; it does not make the module stateless.

## Invariants

- Each stateful module is inferred once per build.
- `state_id` is `module_path`; the root uses `"<root>"`.
- Equal shapes and module types do not merge state declarations.
- Every reference resolves to one declaration; every declaration has exactly
  one reference in this PR.
- Entry names are unique within a declaration; all state fields are validated.
- Every generated `module_path` must resolve through `model.get_submodule()`
  to the same module instance visited by Sema.
- Module/declaration order is not a binding key.
- A parent may contain multiple stateful children and stateless work. Each
  stateful child has its own module path and reference. Multiple registered
  paths to the same stateful instance, including through an aliased parent,
  are rejected. Stateless module instances may appear at multiple paths.

`validate_model_contract()` checks the materialized fields and reference links;
Sema additionally checks the live module tree and each invocation's inferred
requirements before returning that contract.

Sema does not execute or trace `forward()`. Exactly-once stateful invocation per
root forward remains a runtime requirement: static traversal cannot detect
repeated or skipped calls. Host projection, realization, binding, and recovery
after possible state mutation are outside this builder.

## Integration responsibilities

- Op registration supplies the registered `op_ids` and the inference callable
  for each supported stateful op. The current mapping can be replaced by another
  `Mapping` without changing Sema or the op-owned inference functions.
- Component construction supplies `stateful_op_id` and canonical `spec`.
  Model authors using those components do not provide `StateSpec` or perform
  inference registration. Each managed stateful invocation needs a registered
  module path; the GDN component supplies separate `conv` and `core` children.
- State inference and Sema own portable requirements, reference validation,
  and assembly of the model-owned contract. Parameters, aliases, other
  model fields, and execution identity remain separate integration work.
- Host integration consumes the validated contract, selected implementation
  requirements, and host config. Runtime realization and binding, KV sharing,
  and repeated/skipped invocation enforcement are follow-ups.

State declarations are not yet integrated into `isoexec.nn` or `OpTable`.
The CPU fixtures exercise the proposed stateful module interface.
`kv_sharing_target_layer_name`, target resolution, multiple `StateRef` objects
for one `StateDecl`, and KV-sharing execution remain outside this implementation.

## CPU verification

`tests/test_integration_cpu.py` builds one contract containing GQA, MLA, short
convolution, and GDN recurrence, alongside a stateless projection. Its parameters
are on `meta` or contain CPU NaNs, and its `forward()` raises if called. A second
case adds a registered test-only op with opaque metadata through a read-only
inference mapping and verifies that the existing declarations/references stay
unchanged.

These checks establish state-only construction and validation; they do not
establish native runtime support, GPU parity, or state round-trip equality.

Run from the repository root:

```bash
pytest isoexec/state/tests \
  isoexec/ops/attention/tests/test_state_inference_cpu.py \
  isoexec/ops/gdn/tests/test_conv_state_inference_cpu.py \
  isoexec/ops/gdn/tests/test_state_inference_cpu.py -q
ruff check isoexec/state \
  isoexec/ops/attention/state.py \
  isoexec/ops/attention/tests/test_state_inference_cpu.py \
  isoexec/ops/gdn/conv_state.py \
  isoexec/ops/gdn/tests/test_conv_state_inference_cpu.py \
  isoexec/ops/gdn/state.py \
  isoexec/ops/gdn/tests/test_state_inference_cpu.py
ruff format --check isoexec/state \
  isoexec/ops/attention/state.py \
  isoexec/ops/attention/tests/test_state_inference_cpu.py \
  isoexec/ops/gdn/conv_state.py \
  isoexec/ops/gdn/tests/test_conv_state_inference_cpu.py \
  isoexec/ops/gdn/state.py \
  isoexec/ops/gdn/tests/test_state_inference_cpu.py
```

For the macOS CPU environment used here, without resolving the project's
CUDA-only dependencies:

```bash
uv run --no-project --python 3.12 \
  --with torch==2.11.0 --with pytest --with numpy \
  python -m pytest isoexec/state/tests \
  isoexec/ops/attention/tests/test_state_inference_cpu.py \
  isoexec/ops/gdn/tests/test_conv_state_inference_cpu.py \
  isoexec/ops/gdn/tests/test_state_inference_cpu.py -q
```
