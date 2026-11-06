# IsoExec package

The top-level `isoexec` package exports `IsoExecConfig`, `ModelSource` and
`ModelSourceError`. See the repository [README](../README.md) for installation,
[Support a new model](../docs/support-new-model.md) for the model package contract,
the [compiler design](compiler/DESIGN.md) for the internals, and [STATUS](../STATUS.md)
for measured support and limits.

Importing the package initializes no CUDA context and imports no trainer or
serving framework. The SkyRL integration constructs the Megatron trainer model and
registers the vLLM engine model in each worker.

| Directory | Responsibility |
| --- | --- |
| `models/` | Built-in model packages (`model.py` + `weight.py`) and the `ModelSource` descriptor. |
| `nn/` | Model components (`Attention`, `GDN`, `MLP`, `MoE`, norms, embedding, head). |
| `compiler/` | Source reconstruction, export capture, stage partitioning, placement and checkpoint realization. |
| `core/`, `ops/` | Operator registration, numerical kernels and their bindings. |
| `schema/`, `state/`, `storage/`, `weights/` | Typed tensor/state contracts, packed storage and checkpoint weight operations. |
| `checks/` | Configuration, dependency, logprob and weight compatibility checks. |
| `runtimes/` | Megatron trainer and vLLM engine adapters. |
| `sync/` | Trainer-to-engine weight synchronization. |
| `integrations/` | SkyRL configuration, training, scoring and full-distribution transport. |

The native training loop recomputes policy scores before an update and checks
exact equality against rollout scores for valid tokens from the same policy.
These checks enforce agreement; architecture support alone does not certify every
checkpoint, parallel layout or training feature.
