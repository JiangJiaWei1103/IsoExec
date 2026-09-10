# IsoExec package

The public entry point is `isoexec`. See the repository [README](../README.md)
for installation, framework flags and the seven-function API, and
[STATUS](../STATUS.md) for measured support and remaining limitations.

Importing the package initializes no CUDA context and imports no trainer or
serving framework. Host installation is explicit through `register`; framework
adapters call it in each worker before constructing the host model.

| Directory | Responsibility |
| --- | --- |
| `schema/`, `models/` | Typed model configuration, placement, precision and supported model import. |
| `core/`, `common/` | Operator registration and shared model execution. |
| `ops/` | Numerical kernels and their bindings. |
| `checks/` | Execution, topology, toolchain, weight and scoring compatibility checks. |
| `runtimes/` | Eager, Megatron, FSDP, FSDP2, vLLM and SGLang host implementations. |
| `sync/` | Canonical weight streams, shard selection and verified receiver updates. |
| `integrations/` | Native SkyRL and verl configuration, training and transport adapters. |
| `pinned-wheels/` | Runtime provenance for the certified environment. |

The native training loop recomputes policy scores before an update and checks
exact equality against rollout scores for valid tokens from the same policy.
Weight updates verify complete coverage and applied bytes before generation
resumes. These checks enforce agreement; architecture support alone does not
certify every checkpoint, parallel layout or training feature.
