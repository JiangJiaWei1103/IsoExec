# Unified model layout

Every supported checkpoint routes to one canonical package under `isoexec/models/`.
The former `_experimental` packages and their separate routing map have been
removed. `component_folder_for(raw_config)` selects the canonical package from
checkpoint architecture facts.

Each package exports `Model` and `model_config_from_hf`. The generic
`build_component_model(folder, raw_config)` calls those exports to construct a
model with global parameter shapes on the meta device. `component_model_for(path)`
reads the checkpoint's `config.json` and performs the same route and construction.
No architecture selection or kernel import occurs during model construction.

A base model package contains:

| File | Responsibility |
| --- | --- |
| `model.py` | Ordinary module composition and forward |
| `component_config.py` | Family-native configuration and strict checkpoint importer |
| `component_weights.py` | Checkpoint mapping derived from the constructed model |
| `config.py` | Schema configuration still consumed by deployment metadata |
| `weights.py` | Schema checkpoint vocabulary used by existing build and sync APIs |
| `profile.py`, when supplied | Published precision variants and GEMM coverage |

Qwen3.5-9B and Qwen3.6-27B reuse the Qwen3.5 family model, importer and component
weight mapping. Their released checkpoint documents are shared with their schema
configuration rather than duplicated. MiMo and GLM each own their model composition.

The schema configuration remains a production dependency: precision expansion,
installation coverage and existing build/sync interfaces still consume it. It is
not an alternative forward implementation. Removing it requires migrating those
consumers and preserving their published policies; moving it into tests would
break production. Component tests compare shapes, checkpoint mapping, state and
numerical execution with the independent test oracle while this boundary remains.

Placement walks the components and binds their numerical implementations through
one private [OpTable](op-table-redesign.md). Models contain no host-specific table
wiring. Engine adapters attach engine-owned resources before execution validation.

To add a model using supported components, provide its composition, strict config
importer, checkpoint mapping, published deployment metadata and discovery entry.
Add inventory, checkpoint and numerical parity tests for the new architecture.
Shared numerical implementations belong to operation families; reusable parameter
and state ownership belongs to `isoexec.nn` components.
