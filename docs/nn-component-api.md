# `isoexec.nn` component API

Design against the `ops-registration-refactor` branch. Companion to [model refactor](model-module-refactor.md),
[OpTable redesign](op-table-redesign.md) and [contract redesign](contract-redesign.md). Documentation only.

> **How to read this note.** It is part description and part plan, and the two are marked, because a
> reader who cannot tell them apart will go looking in the code for something that was never built.
>
> - Unmarked prose and every code block describe **what the code is today**. Code blocks are
>   transcribed from the source and are expected to match it; if one does not, the source is right.
> - **INTENDED:** marks a design decision that has **not landed**. It is the plan, not the code.
>   Each one names what is there instead, so the gap is checkable rather than implied.
>
> §9 tracks the migration order and is the authority on what step the work is on.

A model author composes `isoexec.nn.Attention(hidden=..., heads=...)` and writes `forward`. This note
specifies what those components are: how they obtain their kernels, how placement reaches them, how an
engine substitutes a cache-aware kernel, and what they report for the peer digest.

**1. "Components import their ops" is true for one of three classes**

Read `trainer_op_table` ([eager host](../isoexec/runtimes/eager/host.py)), `sharded_op_table`
([parallel](../isoexec/runtimes/parallel.py)) and `engine_op_table` ([vLLM wrapper](../isoexec/runtimes/vllm/wrapper.py))
side by side. The entries separate by *what the callable is a function of*:

| Class | Examples | Function of | Fill path |
| --- | --- | --- | --- |
| Stateless arithmetic | `mm`, `norms.*`, `rope.apply`, `attention.gate`, `residual.add`, `embed.lookup`, `logprobs.head`, trainer `attention.core.gqa`, `gdn.core`, `moe.route_*` | arch only | **imported** from the family facade |
| Placement movement | `row_parallel`, `tree_all_reduce`, `tp_copy`, `all_gather`, `kv_gather`, SP seams, the CP attention seam (`cp_gather`), EP/ETP-wrapped `expert_mlp`/`combine`, vocab-parallel `embed` | a `Placement` | **constructed** by the component from a `Placement` it receives once, through `nn.Seams` (reached as `self.seams`) |
| Engine state | paged `attention.core.gqa`, cpr `gdn.core`, `attention.core.mla`, `lm_head_slice`, group-bearing `log_softmax` | engine objects the component must never see | **attached** by the adapter into a slot that refuses until filled |

Stating the slogan without this split is what produces `mixer.core = closure` patches. The design is: no
table; one slot type; three fill paths; one resolution point (`apply_placement`); one injection point
(`attach_core`); one test seam (slot assignment).

**All three fill paths are PUBLIC**, and that is what makes a component this tier does not ship a real
option rather than an argument. `nn.resolve` answers for stateless arithmetic, `attach_core` is the
adapter's own, and `nn.Seams` answers for placement movement — reached on a placed component as
`self.seams`, narrowed per part with `seams.at("fc1")`, with `bind_seam` for handing an already
resolved binding its collective. Until it was published, the one out-of-tier component in the tree
(the MLA mixer, then in `models/glm4_7_flash_experimental/`) filled its `mm` honestly and reached
into `nn/_seams` for its `tp_copy` and its `row_parallel`, and said so in its own header. The mixer
is `isoexec/nn/mla.py` now — a fleet component, one architecture's row and several checkpoints' —
and `isoexec/tests/test_nn_public_surface_cpu.py` — outside the tier, on purpose — builds a novel component against the public names alone
and refuses, by reading its own AST, any `_`-prefixed import.

**Context parallelism is refused, not implemented** (`Component.CONTEXT_PARALLEL`). A CP cut gives a
rank a subset of the tokens and the qualification for it is a seam — the incumbent's
`collectives.cp_gather` in front of the core — which this tier does not build. Because no op id,
impl id or recorded input is a function of which tokens a rank holds, a cp=2 placement used to
resolve *byte-identically* to cp=1 and fold to the same execution digest: a handshake that passes
while the bits differ. The default is `None` and `apply_placement` refuses, so a kind fails closed
rather than silently. `checks/topology.py` still admits `("megatron", "sm90", 1, 1, 1, 1, 2)`; that
row is the Stack's qualification, and the two need reconciling.

**INTENDED:** `bind()` does not survive — its three jobs separate. It is still here: the
`integration.bind` retaggers serve the host-table path and, per §9 step 2, go with the host tables at
step 8. Until then both paths exist, and they read the same impl-id constants so they cannot name
different kernels for one selected package.

**2. Slots**

```python
@dataclass(frozen=True)
class ResolvedOp:                    # isoexec/nn/_slots.py
    op: str          # "attention.core.gqa"
    impl: str        # "varlen_custom"
    version: int | None             # None when the provider declares none — see below
    provider: str    # "ops.attention" | "ops.attention.sm90" | "runtimes.vllm" | "test"
    inputs: Mapping[str, Any] = {}  # ACTUAL caller-supplied values the callable was built with
    fn: Callable = ...

    @property
    def owns(self) -> Mapping[str, str]:   # {op id: impl id} this callable ALSO computes
        ...                                # over fn.owns -- a property, deliberately not a field
    @property
    def ops(self) -> tuple[str, ...]:      # every op id it executes; (self.op,) unless composed
        ...
```

`version` is `None`, never a fabricated `1`, when the provider declares none: the plain-torch
references in `common/reference.py` carry no version, and recording a `1` for them would make a
reference compare *equal* to a peer's real v1 kernel — the one comparison the record exists to make
fail. A consumer that requires a version refuses `None`; it cannot be fooled by it.

`owns` is what the resolution says this implementation also computes — the GDN scan folds the q/k
l2 norm and the gate in kernel; the fused q/k-norm-plus-rope kernel computes the rotation. A
component reads it to decide what **not** to resolve separately.

It is a **property over `fn.owns`, not a field**, and that is the load-bearing part: the statement
has exactly one home and that home is the callable. Every reader already looks there (`ops` reads
its keys, `checks/execution.py` reads its values), so a copy on the record would be a second home
for one sentence — and the two composed-stage builders in this tier were observed filling it
differently, a stage owning three ops beside a record that said it owned none. The resolvers still
state it from their own authority (`OpBinding` in `ops/reference.py` on a non-accelerator host, the
kernel package's `_OWNED` on an accelerator) and `nn/_resolve.py` stamps it onto the callable.

`OpSlots` is per-instance, attribute-addressed, over a closed set the component class declares. Reading a
slot yields the callable; `resolved()` yields `{name: ResolvedOp}`; assigning a bare callable records
`provider="test"`, so a substituted op is visible in the identity report and cannot become a silent
production fallback. A slot's value before it is filled is an `Unbound` sentinel that raises on call,
naming the site, the slot, and the verb that fills it — never a `None` call mid-forward. An `Unbound`
slot is also how a component states a **settled** absence: `verify_placed` reports the verb, and a
verb beginning "nothing does:" means the configuration leaves that slot empty for good (an ungated
row's `gate`, a GDN row whose core absorbs the convolution) rather than something somebody owes.

Kernel-fixed properties (`num_splits`, `kv_dtype`, `COMBINE_ORDER`) are **not** carried in `inputs`; they
are implied by `(impl, version)` and written once in the family's `spec.py`. Caller-supplied values
(`leaves`, `leaf_dtype`, `tp`, `convention`) are inputs, recorded as the value the callable was actually
built with, read back off the constructed callable and never re-declared. That distinction is the whole
point: a declaration that restates a value can drift from it, which is the failure commit `4198611` records.

**3. Constructors**

```python
class Attention(Component):          # isoexec/nn/attention.py
    SLOT_OPS = {                     # {slot: op id}; SLOTS = tuple(SLOT_OPS)
        "mm": "mm",
        "qk_norm": "norms.qk",
        "qk_rope": "rope.apply",
        "core": "attention.core.gqa",
        "gate": "attention.gate",
        "row_parallel": "collectives.row_parallel",
        "tp_copy": "collectives.tp_copy",
        "kv_gather": "collectives.all_gather",
        "cp_gather": "collectives.cp_gather",
    }

    def __init__(self, *, hidden, heads, kv_heads, head_dim, rope_theta,
                 rotary_fraction=1.0, rope_style="neox",
                 mrope_section=None, mrope_interleaved=False, qkv_bias=False,
                 qk_norm="rms_zero_centered", eps=1e-6, out_gate="sigmoid",
                 device="meta") -> None: ...
```

The base class is `Component` (`isoexec/nn/component.py`), not `nn.Module` directly. A slot maps to
an **op id**, and the pair is what the inspection walk reports; `SLOTS` is derived from `SLOT_OPS`
so the two cannot drift.

`qk_norm` is a slot of its own, and it is filled **only when the norm is a separate op**. A rope
package whose kernel spans both halves owns the whole stage, and then the slot stays `Unbound` —
which is the ownership statement itself, rather than something re-derived out of digest metadata
afterwards. This is the one place the tree makes a non-trivial ownership claim.

`mrope_section` (the three multimodal rope sections, summing to `rotary_dim // 2`, or `None` for
text-only positions) and `mrope_interleaved` (the Qwen3.5 layout, where height and width coordinates
replace interleaved columns of the temporal table rather than following it) are constructor inputs:
they are part of the rotary identity and hash into the config digest.

No `cfg`, no row dataclass, no `ns`, no table. Construction registers parameters at **global** shape on
meta, resolves nothing, and touches no device. Held dtype is family policy, not an argument.

Each component also declares, for the inspection walk:

- `tensor_axes() -> {name: ShardAxis}` — replaces the per-kind folds in `common/vocabulary.py`.
- `state_specs() -> tuple[StateSpec, ...]` — the slot for the state refactor; this note does not specify it.
- `facts() -> Mapping[str, Any]` — the effective-configuration record the runtime config hash reads.

Norm convention is a constructor input validated against the family's declared domain, not a string on a
block. It is the weights' identity — the ±1 mapping that `check_convention` guards — so it belongs with the
parameter's owner, and the loader's value transform reads it from the same attribute.

**4. `apply_placement`**

One tree walk calling every placed component:

```python
def apply_placement(self, placement: Placement, *, site: str) -> None
```

In order: refuse re-entry; record `site` and `placement`; compute **activation** geometry (never parameter
geometry); prune submodules this rank will not hold; construct placement movement into slots; resolve
stateless ops through the family facades (arch selection happens *here*, not at construction); install
side-dependent slots, leaving engine-side state slots `Unbound`.

The walk itself is `isoexec.nn.place(model, placement)`.

**INTENDED:** that the walk is **owned by the sharder** — i.e. that the production sharding path runs
it. It does not yet. Today `nn.place` is called only from tests (`checks/tests/_trees.py` and the
`models/*_experimental/tests/` folders); no runtime calls it, and `runtimes/parallel.py` still shards
the incumbent tree. `checks/handshake.state_for` *accepts* an already-placed `model=` and folds it,
but does not place anything itself. Step 5 of §9 is where the sharder takes the walk over.

The component owns the subtlety that `_set_local_dims` encodes today: at `units < tp` on a trainer the
*weight* is split below the head while `kv_gather` reassembles whole heads, so local activation heads are
whole heads even though the weight shard is a fraction of one. The component knows both facts; the sharder
should not.

Parameter storage localization stays generic in the sharder, because the shard plan must also be computable
for a destination side with no model (§5). Two copies of that arithmetic is the drift this design exists to
remove.

**INTENDED:** `validate_placement` is deleted. It exists only to compare a binding's declared
`leaves`/`leaf_dtype` against the live `Placement`; once those are inputs there is one value, and the
collective's resolver validates its own domain. Cross-peer agreement on them moves to comparing
`ResolvedOp.inputs`, which is a `checks/` concern.

It is **alive** today at `runtimes/parallel.py:477` and called from `shard()` at
`runtimes/parallel.py:1370`, because the table path it guards is still the production path. It is
scheduled for deletion at §9 step 5. One of its refusals has already gone the way this note
describes: the MoE combine check now tests membership of the `COMBINE_TWIN_CLASS` rather than
comparing restated pin literals, and `parallel.py` records that the literal comparison it replaced
"read values no host writes and no impl declares, so both of its refusals were dead".

**5. Inventory and cross-topology sync**

`nn.inspect.inventory(meta_model)` replaces `sub_tensor_table(cfg)`: `{FQN: LogicalTensor}` in
`named_parameters()` order, plus ties (from parameter identity), synced buffers (component-declared), and
aliases. A module with direct parameters and no `tensor_axes()` is refused by name.

The purity that `destination_plan` depends on is preserved by changing its *input*, not its nature:
`shard_plan(inventory, placement)` is pure over the inventory, and the inventory is pure over
`(model class, config)` on meta — no bytes, no device, no groups. The sharder snapshots it **before** PP
slicing and expert pruning, so the global record survives both.

What is sacrificed is answering plan questions with no model at all. Every consumer either holds a model or
is vLLM's pre-instance cache classmethod, which gets a memoized meta build keyed on
`(family, config digest)`. Cost: one meta construction per process. This is what
[model-module-refactor](model-module-refactor.md) means by caching detached inspection results per build
identity, and the memo must be immutable — a cached preflight never substitutes for inspecting the model
the engine actually constructs.

Migration test, per family, and decisive: `inventory(Model(cfg)) == sub_tensor_table(cfg)` compared as a
list — names, shapes, dtypes, axes and order. It runs on CPU, costs nothing, and retires itself when the
old fold is deleted.

**6. Site, and the identity report**

`ns` is doing two jobs. The FQN prefix is PyTorch's. The site string is supplied by the one walk that must
happen anyway: `apply_placement(placement, site=path)` with `path` from `named_modules()`. Nothing executes
before placement, so nothing else needs it.

`nn.inspect.resolved_ops(model) -> {site: {slot: ResolvedOp}}` replaces the hand-maintained `describe()`
methods, which already drift, and the row-derived census. The site-typed op ids (`norms.rms.pre_attn` vs
`.pre_mlp` vs `.final`; `residual.add.attn` vs `.mlp`) lose their reason to exist, since the role is the
module path — collapsing them is a contract-side change and is not assumed here.

**7. Tiering: add a third tier, change no existing rule**

`checks/lint.py` forbids `common -> ops` with no exemption mechanism. The stated reason is layering
hygiene; the load-bearing reason is `ZERO_EXEMPTION_ROOTS`, which holds `common` (and now `nn`) at
zero. `ops/` imports runtimes at module scope — 61 imports as of this writing, carried by the
exemption ledger — so the ban is what makes *"common transitively imports no runtime"* a free theorem
rather than a per-file audit. Flipping it would also create real cycles: eight non-test `ops/` files
imported `common/` when this was written, and §9 step 2 has taken that down to one
(`ops/moe/eager.py`). `python -m isoexec.checks.lint` prints the live count; the numbers here are
illustrative and the lint is authoritative.

But `common/` does not need to be retired either. It is **two tiers fused**: substrate that `ops/` already
imports (`rope.py`, `moe/routing.py`, `ExpertOutputs`, `SharedExpertPartial`, `RoutingResult`, `context.py`,
`reference.py`, `LogicalTensor`) and composition that will move up (`attention.py`, `gdn.py`, `mla.py`,
`mlp.py`, `moe/layer.py`, `block.py`, `stack.py`). Splitting along that seam costs one package and two new
edges, and changes no existing rule:

- `common -> ops`: **unchanged, forbidden, no exemption.** The sentence survives verbatim.
- `nn -> ops` and `nn -> common`: permitted. Facades are import-light and arch-lazy, so importing
  `isoexec.nn` touches no kernel and no device.
- `ops -> nn`: **new, forbidden, no exemption.** `packed_proj.attach` and `packed_experts.attach` are
  already duck-typed for exactly this reason.
- `nn` joins `ZERO_EXEMPTION_ROOTS` for the runtime-import rule, which is otherwise untouched.

Plus two subprocess tests: importing `isoexec.nn` leaves the serving frameworks out of `sys.modules` with
no CUDA context, and constructing every component on meta never calls arch selection. The second is what
keeps the plugin path and pre-instance cache planning import-light.

An earlier draft of this note proposed retiring `common/` and pushing its interface types down into `ops/`.
That is strictly more disruptive for no gain: it forces rope math, routing types and the reference
functions into op packages that are not their owner, to avoid a cycle that the third tier never creates.

**8. Rejected alternatives**

- **Ops as a constructor argument.** Threads a host-specific object through every `model.py`, so a model can
  only be constructed by the host owning the right table. Forces resolution at construction, which forces
  kernel imports at meta build and breaks pre-instance planning.
- **Direct import for everything.** Impossible for placement movement (needs groups) and engine state (needs
  engine objects). Doing it anyway means reading a process global the adapter set — injection with the type
  erased.
- **Adapter injection for everything.** Every host re-lists every op: the handwritten-table problem moved
  from a dict into a loop.
- **A generated private `OpTable` first**, as [op-table-redesign](op-table-redesign.md) recommends. A
  process-global table of resolved callables is a second copy of state that the digest reads *instead of*
  the module that executes. Per-instance slots live on the executing object, so there is nothing to drift
  from. This is the one recommendation in the three notes that should be dropped rather than sequenced.
- **Flipping the layering edge**, for the reasons in §7.

**9. Migration order, green at each step**

1. Move the pure shard math out of `runtimes/parallel.py` into `schema/`; re-export.
2. Resolvers and references beside their families: `ops/<family>/reference.py`, with `reference_table()`
   re-implemented over them so existing tests are untouched. Move the interface types down. `ops -> common`
   reaches zero and is linted.

   *Status: **done**, both halves.* `ops/_resolve.py` routes an op id to the family that owns it and
   `ops/<family>/resolve.py` answers with the implementation the live arch selected; `ops/reference.py`
   asks the same nine families for the plain-torch statement of the op ids they own and merges the
   answers into `reference_table()`. `isoexec.nn.resolve` takes the first arm on an accelerator and the
   second on a non-accelerator host, so a family's accelerator domain (`resolve.py`), its production
   trainer callables (`eager.py` / `trainer.py`) and its reference (`reference.py`) are three files
   read together instead of three tiers correlated.

   Every trainer callable that was *defined in* `runtimes/eager/host.py` moved to its family first
   (`ops/norms/eager.py`, `ops/mlp/eager.py`, `ops/residual/eager.py`, `ops/embed/eager.py`,
   `ops/mm/trainer.py`, `ops/collectives/trainer.py`, `ops/attention/varlen_core.py`,
   `ops/attention/mla_trainer.py`, `ops/gdn/trainer.py`, `ops/moe/eager.py`, `ops/logprobs/eager.py`),
   because `nn -> runtimes` is forbidden with no exemption and a resolver could not have reached them
   there; the host re-exports every name unchanged. The `integration.bind` retaggers stay for the table
   path and read the same impl-id constants the resolvers do, so the two cannot name different kernels
   for one selected package; they go with the host tables at step 8.

   The **interface types** moved DOWN rather than sideways. `OpBinding` / `OpTable` are now
   `core/bindings.py`, beside the `ImplSpec` they are the bound counterpart of: `ops/*/integration.py`
   builds them for a host table while `common/` and `runtimes/` consume them, and both `common -> ops`
   and `ops -> common` are edges we do not want, so a type two tiers must name belongs under both.
   The mixture carriers (`RoutingResult`, `ExpertOutputs`, `SharedExpertPartial`) and the routing
   functions moved the other way, INTO the family that defines the op ids they belong to
   (`ops/moe/carriers.py`, `ops/moe/routing.py`): every producer and consumer of them was already in
   `ops/`, and `common/moe/layer.py` reads what its bound callables return duck-typed, which is the
   same inversion `ops/mm/packed_proj.py` uses in the other direction. `temperature_divide` went to
   `ops/logprobs/temperature.py`, the op whose rounding schedule it is part of.

   `ops -> common` went from 33 import edges to 7 (18 non-test to 1). What is left is deliberate:
   `ops/moe/eager.py` takes `packed_view` from `common/linear.py` (a pure `torch.cat` helper, in the
   permitted direction, whose one other caller is `common/gdn.py`), and six edges are in cross-tier
   integration tests under `ops/*/tests/` that build a whole model composition to prove a kernel wires
   up. The edge is therefore NOT added to `FORBIDDEN_LAYER_EDGES`; forcing those last seven to zero
   would either duplicate a `cat` or move kernel tests away from their kernels. `common -> ops` stays
   at zero, which is what required the seven `common/tests/` files that build a reference table to
   move: two to the family that now owns what they test (`ops/moe/tests/test_routing_cpu.py`,
   `ops/logprobs/tests/test_temperature_divide_cpu.py`) and five, which compare a `common/`
   composition against the references, to `isoexec/tests/`.

   The contract the arm owes is in `ops/tests/test_reference_cpu.py`, beside the resolver's in
   `ops/tests/test_resolve_cpu.py`. Two of its claims are load-bearing: no reference impl id is one
   any `ops/*/spec.py` declares (so a reference table can never digest equal to a kernel table while
   computing a different function — the defect that once had a CPU reference report a GPU peer's
   digest), and two families claiming one op id refuse rather than resolving by import order.
3. `isoexec/nn/` additive: slots, the placement protocol, the inspection walk, the new lint edges, both
   purity tests, `Attention` first, with a bit-exact CPU parity test against the incumbent composition.
4. Remaining components, same parity test, plus a temporary bridge that builds the old-shaped tree so
   whole-model inventory equality holds for every family.
5. Generic sharder accepting either tree; snapshot the inventory; sync reads it; delete `validate_placement`.
6. Port one model folder as the usability test.
7. Engine adapters: `named_modules()` walk and `attach_core`.
8. Port the rest; retire `Stack`, `Block` and the host tables from production. **DONE**, though not
   as written: what the step called deletion turned out to be RELOCATION, for a reason worth keeping.

   *Status: done, with one correction to the step's own premise.* The **Megatron trainer**,
   **vLLM** and **SGLang** all build an `isoexec.nn` model: `_build_megatron_host_model` takes a
   `component_model` and nothing else, there is no `table=`, `StageSurface` and `EngineSurface` have
   one adapter each, and the SkyRL launcher routes the model folder off the checkpoint
   (`models.component_folder_for`). `trainer.isoexec_component_model` is not merely unread but
   REFUSED (`integrations/skyrl/model_folder.py::refuse_retired_field`), because an operator who
   writes a folder name and sees a run start would reasonably believe the run built that folder.

   **`common/` is gone as a package and has zero importers — but the Stack was not deleted.** It
   moved to `isoexec/tests/incumbent/` (`stack.py`, `block.py`, `attention.py`, `gdn.py`, `mla.py`,
   `mlp.py`, `moe/`, `norms.py`, `rope.py`, `linear.py`, `shard.py`, `table.py`, `trainer_table.py`).
   Deleting it was the wrong goal. `trainer_op_table` is the SECOND DERIVATION in the comparison that
   proves the first one right: `checks/tests/resolver_biteq_gpu.py` asks whether `isoexec.nn.resolve`
   selects the same implementation the incumbent bound, and for most ops the answer is the very same
   function object — identity, not a bit comparison standing in for it. Delete the incumbent and that
   proof cannot run; the tier would be compared only against itself. So it lives under `tests/`,
   where production cannot import it and the lint edge enforces that, and it stays.

   The same argument already applied to `vocabulary.py`, which this step also listed and which also
   stayed: `sub_tensor_table` is the independent oracle every `test_inventory_equality_cpu.py`
   compares `nn.inventory` against.

   **`core/bindings.py` stays in `core/` too**, and that is not residue. `OpBinding`/`OpTable` have
   production callers — `runtimes/parallel.py` and `checks/execution.py::records_from_table`, which
   admits an `OpTable` as one of the two source forms the digest reads. A type two tiers must name
   belongs under both, which is what the module says about itself.

   What genuinely went: the `Stack` and `Block` classes from production, the per-op module bodies the
   Stack composed, and `nn -> common` as an import edge (nine modules, now zero, linted).

   * **`bindings.py` is no longer the component tier's carrier.** It was: `reference_table()`
     returned an `OpTable`, `nn/_resolve.py` took it as the reference (non-accelerator) arm, and the
     resolver wrapped a single binding in `OpTable({op: binding})` to satisfy `check_convention`'s
     signature — the tier constructing the host table's type to talk to itself. The reference arm
     states `ops/binding.py::ReferenceBinding` now (`fn`, `impl_id`, `owns`, `declares`), which is
     the four fields it ever read; `reference_table()` remains as the labelled adapter for the tiers
     still on the Stack and is the one line of the arm that names `OpTable`. `core/bindings.py` has
     no consumer in `nn/` or in the reference arm, and goes with the host tables.
   * **`vocabulary.py` is not on the list any more.** `sub_tensor_table` is the INDEPENDENT oracle
     every `test_inventory_equality_cpu.py` compares `nn.inventory` against, and it is a live
     dependency of the Megatron checkpoint writer and HF export. Deleting it would leave the
     inventory proof comparing the tree against itself.
   * **`common/` is not the Stack's private package**, which is what step 8 assumed when it listed
     the package for deletion — and `isoexec/nn/` used to prove it by importing from it in nine
     modules. It no longer does. Each of those five things went to the tier that owns it rather than
     the one it was nearest to:

     | was | is | why there |
     | --- | --- | --- |
     | `vocabulary.torch_dtype` / `TORCH_DTYPES` | `schema/params.py` | `StateSpec` beside it already states a held dtype as one of these names; torch stays inside the function, so the package is still stdlib-only to import |
     | `vocabulary.LogicalTensor` | `schema/params.py` | the unit `sub_tensor_table` folds and `nn.inventory` reads off a tree — one type, or the inventory proof compares two |
     | `linear.split_columns` / `packed_view` | `core/linear.py` | `common/attention.py`, `nn/gdn.py` and `ops/moe/eager.py` all pack a projection, and `common -> ops` / `common -> nn` are both forbidden: what three tiers name belongs under all three, which is what `core/bindings.py` says about itself |
     | `rope.resolve_rope` / `ensure_rope_freqs` / `RotaryTables` / `rotary_freqs` | `core/rope.py` | same reason; `qk_rope_stage` stayed in `common/rope.py` because it reads an `OpTable`, which is composition against a host table |
     | `norms.check_convention` | nowhere — `nn/_resolve.py` states its own | two sentences were hiding in one function: `common/`'s is a construction-time guard over a flat table where an unbound op legitimately passes, and the resolver's is the post-condition of a selection that already refused an unknown convention by name |

     `nn -> common` is a linted rule now, for production source and not for a parity PROOF, which
     has to build the incumbent beside the component to compare them
     (`checks/lint.py::PRODUCTION_ONLY_LAYER_EDGES`). What still ties `common/` to the rest is
     `sub_tensor_table` (the inventory oracle, next bullet) and
     `common/stack.py::positions_from_cu_seqlens`, imported by `megatron/host.py` and
     `fsdp2/host.py`. What goes is `Stack`, `Block`, and the per-op module bodies the Stack
     composed.

Steps 1–2 are useful whatever is decided about the rest.

**10. Four consequences of the pin/input test, applied**

Running "does the caller supply it?" over the current declarations turns up more than the pins dict:

- **`subsumes` is a per-site property, not a per-component one.** [op-table-redesign](op-table-redesign.md)
  says one component owns the fused computation. That is false for GDN: the *engine's* core absorbs the
  convolution because it reads the paged conv state, and the trainer's does not. Ownership belongs to the
  bound callable at a site — `fn.owns`, checked when the core is bound — not to a declaration.
- **`chunk_size` is a kernel pin wearing model clothes.** It is the cpr kernel's `FLA_CHUNK_SIZE`, and the
  engine's state-pool builder today refuses a mismatch between the two copies. With one copy there is
  nothing to compare, and the constructor argument disappears. The same test should be run over every
  remaining config field.

  This one has landed on the component side: `nn/gdn.py`'s core stage passes no `chunk_size` at all,
  because the value is the kernel's own and the component has no second copy to hand over. The same
  test applied to `gdn.core`'s `pins={"kernel": "cpr"}` retired it for the same reason — no `gdn.core`
  impl declares a `kernel` input, so the fold dropped it and no peer ever compared it. What does
  attest the GDN autotune state across the pair is
  `ops/gdn/gdn_sm90/gdn_batch_invariant.fla_pin_fingerprint()`, which is a readback rather than a
  literal and is compared at the weight-sync handshake.
- **INTENDED: `_row_kind` dies.** The below-units policy asks whether a consumer has a gather seam,
  which is a property of the consumer, so it belongs on the axis: `below_units="gather"` (attention
  k/v) versus `"whole"` (GDN). `shard_plan` then maps (gather, trainer) → split, (gather, engine) →
  replicate, (whole, trainer) → refuse, (whole, engine) → replicate, and the row-kind lookup into
  `cfg` goes away.

  None of that exists. `_row_kind` is alive at `runtimes/parallel.py:352` and is read at
  `parallel.py:374` and `:391`. There is no `below_units` **axis property**: `below_units` is a
  *mode* on the shard call — one of `"refuse"` / `"split"` / `"replicate"` — and the policy is the
  free function `below_units_policy(side, row_kind)` at `parallel.py:109`, which still takes the row
  kind as an argument. The values `"gather"` and `"whole"` do not appear.
- **INTENDED: the activation-versus-weight arithmetic gets one home.** `LocalSpec` grows
  `units_local` (complete units consumed after the declared gather) beside `rows_local` (held), so
  the subtlety is computed once instead of being duplicated between the sharder's local-dims pass
  and the gather factory.

  `LocalSpec` (`runtimes/parallel.py:250`) has no `units_local` field; the name appears nowhere in
  the tree. It carries `units` and the duplication this bullet describes is still there.

**11. What this does not settle**

State semantics belong to the state refactor; this note reserves `state_specs()` and specifies nothing
further. Everything digest-facing — comparing `ResolvedOp.inputs` across peers, folding arch into twin
classes, retiring engagement counters — waits for the contract work. Engagement receipts in particular
cannot be deleted on the strength of refusing slots alone: those cover the *installed* half, while the
*reached* half still needs runtime evidence for as long as an adapter can route around the shared entry
point.
