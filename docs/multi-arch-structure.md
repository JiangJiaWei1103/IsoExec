# Multi-architecture op structure

Design notes originating on the `ops-registration-refactor` branch. Companion to
[OpTable redesign](op-table-redesign.md) and [`isoexec.nn` component API](nn-component-api.md).
The proposals below are not a description of an implemented multi-architecture API.

Production declarations currently qualify SM90. The registry now excludes historical eager and
vendor implementations retained by the test oracle, and the SM90 GDN default is `gdn_cpr_sm90`.
This note records remaining single-architecture assumptions and proposals for a future accelerator.
Counts and package-size estimates below describe the original design baseline, not the current tree.

**1. `supported_archs` is two fields wearing one name**

It reads as a tautology, and on half the declarations it is one. The distinction matters:

| Declaration | Meaning of `{"sm90"}` |
| --- | --- |
| `sm90_rms_v1`, `sm90_cuda_v1`, `cuda_wgmma_v1` | **Tautology.** The impl id already names the arch. |
| `triton_batch_invariant`, `varlen_custom`, embedding/residual `eager` | **The load-bearing claim in the registry:** this portable kernel's bits were checked *here and nowhere else*. |

An aten or Triton kernel runs on sm100 and codegens differently there. Roughly half the declarations are of
the second kind, so the field must survive — but it should be *derived* on the first kind and *written* on
the second.

**2. The arch packages are the families**

`ops/gdn/gdn_sm90/` is ~7,000 Python lines. The part that is actually Hopper — `csrc/`, the extension
builder with its `compute_90a` gencode, the wgmma launch gate, the state adapter, `integration.py` — is
under 900. The remaining ~6,100 lines are family code: the CPR and FLA state machines, metadata caches, the
float64 oracle, vendored FLA. `gdn_ops.py`'s own docstring calls it *"one implementation used by both the
engine and the trainer."* `moe_sm90` has the same shape; `conv/conv_sm90/vendored/` holds the Triton
*reference* the sm90 kernel replaces.

Consequences, all of which arrive together the day `gdn_sm100/` exists: the portable impls are declared
inside an sm90 package and must be re-declared per arch; `Family.reference_package` points at the sm90
package, so a CPU box imports "sm90" to read reference metadata; adding a second arch either duplicates
6,100 lines or imports them from a sibling, which puts sm100 behavior under an sm90 path and breaks a test
that already asserts sm100 imports nothing named `gdn_sm90`.

**Recommended layout** — hoist the family out, leaving the arch package holding only kernels:

```
ops/gdn/
  __init__.py     facade, arch-neutral, lazy (unchanged shape)
  spec.py         family declarations: op vocabulary + the portable impls
  gdn_ops.py, gdn_cpr_state.py, reference.py, vendored_fla/, ...   <- hoisted
  tests/          family tests
  sm90/           renamed from gdn_sm90; the name says arch and nothing else
    spec.py       ARCH = "sm90"; only this package's kernels
    ops.py, _extension.py, csrc/, integration.py, tests/
  sm100/          future; same shape; imports ../gdn_ops, never ../sm90
```

Lintable rule: `ops/<f>/sm<N>/` may import `ops/<f>/*` and other families' facades, never a sibling arch
package; nothing outside `ops/<f>/` imports `ops/<f>/sm<N>/`.

**3. Selection: decentralized declaration, centralized resolution**

`_dispatch.FAMILIES` is a central table patched per family per arch. vLLM went the other way — its platform
selector holds no SM checks and each backend class declares its own capability.

Take half of that. Each arch package declares `ARCH = "sm90"` in its own `spec.py`; the family lists its
packages; `selected(family)` is **the unique** package whose `ARCH` matches the live arch. None is a
refusal; two is also a refusal, because ambiguity is a configuration bug and never a preference. Adding
sm100 becomes: create the package, append to the family list. No central edit.

Do **not** take vLLM's priority-list fallthrough. It chooses a performance preference and renders a
rejection reason for a human; IsoExec chooses a numerical identity that two processes must derive
identically and then compare. With a priority list, a failed `supports()` is a fallthrough to the next
candidate — the silent downgrade the README forbids. Refusal-not-fallback has to be structural.

**4. Architecture admission spans several mechanisms**

- `FAMILIES` + `_assert_proven` validates selected kernel packages. Family resolution also checks
  every selected implementation's `supported_archs` before constructing its production binding,
  including plain families such as `attention`, `mm`, `embed`, `mlp` and `residual`.
  Placement-owned collectives and runtime attachment factories have separate binding paths; a
  future accelerator needs those paths audited as well.
- `checks/toolchain.py` performs the real trainer≠engine arch refusal.
- ~~`HardwareTarget.assert_homogeneous` in `core/arch.py` promises that refusal and **has no callers**.~~
  **Done** (ordering step 6): `HardwareTarget`, `assert_homogeneous` and `ArchMismatchError` are deleted,
  and `core/arch.py`'s docstring now points at `checks/toolchain.py` as the module that enforces it.
- `checks/topology.py` is keyed by `(host, arch, …)` — the one place arch is already a first-class proof
  key, and the right precedent.
- Twelve ad-hoc `torch.cuda.get_device_capability()` guards that disagree: some spell `!= (9, 0)` (refuse
  sm100 at call time, *after* selection succeeded), others spell `major < 9`, i.e. "Hopper or newer", which
  would **silently admit sm100 into FA3 and Hopper paths**.

Family binding now refuses a declaration that excludes the live architecture. Remaining work for
another accelerator includes auditing runtime/placement bindings and consolidating ad-hoc guards
against the resolved `ARCH`.

**5. Proofs must be scoped by arch**

`TWIN_PROOFS` maps an equivalence class to test file paths, with no arch dimension. A bitwise-equality
battery run on sm90 says nothing about sm100. Worse, the execution view hashes the *twin class*, not the
impl id, so on a second arch two members would digest equal though nothing ever compared them there.

Key it `(class, arch)`, following what `checks/topology.py` already does, and enforce two rules at
declaration: a member's `supported_archs` must be a subset of the archs its class has proofs for — so
widening a declaration to sm100 is refused until an sm100 battery entry exists — and a class name must not
contain an arch, because the arch is the key and the name says what is equal. `gdn.sm90` and
`moe.expert_mlp.sm90_wgmma_v1` are misnamed on that axis today.

Whether a battery actually *passed* on an arch cannot be expressed by a path string, and a receipt ledger
does not belong in the registry. Point at the evidence the way `topology.py` does, and have each GPU battery
assert that its class has an entry for the live arch, so running it on an unqualified arch fails loudly.

**6. Heterogeneous deployment**

Keep refusing trainer-arch ≠ engine-arch, as a decision rather than a placeholder. For anything containing a
GEMM the bits genuinely differ across architectures — `ops/collectives/pik/arch.py` records the reason, a
wgmma k-step of 16 against tcgen05's 32, changing fp32 accumulation order. A cross-arch bitwise claim over a
whole model is very likely false for every admitted model. Where it could be true — bf16 elementwise with
pinned rounding and no FMA — an arch-keyed twin class can express it, listing both archs and naming a
cross-arch battery. The blocker is that no two-node battery harness exists; every gate today is single-node.

~~Delete `HardwareTarget`/`assert_homogeneous`: it is dead, and its docstring promises something another
module actually enforces.~~ **Done.** They are gone, together with `ArchMismatchError`, which nothing
outside them raised. `core/arch.py` now states plainly that arch homogeneity is enforced in
`checks/toolchain.py` and nowhere in `core/`: `toolchain_fingerprint` puts `detect_arch()`'s answer in
the handshake message under `"arch"`, `COMPARED` names that field, and `check_toolchain` refuses any
field the two sides disagree on.

**7. A contradiction that exists today**

```
ops/collectives/pik/arch.py   BLACKWELL = ArchProfile("blackwell", 100, "tcgen05.mma", 32, ..., verified=True)
ops/collectives/spec.py       _SM90 = frozenset({"sm90"})   on every pik impl
```

The kernel declares Blackwell verified with a self-check that has passed. The registry declares the same
code sm90-only. Neither can see the other and nothing reconciles them. Whichever is wrong, the fact that the
two cannot observe each other is the defect this design removes — and `pik/arch.py`, with per-arch profiles
carrying `mma`, `k_step` and a verification flag, is the tree's own best statement of the right shape.

**8. Ordering**

Before any sm100 code exists, in decreasing order of what gets more expensive later:

1. Hoist family code out of the `*_sm90` packages. Mechanical moves and import rewrites; digest-neutral
   today; a restructure afterwards.
2. Family `spec.py` holds the portable impls; arch `spec.py` holds `ARCH` and its own kernels; derive the
   selection rows from `ARCH`.
3. Key `TWIN_PROOFS` by `(class, arch)` with the subset rule; rename the arch-bearing class names.
4. Drop the arch-bearing op ids (`norms_sm90.add_rms`, `gdn_sm90.core`, `conv_sm90.short`, `moe_sm90.*`).
   None is bound on a host table, so none is in a digest: free now, not free later.
5. Binding-time arch enforcement; collapse the twelve capability guards.
6. ~~Delete `HardwareTarget`.~~ **Done.**

At the first sm100 kernel: splitting attention's arch-specific parts out of the three runtimes that pin
`FLASH_IMPL` today, and everything digest-facing — folding arch into twin classes, arch enforcement in the
execution check, census rows for sm100 impls — which waits for the contract work.

Never: renaming impl ids (the id *is* the recipe, and the sm100 recipe is a different recipe), or renaming
the user-facing environment variables.
