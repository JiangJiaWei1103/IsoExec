# Racecheck audit, updated 2026-09-28

The two-pass prefill now uses separate sweep and output launches. The former combined kernel is
removed: no CTA changes from the sweep shared-memory layout to the output layout or back. Same-stream
kernel order completes every sweep operand before any output CTA reads it. Both kernels have only
CTA-local waits. This avoids the unresolved asynchronous write/write warning pattern rather than
asserting that it was a false positive.

The split prototype passes the mixed-pack racecheck below with zero errors and warnings, and matches
all meaningful outputs, engine state and trainer saves bitwise across 24 benchmark cases. On the
measured few-long-sequence cases it costs about 4–11% versus the former combined kernel. These results
are scoped checks, not proof that every package operation is sanitizer-clean. Final retained-source
qualification is recorded below and in [summary excerpts](summaries.txt).

The earlier read/write reports were removed by changing both `empty` barriers in `sweep.cu` from four
warp-leader arrivals to 128 direct consumer arrivals. Each reader now releases the buffer after its
generic reads and completed WGMMA groups; the loader waits for every reader before overwriting it.
All 128 consumers execute this release uniformly. Arithmetic, layouts and work order are unchanged.
The former `__syncwarp()` plus warp-leader release appears logically sufficient under transitive CUDA
synchronization, so sanitizer results alone do not prove that the old form produced incorrect outputs.
The retained form makes every reader's participation explicit and removes the reported read/write
hazards without disabling checking.

## Retained-source qualification, 2026-09-28

With Compute Sanitizer 2026.3 and nvcc 12.8 on H100:

- 191 focused tests passed: packs, sequence splits, slots and the oversubscribed concurrent graph test.
- Eight mixed-pack comparisons passed under each of racecheck, memcheck and synccheck. They cover
  stateless, fresh state, continued state and trainer saves, comparing two-pass with fused and prepared.
  Racecheck reported **0 errors, 0 warnings**; memcheck and synccheck each reported **0 errors**.
- A separate 64-sequence, 32-token-per-sequence zero-start pack reported **0 racecheck hazards**.

No asynchronous-copy checks were disabled, and no suppressions were supplied. These tests certify the
reported cases on this GPU/toolchain, not arbitrary inputs or every package operation.

## Evidence and limits

The archived pre-change extension reproduces both classes of report, so they predate the performance
changes in this round. After direct reader releases, the former combined kernel on a representative
stateless mixed pack reported zero errors and eight or nine write/write warning groups; the count varies with scheduling.

The sweep-only diagnostic, zero-start output-only packs, and separate sweep/output launches were clean.
These experiments narrowed the warning to the combined kernel and its role transitions. The combined
kernel was replaced outright; there is no fallback or dispatch option that still launches it. Additional
proxy fences, producer completion waits on reuse and at role exit, extra tracked barriers, and common barrier offsets did not remove the warnings.
None of those experimental changes were retained.

Tools checked on H100 SM90:

- CUDA 12.8 compiler; Compute Sanitizer **2025.1.0.0**, build 35351055.
- Standalone Compute Sanitizer **2026.3.0.0**, build 38855100, from CUDA component 13.4.92.
- The standalone warp-leader diagnostic also reproduces with nvcc/ptxas 13.4.92 and Sanitizer 2026.3.

Checking used the default enabled asynchronous-copy checks, with no suppressions. The deliberate race
control below confirms that the checker detects injected errors. See [summary excerpts](summaries.txt).
Newer sanitizer releases document fixes for some barrier-related false positives, but upgrading did
**not** resolve these reports: [NVIDIA release notes](https://docs.nvidia.com/compute-sanitizer/ReleaseNotes/index.html).

## Check the current path or reproduce an archived warning

From the repository root, use a Python environment with PyTorch, the package, and its CUDA build
dependencies. Select an available SM90 GPU. Keep generated files outside the source workspace:

```bash
export ISOEXEC_GDN_CPR_SM90_BUILD_DIR=/mnt/local_store/gdn-cpr-diagnostics/build
export TORCH_EXTENSIONS_DIR=/mnt/local_store/gdn-cpr-diagnostics/torch-extensions
CS=compute-sanitizer  # Or the absolute path to a selected standalone version.
"$CS" --version
CUDA_VISIBLE_DEVICES=6 "$CS" --tool racecheck --error-exitcode 99 \
  python -m isoexec.ops.gdn.gdn_cpr_sm90.diagnostics.sweep_racecheck
```

The script forces `two_pass` and generates the stateless mixed pack used by the audit. A normal script
exit or its `completed` message only means the GPU call completed; read the sanitizer summary as well.
`--extension /absolute/path/module_name.so` loads a compatible cached extension, allowing comparisons
with an archived binary without rebuilding it. The filename must match its Python extension module
name. `--zero-only` runs the output-only single-chunk diagnostic. `--mode fused` and `--mode prepared`
check those modes independently and do not exercise the two-pass sweep warning.

For individual hazards, add `--racecheck-report hazard --show-backtrace no --print-limit 3` to the
sanitizer options. For the broader mode-comparison tests:

```bash
for CHECK in racecheck memcheck synccheck; do
  CUDA_VISIBLE_DEVICES=6 "$CS" --tool "$CHECK" --error-exitcode 99 \
    python -m pytest -q isoexec/ops/gdn/gdn_cpr_sm90/tests/test_packs_gpu.py -k prefill_modes_agree
done
CUDA_VISIBLE_DEVICES=6 "$CS" --tool racecheck --error-exitcode 99 \
  python -m isoexec.ops.gdn.gdn_cpr_sm90.diagnostics.sweep_racecheck --zero-only
CUDA_VISIBLE_DEVICES=6 python -m pytest -q \
  isoexec/ops/gdn/gdn_cpr_sm90/tests/test_packs_gpu.py \
  isoexec/ops/gdn/gdn_cpr_sm90/tests/test_splits_and_slots_gpu.py \
  isoexec/ops/gdn/gdn_cpr_sm90/tests/test_forward_progress_gpu.py
```

## Standalone release diagnostic and positive control

[tma_release.cu](tma_release.cu) uses the production TMA/barrier helpers but no PyTorch. It reproduces
the former read/write reports, **not** the historical combined-kernel role-transition write/write warning.
Build three variants from the repository root:

```bash
DIAG_OUT=/mnt/local_store/gdn-cpr-diagnostics
mkdir -p "$DIAG_OUT"
nvcc -O3 -arch=sm_90a --ftz=false --fmad=false -lineinfo \
  isoexec/ops/gdn/gdn_cpr_sm90/diagnostics/tma_release.cu -o "$DIAG_OUT/warp_leaders"
nvcc -O3 -arch=sm_90a --ftz=false --fmad=false -lineinfo -DALL_READERS=1 \
  isoexec/ops/gdn/gdn_cpr_sm90/diagnostics/tma_release.cu -o "$DIAG_OUT/all_readers"
nvcc -O3 -arch=sm_90a --ftz=false --fmad=false -lineinfo -DALL_READERS=1 -DINJECT_RACE=1 \
  isoexec/ops/gdn/gdn_cpr_sm90/diagnostics/tma_release.cu -o "$DIAG_OUT/racy_control"

CUDA_VISIBLE_DEVICES=6 "$CS" --tool racecheck --error-exitcode 99 "$DIAG_OUT/warp_leaders"
CUDA_VISIBLE_DEVICES=6 "$CS" --tool racecheck --error-exitcode 99 "$DIAG_OUT/all_readers"
CUDA_VISIBLE_DEVICES=6 "$CS" --tool racecheck --error-exitcode 99 "$DIAG_OUT/racy_control"
```

Observed behavior: warp-leader release reports read/write errors; direct reader release is clean;
the intentionally conflicting stores in `racy_control` produce errors and exit 99. Do not run the
injected-race variant as a correctness or performance benchmark.
