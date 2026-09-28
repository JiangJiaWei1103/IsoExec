# GDN sanitizer diagnostics

Run from the repository root with an SM90 GPU, Compute Sanitizer, PyTorch and
the CUDA build dependencies installed. Set `ISOEXEC_GDN_CPR_SM90_BUILD_DIR` and
`TORCH_EXTENSIONS_DIR` to cache directories outside the source tree.

```bash
compute-sanitizer --tool racecheck --error-exitcode 99 \
  python -m isoexec.ops.gdn.gdn_cpr_sm90.diagnostics.sweep_racecheck
```

`sweep_racecheck.py` checks a mixed pack. `--zero-only` checks single-chunk
sequences; `--mode fused` and `--mode prepared` select the other execution modes.
`--extension /path/module_name.so` loads a compatible cached extension whose
filename matches its Python module name. Inspect the sanitizer summary even
when the script completes normally.

For stateful and saved-training mode comparisons, run `tests/test_packs_gpu.py`
with `-k prefill_modes_agree` under racecheck, memcheck or synccheck.

`tma_release.cu` isolates TMA reader-release synchronization. Compile with
`nvcc -O3 -arch=sm_90a --ftz=false --fmad=false -lineinfo` and an output path
outside the source tree. `-DALL_READERS=1` enables direct reader releases;
adding `-DINJECT_RACE=1` deliberately introduces conflicting stores as a
positive control for the checker. It is not a correctness benchmark.
