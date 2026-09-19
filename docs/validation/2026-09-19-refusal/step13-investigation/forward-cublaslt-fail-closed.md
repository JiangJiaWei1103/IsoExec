# Eligible forward cuBLASLt failures now propagate

The installed forward wrapper caught every exception from an admitted cuBLASLt call and silently ran its Triton predecessor. That changes the arithmetic provider after admission. Some admitted legacy shapes have only the older soundness check, so admission does not establish byte equality with that fallback for all operands. No retained production evidence establishes that this exception branch caused a historical mismatch.

The change removes only that catch in `isoexec/ops/mm/mm_cublaslt.py`. The original exception propagates; successful admitted calls and normal ineligible routing are unchanged. Admission, algorithm selection, compiled kernels, and workspace policy are unchanged. The served counter increments only after success; a failed admitted call is not counted as an ordinary decline.

An old capture-time fallback could persist inside a CUDA graph: graph replay executes the captured kernels rather than this Python wrapper. Updating the wrapper cannot repair an already captured graph. Production workers were stopped before this edit; a new process will capture under the new policy. This describes a possible persistence mechanism, not an observed historical event.

## Validation

- Before editing the live wrapper, the external regression test against the original source produced exactly three expected failures: injected `RuntimeError`, `ValueError`, and `torch.cuda.OutOfMemoryError` were swallowed. Six success/ineligible cases passed. The live source was never reverted for this check.
- After the edit, all nine focused cases pass. They verify original exception identity, no alternate-provider call on failure, unchanged success routing, and unchanged bias/dtype/shape/weight-layout/activation-layout exclusions.
- The focused regression, existing MM budget tests, workspace-startup tests, and native-backward exception tests pass together: **34 passed**, with 14 existing package deprecation warnings.
- Execution digests for the actual 35B trainer and engine tables remain equal to their baselines: CPU `e030a75307a7c70ad4f8e511ad1c310a47213b8e9eb3e11f4b500f3bd8a18215`; SM90 `ff0e1f845a5520a56aba796f12f6307500135f3465eada39319c0b852efc6e66`. This was CPU-only architecture-selector validation, with CUDA uninitialized; it is not new GPU arithmetic evidence.
- The new test passes Ruff. Whole-file Ruff reports the pre-existing unused `K` in `_call`; this patch leaves that unrelated code unchanged. The implementation diff passes whitespace validation.

The test is `isoexec/ops/mm/tests/test_mm_cublaslt_fail_closed_cpu.py`. Detailed logs and digest receipts are under `/mnt/local_store/refusal-work-20260919/forward-cublaslt-fail-closed/`: `baseline-tests.log`, `fixed-tests.log`, `focused-tests.log`, and `execution-digests.json`. Tests used empty `CUDA_VISIBLE_DEVICES`, disabled bytecode writes, and an external pytest cache. No GPU job or build-cache mutation was needed.
