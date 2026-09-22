# CPR follow-up

- [ ] Audit the retained CPR/chunk implementation and its vendored dependencies.
  The current SM90 trainer, vLLM and SGLang forward paths use the CUDA recurrence
  in `../csrc`; training backward loads a separate upstream FLA checkout through
  `../gdn_fla_backward.py`. This directory is not that backward implementation.
  Trace reference paths, shared helpers and numerical tests before removing files.
- [ ] Revisit CPR only with measured improvements over the current recurrence.
  The former implementation buffered chunks, generated outputs recurrently and
  reconstructed state at boundaries, adding work and host coordination. A proposed
  replacement must preserve exact output and state agreement across trainer,
  prefill splits and decode, including state reset/reuse and CUDA graph execution.
  Compare full forward/backward and decode including boundary work, not just the
  chunk kernel. The historical comparison is in `../PERFORMANCE.md`.

CPR has not been established as the cause of the earlier rare score mismatch.
Keep this algorithm investigation separate from behavior-preserving cleanup.
Any vendored-kernel update must follow `PROVENANCE.json`; do not hand-edit the
copied kernels as part of this task.
