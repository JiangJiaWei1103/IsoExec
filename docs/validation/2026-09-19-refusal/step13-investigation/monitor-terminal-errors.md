# Terminal-error monitoring

Added `terminal_error` to the production status and watch summary. It retains the logged training step and exception type, then the last matching exception line from that traceback. It excludes adjacent config/traceback lines and late startup warnings, limits the message to 800 characters, and redacts credential assignments, known token formats, and URLs. Without a training-failure header, a nonzero exit can use the final traceback exception. An explicit training failure also prevents local success.

Read-only validation recovered the previous provenance Refusal (logged training step 12, artifact step 13) and the sckdzlus step-1 ClientResponseError with the missing mapped Triton `.so (deleted)` path. A synthetic clean 50-step run reports success without a terminal error. Fallback exception, credential redaction, and unrelated startup warning controls passed. No torch/CUDA import, monitor launch, runtime edits, or commit.

Evidence: `/mnt/local_store/refusal-work-20260919/monitor-terminal-validation/{result.json,validate.py}`.
