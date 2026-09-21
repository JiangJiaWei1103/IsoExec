"""Small shared GPU-gate utilities; importing this module initializes no runtime."""

import time


def wait_for_gpu(min_free_mib: int, wait_s: int, *, log=print) -> int:
    """Wait for the requested headroom and report the final free-memory reading.

    As before, the wait deadline bounds polling; the caller decides whether the
    returned headroom is sufficient to proceed with its own memory budget.
    """
    import torch

    deadline = time.time() + wait_s
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >> 20 >= min_free_mib or time.time() > deadline:
            log(f"GPU free={free >> 20} MiB of {total >> 20} MiB (wanted >= {min_free_mib})")
            return free >> 20
        time.sleep(5)
