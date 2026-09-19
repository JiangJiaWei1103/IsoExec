"""Hard gate on the pre-update rollout versus trainer measurement.

The gate is exact zero over every masked response token, so at production batch sizes it clears ~17M
tokens a step. A divergence that survives that long is RARE and input-dependent, and the refusal is
the only moment its operands exist -- so it names the magnitude class (one ULP against fp32 logprob
scale vs structural), the clustering (one sequence vs everywhere), and the composition the process
resolved, then dumps the tensor so the next occurrence does not have to be reproduced to be read.
"""

import os
import tempfile

import torch

from isoexec.checks import Refusal

#: fp32 ULP at |logprob| ~1. A diff within an order of magnitude of this is a rounding difference in
#: one op; orders above it is a different kernel or a state bug.
_ULP_AT_ONE = 1.1920929e-7


def require_comparison(batch, logprobs):
    if batch.get("rollout_logprobs") is None or logprobs is None:
        raise Refusal("trainer.enable_isoexec requires rollout_logprobs and a pre-update policy forward")
    if not bool((batch["loss_mask"] > 0).any()):
        raise Refusal("trainer.enable_isoexec has no trainable response tokens to audit")


def _forensics(difference) -> str:
    """Magnitude class and clustering, from the only tensor this gate is handed."""
    d = difference.detach().float().flatten()
    n = d.numel()
    bad = ~torch.isfinite(d)
    nb = int(bad.sum())
    nz = torch.nonzero(torch.nan_to_num(d, 0.0, 0.0, 0.0), as_tuple=False).flatten()
    k = int(nz.numel())
    parts = [f"{k}/{n} masked tokens differ ({100.0 * k / max(n, 1):.6f}%)"]
    if nb:
        parts.append(f"{nb} NON-FINITE")
    if k:
        v = d[nz].abs()
        mx = float(v.max())
        parts.append(f"max={mx:.6e} (={mx / _ULP_AT_ONE:.3g} ULP at |logprob|~1) mean={float(v.mean()):.6e}")
        parts.append(f"min_nonzero={float(v.min()):.6e}")
        parts.append(f"distinct magnitudes={int(torch.unique(v).numel())}")
        # One contiguous run means one sequence's tokens; scattered runs mean a per-token operand class.
        runs = 1 + int((nz[1:] - nz[:-1] != 1).sum()) if k > 1 else 1
        parts.append(f"{runs} contiguous run(s) spanning flat index {int(nz[0])}..{int(nz[-1])}")
    return "; ".join(parts)


def _composition() -> str:
    """What this process resolved -- the arch selection is not in the execution digest for gdn/conv."""
    from isoexec.ops._dispatch import ARCH, resolved

    return f"arch={ARCH} impls={resolved()}"


def _dump(difference) -> str:
    """Persist the operand so a rare refusal does not have to be reproduced to be read.

    TMPDIR, not a flag: the refusal message carries the path, and coupling this to
    ``ISOEXEC_DEBUG_TRACE`` would make choosing a dump location switch on tree-wide region tracing.
    """
    out = tempfile.gettempdir()
    path = os.path.join(out, f"isoexec-audit-refusal-r{os.environ.get('RANK', '0')}-{os.getpid()}.pt")
    torch.save({"difference": difference.detach().cpu(), "composition": _composition()}, path)
    return path


def check_difference(difference):
    if bool(torch.isfinite(difference).all()) and not bool((difference != 0).any()):
        return
    try:
        detail = f" | {_forensics(difference)} | {_composition()} | operand dumped to {_dump(difference)}"
    except Exception as exc:  # noqa: BLE001 - the diagnostic must never stand in for the refusal
        detail = f" | (diagnostic failed: {type(exc).__name__}: {exc})"
    raise Refusal(
        "scoring: trainer.enable_isoexec requires exact-zero pre-update rollout/trainer logprob "
        "differences" + detail
    )
