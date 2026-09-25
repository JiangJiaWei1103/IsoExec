"""The eight checks (design 00 section 2.8): the whole of enforcement, and nothing else.

Given deterministic kernels, "zero trainer/inference mismatch" reduces to *same code, same
constants, same weights, measured*. That is eight comparisons, one module each:

===  ================  =====================================================================
 #   Module            What it compares
===  ================  =====================================================================
 1   ``config``        the model config digest, at the handshake -- the config object's
                       canonical JSON, or, for a folder that composes ``isoexec.nn``, the
                       document the constructed component tree declares
 2   ``execution``     the resolved composition + precision digest, after install -- folded
                       from the host's ``OpTable`` or from a walk of the placed component
                       tree, which also says WHERE (per site) and compares per op under a
                       pipeline deployment
 3   ``toolchain``     torch / triton / cuda / nccl / pinned wheels / process switches
 4   ``weights``       a rolling digest over the bytes a weight sync actually moved
 5   ``logprob``       trainer logprobs vs the engine's, against a declared bound
 6   ``engagement``    every selected impl that can silently decline served > 0 calls
 7   ``topology``      the resolved TP/EP/ETP/PP/CP degrees vs the domain the gates proved
 8   ``lint``          runtime-import layering and refusal-field existence (CI)
===  ================  =====================================================================

Every failure is a :class:`Refusal`. There is no severity ladder, no strict/lenient mode, no debug
demotion and no per-check kill switch: a check that can be turned off is not a check, and this
repository has already produced one green run that diverged by three orders of magnitude behind
exactly such a switch. Diagnostic tooling lives on the ``debug`` branch; these checks always enforce.

House rules for this package, both enforced by ``checks/tests/test_no_env_reads_cpu.py``:

* **No ``os.environ`` outside** :mod:`~.toolchain`. A check that reads ambient environment is
  comparing something other than what it claims to. ``toolchain`` reads environment because the
  process switches ARE the thing it compares, and it reports them rather than acting on them.
* **Every refusal names the field it disagreed about**, so a refusal is a diagnosis and not just a
  stop.
"""

from __future__ import annotations


class Refusal(RuntimeError):
    """A check disagreed. The pair does not share a composition; the run stops.

    The message always begins with the dotted name of the field that disagreed (``digests.config``,
    ``toolchain.engine_switches.VLLM_BATCH_INVARIANT``, ``topology``, ...) so the first line of a
    traceback says which of the eight checks refused and about what.
    """


__all__ = ["Refusal"]
