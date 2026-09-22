"""VENDORED: the output-gate function ``attention.gate`` binds, copied from megatron-core.

Qwen3.5 gates every softmax-attention output by a per-head sigmoid; Qwen3.6 gates it by a swish.
Which one runs is a property of the CHECKPOINT, never of a flag -- ``Attn.out_gate``
carries it and ``models/build_contract._gate_rule`` turns it into the composition's impl id. Both
arms live here now, so the op's two functions sit beside each other and beside their registry
entry.

Under kernel-ownership.md §1 the sigmoid arm is ours to own:

 1. **Does it determine a pinned rounding schedule?** Yes, and a subtle one:
    ``gate_dtype: fp32`` with ``mul_dtype: bf16_one_round``. Taking the sigmoid in the activation
    dtype instead is a DIFFERENT function -- that is exactly why ``eager_sigmoid`` (the HF
    transcription) is a separate registered impl.
 2. **Is upstream a released, versioned artifact with an API-stability contract?** No.
    ``megatron.core.transformer.attention.Attention._apply_output_gate`` is a PRIVATE METHOD on an
    internal class of megatron-core. There is no interface here at all, let alone a stable one:
    the binding reached in and called an unbound method with ``self=None``. Test 2 says: vendor it.

THE THING THAT MAKES THIS COPY NON-OBVIOUS, MEASURED RATHER THAN ASSUMED. Upstream decorates the
method ``@jit_fuser``, which ``megatron/core/jit.py`` resolves to ``torch.compile`` on any torch
>= 2.2. **That decorator is part of the rounding schedule, not packaging.** A plain eager
transcription of the same three lines is NOT bitwise equal to it: inductor's sigmoid and ATen's
sigmoid disagree by one ulp on a small fraction of inputs, and the disagreement survives the fp32
multiply into the bf16 result. Measured on this branch before the copy was written
(``tests/attention_gate_biteq_gpu.py`` keeps the measurement running):

    eager transcription vs mcore's compiled method   10 of 160 cases differ, up to 12 elements
    this file's compiled copy vs the same method      0 of 160 cases differ

So the copy is decorated the way upstream decorates it, and ``attention_gate_sigmoid`` calls it the
way the binding always called it -- unbound, with ``self=None``. ``common/reference.py::
ref_attention_gate`` is the un-compiled fp32 sigmoid and stays what it is: the base reference
table's own function (``ref.sigmoid_gate``), a different impl id, not a twin of this one.

WHAT IS COPIED. One method, byte for byte including its decorator, sliced out of the installed
megatron-core by ``ast``. It is held on a shim class rather than lifted to module level so the
slice keeps upstream's indentation and the recorded sha256 is computable from both sides; the
method ignores ``self``, which is why calling it unbound works at all.

WHAT IS NOT VERBATIM. Exactly one substitution, recorded in ``_VENDORED_FROM["substitutions"]`` and
checked by the provenance test: ``jit_fuser``. Upstream picks it at import time in ``megatron/core/
jit.py`` (``torch.compile`` when ``is_torch_min_version("2.2.0a0")``, otherwise ``torch.jit.script``
or a no-op). We reproduce the rule over the same predicate and REFUSE below the threshold rather
than silently taking a different branch -- the fallbacks are different rounding schedules, and a
reference that quietly matches the wrong one is worse than one that will not import.

WHAT VENDORING COSTS (§4). Nothing measurable: the work is one fused elementwise kernel that
inductor generates from three lines, and it is generated here by the same inductor from the same
three lines. There is no upstream tuning to fall behind.

THE RE-DIFF (§4). ``tests/test_attention_gate_provenance_cpu.py``, same three-way shape as
``ops/mm``'s. Owner: the IsoExec numerics owner (whoever owns ``ops/attention/_register.py``).
Trigger: every CI run, and therefore every ``pinned-wheels/`` bump.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``attention.gate:compiled_sigmoid_gate_fp32``
    ops/attention/attention_gate.py::attention_gate_sigmoid -- the vendored, byte-for-byte copy of
    megatron.core.transformer.attention.Attention._apply_output_gate (megatron-core 0.19.0+71e418ea7), decorator
    included, called unbound on mcore's thd [T, 1, hq*dv] layout: `x * torch.sigmoid(gate.float())` in fp32 with
    one bf16 round. ONE kernel at every site -- the unified engine table inherits the trainer binding unchanged
    -- so no equivalence proof is owed. NOT bitwise-equal to `eager_sigmoid` (bf16 sigmoid), which is why they
    are two impl ids. Bitwise vs the upstream it was copied from:
    ops/attention/tests/attention_gate_biteq_gpu.py, 1280 comparisons / 0 differing elements on both models'
    real per-rank widths.

``attention.gate:eager_swish``
    `core_attn_out * F.silu(gate.float())` with one bf16 round, the swish form Qwen3.6 declares. Elementwise
    over (token, head, dim), so batch and prefix invariant by construction, exactly as the sigmoid twin.
"""

from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

#: Machine-readable provenance, in the shape ``ops/mm/mm_batch_invariant.py`` established.
_VENDORED_FROM = {
    "project": "megatron-core",
    "module": "megatron.core.transformer.attention",
    "version": "0.19.0+71e418ea7",
    "commit": "71e418ea7",
    "wheel": "megatron_core-0.19.0+71e418ea7 (isoexec runtime venv; NVIDIA/Megatron-LM)",
    "url": "https://github.com/NVIDIA/Megatron-LM/blob/71e418ea7/megatron/core/transformer/attention.py",
    "vendored_on": "2026-09-04",
    "upstream_total_lines": 1377,
    "vendored_lines": 8,
    #: Dotted, because this symbol is a METHOD: the provenance test slices `Attention.
    #: _apply_output_gate` out of upstream and `_McoreAttention._apply_output_gate` out of this
    #: file, at the same indentation, and the two texts must be equal.
    "symbols": {
        "Attention._apply_output_gate": "bf3f16356bbfac10e233d0f611d39ab15d9492da69eb93f6e1fbcef5bcc59003",
    },
    "vendored_symbol_holder": "_McoreAttention",
    "substitutions": [
        (
            "megatron.core.jit.jit_fuser (torch.compile via enable_jit_fuser)",
            "jit_fuser = torch.compile, with the same torch>=2.2.0a0 predicate, refusing below it",
            "The decorator IS part of the rounding schedule: inductor's sigmoid differs from ATen's "
            "by one ulp on some inputs, so an undecorated copy is a different function. mcore's "
            "sub-2.2 fallbacks (torch.jit.script / no-op) are two more different functions, so we "
            "raise instead of taking one.",
        ),
    ],
}

#: The upstream statement the substitution re-expresses, asserted verbatim by the provenance test so
#: the one hand-written decision in this vendoring cannot drift unnoticed. (Same device as
#: ``ops/mm``'s ``_FP16_BLOCK_SIZE_N_UPSTREAM_STMT``.)
_JIT_FUSER_UPSTREAM_STMT = '        if is_torch_min_version("2.2.0a0"):\n            jit_fuser = torch.compile'

#: mcore's own threshold, reproduced rather than approximated.
_MIN_TORCH_FOR_COMPILE = "2.2.0a0"


def _torch_is_at_least(version: str) -> bool:
    """``megatron.core.utils.is_torch_min_version`` -- ``Version(torch.__version__) >= Version(v)``."""
    from packaging.version import Version

    return Version(torch.__version__.split("+")[0]) >= Version(version)


if not _torch_is_at_least(_MIN_TORCH_FOR_COMPILE):  # pragma: no cover -- pinned wheels are far above
    raise RuntimeError(
        f"[isoexec] attention.gate: torch {torch.__version__} is below {_MIN_TORCH_FOR_COMPILE}, where "
        "megatron's jit_fuser stops being torch.compile. The vendored gate is bitwise-equal to the "
        "COMPILED function only; torch.jit.script and the no-op decorator are different rounding "
        "schedules. Refusing rather than matching the wrong reference."
    )

#: What ``megatron/core/jit.py`` resolves to on every torch this repo pins. See the substitution.
jit_fuser = torch.compile


def provenance() -> dict:
    """The recorded upstream identity of this copy."""
    return dict(_VENDORED_FROM)


def source_digests() -> dict:
    """sha256 of the vendored method's decorated source text, recomputed from THIS file.

    Sliced out of ``_McoreAttention`` and keyed by the UPSTREAM name (``Attention.
    _apply_output_gate``), so the digest is directly comparable with the one the provenance test
    slices out of megatron.
    """
    import ast
    import pathlib

    text = pathlib.Path(__file__).read_text()
    lines = text.split("\n")
    holder = _VENDORED_FROM["vendored_symbol_holder"]
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.ClassDef) or node.name != holder:
            continue
        for sub in node.body:
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            key = f"Attention.{sub.name}"
            if key not in _VENDORED_FROM["symbols"]:
                continue
            first = min([d.lineno for d in sub.decorator_list] + [sub.lineno])
            body = "\n".join(lines[first - 1 : sub.end_lineno]) + "\n"
            out[key] = hashlib.sha256(body.encode()).hexdigest()
    return out


# ======================================================================================================
# VENDORED REGION -- BYTE FOR BYTE. DO NOT EDIT, DO NOT REFORMAT.
#
# `# fmt: off` rather than a [tool.black]/[tool.ruff] exclude, for the same reason as
# ops/rope/rope_sm90/rope_reference.py: this is a PARTIAL-file vendoring. The repo's convention, now that a
# third kernel has been vendored (§22.8 item 3 asked for it to be settled here): a whole vendored
# FILE gets a formatter exclude (ops/gdn/gdn_sm90/vendored_fla, ops/conv/conv_sm90/vendored); vendored SYMBOLS inside
# one of our own modules get `# fmt: off`. Upstream's layout is part of the digest either way.
#
# The class exists ONLY to hold the method at upstream's indentation. It is never instantiated:
# the method ignores `self`, and the binding calls it unbound exactly as the previous binding
# called megatron's -- `_McoreAttention._apply_output_gate(None, x, gate)`.
# ======================================================================================================
class _McoreAttention:
    """Shim holder for the vendored method. Not a model class; see the note above."""

    # fmt: off
    @jit_fuser
    def _apply_output_gate(self, x, gate):
        x_dtype = x.dtype
        gate = gate.contiguous()
        gate = gate.view(*x.shape)
        x = x * torch.sigmoid(gate.float())
        x = x.to(x_dtype)
        return x
    # fmt: on


# ======================================================================================================
# END VENDORED REGION
# ======================================================================================================


def attention_gate_sigmoid(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attention.gate`` impl ``compiled_sigmoid_gate_fp32``: ``x * sigmoid(gate.float())`` in fp32
    with one bf16 round, under the ``torch.compile`` decoration that is part of the schedule.

    Verbatim transcription of what ``runtimes/eager/host.py::attention_gate_megatron`` did around
    mcore's method: the ``[T, 1, hq*dv]`` thd view mcore's own call site uses, then the caller's
    shape back. Both hosts bind this same callable, so the entry is symmetric and owes no
    equivalence proof.
    """
    T = o.shape[0]
    x = o.reshape(T, 1, -1)
    g = gate.reshape(T, 1, -1)
    y = _McoreAttention._apply_output_gate(None, x, g)
    return y.reshape(o.shape)


def attention_gate_swish(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attention.gate`` impl ``eager_swish``: Qwen3.6's declared ``output_gate_type: "swish"``,
    ``x * silu(gate.float())`` in fp32 with one bf16 round.

    OURS ALREADY -- nothing is vendored here. It is the same shape as the sigmoid twin and a
    different function, selected by ``Attn.out_gate`` and never by a flag. It moved
    out of the eager host with its twin so both arms of one op id live in one place; the bytes are
    unchanged (``ops/attention/tests/attention_gate_biteq_gpu.py`` gates it against the transcription
    that used to live in the host).

    It is deliberately NOT decorated: it never was, no recorded evidence was taken under a
    decorated version of it, and decorating it now would be a silent rounding change on the one
    model that runs it.
    """
    y = o.to(torch.float32) * F.silu(gate.to(torch.float32))
    return y.to(o.dtype)


__all__ = ["attention_gate_sigmoid", "attention_gate_swish", "provenance", "source_digests"]
