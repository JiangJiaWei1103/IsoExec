"""VENDORED: the stock Megatron rotate-half RoPE that ``rope.apply`` binds as its reference twin.

``rope.apply`` runs on every softmax-attention layer of every case, and ``ops/rope/_register.py``
pins its rounding schedule: cos/sin of the fp32 angles rounded to the input dtype, then a
THREE-ROUND bf16 multiply-add (``bf16(t*cos_) + bf16(rot*sin_)``, rounded again) rather than one
fp32 round. Under kernel-ownership.md §1 that makes it ours to own:

 1. **Does it determine a pinned rounding schedule?** Yes -- it IS the schedule those two pins
    describe, and the `fused` engine kernel is declared ``bitwise_equal_to`` it, so this function
    is the reference the engine's kernel is measured against.
 2. **Is upstream a released, versioned artifact with an API-stability contract whose schedule we
    fix by the parameters we pass?** No. ``megatron.core.models.common.embeddings.rope_utils`` is
    an internal module of megatron-core -- both symbols are private (leading underscore), neither
    appears in that module's ``__all__``, and mcore ships from a monorepo with no API-stability
    promise for internals. Test 2 says: vendor it.

WHY THIS ONE MATTERS BEYOND THE RULE. ``runtimes/eager/host.py`` is the A19 REFERENCE ORACLE, and
before this copy existed it could not complete a first forward without megatron-core importable
(``host.py:292``, inside the ``rope.apply`` binding -- an import that fires on the first call, not
at startup, so a process could come up and only then discover it). kernel-ownership.md §3.2: *"the
reference oracle depends on both things it arbitrates"*. §3.3 adds the other half: the SGLang host
builds its table from ``trainer_op_table`` and replaced neither binding, so a serving stack was
transitively pulling in a training framework for rope numerics.

WHAT IS COPIED. Two functions, byte for byte, sliced out of the installed megatron-core by ``ast``:
``_rotate_half`` and ``_apply_rotary_pos_emb_bshd``. Nothing else from ``rope_utils`` is reachable
from this binding -- the thd/CP wrappers, the yarn/mscale table builders and the TE fused entry
points are all above it -- and copying them would have been fork-by-reflex.

WHAT IS NOT VERBATIM. Nothing inside the vendored region. The two module-level names those
functions close over (``torch``, ``warnings``, ``Tensor``, ``Optional``, and ``_rotate_half``
itself) are imported here exactly as ``rope_utils`` imports them; there is no substitution rule and
therefore nothing hand-written that can drift. That is why this file has no analogue of ``mm``'s
``_FP16_BLOCK_SIZE_N_UPSTREAM_STMT``.

WHAT VENDORING COSTS (§4, stated rather than discovered later). Nothing measurable: these are two
plain torch expressions, not a tuned kernel, and the engine's throughput path is the fused Triton
kernel in ``rope_fused.py``, which this file only serves as the declined-shape fallback and as the
bitwise reference. There is no upstream tuning to fall behind.

THE RE-DIFF (§4). ``tests/test_rope_vendor_provenance_cpu.py``: three comparisons that must all
agree -- what mcore has now, what ``_VENDORED_FROM["symbols"]`` records, and what this file
actually contains. Owner: the IsoExec numerics owner (whoever owns ``ops/rope/_register.py``).
Trigger: every CI run, and therefore every ``pinned-wheels/`` bump.

Rounding schedules recorded on this module's ops (moved verbatim from ``ImplSpec.rounding.documentary``, which
M6.4 deleted; the registry keeps only the pins a host must set):

``rope.apply:eager``
    stock _apply_rotary_pos_emb_bshd. rotate-half order: lane d takes lane d+R/2 NEGATED for d<R/2 and lane
    d-R/2 as-is above (cat((-x2, x1)) over the first R lanes; upper D-R lanes copied). Three-round bf16
    multiply-add: bf16(t*cos_) + bf16(rot*sin_), rounded again. NOTE the fp32 RoPE patch (megatron_patches) is a
    DIFFERENT rounding chain (one fp32 round) used only off the local-spec path -- not this impl.
"""

from __future__ import annotations

import hashlib
import warnings
from typing import Optional

import torch
from torch import Tensor

#: Machine-readable provenance, in the shape ``ops/mm/mm_batch_invariant.py`` established: a sha256
#: of each symbol's decorated source text exactly as ``ast`` slices it, computable from BOTH sides
#: so the copy is checkable as a copy without trusting either end.
_VENDORED_FROM = {
    "project": "megatron-core",
    "module": "megatron.core.models.common.embeddings.rope_utils",
    "version": "0.19.0+71e418ea7",
    "commit": "71e418ea7",
    "wheel": "megatron_core-0.19.0+71e418ea7 (isoexec runtime venv; NVIDIA/Megatron-LM)",
    "url": "https://github.com/NVIDIA/Megatron-LM/blob/71e418ea7/megatron/core/models/common/embeddings/rope_utils.py",
    "vendored_on": "2026-09-04",
    "upstream_total_lines": 461,
    "vendored_lines": 51,
    "symbols": {
        "_rotate_half": "de7b8b4e63615eb85f5334de600caf51c665f0ac17d98288bbfbb33c451015e8",
        "_apply_rotary_pos_emb_bshd": "4a54b66e47ae8722278401fdd948138540678e67e2331067685ef94cdc801282",
    },
    #: Empty on purpose: the vendored region needs no substitution. Kept as a key so the provenance
    #: test asserts emptiness rather than inferring it from an absent field.
    "substitutions": [],
}


def provenance() -> dict:
    """The recorded upstream identity of this copy."""
    return dict(_VENDORED_FROM)


def source_digests() -> dict:
    """sha256 per vendored symbol, recomputed from THIS file.

    Comparing only "upstream now" against "the record" would let an edit to the copy pass as
    agreement; this is the third leg that closes that.
    """
    import ast
    import pathlib

    text = pathlib.Path(__file__).read_text()
    lines = text.split("\n")
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in _VENDORED_FROM["symbols"]:
            continue
        first = min([d.lineno for d in node.decorator_list] + [node.lineno])
        body = "\n".join(lines[first - 1 : node.end_lineno]) + "\n"
        out[node.name] = hashlib.sha256(body.encode()).hexdigest()
    return out


# ======================================================================================================
# VENDORED REGION -- BYTE FOR BYTE. DO NOT EDIT, DO NOT REFORMAT.
#
# `# fmt: off` rather than a [tool.black]/[tool.ruff] exclude: this is a PARTIAL-file vendoring (two
# upstream functions inside a module of our own), so a path exclude would also stop formatting the
# hand-written wrapper below it. The convention this repo now follows, stated once here and once in
# ops/attention/attention_gate.py: a whole vendored FILE gets a formatter exclude (ops/gdn/
# vendored_fla, ops/conv/vendored); vendored SYMBOLS inside one of our modules get `# fmt: off`.
# Either way the rule is the same -- upstream's layout is part of the digest, and reflowing it to
# this repo's 120 columns would make every recorded sha256 stop matching the source it came from.
# ======================================================================================================
# fmt: off
def _rotate_half(x: Tensor, rotary_interleaved: bool) -> Tensor:
    """Change sign so the last dimension becomes [-odd, +even]

    Args:
        x (Tensor): Input tensor

    Returns:
        Tensor: Tensor rotated half
    """
    if not rotary_interleaved:
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    else:
        x1 = x[:, :, :, ::2]
        x2 = x[:, :, :, 1::2]
        x_new = torch.stack((-x2, x1), dim=-1)
        return x_new.view(x_new.shape[0], x_new.shape[1], x_new.shape[2], -1)


def _apply_rotary_pos_emb_bshd(
    t: Tensor,
    freqs: Tensor,
    rotary_interleaved: bool = False,
    mla_rotary_interleaved: bool = False,
    mscale: float = 1.0,
    multi_latent_attention: Optional[bool] = None,
) -> Tensor:
    """Apply rotary positional embedding to input tensor T.

    check https://kexue.fm/archives/8265 for detailed formulas

    Args:
        t (Tensor): Input tensor T is of shape [seq_length, ... , dim]
        freqs (Tensor): Rotary Positional embedding tensor freq is of shape [seq_length, ..., dim]
        rotary_interleaved (bool): Whether to apply interleaving in the rotate half function.
        mla_rotary_interleaved (bool): Whether to apply MLA-style interleaving for RoPE.
        mscale (float): The scaling factor for the RoPE.

    Returns:
        Tensor: The input tensor after applying RoPE
    """
    if multi_latent_attention is not None:
        warnings.warn(
            "multi_latent_attention is deprecated. Please use mla_rotary_interleaved instead.",
            DeprecationWarning,
        )
        mla_rotary_interleaved = multi_latent_attention

    rot_dim = freqs.shape[-1]

    # ideally t_pass is empty so rotary pos embedding is applied to all tensor t
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]

    if mla_rotary_interleaved:
        x1 = t[..., 0::2]
        x2 = t[..., 1::2]
        t = torch.cat((x1, x2), dim=-1)

    # first part is cosine component
    # second part is sine component, need to change signs with _rotate_half method
    cos_ = (torch.cos(freqs) * mscale).to(t.dtype)
    sin_ = (torch.sin(freqs) * mscale).to(t.dtype)

    t = (t * cos_) + (_rotate_half(t, rotary_interleaved) * sin_)
    return torch.cat((t, t_pass), dim=-1)
# fmt: on
# ======================================================================================================
# END VENDORED REGION
# ======================================================================================================


def rope_apply_eager(q, k, freqs, *, style: str, rotary_dim: int, seq=None):
    """``rope.apply`` impl ``eager``: stock rotate-half RoPE on q and k, in the layout the thd path
    calls it with.

    Verbatim transcription of what ``runtimes/eager/host.py::rope_megatron`` did around mcore's
    function, moved here with the function it wraps so the op's numerics and the op's call
    convention live in one place: ``q``/``k`` arrive ``[T, heads, head_dim]``; mcore's thd path is
    ``t.unsqueeze(1)`` into bshd with ``B = 1``, and ``freqs`` is widened to ``RotaryEmbedding.
    get_emb``'s ``[T, 1, 1, rot]`` layout by the same ``cat((freqs, freqs), -1)`` mcore uses.

    ``seq`` is the forward's ``SequenceContext``, part of the ``rope.apply`` call convention so the
    fused twin can park its cos/sin on it. THIS impl ignores it: cos/sin are computed inside the
    vendored mcore function, on the doubled ``emb``, and hoisting them out would move the vendored
    call -- so the eager path pays its own two rounds per tensor, as stock does, and carries nothing.

    ``style`` is DATA from the model config (``common/rope.py``), never inferred, and maps onto
    upstream's ``rotary_interleaved``. Partial rotary falls out of ``freqs`` being half of
    ``rotary_dim`` wide: upstream splits ``t`` at ``freqs.shape[-1]`` and concatenates the
    untouched tail back on.
    """
    if freqs.shape[-1] * 2 != rotary_dim:
        raise ValueError(f"freqs [T,{freqs.shape[-1]}] do not match rotary_dim {rotary_dim}")
    emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]  # RotaryEmbedding.get_emb layout [T,1,1,rot]
    inter = style == "interleaved"
    q4 = _apply_rotary_pos_emb_bshd(q.unsqueeze(1), emb, rotary_interleaved=inter, mscale=1.0)
    k4 = _apply_rotary_pos_emb_bshd(k.unsqueeze(1), emb, rotary_interleaved=inter, mscale=1.0)
    return q4.squeeze(1), k4.squeeze(1)


__all__ = ["rope_apply_eager", "provenance", "source_digests"]
