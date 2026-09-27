"""Engine operation bindings shared by vLLM and SGLang. Bindings retain family-declared numerical
identities and require an explicit host provider.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch


class BindingError(RuntimeError):
    """An invalid engine deployment, cache geometry, row kind or step fact."""


#: ``logprobs.lm_head_slice`` on an engine: the rows the sampler selected. The other member of the
#: ``logprobs.row_select`` twin class is the trainer's ``identity``, and which rows arrived is
#: exactly what the two sides compare.
SLICE_IMPL = "sampled_rows"


def lm_head_slice_sampled_rows(h: torch.Tensor) -> torch.Tensor:
    """Keep sampled hidden rows unchanged; the engine has already selected them."""
    return h


def gather_vocab(logits_local: torch.Tensor, group) -> torch.Tensor:
    """All-gather a vocab-parallel logits shard along the vocab dim in rank order (a byte copy)."""
    if group is None:
        return logits_local
    world = torch.distributed.get_world_size(group=group)
    if world == 1:
        return logits_local
    parts = [torch.empty_like(logits_local) for _ in range(world)]
    torch.distributed.all_gather(parts, logits_local.contiguous(), group=group)
    return torch.cat(parts, dim=-1)


def log_softmax_rowinv_full(
    logits_fp32: torch.Tensor, targets: torch.Tensor | None, temperature: float = 1.0, *, group=None
):
    """Compute full engine logprobs, or select requested tokens, using the shared numerical recipe."""
    from isoexec.ops.logprobs import full_logprobs
    from isoexec.ops.logprobs.temperature import temperature_divide

    logits_fp32 = gather_vocab(logits_fp32, group)
    # The divide is the engines' divide, by a float32 tensor -- see ops/logprobs/temperature.py.
    x = temperature_divide(logits_fp32, temperature)
    full = full_logprobs(x, src_dtype=x.dtype, reference=lambda: torch.log_softmax(x, dim=-1, dtype=torch.float32))
    if full is None:
        raise RuntimeError(
            "selected logprobs provider declined the full-row layout; refusing to serve silently different bits"
        )
    if targets is None:
        return full
    return full.gather(-1, targets.to(torch.long).unsqueeze(-1)).squeeze(-1)


def _declared_version(op: str, impl: str) -> int | None:
    """Read a recipe's declared version; undeclared recipes fail execution admission."""
    from isoexec.core.registry_build import build_registry

    registry = build_registry()
    if not registry.has_op(op):
        return None
    spec = registry.get_op(op).impls.get(impl)
    return None if spec is None else spec.version


def engine_resolution(
    op: str,
    impl: str,
    fn,
    *,
    inputs: Mapping[str, object] | None = None,
    owns=None,
    provider: str,
):
    """Describe the engine callable and its explicit fused-operation ownership."""
    from isoexec.core.bindings import BoundOp

    return BoundOp(
        op, impl, _declared_version(op, impl), provider,
        dict(inputs or {}), fn, owns=dict(owns or {}),
    )


def gdn_core_resolution(site: str, fn, *, table, provider: str):
    """Bind the state-bearing GDN core using identities from the selected family, including its
    fused convolution, l2 normalization and gating. Chunk length and state dtype are
    kernel-owned properties reported by the pool, not binding inputs.
    """
    core = table.bind("gdn.core", site=f"{site}.core")
    owns = dict(core.owns) or {core.op: core.impl}
    owns[core.op] = core.impl
    owns["conv.short"] = table.bind("conv.short", site=f"{site}.conv").impl
    # Explicit reference builds retain their reference identity. A host adapter
    # cannot turn an undeclared reference recipe into a production implementation
    # merely by changing the provider label.
    return replace(core, fn=fn, owns=owns, provider=core.provider if table.mode == "reference" else provider)


def mla_core_resolution(site: str, fn, *, table, provider: str):
    """Bind the cache-bearing MLA core using its family-declared identity. Rotation, latent norms
    and up projections remain separate mixer stages.
    """
    core = table.bind("attention.core.mla", site=f"{site}.core")
    return replace(core, fn=fn, provider=core.provider if table.mode == "reference" else provider)




__all__ = [
    "BindingError",
    "SLICE_IMPL",
    "engine_resolution",
    "gather_vocab",
    "gdn_core_resolution",
    "lm_head_slice_sampled_rows",
    "log_softmax_rowinv_full",
    "mla_core_resolution",
]
