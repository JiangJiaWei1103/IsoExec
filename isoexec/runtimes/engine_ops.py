"""What an ENGINE BINDS, stated as resolutions -- one statement, two providers.

A stage arrives at the component WITH its provenance: through ``attach_core`` and through the two
head slots ``nn/head.py`` leaves unbound, recorded on the module that runs it. The three facts a
binding carries (the op id, the impl id, the declared version) are stated here, once, in the shape
a component takes -- an :class:`~isoexec.nn._slots.ResolvedOp` -- and both engine hosts build them
through these functions.

WHY THIS IS A MODULE OF ITS OWN

It was ``runtimes/vllm/wrapper.py``'s, and the SGLang host imported eight names out of it: the
resolution builder, the two core namers, the head slice and its impl id, the full-row log-softmax
and the vocabulary gather. None of those is vLLM's -- the only per-host fact in any of them is the
PROVIDER, which is a parameter -- so the SGLang host was reaching into the vLLM host's module for
machinery neither owns. With one model tier the two hosts bind the same three facts through the
same record (``runtimes/engine_surface.py``), and that made the shared half visible enough to name.

The provider stays a parameter and is never defaulted here. ``nn/attention.py::attach_core``
promises a core "shows up in the identity report as the vLLM or SGLang binding it is", and a module
with a default would let a host forget to say which it is. Nothing HASHES the provider -- a trainer
and an engine legitimately differ in it -- but ``provider="test"`` is what a slot filled with a
bare callable records and the execution fold REFUSES that, so a production core arriving with a
real provider is what keeps that refusal meaningful.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch


class BindingError(RuntimeError):
    """What an engine host REFUSES: a deployment field, a cache geometry, a row kind, a step fact.

    ONE class for both engine packages and for every layer of each. There were two -- this, raised
    by the binding layers, and ``engine_surface.SurfaceError``, raised by the row adapter -- and
    nothing anywhere caught either one, let alone told them apart: every catch site in the fleet
    catches nothing narrower than ``Exception``, and the only code that named a type was a handful
    of ``pytest.raises``. Two names for one refusal is a distinction a reader has to learn and a
    test can accidentally depend on, so there is one.
    """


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
    from ..ops.logprobs import full_logprobs
    from ..ops.logprobs.temperature import temperature_divide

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
    """The version ``ops/*/spec.py`` declares for ``(op, impl)``, read off the built registry.

    Read rather than written down for the reason ``nn/_seams._declared_version`` gives: a version is
    the only declared signal that a schedule changed, and a host that wrote its own copy would be
    stating a fact it does not own. ``None`` where the registry declares nothing, which is what an
    ``OpTable``'s records answer for every entry.
    """
    from ..core.registry_build import build_registry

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
    """One engine binding as a :class:`~isoexec.nn._slots.ResolvedOp`.

    ``owns`` belongs on the CALLABLE and nowhere else: ``ResolvedOp.owns`` is a property over
    ``fn.owns`` and ``checks/execution.py::_owned_impl`` reads the same attribute, so a copy beside
    it would be a second home for one sentence.

    It goes on a SHIM rather than on the function handed in, for the reason ``nn/_resolve._owning``
    gives: a resolution is a per-SITE answer and must not leave state on a callable the process
    shares. ``lm_head_slice_sampled_rows`` is a module-level function bound at every head, and two
    rows binding one stage object would otherwise have the second row's ownership statement read
    back at the first. ``functools.wraps`` carries the wrapped callable's own attributes and its
    ``__wrapped__`` link forward, so ``inspect.signature`` -- which is how ``bind_seam`` decides
    whether a binding exposes a seam -- still reaches the real one.
    """
    import functools

    from ..nn import ResolvedOp

    if owns:
        inner = fn

        @functools.wraps(inner)
        def stage(*args, **kwargs):
            return inner(*args, **kwargs)

        stage.owns = dict(owns)
        fn = stage
    return ResolvedOp(op, impl, _declared_version(op, impl), provider, dict(inputs or {}), fn)


def gdn_core_resolution(site: str, fn, *, provider: str):
    """The engine's state-bearing ``gdn.core``, NAMED by the kernel package the arch selected.

    The identity is not written here, and that is the whole content of this function. On an arch
    that ships a GDN package, the engine's cpr core and the trainer's recurrence are that package,
    and the package's own ``IMPL`` is the name they answer under. This host asks the family facade
    for it rather than writing it down, and gets the same constant the trainer's resolution read.

    Spelling an id here instead was measured, not argued: it made the engine's ``gdn.core``,
    ``gdn.l2norm`` and ``gdn.gating`` three per-op differences against a component trainer that had
    asked the facade -- three ops out of twenty-one, at sites running the identical kernel.

    ``conv.short`` is asked of the same facade for the same reason: this core reads the paged conv
    window and computes the convolution in kernel, and what it must not do is name a different
    convolution from the one the peer ran standalone.

    NO INPUTS, which is the same statement ``isoexec.nn.GDN`` makes when it resolves a trainer
    core: every operand of the delta rule is a tensor the forward hands it, and the four scalars a
    reader might expect here -- the kernel name, the state form, the chunk length, the ssm dtype --
    are all implied by ``(impl, version)``. The fold drops them (this impl declares no input), so
    carrying them would buy nothing and cost a second copy of four kernel-fixed values. They are
    still REPORTED: the pool's chunk length and state dtype are ``state_binding.describe()``'s, and
    each host's pool asserts that chunk length against its own framework's constant when it is
    built.
    """
    from ..nn import resolve

    core = resolve("gdn.core", site=f"{site}.core")
    owns = dict(core.owns) or {core.op: core.impl}
    owns[core.op] = core.impl
    owns["conv.short"] = resolve("conv.short", site=f"{site}.conv").impl
    return engine_resolution(core.op, core.impl, fn, owns=owns, provider=provider)


def mla_core_resolution(site: str, fn, *, provider: str):
    """The engine's cache-bearing ``attention.core.mla``, NAMED by the family facade.

    Same reading as :func:`gdn_core_resolution` one function up, and for the same reason: the
    absorbed forward this host runs over its paged latent pages and the one a trainer runs over a
    packed sequence are the SAME kernel entry (``ops/attention/spec.py`` declares exactly one impl
    on this op), so the id is asked of the facade rather than written down on the host that happens
    to be binding it. Writing it here would make the engine's ``attention.core.mla`` a per-site
    difference against a trainer that had asked.

    It owns nothing: the absorbed core scores the latent and unabsorbs the output, and the rotation,
    the two latent norms and the up projections are the mixer's own slots, each resolved and
    reported under its own op.
    """
    from ..nn import resolve

    core = resolve("attention.core.mla", site=f"{site}.core")
    return engine_resolution(core.op, core.impl, fn, provider=provider)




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
