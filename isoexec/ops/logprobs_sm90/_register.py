"""Standalone declaration for the SM90 logprobs family. Declarations only.

``logprobs_sm90.log_softmax`` is a class of one (arithmetic version 1, see ``ops.py``). Its engine full-row
kernel and trainer sampled/TP-shard path are one impl: the same leaf states and merge, proven bitwise by
``tests/test_logprobs_sm90_gpu.py``. It is NOT bitwise equal to ``logprobs.log_softmax:rowinv_leaftree``
(Kahan BLOCK=4096 leaves, Triton fold) nor to ATen, so selecting it is a composition change for BOTH
runtimes; the engine and trainer must switch together.

The SAME impl is also added to the EXISTING ``logprobs.log_softmax`` op, which is the table seam both
hosts bind (``runtimes/eager/host.trainer_op_table`` and ``runtimes/vllm/wrapper.engine_op_table``, both
through :func:`integration.bind`). Without that declaration the digest refuses the binding
(``checks/execution.UnregisteredImpl``), which is the same shape ``norms_sm90`` / ``rope_sm90`` use --
they add impls to the existing ``norms.*`` / ``rope.apply`` ops rather than inventing a parallel op id.
It carries NO ``twin_class``: it is a class of one, so the digest hashes
``logprobs.log_softmax:sm90_online_leaf8_v1`` and the two hosts agree only by both binding it.

Pins are the leaf plan (``leaves``, ``strip``, ``lanes``) and the accumulation, because all four change
bits. The execution plan (rows per CTA, grid, graph shape) does not and is not pinned; changing the row
recipe requires a version bump.
"""

from ...core.registry import ImplSpec, OneOf, OpSpec

VERSION = 1
IMPL = "sm90_online_leaf8_v1"
_SM90 = frozenset({"sm90"})
_PINS = {"leaves": OneOf(8), "strip": OneOf(8), "lanes": OneOf(256), "accum": OneOf("fp32")}


def _impl() -> ImplSpec:
    return ImplSpec(impl_id=IMPL, version=VERSION, supported_archs=_SM90, pins=dict(_PINS))


def _op(reg, name):
    return reg.get_op(name) if reg.has_op(name) else reg.register_op(OpSpec(name=name))


def register(reg):
    reg.register_op(OpSpec(name="logprobs_sm90.log_softmax").add_impl(_impl()))
    # The table seam both hosts actually bind (registered by ops/logprobs/_register.py; this family
    # is ordered after it in core/registry_build._FAMILIES).
    _op(reg, "logprobs.log_softmax").add_impl(_impl())
