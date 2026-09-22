"""Standalone declaration for the SM90 conv family. Declarations only.

``conv_sm90.short`` is a class of one (version 1 arithmetic, see ``ops.py``): its decode update, varlen
prefill (with carried state) and trainer forward kernels are one impl because they evaluate the same
scalar graph per (token, channel) -- proven bitwise by ``tests/test_conv_sm90_gpu.py``. It claims no
bitwise equality with the vendored vLLM Triton ``causal_conv1d_fn``/``causal_conv1d_update`` pair, so
enabling it is a composition change for BOTH runtimes (engine and trainer switch together).
"""

from ....core.registry import ImplSpec, OneOf, OpSpec


def register(reg):
    reg.register_op(
        OpSpec(name="conv_sm90.short").add_impl(
            ImplSpec(
                impl_id="sm90_cuda_v1",
                version=1,
                supported_archs=frozenset({"sm90"}),
                pins={"width": OneOf(4), "activation": OneOf("silu", "none")},
            )
        )
    )
