"""Declarative registry entries for the attention family.

``attention.core.gqa`` carries four impls of ONE twin class: ``varlen_custom`` (torch FA3 varlen,
grad-capable, the trainer's binding and the class reference), ``torch_varlen_fa3_ns1_paged`` (the
unified engine binding on both vLLM and SGLang: the same torch kernel run over the host's paged KV
cache), ``vllm_flash_ns1`` (vLLM's own FA3 kernel) and ``sgl_fa3_kvcache_ns1`` (SGLang's FA3
backend, admitted only inside its seam gate's head-dim evidence domain). The seam gates prove all
four bitwise-equal to ``varlen_custom``, which is what lets a trainer and a paged engine digest the
same table.

Three pins, and all three are the host's: ``num_splits=1`` is THE core attention pin (one
KV-reduction split makes each query row independent of the launch geometry, hence bitwise
decode==prefill and trainer==engine at all lengths), FA3 activation is equally load-bearing, and
the KV cache dtype decides what the kernel reads. Everything the hosts add beyond that -- the
kernel path string, the backend name, the window tuple, SGLang's ``kv_layout`` -- is report
material and stays out of the digest.
"""

from __future__ import annotations

from ...core.registry import ImplSpec, OneOf, OpSpec

_SM90 = frozenset({"sm90"})
_TWIN = "attention.varlen_ns1"
#: The keys every member of the class must set, so the four members digest identically.
_NS1_PINS = {"num_splits": 1, "flash_impl": OneOf("FA3"), "kv_dtype": OneOf("bf16")}


def register(reg) -> None:
    reg.register_op(OpSpec(name="attention.core.mla").add_impl(
        ImplSpec(impl_id="fa3_absorbed_ns1", version=1, supported_archs=_SM90, pins=dict(_NS1_PINS))))
    reg.register_op(OpSpec(name="norms.mla").add_impl(
        ImplSpec(impl_id="eager_torch_rms", version=1, supported_archs=_SM90, pins={"convention": "rms"})))
    reg.register_op(
        OpSpec(name="attention.core.gqa")
        .add_impl(
            ImplSpec(impl_id="varlen_custom", version=1, supported_archs=_SM90, pins=dict(_NS1_PINS), twin_class=_TWIN)
        )
        .add_impl(
            ImplSpec(
                impl_id="torch_varlen_fa3_ns1_paged",
                version=1,
                supported_archs=_SM90,
                pins=dict(_NS1_PINS),
                twin_class=_TWIN,
            )
        )
        .add_impl(
            ImplSpec(
                impl_id="vllm_flash_ns1",
                version=1,
                supported_archs=_SM90,
                pins=dict(_NS1_PINS),
                twin_class=_TWIN,
            )
        )
        # SGLang's FA3 backend (`runtimes/sglang/bindings.SGLangFA3Binding`). Registered here so a
        # table that binds it can be digested at all: an impl id the registry does not declare
        # refuses in `checks/execution.py`, and an unregistered binding is exactly the kind of
        # kernel nothing can say anything about.
        .add_impl(
            ImplSpec(
                impl_id="sgl_fa3_kvcache_ns1",
                version=1,
                supported_archs=_SM90,
                pins=dict(_NS1_PINS),
                twin_class=_TWIN,
            )
        )
    )
    # The GDN/attention output gate. The two impls are DIFFERENT functions -- fp32 sigmoid with one
    # round on the product vs the bf16 activation-dtype chain -- so each is a class of one.
    reg.register_op(
        OpSpec(name="attention.gate")
        .add_impl(ImplSpec(impl_id="compiled_sigmoid_gate_fp32", version=1, supported_archs=_SM90))
        .add_impl(ImplSpec(impl_id="eager_swish", version=1, supported_archs=_SM90))
    )
