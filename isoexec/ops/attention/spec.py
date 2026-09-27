"""Attention declarations: four seam-proven FA3 GQA implementations share fixed single-split and cache-dtype pins.
MLA offers distinct FA3 and segmented-tree recipes; gate variants likewise have separate identities.
RoPE declarations are loaded lazily from the selected package, and reading metadata imports no kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isoexec.core.registry import ANY, ImplSpec
from isoexec.ops._dispatch import family_impls

if TYPE_CHECKING:  # never executed: it names what the lazy ``__getattr__`` below otherwise hides.
    IMPLS: tuple[ImplSpec, ...]

#: One KV-reduction split, so a row's arithmetic does not depend on how the launch was tiled.
NUM_SPLITS = 1

#: The FlashAttention generation the twin-class proofs cover, in the two spellings the call sites
#: use: ``FLASH_IMPL`` is ``torch.nn.attention``'s impl name, ``FA_VERSION`` the FA3 entry point's
#: integer argument. They are one fact.
FLASH_IMPL = "FA3"
FA_VERSION = 3

#: The KV cache format the kernel reads (A36). This refuses every fp8/nvfp4 cache.
KV_DTYPE = "bf16"

_SM90 = frozenset({"sm90"})
_TWIN = "attention.varlen_ns1"

#: The family's own declarations, written here. The rope seam's are appended by ``__getattr__``.
_CORE: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.mla", impl_id="fa3_absorbed_ns1", version=1, supported_archs=_SM90),
    # SEG changes the balanced merge tree and is digested; page/cache dtype are constants.
    # This recipe has no bitwise twin claim with FA3's serial KV reduction.
    ImplSpec(
        op="attention.core.mla",
        impl_id="sm90_absorbed_segtree",
        version=1,
        supported_archs=_SM90,
        inputs={"seg_tokens": ANY},
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="varlen_custom",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="torch_varlen_fa3_ns1_paged",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    ImplSpec(
        op="attention.core.gqa",
        impl_id="vllm_flash_ns1",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    # SGLang's FA3 implementation is admitted only within its seam evidence domain.
    ImplSpec(
        op="attention.core.gqa",
        impl_id="sgl_fa3_kvcache_ns1",
        version=1,
        supported_archs=_SM90,
        twin_class=_TWIN,
    ),
    # Sigmoid and SiLU gates have distinct numerical identities.
    ImplSpec(op="attention.gate", impl_id="compiled_sigmoid_gate_fp32", version=1, supported_archs=_SM90),
    ImplSpec(op="attention.gate", impl_id="eager_swish", version=1, supported_archs=_SM90),
)

__all__ = ("FA_VERSION", "FLASH_IMPL", "IMPLS", "KV_DTYPE", "NUM_SPLITS")


# Registry.add groups flat declarations by op; family ordering affects presentation only.
__getattr__ = family_impls(__name__, "rope", own=_CORE)
