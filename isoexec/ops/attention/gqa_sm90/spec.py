"""Import-light declarations for SM90 GQA attention: vendored FlashAttention-3 (hopper) with one KV split.

The trainer core (packed THD varlen, forward + FA3's own backward) and the engine core (paged KV)
run the same FA3 kernels, built from ``fa3/`` with the profile below, with ``num_splits`` pinned to
1 so a row's KV reduction does not depend on how many queries share the launch. They form one twin
class: ``tests/test_seam_gpu.py`` proves trainer rows == paged prefill rows == paged decode rows bitwise.

The numerical identity is FA3 at the pinned commit + ``BUILD_DEFINES`` + ``NVCC_FLAGS`` + the pinned
CUTLASS headers. A change to any of them is a recipe version bump.
"""

from __future__ import annotations

from isoexec.core.registry import ImplSpec

#: One KV-reduction split (FA3 ``num_splits=1``); the build compiles split-KV out, so the C++ refuses any other value.
NUM_SPLITS = 1

#: The FA3 commit ``fa3/`` was copied from (fa3/PROVENANCE.json states the same).
FA3_COMMIT = "e81a70ce92d6dd96e213c08adbadd7c7e3d17f01"

#: Feature switches of the build. bf16 SM90 only; head dims 64/128/256 plus the HDIMDIFF64 (64, 256)
#: and (64, 512) forward kernels for absorbed MLA; varlen and paged KV kept; fp16/fp8/local/softcap/
#: sm80 out. Split-KV is out as well: it only ever ran for ``num_splits > 1``, which this op never
#: passes, so every remaining kernel template is the one a full build would select.
BUILD_DEFINES = (
    "FLASHATTENTION_DISABLE_SPLIT",
    "FLASHATTENTION_DISABLE_LOCAL",
    "FLASHATTENTION_DISABLE_SOFTCAP",
    "FLASHATTENTION_DISABLE_FP16",
    "FLASHATTENTION_DISABLE_FP8",
    "FLASHATTENTION_DISABLE_HDIM96",
    "FLASHATTENTION_DISABLE_HDIM192",
    "FLASHATTENTION_DISABLE_SM8x",
    "FLASHATTENTION_DISABLE_HDIMDIFF192",
)

#: FA3's own nvcc flags (hopper/setup.py at FA3_COMMIT), in its order. ``--use_fast_math`` is FA3's
#: recipe; IsoExec's ``NUMERICS_FLAGS`` do not apply to this vendored kernel.
NVCC_FLAGS = (
    "-O3",
    "-std=c++17",
    "--ftemplate-backtrace-limit=0",
    "--use_fast_math",
    "--resource-usage",
    "-lineinfo",
    "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
    "-DCUTLASS_ENABLE_GDC_FOR_SM90",
    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-DNDEBUG",
    "-gencode=arch=compute_90a,code=sm_90a",
)
#: Host flags for flash_api_stable.cpp (setup.py: ``cxx`` args, torch-stable-ABI target 2.9).
CXX_FLAGS = ("-O3", "-std=c++17", "-DPy_LIMITED_API=0x03090000", "-DTORCH_TARGET_VERSION=0x0209000000000000")

#: Q/K head-dim kernels built (``round_up_headdim``); V may be wider only through HDIMDIFF64.
HEAD_DIMS = (64, 128, 256)
#: (Q/K, V) forward kernels with a V wider than Q/K.
HDIMDIFF64 = ((64, 256), (64, 512))
#: FA3 compiles its deterministic backward only below head dim 256 (flash_bwd_launch_template.h:
#: ``Deterministic_ && kHeadDim < 256``; flash_api refuses ``deterministic`` at 256). Above it the
#: backward is FA3's atomic kernel, or torch's FA2 deterministic one when determinism is required (ops.py).
DETERMINISTIC_BWD_MAX_HEAD_DIM = 128

TRAINER_IMPL = "sm90_fa3_varlen_ns1"
PAGED_IMPL = "sm90_fa3_paged_ns1"
TWIN_CLASS = "attention.gqa_sm90_ns1"
RECIPE_VERSION = 1
_SM90 = frozenset({"sm90"})

IMPLS: tuple[ImplSpec, ...] = (
    ImplSpec(op="attention.core.gqa", impl_id=TRAINER_IMPL, version=RECIPE_VERSION, supported_archs=_SM90,
             twin_class=TWIN_CLASS),
    ImplSpec(op="attention.core.gqa", impl_id=PAGED_IMPL, version=RECIPE_VERSION, supported_archs=_SM90,
             twin_class=TWIN_CLASS),
)

HAZARDS = (
    "head_dim_fallthrough",  # a compiled-out head dim silently runs a wider kernel (forward_kernel refuses it)
    "split_kv_query_length_dependence",  # num_splits != 1 (compiled out; the API pins 1)
    "pack_gqa_heuristic",  # FA3 chooses PackGQA per launch; per-row arithmetic must not depend on it
    "hdim256_backward_nondeterminism",  # FA3 has no deterministic backward at 256 (atomic dQ/dK/dV)
    "paged_vs_packed_kv",  # TMA vs non-TMA paged loads vs contiguous varlen
)
