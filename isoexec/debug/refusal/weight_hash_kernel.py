"""Integer-only diagnostics; never part of a model execution digest."""

import triton
import triton.language as tl


@triton.jit
def chunk_hash_kernel(P, N, O, BLOCK: tl.constexpr):
    chunk = tl.program_id(0)
    ptr = tl.load(P + chunk).to(tl.pointer_type(tl.uint8))
    n = tl.load(N + chunk)
    ix = tl.arange(0, BLOCK).to(tl.uint64)
    a = tl.full((BLOCK,), 0, tl.uint64)
    b = tl.full((BLOCK,), 0, tl.uint64)
    for start in range(16):
        j = ix + start * BLOCK
        v = tl.load(ptr + j, j < n, 0).to(tl.uint64)
        a += v * (j * 2 + 1) * 0x2545F4914F6CDD1D
        b += (v ^ ((j + 1) * 0x1D8E4E27C47D124)) * 0x5851F42D4C957F2D * (j < n).to(tl.uint64)
    tl.store(O + chunk * 2, tl.sum(a, 0))
    tl.store(O + chunk * 2 + 1, tl.sum(b, 0))
