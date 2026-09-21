// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet core, arithmetic identity version 1 (the numerical recipe).
//
// Every kernel of this family (prep, prefill/trainer recurrence, decode) evaluates a token's arithmetic
// through the inline functions in this header and nothing else, compiled with one profile
// (sm_90a, --fmad=false, --ftz=false). The recipe is a function of (token inputs, prior state) only:
//
//   per (token t, head h), with kf/qf the bf16 inputs widened exactly to fp32:
//     ss_k  = FOLD32(chunk c: fma-chain_{i<4} kf[4c+i]^2 from +0)       ik  = rsqrt_rn(ss_k (+) 1e-6)
//     ss_q  = FOLD32(... qf ...)                                        iqs = rsqrt_rn(ss_q (+) 1e-6) (*) scale
//     kn_j  = kf_j (*) ik                                               qn_j = qf_j (*) iqs
//     x     = a (+) dt_bias;  sp = x <= 20 ? log1pf(expf(x)) : x;  g = expf(-(expf(A_log) (*) sp))
//     beta  = 1 (/) (1 (+) expf(-b))
//   per row r (value dim), from state S_r (128 fp32):
//     sd_j  = S_rj (*) g
//     acc   = FOLD32(chunk c: fma-chain_{i<4} (sd, kn) from +0)
//     u     = (v_r (-) acc) (*) beta
//     S'_rj = fma(u, kn_j, sd_j)
//     o     = FOLD32(chunk c: fma-chain_{i<4} (S', qn) from +0);  out = bf16_rn(o)
//
//   FOLD32 merges the 32 chunk partials by the adjacent-pairs balanced tree (lane butterfly with
//   ascending offsets 1,2,4,8,16; IEEE addition is commutative, so every lane holds the same bits).
//   (+) (-) (*) (/) are RN single operations, fma is one RN fused multiply-add.
//
// The recipe never depends on batch, packing, position in the pack, chunking, window size, rows per
// thread, threads per block or kernel. Those are execution choices.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace gdn_sm90 {

constexpr int D = 128;   // head_k_dim == head_v_dim
constexpr int NC = 32;   // chunks per fold (== lanes per warp)
constexpr int CE = 4;    // elements per chunk

__device__ __forceinline__ float bf(uint16_t bits) { return __bfloat162float(__ushort_as_bfloat16(bits)); }
__device__ __forceinline__ uint16_t to_bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fsub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }

// Merge the 32 chunk partials held by the lanes of one warp. All lanes execute it; each ends with the
// root of the adjacent-pairs tree.
__device__ __forceinline__ float fold32(float x) {
  x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 1));
  x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 2));
  x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 4));
  x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 8));
  x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, 16));
  return x;
}

// Two independent accumulators merged by the same tree (execution fusion only).
__device__ __forceinline__ void fold32_pair(float &x, float &y) {
  #pragma unroll
  for (int off = 1; off < NC; off *= 2) {
    x = __fadd_rn(x, __shfl_xor_sync(0xffffffff, x, off));
    y = __fadd_rn(y, __shfl_xor_sync(0xffffffff, y, off));
  }
}

__device__ __forceinline__ float inv_norm(float folded_sum_sq) { return __frsqrt_rn(__fadd_rn(folded_sum_sq, 1e-6f)); }

struct Gate {
  float g;
  float beta;
};

__device__ __forceinline__ Gate gate(float a, float b, float A_log, float dt_bias) {
  float x = fadd(a, dt_bias);
  float sp = x <= 20.0f ? log1pf(expf(x)) : x;
  float lg = -fmul(expf(A_log), sp);
  return Gate{expf(lg), __fdiv_rn(1.0f, fadd(1.0f, expf(-b)))};
}

}  // namespace gdn_sm90
