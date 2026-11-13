// SPDX-License-Identifier: Apache-2.0
// Reversible FP32 storage with a decode-ready BF16 upper image.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace gdn_cpr {

__device__ __forceinline__ uint16_t encoded_state_hi(uint32_t bits) {
  const uint16_t upper = uint16_t(bits >> 16);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    // Keep every original NaN payload bit. A low-only NaN gets a one-bit tag
    // in its upper mantissa, recorded by the same inverse bit as finite RNE.
    return uint16_t(upper + int((upper & 0x7fu) == 0));
  }
  return __bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(bits)));
}

__device__ __forceinline__ int state_inverse_bit(uint32_t bits) {
  return int(encoded_state_hi(bits) != uint16_t(bits >> 16));
}

__device__ __forceinline__ uint32_t state_raw_bits(uint16_t upper, uint16_t lower, int inverse) {
  return (uint32_t(uint16_t(upper - inverse)) << 16) | lower;
}

__device__ __forceinline__ uint32_t state_operand_pair(uint32_t image) {
  // CUDA's canonical BF16 NaN is 0x7fff. Finite values and infinities are
  // already rn(S), including signed zero, subnormals and overflow to infinity.
  const uint32_t nan = __vcmpltu2(0x7f807f80u, image & 0x7fff7fffu);
  return (image & ~nan) | (0x7fff7fffu & nan);
}

}  // namespace gdn_cpr
