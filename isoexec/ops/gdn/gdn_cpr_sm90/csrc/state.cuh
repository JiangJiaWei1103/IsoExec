// SPDX-License-Identifier: Apache-2.0
// The recurrent state record and the chunk geometry of a packed batch (execution only; no arithmetic).
//
// State record, one per (slot, value head), 16-byte aligned sections:
//   S    [128 v][128 d] fp32   boundary state S_c of the open chunk
//   sh   [128 v][128 d] bf16   S^ = rn(S_c), written with S (a decode step reads only this), stored as the
//                              mma A-fragment image: 16 bytes per (16-row value tile t, k16 step ks,
//                              lane), lanes contiguous, holding the lane's a[0..3] -- one 16-byte load per
//                              step for decode; element (v, d) sits at lane 4 (v mod 8) + (d / 2) mod 4,
//                              register (v / 8) mod 2 + 2 ((d / 8) mod 2), half d mod 2
//   kb   [64 i][128 d]  bf16   k^ rows of the open chunk            (the byte image of a Wide<64> tile)
//   vb   [128 v][64 i]  bf16   the values v, value-major            (the byte image of a Cols<128>)
//   db   [128 v][64 i]  bf16   delta, value-major                   (the byte image of a Cols<128>)
//   xb   [64 j][64 m]   fp32   rows of X = (I + L)^-1
//   pb   [16][64]       fp32   rows of P of the open 16-row block (row 16B + r at r; recipe.cuh)
//   gb   [64]           fp32   G (chunk-local cumulative log decay)
//   bb   [64]           fp32   beta
//   pos  int32 [NPOS]          tokens consumed so far (NPOS equal copies: a decode CTA reads and writes
//                              only its own copies, so the CTAs of a head need no ordering between
//                              them); the open chunk holds rows [0, pos mod 64)
// The bf16 buffers are stored exactly as the shared-memory tiles decode reads them into (tile.cuh), so a
// decode step moves them with a few bulk copies. Only rows (value-major: columns) [0, pos mod 64) are
// meaningful; the rest may hold anything (stale rows, NaN) -- readers zero the absent rows they use as
// operands and select, never multiply, past them. A slot is fresh when pos == 0 and S == S^ == 0 -- a
// NULL (negative) input slot stands for exactly that without touching memory.
#pragma once
#include <stdint.h>

#include "recipe.cuh"
#include "state_encoding.cuh"
#include "tile.cuh"

namespace gdn_cpr {

constexpr int NPOS = 8;   // copies of pos: one per CTA of the widest decode split

struct Rec {
  static constexpr int64_t S = 0;
  static constexpr int64_t SH = S + int64_t(D) * D * 4;
  static constexpr int64_t KB = SH + int64_t(D) * D * 2;
  static constexpr int64_t VB = KB + int64_t(C) * D * 2;
  static constexpr int64_t DB = VB + int64_t(C) * D * 2;
  static constexpr int64_t XB = DB + int64_t(C) * D * 2;
  static constexpr int64_t PB = XB + int64_t(C) * C * 4;
  static constexpr int64_t GB = PB + int64_t(16) * C * 4;
  static constexpr int64_t BB = GB + int64_t(C) * 4;
  static constexpr int64_t POS = BB + int64_t(C) * 4;
  static constexpr int64_t BYTES = (POS + 4 * 8 + 255) / 256 * 256;   // per (slot, head)
  // SGLang keeps boundary snapshots in mamba slots and open rows by request row.
  // Store a decode-ready upper image and exact lower bits. One inverse bit
  // restores each raw FP32 upper half, including NaN payloads. No bytes grow.
  static constexpr int64_t SLOT_LO = int64_t(D) * D * 2;
  static constexpr int64_t SLOT_ROUND = int64_t(D) * D * 4;
  static constexpr int64_t SLOT_POS = SLOT_ROUND + int64_t(D) * D / 8;
  static constexpr int64_t SLOT_BYTES = (SLOT_POS + 4 * NPOS + 255) / 256 * 256;
  static constexpr int64_t WORK_BYTES = POS - KB;
};

__device__ __forceinline__ int sh_image_offset(int v, int d);

struct StateRef {
  char *base;   // [P, hv, Rec::BYTES]; nullptr = stateless (trainer)
  int hv;
  char *work = nullptr;   // [request rows, hv, Rec::WORK_BYTES], or nullptr for full records
  const int *work_indices = nullptr;   // mamba slot -> request row
  int work_rows = 0;
  bool by_request = false;
  int cached_slot = -2, cached_head = -1;
  char *cached_open = nullptr;
  __device__ __forceinline__ char *rec(int slot, int h) const {
    return base + (int64_t(slot) * hv + h) * (by_request ? Rec::SLOT_BYTES : Rec::BYTES);
  }
  __device__ __forceinline__ char *open(int slot, int h) const {
    if (!by_request) return rec(slot, h) + Rec::KB;
    if (slot == cached_slot && h == cached_head) return cached_open;
    const int row = __ldg(work_indices + slot);
    if (row <= 0 || row >= work_rows) __trap();
    return work + (int64_t(row) * hv + h) * Rec::WORK_BYTES;
  }
  __device__ __forceinline__ float *S(int slot, int h) const { return reinterpret_cast<float *>(rec(slot, h) + Rec::S); }
  __device__ __forceinline__ uint16_t *hi(int slot, int h) const { return reinterpret_cast<uint16_t *>(rec(slot, h)); }
  __device__ __forceinline__ uint16_t *lo(int slot, int h) const { return reinterpret_cast<uint16_t *>(rec(slot, h) + Rec::SLOT_LO); }
  __device__ __forceinline__ uint8_t *round_bits(int slot, int h) const { return reinterpret_cast<uint8_t *>(rec(slot, h) + Rec::SLOT_ROUND); }
  __device__ __forceinline__ float load_S(int slot, int h, int off) const {
    if (!by_request) return S(slot, h)[off];
    const int image = sh_image_offset(off / D, off % D);
    const int inverse = (round_bits(slot, h)[image / 8] >> (image & 7)) & 1;
    return __uint_as_float(state_raw_bits(hi(slot, h)[image], lo(slot, h)[off], inverse));
  }
  __device__ __forceinline__ void store_S(int slot, int h, int off, float x) const {
    if (!by_request) { S(slot, h)[off] = x; return; }
    const uint32_t bits = __float_as_uint(x);
    hi(slot, h)[sh_image_offset(off / D, off % D)] = uint16_t(bits >> 16);
    lo(slot, h)[off] = uint16_t(bits);
  }
  __device__ __forceinline__ float2 load_S2(int slot, int h, int off) const {
    if (!by_request) return *reinterpret_cast<const float2 *>(S(slot, h) + off);
    const int image = sh_image_offset(off / D, off % D);
    const uint32_t encoded = *reinterpret_cast<const uint32_t *>(hi(slot, h) + image);
    const int mask = round_bits(slot, h)[image / 8] >> (image & 7);
    // No low half can borrow: encoded_hi is raw_hi or raw_hi+1 for every word.
    const uint32_t raw = encoded - uint32_t(mask & 1) - (uint32_t((mask >> 1) & 1) << 16);
    const uint32_t low = *reinterpret_cast<const uint32_t *>(lo(slot, h) + off);
    return make_float2(__uint_as_float((raw << 16) | (low & 0xffffu)),
                       __uint_as_float((raw & 0xffff0000u) | (low >> 16)));
  }
  __device__ __forceinline__ void store_S2(int slot, int h, int off, float x, float y) const {
    if (!by_request) { *reinterpret_cast<float2 *>(S(slot, h) + off) = make_float2(x, y); return; }
    store_S(slot, h, off, x); store_S(slot, h, off + 1, y);
  }
  __device__ __forceinline__ uint16_t rounded_hi(uint16_t upper, int changed) const {
    return uint16_t(state_operand_pair(upper));
  }
  __device__ __forceinline__ uint4 load_sh_fragment(int slot, int h, int t, int ks, int lane) const {
    const int image = ((t * 8 + ks) * 32 + lane) * 8;
    if (!by_request) return *reinterpret_cast<const uint4 *>(sh(slot, h) + image);
    const uint4 raw = *reinterpret_cast<const uint4 *>(hi(slot, h) + image);
    return make_uint4(state_operand_pair(raw.x), state_operand_pair(raw.y),
                      state_operand_pair(raw.z), state_operand_pair(raw.w));
  }
  __device__ __forceinline__ void store_round_fragment(int slot, int h, int t, int ks, int lane,
                                                       const float (&x)[8]) const {
    const int image = ((t * 8 + ks) * 32 + lane) * 8;
    int mask = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t bits = __float_as_uint(x[i]);
      hi(slot, h)[image + i] = encoded_state_hi(bits);
      mask |= state_inverse_bit(bits) << i;
    }
    round_bits(slot, h)[image / 8] = uint8_t(mask);
  }
  __device__ __forceinline__ uint16_t *sh(int slot, int h) const { return reinterpret_cast<uint16_t *>(rec(slot, h) + Rec::SH); }
  __device__ __forceinline__ uint16_t *sh_frag(int slot, int h, int t, int ks, int lane) const {
    return sh(slot, h) + ((t * 8 + ks) * 32 + lane) * 8;
  }
  __device__ __forceinline__ uint16_t *kb(int slot, int h) const { return reinterpret_cast<uint16_t *>(open(slot, h)); }
  __device__ __forceinline__ uint16_t *vb(int slot, int h) const { return reinterpret_cast<uint16_t *>(open(slot, h) + Rec::VB - Rec::KB); }
  __device__ __forceinline__ uint16_t *db(int slot, int h) const { return reinterpret_cast<uint16_t *>(open(slot, h) + Rec::DB - Rec::KB); }
  __device__ __forceinline__ float *xb(int slot, int h) const { return reinterpret_cast<float *>(open(slot, h) + Rec::XB - Rec::KB); }
  __device__ __forceinline__ float *pb(int slot, int h) const { return reinterpret_cast<float *>(open(slot, h) + Rec::PB - Rec::KB); }
  __device__ __forceinline__ float *gb(int slot, int h) const { return reinterpret_cast<float *>(open(slot, h) + Rec::GB - Rec::KB); }
  __device__ __forceinline__ float *bb(int slot, int h) const { return reinterpret_cast<float *>(open(slot, h) + Rec::BB - Rec::KB); }
  __device__ __forceinline__ int *pos(int slot, int h) const { return reinterpret_cast<int *>(rec(slot, h) + (by_request ? Rec::SLOT_POS : Rec::POS)); }
  __device__ __forceinline__ Wide<64> kb_tile(int slot, int h) const { return Wide<64>{kb(slot, h)}; }
  __device__ __forceinline__ Cols<D> vb_tile(int slot, int h) const { return Cols<D>{vb(slot, h)}; }
  __device__ __forceinline__ Cols<D> db_tile(int slot, int h) const { return Cols<D>{db(slot, h)}; }
};

// Offset of S^ element (v, d) in the record's A-fragment image (state.cuh).
__device__ __forceinline__ int sh_image_offset(int v, int d) {
  const int lane = 4 * (v & 7) + ((d >> 1) & 3), reg = ((v >> 3) & 1) + 2 * ((d >> 3) & 1);
  return ((((v >> 4) * 8 + (d >> 4)) * 32 + lane) * 8) + reg * 2 + (d & 1);
}

// Chunks of a packed batch. Sequence n (tokens [cs, ce) of the pack, starting at absolute position
// pos_in) covers chunks k = 0 .. nch-1; tile row i of chunk k is token cs - j0 + 64k + i, where
// j0 = pos_in mod 64, and the rows present in this call are [r_lo, r_hi).
struct ChunkGeo {
  int n, k;          // sequence, chunk within this call
  int cs, len, j0;   // packed start, tokens in this call, first open row
  int r_lo, r_hi;    // rows present
  int nch;           // chunks of this sequence in this call
  __device__ __forceinline__ int64_t token(int i) const { return int64_t(cs) - j0 + 64 * k + i; }   // packed row
  __device__ __forceinline__ bool first() const { return k == 0; }
  __device__ __forceinline__ bool last() const { return k == nch - 1; }
  __device__ __forceinline__ bool complete() const { return r_hi == C; }
};

__host__ __device__ __forceinline__ int chunks_of(int len, int j0) { return len > 0 ? (j0 + len + C - 1) / C : 0; }

__device__ __forceinline__ ChunkGeo chunk_geo(int n, int k, int cs, int len, int j0) {
  ChunkGeo g;
  g.n = n;
  g.k = k;
  g.cs = cs;
  g.len = len;
  g.j0 = j0;
  g.nch = chunks_of(len, j0);
  g.r_lo = k == 0 ? j0 : 0;
  int hi = j0 + len - 64 * k;
  g.r_hi = hi < C ? hi : C;
  return g;
}

}  // namespace gdn_cpr
