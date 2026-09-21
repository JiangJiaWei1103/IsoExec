// SPDX-License-Identifier: Apache-2.0
// Single-token recurrence over a pooled state (engine decode, one token per sequence).
//
// Execution plan (free): worker = (sequence, value head); NW warps x R rows (NW * R = 128); lane c holds chunk c.
// Token preparation (normalization, gating) is evaluated in-worker with the recipe.cuh functions, so a decode
// step is one launch with no workspace. Sequences whose input and output slots are both negative are NULL lanes:
// they read and write nothing.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "recipe.cuh"

namespace gdn_sm90 {
namespace {

struct DecodeParams {
  const uint16_t *q, *k, *v, *a, *b;  // q,k [N, hk, 128]; v [N, hv, 128]; a,b [N, hv] (bf16 bits)
  int64_t qs0, qs1, ks0, ks1, vs0, vs1, as0, as1, bs0, bs1;
  const void *A_log, *dt_bias;        // [hv], fp32 or bf16 (param_bf16)
  int param_bf16;
  float *state;                       // [P, hv, 128, 128]
  const int *slot_in, *slot_out;      // [N]
  uint16_t *out;                      // [N, hv, 128]
  int64_t os0, os1;
  int n, hk, hv;
  float scale;
};

template <int NW, int R, int GRP = 1>
__global__ __launch_bounds__(1024) void decode_kernel(const __grid_constant__ DecodeParams p) {
  constexpr int RPB = D / GRP;   // rows per worker
  int seq = blockIdx.x / (p.hv * GRP);
  int h = (blockIdx.x / GRP) % p.hv;
  int grp = blockIdx.x % GRP;
  if (seq >= p.n) return;
  int si = p.slot_in[seq], so = p.slot_out[seq];
  if (si < 0 && so < 0) return;
  int hq = h / (p.hv / p.hk);
  int tid = threadIdx.x;
  int w = tid / NC, c = tid % NC;
  int base = grp * RPB + w * R;

  const uint16_t *qp = p.q + seq * p.qs0 + hq * p.qs1 + c * CE;
  const uint16_t *kp = p.k + seq * p.ks0 + hq * p.ks1 + c * CE;
  float qf[CE], kf[CE];
  float sq = 0, sk = 0;
  #pragma unroll
  for (int e = 0; e < CE; ++e) {
    qf[e] = bf(qp[e]);
    kf[e] = bf(kp[e]);
    sq = fma(qf[e], qf[e], sq);
    sk = fma(kf[e], kf[e], sk);
  }
  float iqs = fmul(inv_norm(fold32(sq)), p.scale);
  float ik = inv_norm(fold32(sk));
  float qn[CE], kn[CE];
  #pragma unroll
  for (int e = 0; e < CE; ++e) {
    kn[e] = fmul(kf[e], ik);
    qn[e] = fmul(qf[e], iqs);
  }
  float A = p.param_bf16 ? bf(static_cast<const uint16_t *>(p.A_log)[h]) : static_cast<const float *>(p.A_log)[h];
  float dtb = p.param_bf16 ? bf(static_cast<const uint16_t *>(p.dt_bias)[h]) : static_cast<const float *>(p.dt_bias)[h];
  Gate gt = gate(bf(p.a[seq * p.as0 + h * p.as1]), bf(p.b[seq * p.bs0 + h * p.bs1]), A, dtb);

  const uint16_t *vp = p.v + seq * p.vs0 + h * p.vs1;
  #pragma unroll
  for (int ii = 0; ii < R; ++ii) {
    int r = base + ii;
    float4 s4 = make_float4(0, 0, 0, 0);
    if (si >= 0) s4 = *reinterpret_cast<const float4 *>(p.state + ((int64_t(si) * p.hv + h) * D + r) * D + c * CE);
    float S[CE] = {s4.x, s4.y, s4.z, s4.w};
    float sd[CE], acc = 0;
    #pragma unroll
    for (int e = 0; e < CE; ++e) {
      sd[e] = fmul(S[e], gt.g);
      acc = fma(sd[e], kn[e], acc);
    }
    acc = fold32(acc);
    float u = fmul(fsub(bf(vp[r]), acc), gt.beta);
    float o = 0;
    #pragma unroll
    for (int e = 0; e < CE; ++e) {
      S[e] = fma(u, kn[e], sd[e]);
      o = fma(S[e], qn[e], o);
    }
    o = fold32(o);
    if (so >= 0)
      *reinterpret_cast<float4 *>(p.state + ((int64_t(so) * p.hv + h) * D + r) * D + c * CE) =
          make_float4(S[0], S[1], S[2], S[3]);
    if (c == 0) p.out[seq * p.os0 + h * p.os1 + r] = to_bf(o);
  }
}

}  // namespace
}  // namespace gdn_sm90

void gdn_sm90_decode(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &a,
                     const at::Tensor &b, const at::Tensor &A_log, const at::Tensor &dt_bias, at::Tensor state,
                     const at::Tensor &slot_in, const at::Tensor &slot_out, at::Tensor out, double scale, int64_t R) {
  using namespace gdn_sm90;
  const c10::cuda::CUDAGuard guard(q.device());
  int n = q.size(0);
  if (n <= 0) return;
  int hk = q.size(1), hv = v.size(1);
  DecodeParams p{static_cast<const uint16_t *>(q.data_ptr()),
                 static_cast<const uint16_t *>(k.data_ptr()),
                 static_cast<const uint16_t *>(v.data_ptr()),
                 static_cast<const uint16_t *>(a.data_ptr()),
                 static_cast<const uint16_t *>(b.data_ptr()),
                 q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                 a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                 A_log.data_ptr(), dt_bias.data_ptr(), int(A_log.scalar_type() == at::kBFloat16),
                 state.data_ptr<float>(),
                 slot_in.data_ptr<int>(), slot_out.data_ptr<int>(),
                 static_cast<uint16_t *>(out.data_ptr()),
                 out.stride(0), out.stride(1),
                 n, hk, hv, float(scale)};
  auto stream = at::cuda::getCurrentCUDAStream();
  if (R == 32) {
    decode_kernel<4, 32><<<dim3(int64_t(n) * hv), 128, 0, stream>>>(p);
  } else if (R == 16) {
    decode_kernel<8, 16><<<dim3(int64_t(n) * hv), 256, 0, stream>>>(p);
  } else if (R == 8) {
    decode_kernel<16, 8><<<dim3(int64_t(n) * hv), 512, 0, stream>>>(p);
  } else if (R == 4) {
    decode_kernel<32, 4><<<dim3(int64_t(n) * hv), 1024, 0, stream>>>(p);
  } else if (R == 2) {   // two workers per head: 64 rows each, more CTAs for tiny batches
    decode_kernel<32, 2, 2><<<dim3(int64_t(n) * hv * 2), 1024, 0, stream>>>(p);
  } else if (R == 1) {   // four workers per head
    decode_kernel<32, 1, 4><<<dim3(int64_t(n) * hv * 4), 1024, 0, stream>>>(p);
  } else {
    TORCH_CHECK(false, "gdn_sm90 decode: unsupported execution plan R=", R);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
