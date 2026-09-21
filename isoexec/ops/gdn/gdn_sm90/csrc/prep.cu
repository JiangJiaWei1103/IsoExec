// SPDX-License-Identifier: Apache-2.0
// Token preparation for the windowed recurrence: q/k l2 normalization and gating (recipe.cuh).
// Output layouts are head-major so a recurrence worker streams one head with contiguous copies:
//   kq [hk, T, 256] fp32: chunk c holds kn[4c..4c+3] at 4c and qn[4c..4c+3] at 128+4c
//   gb [hv, T, 4]  fp32: (g, beta, 0, 0)
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "recipe.cuh"

namespace gdn_sm90 {
namespace {

// block = (token, k head), lane = chunk
__global__ __launch_bounds__(32) void prep_qk_kernel(const uint16_t *q, const uint16_t *k, float *kq, int64_t T, int hk,
                                                     int64_t qs0, int64_t qs1, int64_t ks0, int64_t ks1, float scale) {
  int64_t t = blockIdx.x / hk;
  int h = blockIdx.x % hk;
  if (t >= T) return;
  int c = threadIdx.x;
  const uint16_t *qp = q + t * qs0 + h * qs1 + c * CE;
  const uint16_t *kp = k + t * ks0 + h * ks1 + c * CE;
  float qf[4], kf[4];
  float sq = 0, sk = 0;
  #pragma unroll
  for (int i = 0; i < CE; ++i) {
    qf[i] = bf(qp[i]);
    kf[i] = bf(kp[i]);
    sq = fma(qf[i], qf[i], sq);
    sk = fma(kf[i], kf[i], sk);
  }
  float iqs = fmul(inv_norm(fold32(sq)), scale);
  float ik = inv_norm(fold32(sk));
  float *dst = kq + (int64_t(h) * T + t) * 256;
  #pragma unroll
  for (int i = 0; i < CE; ++i) {
    dst[c * CE + i] = fmul(kf[i], ik);
    dst[D + c * CE + i] = fmul(qf[i], iqs);
  }
}

__global__ __launch_bounds__(32) void prep_gate_kernel(const uint16_t *a, const uint16_t *b, const void *A_log,
                                                       const void *dt_bias, float *gb, int64_t T, int hv, int64_t as0,
                                                       int64_t as1, int64_t bs0, int64_t bs1, int param_bf16) {
  int64_t i = int64_t(blockIdx.x) * 32 + threadIdx.x;
  int64_t t = i / hv;
  int h = i % hv;
  if (t >= T) return;
  float A = param_bf16 ? bf(static_cast<const uint16_t *>(A_log)[h]) : static_cast<const float *>(A_log)[h];
  float dtb = param_bf16 ? bf(static_cast<const uint16_t *>(dt_bias)[h]) : static_cast<const float *>(dt_bias)[h];
  Gate gt = gate(bf(a[t * as0 + h * as1]), bf(b[t * bs0 + h * bs1]), A, dtb);
  float *dst = gb + (int64_t(h) * T + t) * 4;
  dst[0] = gt.g;
  dst[1] = gt.beta;
  dst[2] = 0;
  dst[3] = 0;
}

// v regroup: [T, hv, 128] -> [hv, G, T, VP] (execution layout of the recurrence workers); pure data movement.
__global__ __launch_bounds__(128) void regroup_v_kernel(const uint16_t *v, uint16_t *vr, int64_t T, int hv, int RPB,
                                                        int VP, int64_t vs0, int64_t vs1) {
  int64_t t = blockIdx.x / hv;
  int h = blockIdx.x % hv;
  if (t >= T) return;
  int r = threadIdx.x;
  int G = D / RPB;
  vr[((int64_t(h) * G + r / RPB) * T + t) * VP + (r % RPB)] = v[t * vs0 + h * vs1 + r];
}

// inverse movement for the outputs: [hv, G, T, VP] -> [T, hv, 128]
__global__ __launch_bounds__(128) void scatter_out_kernel(const uint16_t *orb, uint16_t *out, int64_t T, int hv,
                                                          int RPB, int VP, int64_t os0, int64_t os1) {
  int64_t t = blockIdx.x / hv;
  int h = blockIdx.x % hv;
  if (t >= T) return;
  int r = threadIdx.x;
  int G = D / RPB;
  out[t * os0 + h * os1 + r] = orb[((int64_t(h) * G + r / RPB) * T + t) * VP + (r % RPB)];
}

}  // namespace
}  // namespace gdn_sm90

void gdn_sm90_prep(const at::Tensor &q, const at::Tensor &k, const at::Tensor &a, const at::Tensor &b,
                   const at::Tensor &A_log, const at::Tensor &dt_bias, at::Tensor kq, at::Tensor gb, double scale) {
  using namespace gdn_sm90;
  const c10::cuda::CUDAGuard guard(q.device());
  int64_t T = q.size(0);
  int hk = q.size(1), hv = a.size(1);
  if (!T) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  prep_qk_kernel<<<dim3(T * hk), 32, 0, stream>>>(
      static_cast<const uint16_t *>(q.data_ptr()), static_cast<const uint16_t *>(k.data_ptr()), kq.data_ptr<float>(), T,
      hk, q.stride(0) * 1, q.stride(1) * 1, k.stride(0) * 1, k.stride(1) * 1, float(scale));
  prep_gate_kernel<<<dim3((T * hv + 31) / 32), 32, 0, stream>>>(
      static_cast<const uint16_t *>(a.data_ptr()), static_cast<const uint16_t *>(b.data_ptr()), A_log.data_ptr(),
      dt_bias.data_ptr(), gb.data_ptr<float>(), T, hv, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
      int(A_log.scalar_type() == at::kBFloat16));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_sm90_regroup_v(const at::Tensor &v, at::Tensor vr, int64_t RPB) {
  using namespace gdn_sm90;
  const c10::cuda::CUDAGuard guard(v.device());
  int64_t T = v.size(0);
  int hv = v.size(1);
  if (!T) return;
  regroup_v_kernel<<<dim3(T * hv), D, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<const uint16_t *>(v.data_ptr()), static_cast<uint16_t *>(vr.data_ptr()), T, hv, int(RPB),
      int(vr.size(3)), v.stride(0), v.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gdn_sm90_scatter_out(const at::Tensor &orb, at::Tensor out, int64_t RPB) {
  using namespace gdn_sm90;
  const c10::cuda::CUDAGuard guard(orb.device());
  int64_t T = out.size(0);
  int hv = out.size(1);
  if (!T) return;
  scatter_out_kernel<<<dim3(T * hv), D, 0, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<const uint16_t *>(orb.data_ptr()), static_cast<uint16_t *>(out.data_ptr()), T, hv, int(RPB),
      int(orb.size(3)), out.stride(0), out.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
