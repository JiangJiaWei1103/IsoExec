// SPDX-License-Identifier: Apache-2.0
// Windowed token recurrence for prefill, chunked prefill and trainer forward (packed varlen).
//
// Execution plan (free, does not change bits):
//   worker (CTA) = (sequence, value head, row group); 4 warps; a row is owned by L lanes of one warp, each
//   holding NC/L of the 32 fold chunks, and a lane carries R rows. FOLD32 is then evaluated as the
//   in-thread balanced tree over the lane's own chunks followed by log2(L) butterfly levels over the L
//   lanes -- the identical adjacent-pairs tree of recipe.cuh, just cut at a different level, so every
//   (R, L, W) plan is bitwise equal.
//   Inputs stream into shared memory in windows of W tokens through a two-stage pipeline of bulk copies;
//   outputs are collected per window and stored with one bulk copy. Consecutive tokens are fused: the
//   update of token t and the decay/key accumulation of token t+1 share one pass (same RN operations in
//   the same dependency order; only their scheduling changes).
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include "pipeline.cuh"
#include "recipe.cuh"

namespace gdn_sm90 {
namespace {

constexpr int NW = 4;   // warps per worker
constexpr int ST = 2;   // pipeline stages

struct RecurParams {
  const float *kq;         // [hk, T, 256]
  const float *gb;         // [hv, T, 4]
  const uint16_t *vr;      // [hv, G, T, VP]
  uint16_t *out;           // [hv, G, T, VP]
  float *state;            // [P, hv, 128, 128]
  const int *cu;           // [nseq + 1]
  const int *slot_in;      // [nseq]
  const int *slot_out;     // [nseq]
  int64_t T;
  int nseq, hk, hv;
};

// R rows per lane, W tokens per window, L lanes per row (L * CH == 128, CH = elements per lane).
template <int R, int W, int L>
__global__ __launch_bounds__(128) void recur_kernel(const __grid_constant__ RecurParams p) {
  constexpr int CH = D / L;            // elements (and CH/CE chunks) per lane
  constexpr int NCH = CH / CE;         // fold chunks per lane
  constexpr int RPW = NC / L;          // rows per warp per R
  constexpr int RPB = NW * RPW * R;    // rows per worker
  constexpr int G = D / RPB;
  constexpr int VP = RPB < 8 ? 8 : RPB;
  int unit = blockIdx.x;
  int seq = unit / (p.hv * G);
  int h = (unit / G) % p.hv;
  int grp = unit % G;
  int hq = h / (p.hv / p.hk);
  int tid = threadIdx.x;
  int w = tid / NC, lam = tid % NC;
  int l = lam % L;                     // this lane's position inside its row
  int base = grp * RPB + (w * RPW + lam / L) * R;   // first row of this lane
  int start = p.cu[seq], end = p.cu[seq + 1];
  if (end <= start) return;
  int nwin = (end - start + W - 1) / W;
  int si = p.slot_in[seq], so = p.slot_out[seq];

  // The window buffers are DYNAMIC shared memory. Declared static they are a compile error from
  // W = 32 up: ptxas caps a kernel's static __shared__ at 48 KB on every architecture, and the two
  // stages of a 32-token window are ~70 KB. The launcher below already opts the kernel in to SM90's
  // larger limit and passes exactly the byte count laid out here, so this is the allocation those
  // bytes were always meant for. Extents, types and order are those of the static declaration, so
  // every access below touches the same bytes it did before; each stage stays 16-byte aligned, which
  // the bulk copies require.
  constexpr int KQN = (W + 1) * 256, GBN = (W + 1) * 4, VN = (W + 1) * VP, ON = W * VP;
  extern __shared__ __align__(16) char dynamic_smem[];
  auto skq = reinterpret_cast<float(*)[KQN]>(dynamic_smem);
  auto sgb = reinterpret_cast<float(*)[GBN]>(dynamic_smem + ST * KQN * 4);
  auto sv = reinterpret_cast<uint16_t(*)[VN]>(dynamic_smem + ST * (KQN * 4 + GBN * 4));
  auto sout = reinterpret_cast<uint16_t(*)[ON]>(dynamic_smem + ST * (KQN * 4 + GBN * 4 + VN * 2));
  auto bars = reinterpret_cast<uint64_t *>(dynamic_smem + ST * (KQN * 4 + GBN * 4 + VN * 2 + ON * 2));
  if (tid == 0) {
    for (int j = 0; j < ST; ++j) {
      barrier_init(bars + j);
      sgb[j][W * 4] = 0;
      sgb[j][W * 4 + 1] = 0;
    }
  }
  // the pad token record (slot W) is read by the fused tail of the last token and discarded; zero it so
  // no garbage (NaN, subnormal) reaches the arithmetic pipeline
  for (int j = 0; j < ST; ++j)
    #pragma unroll
    for (int x = 0; x < NCH; ++x)
      *reinterpret_cast<float4 *>(skq[j] + W * 256 + l * CH + x * CE) = make_float4(0, 0, 0, 0);
  fence_shared();
  __syncthreads();

  float S[R][CH];
  #pragma unroll
  for (int ii = 0; ii < R; ++ii) {
    #pragma unroll
    for (int x = 0; x < NCH; ++x) {
      float4 z = make_float4(0, 0, 0, 0);
      if (si >= 0)
        z = *reinterpret_cast<const float4 *>(p.state + ((int64_t(si) * p.hv + h) * D + base + ii) * D + l * CH
                                              + x * CE);
      S[ii][x * CE] = z.x;
      S[ii][x * CE + 1] = z.y;
      S[ii][x * CE + 2] = z.z;
      S[ii][x * CE + 3] = z.w;
    }
  }

  const float *hkq = p.kq + int64_t(hq) * p.T * 256;
  const float *hgb = p.gb + int64_t(h) * p.T * 4;
  const uint16_t *hv_ = p.vr + ((int64_t(h) * G + grp) * p.T) * VP;
  uint16_t *hout = p.out + ((int64_t(h) * G + grp) * p.T) * VP;
  auto issue = [&](int win) {
    if (tid == 0) {
      int ws = start + win * W;
      int wn = end - ws < W ? end - ws : W;
      int st = win % ST;
      barrier_expect(bars + st, wn * (256 * 4 + 16 + VP * 2));
      bulk_g2s(skq[st], hkq + int64_t(ws) * 256, wn * 256 * 4, bars + st);
      bulk_g2s(sgb[st], hgb + int64_t(ws) * 4, wn * 16, bars + st);
      bulk_g2s(sv[st], hv_ + int64_t(ws) * VP, wn * VP * 2, bars + st);
    }
  };
  // FOLD32 restricted to this lane's chunks: ascending fma chains already folded into `part`, merged by
  // the adjacent-pairs tree over the chunk index.
  auto in_thread_tree = [](float part[NCH]) {
    #pragma unroll
    for (int span = 1; span < NCH; span *= 2)
      #pragma unroll
      for (int x = 0; x + span < NCH; x += 2 * span) part[x] = __fadd_rn(part[x], part[x + span]);
    return part[0];
  };
  issue(0);
  for (int win = 0; win < nwin; ++win) {
    if (win + 1 < nwin) issue(win + 1);
    int st = win % ST;
    barrier_wait(bars + st, (win / ST) & 1);
    __syncthreads();
    int ws = start + win * W;
    int wn = end - ws < W ? end - ws : W;
    const float *K = skq[st];
    const float *GB = sgb[st];
    const uint16_t *V = sv[st];

    float sd[R][CH], acc[R], kk[CH];
    {
      float g = GB[0];
      #pragma unroll
      for (int x = 0; x < NCH; ++x) {
        float4 k4 = *reinterpret_cast<const float4 *>(K + l * CH + x * CE);
        kk[x * CE] = k4.x;
        kk[x * CE + 1] = k4.y;
        kk[x * CE + 2] = k4.z;
        kk[x * CE + 3] = k4.w;
      }
      #pragma unroll
      for (int ii = 0; ii < R; ++ii) {
        float part[NCH];
        #pragma unroll
        for (int x = 0; x < NCH; ++x) {
          part[x] = 0;
          #pragma unroll
          for (int e = 0; e < CE; ++e) {
            sd[ii][x * CE + e] = fmul(S[ii][x * CE + e], g);
            part[x] = fma(sd[ii][x * CE + e], kk[x * CE + e], part[x]);
          }
        }
        acc[ii] = in_thread_tree(part);
      }
      #pragma unroll
      for (int off = 1; off < L; off *= 2)
        #pragma unroll
        for (int ii = 0; ii < R; ++ii) acc[ii] = __fadd_rn(acc[ii], __shfl_xor_sync(0xffffffff, acc[ii], off));
    }
    for (int i = 0; i < wn; ++i) {
      const float *P = K + i * 256;
      const float *N = P + 256;
      float4 gb4 = *reinterpret_cast<const float4 *>(GB + i * 4);
      float gn = GB[(i + 1) * 4];
      float qq[CH], kn[CH];
      #pragma unroll
      for (int x = 0; x < NCH; ++x) {
        float4 q4 = *reinterpret_cast<const float4 *>(P + D + l * CH + x * CE);
        float4 k4 = *reinterpret_cast<const float4 *>(N + l * CH + x * CE);
        qq[x * CE] = q4.x;
        qq[x * CE + 1] = q4.y;
        qq[x * CE + 2] = q4.z;
        qq[x * CE + 3] = q4.w;
        kn[x * CE] = k4.x;
        kn[x * CE + 1] = k4.y;
        kn[x * CE + 2] = k4.z;
        kn[x * CE + 3] = k4.w;
      }
      float o[R];
      #pragma unroll
      for (int ii = 0; ii < R; ++ii) {
        float u = fmul(fsub(bf(V[i * VP + (w * RPW + lam / L) * R + ii]), acc[ii]), gb4.y);
        float po[NCH], pa[NCH];
        #pragma unroll
        for (int x = 0; x < NCH; ++x) {
          po[x] = 0;
          pa[x] = 0;
          #pragma unroll
          for (int e = 0; e < CE; ++e) {
            int j = x * CE + e;
            float y = fma(u, kk[j], sd[ii][j]);
            S[ii][j] = y;
            po[x] = fma(y, qq[j], po[x]);
            sd[ii][j] = fmul(y, gn);
            pa[x] = fma(sd[ii][j], kn[j], pa[x]);
          }
        }
        o[ii] = in_thread_tree(po);
        acc[ii] = in_thread_tree(pa);
      }
      #pragma unroll
      for (int off = 1; off < L; off *= 2)
        #pragma unroll
        for (int ii = 0; ii < R; ++ii) {
          o[ii] = __fadd_rn(o[ii], __shfl_xor_sync(0xffffffff, o[ii], off));
          acc[ii] = __fadd_rn(acc[ii], __shfl_xor_sync(0xffffffff, acc[ii], off));
        }
      #pragma unroll
      for (int j = 0; j < CH; ++j) kk[j] = kn[j];
      // every lane of the row holds the same folded o; an unpredicated broadcast store is much cheaper
      // than a lane-0 predicate and writes the same bits.
      #pragma unroll
      for (int ii = 0; ii < R; ++ii) sout[st][i * VP + (w * RPW + lam / L) * R + ii] = to_bf(o[ii]);
    }
    fence_shared();
    __syncthreads();
    if (tid == 0) {
      bulk_s2g(hout + int64_t(ws) * VP, sout[st], wn * VP * 2);
      bulk_commit();
      bulk_wait<1>();
    }
  }
  if (tid == 0) bulk_wait<0>();
  if (so >= 0) {
    #pragma unroll
    for (int ii = 0; ii < R; ++ii)
      #pragma unroll
      for (int x = 0; x < NCH; ++x)
        *reinterpret_cast<float4 *>(p.state + ((int64_t(so) * p.hv + h) * D + base + ii) * D + l * CH + x * CE) =
            make_float4(S[ii][x * CE], S[ii][x * CE + 1], S[ii][x * CE + 2], S[ii][x * CE + 3]);
  }
}

}  // namespace
}  // namespace gdn_sm90

void gdn_sm90_recur(const at::Tensor &kq, const at::Tensor &gb, const at::Tensor &vr, at::Tensor out, at::Tensor state,
                    const at::Tensor &cu, const at::Tensor &slot_in, const at::Tensor &slot_out, int64_t R, int64_t W,
                    int64_t L) {
  using namespace gdn_sm90;
  const c10::cuda::CUDAGuard guard(kq.device());
  int nseq = cu.size(0) - 1;
  int64_t T = kq.size(1);
  int hk = kq.size(0), hv = gb.size(0);
  if (nseq <= 0 || T <= 0) return;
  RecurParams p{kq.data_ptr<float>(),
                gb.data_ptr<float>(),
                static_cast<const uint16_t *>(vr.data_ptr()),
                static_cast<uint16_t *>(out.data_ptr()),
                state.data_ptr<float>(),
                cu.data_ptr<int>(),
                slot_in.data_ptr<int>(),
                slot_out.data_ptr<int>(),
                T,
                nseq,
                hk,
                hv};
  auto stream = at::cuda::getCurrentCUDAStream();
#define GDN_RECUR(RR, WW, LL)                                                                                          \
  if (R == RR && W == WW && L == LL) {                                                                                 \
    constexpr int RPB = NW * (NC / LL) * RR;                                                                           \
    constexpr int VP = RPB < 8 ? 8 : RPB;                                                                              \
    constexpr int BYTES = ST * ((WW + 1) * (256 * 4 + 16 + VP * 2) + WW * VP * 2) + 64;                                \
    auto kernel = recur_kernel<RR, WW, LL>;                                                                            \
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES));                  \
    kernel<<<dim3(nseq * hv * (D / RPB)), NW * NC, BYTES, stream>>>(p);                                                \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                                                    \
    return;                                                                                                           \
  }
  GDN_RECUR(1, 8, 32)
  GDN_RECUR(1, 16, 32)
  GDN_RECUR(1, 32, 32)
  GDN_RECUR(2, 16, 32)
  GDN_RECUR(2, 32, 32)
  GDN_RECUR(4, 16, 32)
  GDN_RECUR(4, 32, 32)
  GDN_RECUR(8, 16, 32)
  GDN_RECUR(1, 16, 16)
  GDN_RECUR(1, 32, 16)
  GDN_RECUR(2, 16, 16)
  GDN_RECUR(2, 32, 16)
  GDN_RECUR(4, 16, 16)
  GDN_RECUR(1, 16, 8)
  GDN_RECUR(1, 32, 8)
  GDN_RECUR(2, 16, 8)
  GDN_RECUR(2, 32, 8)
  GDN_RECUR(1, 16, 4)
  GDN_RECUR(1, 32, 4)
#undef GDN_RECUR
  TORCH_CHECK(false, "gdn_sm90 recur: unsupported execution plan R=", R, " W=", W, " L=", L);
}
