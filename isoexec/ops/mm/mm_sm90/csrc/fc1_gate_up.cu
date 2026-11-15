// SPDX-License-Identifier: Apache-2.0
// A dense MLP's gate and up GEMMs for at most 256 token rows, in one launch:
//   gate_out[M][N] = x[M][K] gate[N][K]^T,  up_out[M][N] = x[M][K] up[N][K]^T,  BF16 in and out.
//
// Arithmetic, per output element: wgmma k16 atoms in ascending K order from a +0 FP32 accumulator, no split K,
// one round-to-nearest-even to BF16. That is what the vendored Triton kernel computes
// (ops/mm/mm_batch_invariant.py::matmul_kernel_persistent on Hopper); tests/test_fc1_gate_up_gpu.py compares raw
// bits against it.
//
// Layout. A CTA owns NC weight channels of one weight and every token row. Its W = ceil(M / 64) warpgroups each
// multiply 64 token rows (the WGMMA M operand) by the CTA's weight tile (the N operand), so a weight tile is read
// once however many rows there are, and a CTA carries W independent accumulator chains. The first ceil(N / NC)
// CTAs serve gate, the rest serve up; the caller picks NC so that all of them fit the SMs in one round.
// Shared memory holds S stages of one K64 block each (64 W token rows, then NC weight rows, 128 bytes per row);
// S - 2 blocks are in flight ahead of the one being multiplied.
#include "hopper.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <initializer_list>

namespace {
constexpr int SHARED_BYTES = 227 * 1024;   // an SM90 CTA's shared memory

constexpr int stage_bytes(int nc, int w) { return (64 * w + nc) * 128; }
constexpr int stages(int nc, int w) {
  const int fit = (SHARED_BYTES - 1024) / stage_bytes(nc, w);   // the barriers, padded to the stages' alignment
  return fit > 5 ? 5 : fit;
}

template <int NC, int W>
__global__ __launch_bounds__(128 * W) void fc1_gate_up(uint16_t *gate_out, uint16_t *up_out, int m, int n, int k,
                                                       const __grid_constant__ CUtensorMap xm,
                                                       const __grid_constant__ CUtensorMap gm,
                                                       const __grid_constant__ CUtensorMap um) {
  constexpr int ROWS = 64 * W, SS = (ROWS + NC) * 64, S = stages(NC, W);   // SS: uint16 per stage
  static_assert(S >= 3, "three stages are the least the pipeline below can run on");
  const int tiles = (n + NC - 1) / NC;
  const bool second = int(blockIdx.x) >= tiles;
  const int col = (int(blockIdx.x) - (second ? tiles : 0)) * NC, blocks = k / 64, wg = threadIdx.x / 128;
  const CUtensorMap *wm = second ? &um : &gm;
  uint16_t *out = second ? up_out : gate_out;
  extern __shared__ __align__(1024) unsigned char storage[];
  auto *sm = reinterpret_cast<uint16_t *>(storage);
  __shared__ uint64_t bars[S];
  if (threadIdx.x < S) barrier_init(bars + threadIdx.x);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  auto stage = [&](int b) {
    if (!threadIdx.x) {
      uint16_t *base = sm + b % S * SS;
      barrier_expect(bars + b % S, SS * 2);
      tma2(base, &xm, bars + b % S, b * 64, 0);
      tma2(base + ROWS * 64, wm, bars + b % S, b * 64, col);
    }
  };
  // Buffer b % S holds block b. Block b + S - 2 goes into the buffer block b - 2 used: wait_group 1 at the end of
  // iteration b - 1 has retired that block's WGMMA groups, and the __syncthreads after it covers every warpgroup.
  for (int b = 0; b < S - 2 && b < blocks; ++b) stage(b);
  float d[NC / 2];
#pragma unroll
  for (int j = 0; j < NC / 2; ++j) d[j] = 0;
  fence_acc(d);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  for (int b = 0; b < blocks; ++b) {
    if (b + S - 2 < blocks) stage(b + S - 2);
    barrier_wait(bars + b % S, b / S & 1);
    __syncthreads();
    uint16_t *a = sm + b % S * SS + wg * 4096, *w = sm + b % S * SS + ROWS * 64;
#pragma unroll
    for (int ki = 0; ki < 64; ki += 16) mma<NC>(d, descriptor(a + ki), descriptor(w + ki), b != 0 || ki != 0);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // Always "at most one group pending" here, and the last group is retired after the loop. With the last
    // iteration waiting for zero inside the loop instead, ptxas put a WARPGROUP.DEPBAR after every WGMMA in some
    // builds (the four atoms of a block then run one at a time: 34.0 us per weight at M = 219).
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    __syncthreads();
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_acc(d);
  // PTX accumulator layout: a lane owns two token rows (eight apart) of its warp's sixteen-row stripe, and two
  // channels in each group of eight.
  const int lane = threadIdx.x % 32, warp = threadIdx.x % 128 / 32;
#pragma unroll
  for (int j = 0; j < NC / 2; ++j) {
    const int row = wg * 64 + warp * 16 + lane / 4 + (j % 4 / 2) * 8;
    const int nc = col + (j / 4) * 8 + (lane % 4) * 2 + j % 2;
    if (row < m && nc < n) out[int64_t(row) * n + nc] = __bfloat16_as_ushort(__float2bfloat16_rn(d[j]));
  }
}

CUtensorMap rows_of_64(const at::Tensor &t, int rows) {
  CUtensorMap map;
  uint64_t dims[2] = {uint64_t(t.size(1)), uint64_t(t.size(0))}, strides[1] = {uint64_t(t.size(1)) * 2};
  uint32_t box[2] = {64, uint32_t(rows)}, element[2] = {1, 1};
  const auto status = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, t.data_ptr(), dims, strides, box, element,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(status == CUDA_SUCCESS, "TMA descriptor rejected layout: ", int(status));
  return map;
}

template <int NC, int W>
void launch(const at::Tensor &x, const at::Tensor &gate, const at::Tensor &up, at::Tensor &gate_out,
            at::Tensor &up_out) {
  const int m = x.size(0), n = gate.size(0), k = x.size(1);
  const CUtensorMap xm = rows_of_64(x, 64 * W), gm = rows_of_64(gate, NC), um = rows_of_64(up, NC);
  constexpr int BYTES = stages(NC, W) * stage_bytes(NC, W);
  auto kernel = fc1_gate_up<NC, W>;
  // Once per kernel and process: the attribute is a driver call, and an eager prefill launches this per layer.
  static const cudaError_t attribute =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);
  C10_CUDA_CHECK(attribute);
  kernel<<<2 * ((n + NC - 1) / NC), 128 * W, BYTES, at::cuda::getCurrentCUDAStream()>>>(
      static_cast<uint16_t *>(gate_out.data_ptr()), static_cast<uint16_t *>(up_out.data_ptr()), m, n, k, xm, gm, um);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

void fc1_gate_up_cuda(const at::Tensor &x, const at::Tensor &gate, const at::Tensor &up, at::Tensor gate_out,
                      at::Tensor up_out, int64_t channels) {
  for (const at::Tensor *t : std::initializer_list<const at::Tensor *>{&x, &gate, &up, &gate_out, &up_out})
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->dim() == 2 && t->is_contiguous() &&
                    t->get_device() == x.get_device(),
                "fc1_gate_up: contiguous 2-D BF16 CUDA tensors on one device required");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 256 && x.size(1) >= 64 && x.size(1) % 64 == 0,
              "fc1_gate_up: 1..256 token rows and K a positive multiple of 64 required");
  TORCH_CHECK(gate.size(1) == x.size(1) && up.size(0) == gate.size(0) && up.size(1) == gate.size(1) &&
                  gate.size(0) >= 1,
              "fc1_gate_up: gate and up must both be [N][K]");
  for (at::Tensor *t : {&gate_out, &up_out})
    TORCH_CHECK(t->size(0) == x.size(0) && t->size(1) == gate.size(0), "fc1_gate_up: outputs must be [M][N]");
  const c10::cuda::CUDAGuard guard(x.device());
  // PyTorch's device guard can defer context activation, while driver-side TMA encoding requires one.
  CUcontext context;
  TORCH_CHECK(cuCtxGetCurrent(&context) == CUDA_SUCCESS);
  if (!context) C10_CUDA_CHECK(cudaSetDevice(x.get_device()));
  const int groups = (x.size(0) + 63) / 64;
#define RUN(NC)                                                                                                     \
  if (channels == NC) {                                                                                             \
    switch (groups) {                                                                                               \
    case 1: launch<NC, 1>(x, gate, up, gate_out, up_out); return;                                                   \
    case 2: launch<NC, 2>(x, gate, up, gate_out, up_out); return;                                                   \
    case 3: launch<NC, 3>(x, gate, up, gate_out, up_out); return;                                                   \
    default: launch<NC, 4>(x, gate, up, gate_out, up_out); return;                                                  \
    }                                                                                                               \
  }
  RUN(40)
  RUN(72)
  RUN(104)
  RUN(136)
#undef RUN
  TORCH_CHECK(false, "fc1_gate_up: no kernel for ", channels, " weight channels per CTA");
}
