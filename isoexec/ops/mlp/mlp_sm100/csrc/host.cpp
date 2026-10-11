// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <tuple>

namespace mlp_sm100 {

void launch_silu_mul(const __nv_bfloat16 *g, const __nv_bfloat16 *u, __nv_bfloat16 *out, int64_t n,
                     int64_t width, cudaStream_t stream);

using at::Tensor;

Tensor silu_mul(const Tensor &g, const Tensor &u) {
  TORCH_CHECK(g.is_cuda() && u.is_cuda(), "mlp_sm100.silu_mul: g and u must be CUDA tensors");
  TORCH_CHECK(g.scalar_type() == at::kBFloat16 && u.scalar_type() == at::kBFloat16,
              "mlp_sm100.silu_mul: g and u must be bfloat16 (HELD_DTYPE), got ", g.dtype(), "/", u.dtype());
  TORCH_CHECK(g.sizes() == u.sizes(), "mlp_sm100.silu_mul: g and u must have the same shape, got ",
              g.sizes(), " vs ", u.sizes());
  const c10::cuda::CUDAGuard guard(g.device());
  Tensor gc = g.contiguous();
  Tensor uc = u.contiguous();
  Tensor out = at::empty_like(gc);
  int64_t n = gc.numel();
  auto stream = at::cuda::getCurrentCUDAStream();
  int64_t width = gc.dim() ? gc.size(-1) : n;
  launch_silu_mul(reinterpret_cast<const __nv_bfloat16 *>(gc.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16 *>(uc.data_ptr()),
                  reinterpret_cast<__nv_bfloat16 *>(out.data_ptr()), n, width, stream.stream());
  return out;
}

} // namespace mlp_sm100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  using namespace mlp_sm100;
  m.attr("RECIPE_VERSION") = 1;
  m.def("silu_mul", &silu_mul, py::arg("g"), py::arg("u"));
}
