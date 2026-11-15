// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

void fc1_gate_up_cuda(const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, at::Tensor, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("fc1_gate_up", &fc1_gate_up_cuda); }
