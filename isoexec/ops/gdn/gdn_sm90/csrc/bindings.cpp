// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

void gdn_sm90_prep(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                   const at::Tensor &, at::Tensor, at::Tensor, double);
void gdn_sm90_recur(const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, at::Tensor,
                    const at::Tensor &, const at::Tensor &, const at::Tensor &, int64_t, int64_t, int64_t);
void gdn_sm90_decode(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                     const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, const at::Tensor &,
                     const at::Tensor &, at::Tensor, double, int64_t);

void gdn_sm90_regroup_v(const at::Tensor &, at::Tensor, int64_t);
void gdn_sm90_scatter_out(const at::Tensor &, at::Tensor, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prep", &gdn_sm90_prep);
  m.def("recur", &gdn_sm90_recur);
  m.def("decode", &gdn_sm90_decode);
  m.def("regroup_v", &gdn_sm90_regroup_v);
  m.def("scatter_out", &gdn_sm90_scatter_out);
}
