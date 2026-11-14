// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

void gdn_cpr_prefill(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                     const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                     const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &,
                     const c10::optional<at::Tensor> &, at::Tensor, double, int64_t, int64_t,
                     const std::vector<at::Tensor> &, int64_t, int64_t,
                     const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &);
void gdn_cpr_decode(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                    const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, const at::Tensor &,
                    const at::Tensor &, at::Tensor, double, int64_t,
                    const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &);
void gdn_cpr_decode_late(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                         const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, const at::Tensor &,
                         const at::Tensor &, at::Tensor, double, int64_t,
                         const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &);
void gdn_cpr_decode_ordered(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                            const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, const at::Tensor &,
                            const at::Tensor &, at::Tensor, double,
                            const at::Tensor &, const at::Tensor &, const at::Tensor &);
std::map<std::string, int64_t> gdn_cpr_record_layout();
std::vector<at::Tensor> gdn_cpr_state_sh(const at::Tensor &);
std::tuple<at::Tensor, at::Tensor> gdn_cpr_bwd_qk_finish(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                                         const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                                         const at::Tensor &);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill", &gdn_cpr_prefill);
  m.def("decode", &gdn_cpr_decode);
  m.def("decode_late", &gdn_cpr_decode_late);
  m.def("decode_ordered", &gdn_cpr_decode_ordered);   // decode with the caller's grid order (lane -> sequence)
  m.def("state_sh", &gdn_cpr_state_sh);
  m.def("record_layout", &gdn_cpr_record_layout);   // byte offsets inside one (slot, head) state record
  m.def("bwd_qk_finish", &gdn_cpr_bwd_qk_finish);   // trainer backward epilogue (integration.py)
}
