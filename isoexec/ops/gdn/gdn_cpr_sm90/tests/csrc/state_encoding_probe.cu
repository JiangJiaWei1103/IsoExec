#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "state_encoding.cuh"

void gdn_cpr_decode(const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
                    const at::Tensor &, const at::Tensor &, const at::Tensor &, at::Tensor, const at::Tensor &,
                    const at::Tensor &, at::Tensor, double, int64_t,
                    const c10::optional<at::Tensor> &, const c10::optional<at::Tensor> &);

__global__ void all_words(unsigned long long *errors) {
  unsigned long long bad_raw=0,bad_operand=0,bad_pair=0;
  const uint64_t step=uint64_t(gridDim.x)*blockDim.x;
  for (uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<(uint64_t(1)<<32);i+=step) {
    const uint32_t bits=uint32_t(i), other=~bits;
    const uint16_t upper=gdn_cpr::encoded_state_hi(bits), second=gdn_cpr::encoded_state_hi(other);
    const int inverse=gdn_cpr::state_inverse_bit(bits), inverse2=gdn_cpr::state_inverse_bit(other);
    bad_raw += gdn_cpr::state_raw_bits(upper,uint16_t(bits),inverse)!=bits;
    const uint32_t image=uint32_t(upper)|(uint32_t(second)<<16);
    const uint32_t actual=gdn_cpr::state_operand_pair(image);
    const uint32_t expected=uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(bits))))|
         (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(__uint_as_float(other))))<<16);
    bad_operand += actual!=expected;
    const uint32_t raw=image-uint32_t(inverse)-(uint32_t(inverse2)<<16);
    bad_pair += raw != ((bits>>16)|(other&0xffff0000u));
  }
  if(bad_raw) atomicAdd(errors,bad_raw);
  if(bad_operand) atomicAdd(errors+1,bad_operand);
  if(bad_pair) atomicAdd(errors+2,bad_pair);
}

at::Tensor check_encoding() {
  auto out=at::zeros({3},at::TensorOptions().dtype(at::kLong).device(at::kCUDA));
  all_words<<<4096,256,0,at::cuda::getCurrentCUDAStream()>>>(reinterpret_cast<unsigned long long *>(out.data_ptr<int64_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("check_encoding",&check_encoding);
  m.def("decode_before",&gdn_cpr_decode);
}
