#include <cstddef>
#include <memory>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_dispatch.h"
#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {

template <typename T, typename Index>
__global__ void FillKernel(T *data, T value, size_t size, Index layout) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[StridedOffset(idx, layout)] = value;
  }
}

// TODO(dcj): refactor Fill kernel with elementwise template
void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
  const size_t num_tokens = tensor->NumElements();
  if (!num_tokens) {
    return;
  }
  const int threads_per_block = 256;
  const int num_blocks =
      (num_tokens + threads_per_block - 1) / threads_per_block;
  auto device = tensor->GetDevice();
  const auto &cuda_stream =
      dynamic_cast<infini_train::core::cuda::CudaStream *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetStream(device))
          ->cuda_stream();

  core::cuda::DispatchCudaFunc<INFINI_ALL_NUMERIC_TYPES>(
      tensor->Dtype(),
      [=]<typename T>() {
        const T casted_value = scalar.to<T>();
        auto *data = static_cast<T *>(tensor->DataPtr());
        if (tensor->IsContiguous()) {
          FillKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              data, casted_value, num_tokens, DenseIndex{});
        } else {
          FillKernel<<<num_blocks, threads_per_block, 0, cuda_stream>>>(
              data, casted_value, num_tokens, MakeStridedIndex(*tensor));
        }
      },
      "CUDA Fill");
}
}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_FILL_KERNEL(kernel_name)                     \
  REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, \
                          kernel_name,                             \
                          infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_FILL_KERNEL(Fill)

#undef REGISTER_CUDA_FILL_KERNEL
