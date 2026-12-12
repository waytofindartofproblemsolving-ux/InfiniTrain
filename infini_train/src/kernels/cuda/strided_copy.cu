#include <stdint.h>

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"
#include "infini_train/src/kernels/cuda/common/strided_index.cuh"

namespace infini_train::kernels::cuda {
template <class T>
__global__ void CopyStridedKernel(T *dst, const T *src, StridedIndex out,
                                  StridedIndex in, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[StridedOffset(i, out)] = src[StridedOffset(i, in)];
}

void CopyStrided(Tensor *dst, const Tensor *src) {
  const auto device = dst->GetDevice();
  const auto stream =
      static_cast<core::cuda::CudaStream *>(
          core::GetDeviceGuardImpl(device.type())->GetStream(device))
          ->cuda_stream();
  const auto count = src->NumElements();
  auto launch = [&]<class T>() {
    CopyStridedKernel<<<(count + 255) / 256, 256, 0, stream>>>(
        static_cast<T *>(dst->DataPtr()),
        static_cast<const T *>(src->DataPtr()), MakeStridedIndex(*dst),
        MakeStridedIndex(*src), count);
  };
  switch (src->SizeInBytes() / count) {
    case 1:
      launch.template operator()<uint8_t>();
      break;
    case 2:
      launch.template operator()<uint16_t>();
      break;
    case 4:
      launch.template operator()<uint32_t>();
      break;
    case 8:
      launch.template operator()<uint64_t>();
      break;
  }
}
}  // namespace infini_train::kernels::cuda
REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, CopyStrided,
                infini_train::kernels::cuda::CopyStrided)
