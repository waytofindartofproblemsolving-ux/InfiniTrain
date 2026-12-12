#pragma once

#include <stddef.h>
#include <stdint.h>

#include <type_traits>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::kernels::cuda {

// Passed by value in kernel parameter memory. Dimensions are stored innermost
// first. A rank of zero represents the identity mapping.
struct StridedIndex {
  int rank = 0;
  int64_t sizes[kMaxStridedDims]{};
  int64_t strides[kMaxStridedDims]{};
};

// Preserve the dense specialization without copying metadata into the launch.
struct DenseIndex {};

__device__ __forceinline__ int64_t StridedOffset(int64_t linear, DenseIndex) {
  return linear;
}

// Align the tensor to the iteration shape, representing broadcast dimensions
// with stride zero. Collapse adjacent dimensions that form one affine run.
inline StridedIndex MakeStridedIndex(const Tensor &tensor,
                                     const std::vector<int64_t> &shape) {
  StridedIndex index;
  const auto &dims = tensor.Dims();
  CHECK_LE(dims.size(), shape.size());
  if (tensor.IsContiguous() && dims == shape) {
    return index;
  }

  const auto padding = shape.size() - dims.size();
  for (size_t i = shape.size(); i-- > 0;) {
    const auto size = shape[i];
    const auto dim = i < padding ? 1 : dims[i - padding];
    CHECK(dim == size || dim == 1) << "Incompatible broadcast dimensions";
    if (size <= 1) {
      continue;
    }
    const auto stride = dim == 1 ? 0 : tensor.Strides()[i - padding];
    const auto inner = index.rank - 1;
    if (inner >= 0 && stride == index.sizes[inner] * index.strides[inner]) {
      index.sizes[inner] *= size;
    } else {
      CHECK_LT(index.rank, kMaxStridedDims);
      index.sizes[index.rank] = size;
      index.strides[index.rank++] = stride;
    }
  }
  return index;
}

inline StridedIndex MakeStridedIndex(const Tensor &tensor) {
  return MakeStridedIndex(tensor, tensor.Dims());
}

// DataPtr already includes the storage offset. Return an element offset
// relative to that pointer, regardless of the element type.
__device__ __forceinline__ int64_t StridedOffset(int64_t linear,
                                                 const StridedIndex &index) {
  if (index.rank == 0) {
    return linear;
  }
  int64_t offset = 0;
  for (int i = 0; i < index.rank - 1; ++i) {
    offset += (linear % index.sizes[i]) * index.strides[i];
    linear /= index.sizes[i];
  }
  return offset + linear * index.strides[index.rank - 1];
}

template <typename T, typename Index>
struct IndexedInput {
  const T *data;
  Index layout;

  __device__ __forceinline__ T operator[](int64_t i) const {
    return data[StridedOffset(i, layout)];
  }
};

template <typename T, typename Index>
inline IndexedInput<T, Index> MakeIndexedInput(const Tensor &input) {
  const auto *data = static_cast<const T *>(input.DataPtr());
  if constexpr (std::is_same_v<Index, DenseIndex>) {
    return {data, {}};
  } else {
    return {data, MakeStridedIndex(input)};
  }
}

}  // namespace infini_train::kernels::cuda
