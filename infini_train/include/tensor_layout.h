#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace infini_train {

// Limit for passing a fixed-size index descriptor to strided kernels.
// Higher ranks still support views and the generic logical copy path.
inline constexpr int kMaxStridedDims = 16;

// All quantities are in elements. Only Tensor may bind a layout to storage.
struct TensorLayout {
  using Shape = std::vector<int64_t>;

  TensorLayout() = default;
  explicit TensorLayout(Shape shape, int64_t offset = 0);
  int64_t Dim(int64_t dim) const;
  bool IsContiguous() const;
  bool HasBroadcast() const;
  static void CheckBroadcastTo(const Shape &source, const Shape &target);
  int64_t Span() const;
  int64_t OffsetAt(int64_t linear) const;

  // Resolve -1 and strides in one pass. The flag requests a logical copy.
  std::pair<TensorLayout, bool> Reshape(Shape shape) const;
  std::optional<TensorLayout> View(Shape shape) const;
  TensorLayout Slice(const Shape &starts, const Shape &ends,
                     const Shape &steps) const;
  TensorLayout Narrow(int64_t dim, int64_t start, int64_t length) const;
  TensorLayout Permute(const Shape &order) const;
  TensorLayout Expand(Shape shape) const;

  Shape sizes;
  Shape strides;
  int64_t offset = 0;
  int64_t numel = 0;
};

}  // namespace infini_train
