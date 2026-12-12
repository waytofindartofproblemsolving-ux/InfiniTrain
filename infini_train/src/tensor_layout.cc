#include "infini_train/include/tensor_layout.h"

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"

namespace infini_train {
namespace {
int64_t Product(int64_t a, int64_t b) {
  CHECK_GE(a, 0);
  CHECK_GE(b, 0);
  CHECK(a == 0 || b <= std::numeric_limits<int64_t>::max() / a)
      << "Tensor layout overflow";
  return a * b;
}

int64_t AddOffset(int64_t base, int64_t delta) {
  CHECK_LE(delta, std::numeric_limits<int64_t>::max() - base)
      << "Tensor offset overflow";
  return base + delta;
}

int64_t SliceBound(int64_t idx, int64_t length) {
  return std::clamp(idx < 0 ? idx + length : idx, int64_t{0}, length);
}
}  // namespace

TensorLayout::TensorLayout(Shape shape, int64_t start)
    : sizes(std::move(shape)), strides(sizes.size()), offset(start), numel(1) {
  CHECK_GE(offset, 0);
  int64_t stride = 1;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
    strides[i] = stride;
    numel = Product(numel, sizes[i]);
    stride = Product(stride, std::max<int64_t>(sizes[i], 1));
  }
}

int64_t TensorLayout::Dim(int64_t dim) const {
  if (dim < 0) dim += static_cast<int64_t>(sizes.size());
  CHECK_GE(dim, 0);
  CHECK_LT(dim, sizes.size());
  return dim;
}

bool TensorLayout::IsContiguous() const {
  if (!numel) return true;
  int64_t expected = 1;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
    if (sizes[i] > 1 && strides[i] != expected) return false;
    expected *= sizes[i];
  }
  return true;
}

void TensorLayout::CheckBroadcastTo(const Shape &source, const Shape &target) {
  CHECK_LE(source.size(), target.size()) << "Invalid broadcast rank";
  const auto offset = target.size() - source.size();
  for (size_t i = 0; i < source.size(); ++i) {
    CHECK(source[i] == 1 || source[i] == target[offset + i])
        << "Incompatible broadcast dimensions";
  }
}

bool TensorLayout::HasBroadcast() const {
  if (!numel) return false;
  for (size_t i = 0; i < sizes.size(); ++i) {
    if (sizes[i] > 1 && strides[i] == 0) return true;
  }
  return false;
}

int64_t TensorLayout::Span() const {
  if (!numel) return 0;
  int64_t span = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    span = AddOffset(span, Product(sizes[i] - 1, strides[i]));
  }
  return span;
}

int64_t TensorLayout::OffsetAt(int64_t linear) const {
  int64_t result = 0;
  for (int i = static_cast<int>(sizes.size()) - 1; i >= 0; --i) {
    result += linear % sizes[i] * strides[i];
    linear /= sizes[i];
  }
  return result;
}

std::optional<TensorLayout> TensorLayout::View(Shape shape) const {
  auto [layout, copy] = Reshape(std::move(shape));
  if (copy) return std::nullopt;
  return layout;
}

std::pair<TensorLayout, bool> TensorLayout::Reshape(Shape shape) const {
  int infer = -1;
  int64_t known = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] == -1) {
      CHECK_EQ(infer, -1) << "Only one inferred dimension is allowed";
      infer = i;
    } else {
      known = Product(known, shape[i]);
    }
  }
  if (infer >= 0) {
    CHECK_GT(known, 0) << "Ambiguous empty view";
    shape[infer] = numel / known;
  }
  if (shape == sizes) return {*this, false};
  TensorLayout result(std::move(shape), offset);
  CHECK_EQ(result.numel, numel) << "Invalid view size";
  if (IsContiguous()) return {std::move(result), false};

  // Factor each contiguous run independently, working from the innermost
  // axis. Splitting a run is legal, crossing a gap or permutation is not.
  int dst = static_cast<int>(result.sizes.size()) - 1;
  for (int src = static_cast<int>(sizes.size()) - 1; src >= 0;) {
    if (sizes[src] == 1) {
      --src;
      continue;
    }
    const auto unit = strides[src];
    int64_t run = sizes[src--];
    while (src >= 0 &&
           (sizes[src] == 1 || strides[src] == Product(run, unit))) {
      run *= sizes[src--];
    }
    int64_t consumed = 1;
    while (dst >= 0 && (consumed < run || result.sizes[dst] == 1)) {
      result.strides[dst] = Product(consumed, unit);
      consumed *= result.sizes[dst--];
    }
    if (consumed != run) return {TensorLayout(std::move(result.sizes)), true};
  }
  if (dst >= 0) return {TensorLayout(std::move(result.sizes)), true};
  return {std::move(result), false};
}

TensorLayout TensorLayout::Slice(const Shape &starts, const Shape &ends,
                                 const Shape &steps) const {
  CHECK_EQ(starts.size(), sizes.size());
  CHECK_EQ(ends.size(), sizes.size());
  CHECK_EQ(steps.size(), sizes.size());
  auto result = *this;
  result.numel = 1;
  for (size_t i = 0; i < sizes.size(); ++i) {
    CHECK_GT(steps[i], 0) << "Slice step must be positive";
    const auto start = SliceBound(starts[i], sizes[i]);
    const auto end = SliceBound(ends[i], sizes[i]);
    result.sizes[i] = end <= start ? 0 : 1 + (end - start - 1) / steps[i];
    result.numel = Product(result.numel, result.sizes[i]);
    result.offset = AddOffset(result.offset, Product(start, strides[i]));
    result.strides[i] = Product(strides[i], steps[i]);
  }
  return result;
}

TensorLayout TensorLayout::Narrow(int64_t dim, int64_t start,
                                  int64_t length) const {
  dim = Dim(dim);
  CHECK_GE(start, 0);
  CHECK_GE(length, 0);
  CHECK_LE(length, sizes[dim] - start);
  auto result = *this;
  result.offset = AddOffset(offset, Product(start, strides[dim]));
  result.sizes[dim] = length;
  if (sizes[dim]) result.numel = numel / sizes[dim] * length;
  return result;
}

TensorLayout TensorLayout::Permute(const Shape &order) const {
  CHECK_EQ(sizes.size(), order.size());
  auto result = *this;
  std::vector<bool> seen(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    const auto axis = Dim(order[i]);
    CHECK(!seen[axis]) << "Duplicate permutation axis";
    seen[axis] = true;
    result.sizes[i] = sizes[axis];
    result.strides[i] = strides[axis];
  }
  return result;
}

TensorLayout TensorLayout::Expand(Shape shape) const {
  CHECK_GE(shape.size(), sizes.size());
  const auto extra = shape.size() - sizes.size();
  for (size_t i = extra; i < shape.size(); ++i) {
    const auto source = sizes[i - extra];
    if (shape[i] == -1) shape[i] = source;
    CHECK(source == 1 || source == shape[i]) << "Incompatible expand size";
  }
  TensorLayout result(std::move(shape), offset);
  for (size_t i = 0; i < result.sizes.size(); ++i) {
    result.strides[i] = i >= extra && result.sizes[i] == sizes[i - extra]
                            ? strides[i - extra]
                            : 0;
  }
  return result;
}
}  // namespace infini_train
