#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/no_op.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace autograd {
// A single-output transform saves only the original logical shape and
// inverse map. No base tensor needs to be retained for backward.
class LayoutView final : public Function {
 public:
  enum class Kind { kPermute, kExpand, kContiguous };
  using Tensors = std::vector<std::shared_ptr<Tensor>>;

  LayoutView(Kind kind, std::vector<int64_t> args)
      : Function(kind == Kind::kPermute  ? "PermuteFunction"
                 : kind == Kind::kExpand ? "ExpandFunction"
                                         : "ContiguousFunction"),
        kind_(kind),
        args_(std::move(args)) {}

  Tensors Forward(const Tensors &inputs) override {
    const auto &x = inputs.at(0);
    if (kind_ == Kind::kPermute) {
      auto result = x->Alias(x->layout_.Permute(args_));
      inverse_.resize(args_.size());
      for (size_t i = 0; i < args_.size(); ++i)
        inverse_[x->layout_.Dim(args_[i])] = i;
      return {result};
    }
    if (kind_ == Kind::kExpand) {
      inverse_ = x->Dims();
      return {x->Alias(x->layout_.Expand(args_))};
    }
    auto packed =
        std::make_shared<Tensor>(x->Dims(), x->Dtype(), x->GetDevice());
    packed->CopyFrom(x);
    packed->set_sequence_parallel(x->sequence_parallel());
    packed->set_is_expert_parallel(x->is_expert_parallel());
    return {packed};
  }

  Tensors Backward(const Tensors &outputs) override {
    auto grad = outputs.at(0);
    if (kind_ == Kind::kPermute) return {grad->Permute(inverse_)};
    if (kind_ == Kind::kContiguous) return {grad};
    if (!grad->NumElements()) {
      auto zero =
          std::make_shared<Tensor>(inverse_, grad->Dtype(), grad->GetDevice());
      zero->Fill(0.0f);
      return {zero};
    }
    const auto dtype = grad->Dtype();
    const auto extra = args_.size() - inverse_.size();
    for (size_t i = args_.size(); i-- > 0;) {
      if ((i < extra || inverse_[i - extra] == 1) && grad->Dims()[i] != 1) {
        // Promote only when a broadcast dimension is actually reduced.
        // Keep all axes in FP32 until the last reduction.
        if (grad->Dtype() == DataType::kBFLOAT16 ||
            grad->Dtype() == DataType::kFLOAT16)
          grad = std::make_shared<Tensor>(grad->To(DataType::kFLOAT32));
        grad = grad->Sum(i, true);
      }
    }
    if (grad->Dtype() != dtype)
      grad = std::make_shared<Tensor>(grad->To(dtype));
    return {grad->Reshape(inverse_)};
  }

 private:
  Kind kind_;
  std::vector<int64_t> args_;
  std::vector<int64_t> inverse_;
};
}  // namespace autograd

std::shared_ptr<Tensor> Tensor::Contiguous() {
  if (IsContiguous()) return shared_from_this();
  return std::make_shared<autograd::LayoutView>(
             autograd::LayoutView::Kind::kContiguous, std::vector<int64_t>{})
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Reshape(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::NoOp>(dims, true)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Permute(const std::vector<int64_t> &order) {
  return std::make_shared<autograd::LayoutView>(
             autograd::LayoutView::Kind::kPermute, order)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Expand(const std::vector<int64_t> &dims) {
  return std::make_shared<autograd::LayoutView>(
             autograd::LayoutView::Kind::kExpand, dims)
      ->Apply({shared_from_this()})[0];
}

std::shared_ptr<Tensor> Tensor::Narrow(int64_t dim, int64_t start,
                                       int64_t length) {
  const auto size = Dims()[layout_.Dim(dim)];
  if (start < 0) start += size;
  CHECK_GE(start, 0);
  CHECK_GE(length, 0);
  CHECK_LE(length, size - start);
  return Slice(dim, start, start + length);
}

std::vector<std::shared_ptr<Tensor>> Tensor::Split(
    const std::vector<int64_t> &sizes, int dim) {
  return std::make_shared<autograd::Split>(sizes, dim)
      ->Apply({shared_from_this()});
}

std::vector<std::shared_ptr<Tensor>> Tensor::Chunk(int64_t chunks, int dim) {
  CHECK_GT(chunks, 0);
  const auto length = Dims()[layout_.Dim(dim)];
  if (!length) return Split(std::vector<int64_t>(chunks, 0), dim);
  const auto width = 1 + (length - 1) / chunks;
  std::vector<int64_t> sizes(1 + (length - 1) / width, width);
  sizes.back() = length - (sizes.size() - 1) * width;
  return Split(sizes, dim);
}
}  // namespace infini_train
