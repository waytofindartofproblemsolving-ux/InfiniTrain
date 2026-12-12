#include "infini_train/include/autograd/transform.h"

#include <stddef.h>

#include <algorithm>
#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> Tril::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Tril::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TrilBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuForward"}, input, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Triu::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "TriuBackward"}, grad_output, diagonal_)};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto layout = input->layout_;
  const auto first = layout.Dim(dim0_);
  const auto second = layout.Dim(dim1_);
  std::swap(layout.sizes[first], layout.sizes[second]);
  std::swap(layout.strides[first], layout.strides[second]);
  return {input->Alias(std::move(layout))};
}

std::vector<std::shared_ptr<Tensor>> Transpose::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  return Forward(grad_outputs);
}

std::vector<std::shared_ptr<Tensor>> Mask::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  auto mask = std::move(mask_);
  ctx_.SaveForBackward({mask});
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskForward"}, input, mask, value_)};
}

std::vector<std::shared_ptr<Tensor>> Mask::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "MaskBackward"}, grad_output, ctx_.GetSavedTensors().at(0))};
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto device = input->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveForward"}, input, repeat_, dim_)};
}

void RepeatInterleave::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> RepeatInterleave::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "RepeatInterleaveBackward"}, grad_output, input_dims_, dim_)};
}

std::vector<std::shared_ptr<Tensor>> Split::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  dim_ = input->layout_.Dim(dim_);
  const auto length = input->Dims()[dim_];
  if (sizes_.empty()) {
    CHECK_GT(split_size_, 0) << "Invalid split size";
    for (int64_t left = length; left > 0; left -= split_size_)
      sizes_.push_back(std::min(left, split_size_));
    if (!length) sizes_.push_back(0);
  }
  int64_t start = 0;
  std::vector<std::shared_ptr<Tensor>> outputs;
  for (auto width : sizes_) {
    outputs.push_back(input->Alias(input->layout_.Narrow(dim_, start, width)));
    start += width;
  }
  CHECK_EQ(start, length) << "Split sizes must sum to input size";
  return outputs;
}

void Split::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Split::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), sizes_.size());
  const auto first = std::find_if(grad_outputs.begin(), grad_outputs.end(),
                                  [](const auto &g) { return g != nullptr; });
  CHECK(first != grad_outputs.end());
  // Backward GEMMs can produce FP32 alongside BF16 gradients. Normalize
  // before interpreting the inputs as equal-width elements in the merge.
  const auto device = (*first)->GetDevice();
  auto dtype = (*first)->Dtype();
  for (const auto &grad : grad_outputs) {
    if (grad && grad->Dtype() != dtype)
      dtype = PromoteDataTypes(dtype, grad->Dtype());
  }
  auto gradients = grad_outputs;
  for (size_t i = 0; i < gradients.size(); ++i) {
    auto &grad = gradients[i];
    if (!grad) continue;
    auto shape = input_dims_;
    shape[dim_] = sizes_[i];
    CHECK_EQ(grad->GetDevice(), device);
    CHECK(grad->Dims() == shape);
    if (grad->Dtype() != dtype)
      grad = std::make_shared<Tensor>(grad->To(dtype));
  }
  auto result = std::make_shared<Tensor>(input_dims_, dtype, device);
  if (!result->NumElements()) return {result};
  auto &dispatcher = Dispatcher::Instance();
  const Dispatcher::KeyT key{result->GetDevice().type(), "MergeSplitGrad"};
  if (dispatcher.HasKernel(key) &&
      dispatcher.Call<bool>(key, result.get(), gradients, sizes_, dim_))
    return {result};
  int64_t start = 0;
  for (size_t i = 0; i < sizes_.size(); ++i) {
    auto view = result->Narrow(dim_, start, sizes_[i]);
    if (gradients[i])
      view->CopyFrom(gradients[i]);
    else
      view->Fill(0.0f);
    start += sizes_[i];
  }
  return {result};
}

std::vector<std::shared_ptr<Tensor>> Stack::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  return {Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
      {device, "StackForward"}, input_tensors, dim_)};
}

void Stack::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> Stack::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  return {Dispatcher::Instance().Call<std::vector<std::shared_ptr<Tensor>>>(
      {device, "StackBackward"}, input_dims_, dim_, grad_output)};
}

std::vector<std::shared_ptr<Tensor>> Concat::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_GE(input_tensors.size(), 2);
  const auto device = input_tensors[0]->GetDevice().type();

  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatForward"});
  return {kernel.Call<std::shared_ptr<Tensor>>(input_tensors, dim_)};
}

void Concat::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &) {
  for (auto input : input_tensors) {
    input_dims_list_.push_back(input->Dims());
  }
}

std::vector<std::shared_ptr<Tensor>> Concat::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad_output = grad_outputs[0];

  auto device = grad_output->GetDevice().type();
  auto kernel = Dispatcher::Instance().GetKernel({device, "ConcatBackward"});
  return kernel.Call<std::vector<std::shared_ptr<Tensor>>>(
      grad_output, input_dims_list_, dim_);
}

std::vector<std::shared_ptr<Tensor>> Slice::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  return {input->Alias(input->layout_.Slice(starts_, ends_, steps_))};
}

void Slice::SetupContext(const std::vector<std::shared_ptr<Tensor>> &inputs,
                         const std::vector<std::shared_ptr<Tensor>> &) {
  input_dims_ = inputs.at(0)->Dims();
}

std::vector<std::shared_ptr<Tensor>> Slice::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  const auto &grad = grad_outputs.at(0);
  auto input =
      std::make_shared<Tensor>(input_dims_, grad->Dtype(), grad->GetDevice());
  auto target = input->Alias(input->layout_.Slice(starts_, ends_, steps_));
  if (target->NumElements() != input->NumElements()) input->Fill(0.0f);
  target->CopyFrom(grad);
  return {input};
}
}  // namespace infini_train::autograd
