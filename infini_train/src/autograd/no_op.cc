#include "infini_train/include/autograd/no_op.h"

#include <ostream>
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train::autograd {
std::vector<std::shared_ptr<Tensor>> NoOp::Forward(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors) {
  CHECK_EQ(input_tensors.size(), 1);
  const auto &input = input_tensors[0];

  auto [layout, copy] = input->layout_.Reshape(output_dims_);
  CHECK(!copy || allow_copy_)
      << "View is incompatible with input strides. Use Reshape for a copy.";
  if (!copy) return {input->Alias(std::move(layout))};
  auto result = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                         input->GetDevice());
  result->CopyFrom(input);
  result->layout_ = std::move(layout);
  result->set_sequence_parallel(input->sequence_parallel());
  result->set_is_expert_parallel(input->is_expert_parallel());
  return {result};
}

void NoOp::SetupContext(
    const std::vector<std::shared_ptr<Tensor>> &input_tensors,
    const std::vector<std::shared_ptr<Tensor>> &output_tensors) {
  const auto &input = input_tensors[0];
  input_dims_ = input->Dims();
}

std::vector<std::shared_ptr<Tensor>> NoOp::Backward(
    const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
  CHECK_EQ(grad_outputs.size(), 1);
  const auto &grad_output = grad_outputs[0];

  return {grad_output->Reshape(input_dims_)};
}
}  // namespace infini_train::autograd
