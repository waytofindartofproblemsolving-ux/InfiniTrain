#include <cstdint>
#include <memory>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/cuda/common/gemm.cuh"

namespace infini_train::kernels::cuda {
namespace {

void CheckBatchDims(const std::vector<int64_t> &lhs,
                    const std::vector<int64_t> &rhs) {
  CHECK_GE(lhs.size(), 2);
  CHECK_EQ(lhs.size(), rhs.size());
  for (size_t i = 0; i + 2 < lhs.size(); ++i) {
    CHECK_EQ(lhs[i], rhs[i]) << "Batch dims must match";
  }
}

std::shared_ptr<Tensor> MatmulGrad(const std::shared_ptr<Tensor> &saved,
                                   const std::shared_ptr<Tensor> &grad_output,
                                   const std::vector<int64_t> &grad_dims,
                                   bool grad_lhs) {
  CheckBatchDims(saved->Dims(), grad_output->Dims());
  CheckBatchDims(saved->Dims(), grad_dims);

  const auto dtype = saved->Dtype();
  const auto promoted = grad_output->Dtype() == dtype
                            ? grad_output
                            : std::make_shared<Tensor>(grad_output->To(dtype));
  // Preserve fp32 accumulation for bf16 inputs.
  const auto output_dtype =
      dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : dtype;
  auto result = std::make_shared<Tensor>(grad_dims, output_dtype,
                                         grad_output->GetDevice());
  const char *op = grad_lhs ? "MatmulBackwardInput" : "MatmulBackwardOther";
  const auto operand =
      Transposed(PrepareMatrix(saved, GemmMode::kBatched, op, 0));
  const auto grad = PrepareMatrix(promoted, GemmMode::kBatched, op, 1);
  // dA = dC B^T, dB = A^T dC.
  const auto &lhs = grad_lhs ? grad : operand;
  const auto &rhs = grad_lhs ? operand : grad;
  CHECK_EQ(grad_dims[grad_dims.size() - 2], lhs.rows);
  CHECK_EQ(grad_dims.back(), rhs.cols);
  Multiply(lhs, rhs, result);
  return result;
}

}  // namespace

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input,
                                      const std::shared_ptr<Tensor> &other) {
  CheckBatchDims(input->Dims(), other->Dims());
  const auto lhs = PrepareMatrix(input, GemmMode::kBatched, "MatmulForward", 0);
  const auto rhs = PrepareMatrix(other, GemmMode::kBatched, "MatmulForward", 1);
  auto output_dims = input->Dims();
  output_dims.back() = rhs.cols;
  auto output =
      std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
  Multiply(lhs, rhs, output);
  return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(
    const std::shared_ptr<Tensor> &other,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &input_dims) {
  return MatmulGrad(other, grad_output, input_dims, true);
}

std::shared_ptr<Tensor> MatmulBackwardOther(
    const std::shared_ptr<Tensor> &input,
    const std::shared_ptr<Tensor> &grad_output,
    const std::vector<int64_t> &other_dims) {
  return MatmulGrad(input, grad_output, other_dims, false);
}

}  // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_MATMUL_KERNEL(kernel_name)                   \
  REGISTER_STRIDED_KERNEL(infini_train::Device::DeviceType::kCUDA, \
                          kernel_name,                             \
                          infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_MATMUL_KERNEL(MatmulForward)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardInput)
REGISTER_CUDA_MATMUL_KERNEL(MatmulBackwardOther)

#undef REGISTER_CUDA_MATMUL_KERNEL
