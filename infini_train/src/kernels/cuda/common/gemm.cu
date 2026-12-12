#include "infini_train/src/kernels/cuda/common/gemm.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include <cublas_v2.h>

#include "glog/logging.h"

#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/layout_feedback.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

namespace infini_train::kernels::cuda {

namespace {

cublasOperation_t ToCublasOperation(GemmTranspose op) {
  switch (op) {
    case GemmTranspose::kNoTranspose:
      return CUBLAS_OP_N;
    case GemmTranspose::kTranspose:
      return CUBLAS_OP_T;
  }
  LOG(FATAL) << "Gemm: unsupported transpose flag " << static_cast<int>(op);
  return CUBLAS_OP_N;  // unreachable
}

cudaDataType_t ToCudaDataType(DataType dt) {
  switch (dt) {
    case DataType::kFLOAT32:
      return CUDA_R_32F;
    case DataType::kBFLOAT16:
      return CUDA_R_16BF;
    case DataType::kFLOAT16:
      return CUDA_R_16F;
    default:
      LOG(FATAL) << "Gemm: unsupported DataType " << static_cast<int>(dt);
      return CUDA_R_32F;  // unreachable
  }
}

int BlasInt(int64_t value) {
  CHECK_LE(value, std::numeric_limits<int>::max());
  return static_cast<int>(value);
}

}  // namespace

GemmMatrix PrepareMatrix(const std::shared_ptr<Tensor> &input, GemmMode mode,
                         const char *op, int index) {
  const auto &dims = input->Dims();
  const auto &strides = input->Strides();
  const int rank = dims.size();
  CHECK_GE(rank, 2);

  // Linear flattens all leading axes to rows. BMM instead needs a single
  // affine batch stride across all axes preceding its two matrix axes.
  const bool batched = mode == GemmMode::kBatched;
  int64_t count = 1;
  int64_t step = 0;
  bool affine = true;
  for (int i = rank - (batched ? 3 : 2); i >= 0; --i) {
    if (dims[i] == 1 || count == 0) {
      continue;
    }
    if (count == 1) {
      step = strides[i];
    } else if (step != strides[i] / count || strides[i] % count != 0) {
      affine = false;
    }
    count *= dims[i];
  }

  const int rows = BlasInt(batched ? dims[rank - 2] : count);
  const int cols = BlasInt(dims.back());
  const int batches = batched ? BlasInt(count) : 1;
  const int64_t row_step = batched ? strides[rank - 2] : step;
  const int64_t col_step = strides.back();
  const int64_t batch_stride = batched && batches > 1 ? step : 0;

  // Singleton dimensions impose no constraint on their physical stride.
  const bool row_major =
      (cols == 1 || col_step == 1) && (rows == 1 || row_step >= cols);
  const bool col_major =
      (rows == 1 || row_step == 1) && (cols == 1 || col_step >= rows);
  const bool transposed = !row_major && col_major;
  const int64_t ld = transposed ? (cols == 1 ? rows : col_step)
                                : (rows == 1 ? cols : row_step);
  if (affine && (row_major || col_major) &&
      ld <= std::numeric_limits<int>::max()) {
    return {input,      rows,    cols,        static_cast<int>(ld),
            transposed, batches, batch_stride};
  }

  auto packed = MaterializeInput(input, op, index,
                                 affine ? "unsupported GEMM matrix strides"
                                        : "non-affine GEMM outer axes");
  return {packed,
          rows,
          cols,
          cols,
          false,
          batches,
          batches > 1 ? static_cast<int64_t>(rows) * cols : 0};
}

GemmMatrix Transposed(GemmMatrix matrix) {
  std::swap(matrix.rows, matrix.cols);
  matrix.transposed = !matrix.transposed;
  return matrix;
}

void Multiply(const GemmMatrix &lhs, const GemmMatrix &rhs,
              const std::shared_ptr<Tensor> &output, bool add_bias) {
  CHECK_EQ(lhs.cols, rhs.rows);
  CHECK_EQ(lhs.batches, rhs.batches);
  CHECK(lhs.tensor->Dtype() == rhs.tensor->Dtype());
  CHECK_EQ(output->NumElements(),
           static_cast<int64_t>(lhs.batches) * lhs.rows * rhs.cols);
  if (output->NumElements() == 0) {
    return;
  }
  if (lhs.cols == 0) {
    if (!add_bias) {
      output->Fill(0.0f);
    }
    return;
  }

  // cuBLAS uses column-major matrices, so compute C^T = B^T A^T.
  auto flag = [](bool transposed) {
    return transposed ? GemmTranspose::kTranspose : GemmTranspose::kNoTranspose;
  };
  const auto device = output->GetDevice();
  const float beta = add_bias ? 1.0f : 0.0f;
  Dispatcher::Instance().Call<void>(
      {device.type(), "Gemm"}, device,
      GemmParams{
          .trans_a = flag(rhs.transposed),
          .trans_b = flag(lhs.transposed),
          .m = rhs.cols,
          .n = lhs.rows,
          .k = lhs.cols,
          .A = rhs.tensor->DataPtr(),
          .lda = rhs.ld,
          .B = lhs.tensor->DataPtr(),
          .ldb = lhs.ld,
          .C = output->DataPtr(),
          .ldc = rhs.cols,
          .alpha = 1.0f,
          .beta = beta,
          .batch_count = lhs.batches,
          .stride_a = rhs.batch_stride,
          .stride_b = lhs.batch_stride,
          .stride_c =
              lhs.batches > 1 ? static_cast<int64_t>(lhs.rows) * rhs.cols : 0,
          .input_dtype = lhs.tensor->Dtype(),
          .output_dtype = output->Dtype(),
      });
}

void Gemm(Device device, GemmParams p) {
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetBlasHandle(device))
          ->cublas_handle();

  if (p.batch_count == 1) {
    // strides are unused in the non-batched path; assert they are left at 0
    // to catch accidental misuse early.
    DCHECK_EQ(p.stride_a, 0LL);
    DCHECK_EQ(p.stride_b, 0LL);
    DCHECK_EQ(p.stride_c, 0LL);
  }

  const cublasOperation_t trans_a = ToCublasOperation(p.trans_a);
  const cublasOperation_t trans_b = ToCublasOperation(p.trans_b);
  const cudaDataType_t type_a = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_b = ToCudaDataType(p.input_dtype);
  const cudaDataType_t type_c = ToCudaDataType(p.output_dtype);
  // Always use CUBLAS_COMPUTE_32F: required for bf16/fp16 correctness,
  // and fine for fp32 (same compute path).
  const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;

  if (p.batch_count == 1) {
    CUBLAS_CHECK(cublasGemmEx(blas_handle, trans_a, trans_b, p.m, p.n, p.k,
                              &p.alpha, p.A, type_a, p.lda, p.B, type_b, p.ldb,
                              &p.beta, p.C, type_c, p.ldc, compute_type,
                              CUBLAS_GEMM_DEFAULT));
  } else {
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        blas_handle, trans_a, trans_b, p.m, p.n, p.k, &p.alpha, p.A, type_a,
        p.lda, p.stride_a, p.B, type_b, p.ldb, p.stride_b, &p.beta, p.C, type_c,
        p.ldc, p.stride_c, p.batch_count, compute_type, CUBLAS_GEMM_DEFAULT));
  }
}

void SgemvCuda(const Device &device, const SgemvParams &p) {
  const cublasHandle_t blas_handle =
      dynamic_cast<infini_train::core::cuda::CudaBlasHandle *>(
          infini_train::core::GetDeviceGuardImpl(device.type())
              ->GetBlasHandle(device))
          ->cublas_handle();
  CUBLAS_CHECK(cublasSgemv(blas_handle, ToCublasOperation(p.trans), p.m, p.n,
                           &p.alpha, p.A, p.lda, p.x, p.incx, &p.beta, p.y,
                           p.incy));
}

}  // namespace infini_train::kernels::cuda

REGISTER_KERNEL(infini_train::Device::DeviceType::kCUDA, Gemm,
                infini_train::kernels::cuda::Gemm)
