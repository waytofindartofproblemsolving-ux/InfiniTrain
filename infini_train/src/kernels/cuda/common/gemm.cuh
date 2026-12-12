#pragma once

#include <cstdint>
#include <memory>

#include "infini_train/include/tensor.h"

#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::cuda {

// A logical row-major matrix, optionally backed by transposed storage.
// Keep the tensor alive when a layout requires a contiguous temporary.
struct GemmMatrix {
  std::shared_ptr<Tensor> tensor;
  int rows;
  int cols;
  int ld;
  bool transposed;
  int batches;
  int64_t batch_stride;
};

enum class GemmMode { kFlattenRows, kBatched };

GemmMatrix PrepareMatrix(const std::shared_ptr<Tensor> &input, GemmMode mode,
                         const char *op, int index);

GemmMatrix Transposed(GemmMatrix matrix);

void Multiply(const GemmMatrix &lhs, const GemmMatrix &rhs,
              const std::shared_ptr<Tensor> &output, bool add_bias = false);

/**
 * Execute the GEMM described by `p` via the CUDA backend.
 *
 * Arguments are passed by value to match Dispatcher function erasure reliably.
 */
void Gemm(Device device, GemmParams p);

/**
 * Parameter bundle for a single SGEMV call (fp32 only):
 *   y = alpha * op(A) * x + beta * y
 *
 * op(A) is m_phys-by-n_phys when trans==N, or n_phys-by-m_phys when trans==T,
 * where m_phys and n_phys are the physical (pre-transpose) row/col counts of A.
 */
struct SgemvParams {
  GemmTranspose trans = GemmTranspose::kNoTranspose;
  int m = 0;
  int n = 0;
  const float *A = nullptr;
  int lda = 0;
  const float *x = nullptr;
  int incx = 1;
  float *y = nullptr;
  int incy = 1;
  float alpha = 1.0f;
  float beta = 0.0f;
};

void SgemvCuda(const Device &device, const SgemvParams &p);

}  // namespace infini_train::kernels::cuda
