#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "glog/logging.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/matmul.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/common/cuda/common_cuda.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"

#include "infini_train/src/core/runtime/cuda/cuda_runtime_common.h"

#include <cuda_profiler_api.h>
#include <driver_types.h>

using namespace infini_train;

int main(int argc, char **argv) {
  google::InitGoogleLogging(argv[0]);
  nn::parallel::global::InitAllEnv(1);
  const Device dev(Device::DeviceType::kCUDA, 0);
  core::DeviceGuard guard(dev);
  autograd::NoGradGuard no_grad;
  const auto stream = static_cast<core::cuda::CudaStream *>(
                          core::GetDeviceGuardImpl(dev.type())->GetStream(dev))
                          ->cuda_stream();
  // Keep the allocator warm across trial boundaries on both binaries.
  cudaMemPool_t pool;
  CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, dev.index()));
  uint64_t cache_bytes = 1ULL << 30;
  CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold,
                                     &cache_bytes));
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  const std::string filter = argc > 1 ? argv[1] : "";
  constexpr int warmup = 8;
  constexpr int trials = 9;
  constexpr int repeats = 24;
  std::cout << "op,trial,us\n" << std::fixed << std::setprecision(5);
  auto bench = [&](const std::string &name, auto op,
                   std::function<void()> setup = {}) {
    if (!filter.empty() && name.find(filter) == std::string::npos) return;
    for (int i = 0; i < warmup; ++i) {
      if (setup) setup();
      op();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < trials; ++i) {
      // A module backward consumes its graph. Recreate it before each timed
      // invocation. Primitive functions can reuse a saved context.
      const int batch = setup ? 1 : repeats;
      double total_ms = 0;
      for (int step = 0; step < repeats; step += batch) {
        if (setup) setup();
        CUDA_CHECK(cudaEventRecord(start, stream));
        for (int j = 0; j < batch; ++j) op();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        total_ms += ms;
      }
      std::cout << name << ',' << i << ',' << (total_ms * 1000.0 / repeats)
                << '\n';
    }
    std::cout.flush();
  };
  constexpr auto fp = DataType::kFLOAT32;
  auto make = [&](std::vector<int64_t> dims,
                  DataType dtype = DataType::kBFLOAT16) {
    auto t = std::make_shared<Tensor>(dims, dtype, dev);
    t->Fill(0.125f);
    return t;
  };
  auto x = make({80, 64, 2048});
  auto y = make({80, 64, 2048});
  auto packed = make({80, 64, 4096});
  auto tb = make({64, 80, 2048});
  auto w = make({2048, 2048});
  auto affine_weight = make({2048});
  auto affine_bias = make({2048});
  auto square = make({2048, 2048});
  auto q = make({80, 32, 64, 64});
  auto k = make({80, 32, 64, 64});
  auto x_fp = make({80, 64, 2048}, fp);
  auto tb_fp = make({64, 80, 2048}, fp);
  auto rms = std::make_shared<nn::RMSNorm>(2048, 1e-5f, dev);
  auto ln = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto layernorm = [&](const auto &input) {
    return ln->Apply({input, affine_weight, affine_bias});
  };
  auto slice = [&] { return packed->Slice(2, 0, 2048); };
  auto transpose = [&] { return tb->Transpose(0, 1); };
  if (filter == "--views-only") {
    // Exclude input allocation, initialization and teardown from the trace.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaProfilerStart());
    for (int i = 0; i < 100; ++i) {
      auto view = slice()->Transpose(0, 1);
      view->View({64, 80, 32, 64});
      view->Split(512, 2);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaProfilerStop());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 0;
  }
  // Prepare the layout outside the event range to isolate the consumer cost.
  auto kv = make({80, 64, 8, 64});
  auto kv_view = make({80, 64, 32, 64})->Slice(2, 8, 16);
  bench("dense_repeat", [&] { kv->RepeatInterleave(4, 2); });
  bench("slice_repeat", [&] { kv_view->RepeatInterleave(4, 2); });
  bench("dense_neg", [&] { x->Neg(); });
  bench("dense_mul", [&] { x->Mul(y); });
  bench("dense_cast", [&] { x->To(fp); });
  bench("dense_fill", [&] { x->Fill(0.125f); });
  bench("dense_layernorm", [&] { layernorm(x); });
  bench("dense_rmsnorm_fp32", [&] { rms->Forward({x_fp}); });
  bench("dense_linear", [&] { autograd::linear::Forward(x, w, true); });
  bench("dense_matmul", [&] { square->Matmul(w); });
  bench("dense_bmm", [&] { q->Matmul(k); });
  bench("transpose", [&] { transpose(); });
  bench("slice", [&] { slice(); });
  bench("transpose_neg", [&] { transpose()->Neg(); });
  bench("slice_mul", [&] { slice()->Mul(y); });
  bench("slice_cast", [&] { slice()->To(fp); });
  bench("transpose_fill", [&] { transpose()->Fill(0.125f); });
  bench("transpose_layernorm", [&] { layernorm(transpose()); });
  bench("transpose_rmsnorm_fp32",
        [&] { rms->Forward({tb_fp->Transpose(0, 1)}); });
  bench("slice_linear", [&] { autograd::linear::Forward(slice(), w, true); });
  bench("transpose_matmul", [&] { square->Matmul(w->Transpose(0, 1)); });
  bench("transpose_bmm", [&] { q->Matmul(k->Transpose(2, 3)); });
  // Backward pairs use the same saved tensors. A transpose/slice prefix
  // includes creation of the upstream gradient view inside the timed region.
  auto prepare = [](auto fn, auto... inputs) {
    autograd::EnableGradGuard enabled;
    fn->Apply({inputs...});
    return fn;
  };
  x->RequiresGrad();
  y->RequiresGrad();
  w->RequiresGrad();
  packed->RequiresGrad();
  tb->RequiresGrad();
  affine_weight->RequiresGrad();
  affine_bias->RequiresGrad();
  square->RequiresGrad();
  q->RequiresGrad();
  k->RequiresGrad();
  auto neg = prepare(std::make_shared<autograd::Neg>(), x);
  auto mul = prepare(std::make_shared<autograd::Mul>(), x, y);
  auto broadcast = prepare(std::make_shared<autograd::Mul>(), x, affine_weight);
  auto norm = prepare(ln, x, affine_weight, affine_bias);
  auto linear = prepare(std::make_shared<autograd::Linear>(), x, w);
  auto matmul = prepare(std::make_shared<autograd::Matmul>(), square, w);
  auto bmm = prepare(std::make_shared<autograd::Matmul>(), q, k);
  auto transpose_fn = prepare(std::make_shared<autograd::Transpose>(0, 1), tb);
  using Shape = std::vector<int64_t>;
  auto slice_fn =
      prepare(std::make_shared<autograd::Slice>(
                  Shape{0, 0, 0}, Shape{80, 64, 2048}, Shape{1, 1, 1}),
              packed);

  auto repeat = prepare(std::make_shared<autograd::RepeatInterleave>(4, 2), kv);
  auto heads_grad = make({80, 64, 32, 64});
  auto heads_grad_view = q->Transpose(1, 2);
  bench("dense_repeat_bwd", [&] { repeat->Backward({heads_grad}); });
  bench("transpose_repeat_bwd", [&] { repeat->Backward({heads_grad_view}); });
  auto dy = make({80, 64, 2048});
  auto dz = make({2048, 2048});
  auto dq = make({80, 32, 64, 64});
  bench("dense_neg_bwd", [&] { neg->Backward({dy}); });
  bench("dense_mul_bwd", [&] { mul->Backward({dy}); });
  bench("dense_mul_broadcast_bwd", [&] { broadcast->Backward({dy}); });
  bench("dense_layernorm_bwd", [&] { norm->Backward({dy}); });
  bench("dense_linear_bwd", [&] { linear->Backward({dy}); });
  bench("dense_matmul_bwd", [&] { matmul->Backward({dz}); });
  bench("dense_bmm_bwd", [&] { bmm->Backward({dq}); });
  bench("transpose_bwd", [&] { transpose_fn->Backward({dy}); });
  bench("slice_bwd", [&] { slice_fn->Backward({dy}); });
  bench("transpose_neg_bwd", [&] { neg->Backward({transpose()}); });
  bench("slice_mul_bwd", [&] { mul->Backward({slice()}); });
  bench("slice_mul_broadcast_bwd", [&] { broadcast->Backward({slice()}); });
  bench("transpose_layernorm_bwd", [&] { norm->Backward({transpose()}); });
  bench("slice_linear_bwd", [&] { linear->Backward({slice()}); });
  bench("transpose_matmul_bwd",
        [&] { matmul->Backward({dz->Transpose(0, 1)}); });
  bench("transpose_bmm_bwd", [&] { bmm->Backward({dq->Transpose(2, 3)}); });

  auto dy_fp = make({80, 64, 2048}, fp);
  x_fp->RequiresGrad();
  std::shared_ptr<Tensor> output;
  auto setup_rms = [&] {
    autograd::EnableGradGuard enabled;
    x_fp->ZeroGrad();
    rms->parameter(nn::RMSNorm::kParamWeightName)->ZeroGrad();
    output = rms->Forward({x_fp}).at(0);
  };
  bench(
      "dense_rmsnorm_fp32_bwd", [&] { output->Backward(dy_fp); }, setup_rms);
  bench(
      "transpose_rmsnorm_fp32_bwd",
      [&] { output->Backward(tb_fp->Transpose(0, 1)); }, setup_rms);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}
