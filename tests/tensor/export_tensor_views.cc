#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/model_parallel_config.h"
#include "infini_train/include/tensor.h"

namespace infini_train {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;

void Save(const std::string &name, const TensorPtr &tensor) {
  CHECK(tensor) << "Missing tensor " << name;
  tensor->Detach()->To(DataType::kFLOAT32).SaveAsNpy(name + ".npy");
}

void ExportCases(Device device, DataType dtype) {
  core::DeviceGuard guard(device);
  // Exact binary fractions shared with compare_tensor_views.py.
  auto values = [&](const std::vector<int64_t> &dims, int offset = 0) {
    Tensor host(dims, DataType::kFLOAT32);
    auto *data = static_cast<float *>(host.DataPtr());
    for (size_t i = 0; i < host.NumElements(); ++i) {
      data[i] = (static_cast<int>((7 * i + offset) % 19) - 9) / 8.0f;
    }
    return std::make_shared<Tensor>(host.To(device).To(dtype));
  };
  auto check = [&](const std::string &name, const TensorPtr &output,
                   const std::vector<TensorPtr> &leaves) {
    Save(name, output);
    auto dims = output->Dims();
    std::swap(dims.back(), dims[dims.size() - 2]);
    // FP32 frequencies promote the rotary output even with BF16 inputs.
    auto seed = std::make_shared<Tensor>(values(dims, 5)->To(output->Dtype()));
    auto grad = seed->Transpose(-2, -1);
    CHECK(!grad->IsContiguous());
    output->Backward(grad);
    for (size_t i = 0; i < leaves.size(); ++i) {
      Save(name + "_grad" + std::to_string(i), leaves[i]->grad());
    }
  };

  auto base = values({2, 6, 4})->RequiresGrad();
  auto view = base->Slice(1, 1, 6, 2)->Permute({0, 2, 1})->Narrow(1, 1, 2);
  check("views", view->Reshape({4, 3})->View({2, 2, 3}), {base});
  auto parts = values({2, 5, 6})->RequiresGrad();
  check("parts", parts->Chunk(2, 1)[1]->Split({2, 4}, 2)[1], {parts});
  auto row = values({1, 4})->RequiresGrad();
  check("expand", row->Expand({2, 3, 4}), {row});

  auto check_expand = [&](const std::string &name,
                          const std::vector<int64_t> &shape,
                          const std::vector<int64_t> &target) {
    auto x = values(shape)->RequiresGrad();
    auto dy = std::make_shared<Tensor>(target, dtype, device);
    dy->Fill(1.0f);
    x->Expand(target)->Backward(dy);
    Save(name + "_grad", x->grad());
  };
  check_expand("expand_long", {1}, {131072});
  check_expand("expand_multi", {1, 2, 1}, {4, 2, 512});
  auto split = values({2, 5})->RequiresGrad();
  check("parts_zero_width", split->Split({2, 0, 3}, 1)[2], {split});
  auto leaf = values({2, 3})->RequiresGrad();
  check("views_contiguous_leaf", leaf->Contiguous(), {leaf});

  auto data = values({3, 8});
  auto odd = data->Slice(1, 1, 8, 2);
  Save("cast", std::make_shared<Tensor>(odd->To(dtype == DataType::kFLOAT32
                                                    ? DataType::kBFLOAT16
                                                    : DataType::kFLOAT32)));
  odd->Fill(2.5f);
  Save("fill", data);

  auto x = values({2, 4, 3})->RequiresGrad();
  auto b = values({2, 1, 8})->RequiresGrad();
  check("pointwise", x->Transpose(1, 2)->Sin() * b->Slice(2, 1, 8, 2), {x, b});

  auto input = values({3, 6})->RequiresGrad();
  auto weight = values({4, 5})->RequiresGrad();
  auto bias = values({5})->RequiresGrad();
  auto linear = std::make_shared<autograd::Linear>();
  check(
      "linear",
      linear->Apply({input->Narrow(1, 1, 4), weight->Transpose(0, 1), bias})[0],
      {input, weight, bias});

  auto lhs = values({4, 3})->RequiresGrad();
  auto rhs = values({5, 4})->RequiresGrad();
  check("mm", lhs->Transpose(0, 1)->Matmul(rhs->Transpose(0, 1)), {lhs, rhs});
  auto a = values({2, 3, 6})->RequiresGrad();
  auto w = values({2, 5, 4})->RequiresGrad();
  check("bmm", a->Narrow(2, 1, 4)->Matmul(w->Transpose(1, 2)), {a, w});

  auto tokens = values({2, 4, 3})->RequiresGrad();
  auto scale = values({8})->RequiresGrad();
  auto shift = values({4})->RequiresGrad();
  auto ln = std::make_shared<autograd::LayerNorm>(1e-5f);
  check(
      "layer_norm",
      ln->Apply({tokens->Transpose(1, 2), scale->Slice(0, 1, 8, 2), shift})[0],
      {tokens, scale, shift});

  // Read a gapped head range and a nonzero frequency offset. Both pairing
  // conventions must match the compositional path and its input gradient.
  for (bool interleaved : {false, true}) {
    auto packed = values({2, 3, 4, 6})->RequiresGrad();
    auto q = packed->Narrow(2, 1, 2);
    auto freq =
        std::make_shared<Tensor>(values({4, 3, 2})->To(DataType::kFLOAT32));
    auto rotated =
        ApplyRotaryEmbedding(q, q, freq->Narrow(0, 1, 3), interleaved);
    check(interleaved ? "rotary_interleaved" : "rotary_half",
          std::get<0>(rotated), {packed});
  }

  auto hidden = values({2, 4, 3})->RequiresGrad();
  nn::RMSNorm rms(4, 1e-5f, device);
  rms.To(dtype);
  check("rms_norm", rms.Forward({hidden->Transpose(1, 2)})[0],
        {hidden, rms.parameter(nn::RMSNorm::kParamWeightName)});
}
}  // namespace
}  // namespace infini_train

int main(int argc, char **argv) {
  CHECK_EQ(argc, 3) << "Usage: export_tensor_views cpu|cuda fp32|bf16";
  const auto device = infini_train::Device::ParseType(argv[1]);
  CHECK(device);
  const std::string precision = argv[2];
  CHECK(precision == "fp32" || precision == "bf16");
  infini_train::nn::parallel::global::GlobalEnv::Instance().Init(
      1, infini_train::nn::parallel::ModelParallelConfig{});
  infini_train::ExportCases(infini_train::Device(*device, 0),
                            precision == "bf16"
                                ? infini_train::DataType::kBFLOAT16
                                : infini_train::DataType::kFLOAT32);
}
