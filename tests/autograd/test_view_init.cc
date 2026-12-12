#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <optional>
#include <random>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {

class ViewInitTest : public InfiniTrainTest {};

TEST_P(ViewInitTest, RandomWritesFollowLogicalOrder) {
  for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16,
                           DataType::kFLOAT16, DataType::kFLOAT64}) {
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, dtype,
                                         GetDevice());
    auto view = base->Slice(1, 1, 4, 2)->Transpose(0, 1);
    for (const bool normal : {false, true}) {
      base->Fill(-7.0f);
      auto version = base->Version();
      std::mt19937 engine(123);
      std::normal_distribution<float> gaussian(1.0f, 0.5f);
      std::uniform_real_distribution<float> uniform(1.0f, 2.0f);
      const auto result = normal ? nn::init::Normal(view, 1.0f, 0.5f, engine)
                                 : nn::init::Uniform(view, 1.0f, 2.0f, engine);
      EXPECT_EQ(result.get(), view.get());
      EXPECT_EQ(base->Version(), version + 1);
      std::vector<float> expected(8, -7.0f);
      for (int i : {1, 5, 3, 7}) {
        float value = normal ? gaussian(engine) : uniform(engine);
        if (dtype == DataType::kBFLOAT16)
          value = static_cast<float>(BF16(value));
        if (dtype == DataType::kFLOAT16)
          value = static_cast<float>(FP16(value));
        expected[i] = value;
      }
      auto floats = base->To(Device()).To(DataType::kFLOAT32);
      ExpectTensorFloatEqual(floats.Detach(), expected);
    }
  }
}

TEST_P(ViewInitTest, ConstantWritesAcceptBroadcastAliases) {
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                       DataType::kINT32, GetDevice());
  base->Fill(-7);
  auto version = base->Version();
  auto view = base->Narrow(1, 1, 1)->Expand({2, 3});
  EXPECT_EQ(nn::init::Ones(view).get(), view.get());
  EXPECT_EQ(base->Version(), version + 1);
  ExpectTensorFloatEqual(base->To(DataType::kFLOAT32).Detach(),
                         {-7, 1, -7, -7, 1, -7});
  EXPECT_EQ(nn::init::Zeros(view).get(), view.get());
  EXPECT_EQ(base->Version(), version + 2);
  ExpectTensorFloatEqual(base->To(DataType::kFLOAT32).Detach(),
                         {-7, 0, -7, -7, 0, -7});
}

TEST_P(ViewInitTest, RandomWritesRejectOverlappingAndIntegerDestinations) {
  if (IsAccelerator()) GTEST_SKIP() << "Death tests use CPU only";
  auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 1},
                                       DataType::kFLOAT32, GetDevice());
  EXPECT_DEATH(nn::init::Normal(base->Expand({2, 3})), "expanded tensor");
  auto integers = std::make_shared<Tensor>(std::vector<int64_t>{2, 3},
                                           DataType::kINT32, GetDevice());
  EXPECT_DEATH(nn::init::Uniform(integers), "floating-point tensor");
}

INFINI_TRAIN_REGISTER_TEST(ViewInitTest);
}  // namespace
}  // namespace infini_train::test
