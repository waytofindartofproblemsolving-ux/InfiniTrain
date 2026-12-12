#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class StridedRotaryTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Range(int64_t n) {
    return nn::init::Arange(0, n, DataType::kFLOAT32, GetDevice());
  }
};

TEST_P(StridedRotaryTest, RotaryAndRepeatedHeadsReadStridedGradients) {
  const float values[] = {0, 1, 0, 1, 0, 1, 0, 1};
  auto freqs = std::make_shared<Tensor>(values, std::vector<int64_t>{2, 2, 2},
                                        DataType::kFLOAT32, GetDevice());
  for (const bool interleaved : {true, false}) {
    auto x = Range(24)->RequiresGrad();
    auto q = x->View({1, 2, 3, 4})->Narrow(2, 1, 2);
    auto [rotated, key] =
        ApplyRotaryEmbedding(q, q->Detach(), freqs, interleaved);
    auto y = RepeatKVHeads(rotated->Transpose(1, 2), 2);
    y->Backward(Range(32)->View({1, 4, 4, 2})->Transpose(2, 3));
    if (interleaved) {
      test::ExpectTensorFloatEqual(
          rotated->Contiguous(),
          {-5, 4, -7, 6, -9, 8, -11, 10, -17, 16, -19, 18, -21, 20, -23, 22});
      test::ExpectTensorFloatEqual(
          x->grad(), {0, 0, 0, 0, 12, -8,  20, -16, 44, -40, 52, -48,
                      0, 0, 0, 0, 14, -10, 22, -18, 46, -42, 54, -50});
    } else {
      test::ExpectTensorFloatEqual(
          rotated->Contiguous(),
          {-6, -7, 4, 5, -10, -11, 8, 9, -18, -19, 16, 17, -22, -23, 20, 21});
      test::ExpectTensorFloatEqual(
          x->grad(), {0, 0, 0, 0, 16, 20, -8,  -12, 48, 52, -40, -44,
                      0, 0, 0, 0, 18, 22, -10, -14, 50, 54, -42, -46});
    }
  }
}

INFINI_TRAIN_REGISTER_TEST(StridedRotaryTest);
