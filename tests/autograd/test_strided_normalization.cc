#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class StridedNormalizationTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Values(const std::vector<int64_t> &shape,
                                 const std::vector<float> &values,
                                 DataType dtype = DataType::kFLOAT32) {
    auto x = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
    return dtype == x->Dtype() ? x : std::make_shared<Tensor>(x->To(dtype));
  }
};

// Reference values from torch.nn.functional.layer_norm and rms_norm with
// eps=1e-5, using the same transposed inputs and upstream gradients.
TEST_P(StridedNormalizationTest, LayerNormWithStridedAffineParameters) {
  auto x = Values({1, 4, 2}, {-1.5f, -3, -0.5f, -1, 0.5f, 1, 1.5f, 3})
               ->Transpose(1, 2);
  auto weight = Values({8}, {1, 0, 0.5f, 0, -1, 0, 2, 0})->Slice(0, 0, 8, 2);
  auto bias = Values({8}, {0, 0.5f, 0, -0.5f, 0, 1, 0, -1})->Slice(0, 1, 8, 2);
  auto grad =
      Values({1, 4, 2}, {1, 0.5f, 2, -1, 3, 2, 4, -0.5f})->Transpose(1, 2);
  auto norm = std::make_shared<autograd::LayerNorm>(1e-5f);
  auto output = norm->Apply({x, weight, bias});
  test::ExpectTensorNear(output[0],
                         {-0.841635f, -0.723606f, 0.552788f, 1.683271f,
                          -0.841640f, -0.723607f, 0.552787f, 1.683279f},
                         1e-5f);
  auto gradients = norm->Backward({grad});
  test::ExpectTensorNear(gradients[0],
                         {1.609944f, 0.089436f, -5.008767f, 3.309386f,
                          0.156525f, -0.022360f, -0.424853f, 0.290688f},
                         1e-5f);
  test::ExpectTensorNear(gradients[1],
                         {-2.012455f, -0.447210f, 2.236062f, 4.695722f}, 1e-5f);
  test::ExpectTensorNear(gradients[2], {1.5f, 1, 5, 3.5f}, 1e-5f);
}

TEST_P(StridedNormalizationTest, RMSNormWithTransposedInputAndGradient) {
  auto x =
      Values({1, 3, 2}, {1, 4, 2, 5, 3, 6})->Transpose(1, 2)->RequiresGrad();
  auto grad = Values({1, 3, 2}, {1, 2, 3, 4, 5, 6})->Transpose(1, 2);
  auto norm = std::make_shared<nn::RMSNorm>(3, 1e-5f, GetDevice());
  auto output = norm->Forward({x});
  test::ExpectTensorNear(
      output[0],
      {0.462910f, 0.925819f, 1.388729f, 0.789542f, 0.986927f, 1.184313f},
      1e-5f);
  output[0]->Backward(grad);
  test::ExpectTensorNear(
      x->grad(),
      {-0.264518f, -0.066127f, 0.132265f, -0.261471f, -0.030761f, 0.199949f},
      1e-5f);
  test::ExpectTensorNear(norm->parameter(nn::RMSNorm::kParamWeightName)->grad(),
                         {2.041993f, 6.725167f, 14.049520f}, 1e-5f);
}

INFINI_TRAIN_REGISTER_TEST(StridedNormalizationTest);
