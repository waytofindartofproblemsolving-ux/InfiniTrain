#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class StridedMatrixTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Range(int64_t n) {
    return nn::init::Arange(0, n, DataType::kFLOAT32, GetDevice());
  }
};

// Expected values are from PyTorch with the same arange inputs, views and
// explicit output gradients. Check leaf gradients including untouched holes.
TEST_P(StridedMatrixTest, BatchedMatmulWithLeadingDimensionAndTranspose) {
  auto a = Range(16)->RequiresGrad();
  auto b = Range(12)->RequiresGrad();
  auto x = a->View({2, 2, 4})->Narrow(2, 1, 3);
  auto w = b->View({2, 2, 3})->Transpose(1, 2);
  auto y = x->Matmul(w);
  test::ExpectTensorFloatEqual(y, {8, 26, 20, 74, 212, 302, 296, 422});
  y->Backward(Range(8)->View({2, 2, 2})->Transpose(1, 2));
  test::ExpectTensorFloatEqual(
      a->grad(), {0, 6, 8, 10, 0, 9, 13, 17, 0, 78, 88, 98, 0, 93, 105, 117});
  test::ExpectTensorFloatEqual(
      b->grad(), {5, 6, 7, 17, 22, 27, 101, 110, 119, 145, 158, 171});
}

TEST_P(StridedMatrixTest, MatmulWithNonAffineBatchAxes) {
  auto x = Range(8)->RequiresGrad();
  auto q = x->View({2, 2, 2, 1})->Transpose(1, 2);
  auto y = q->Matmul(q->Transpose(-2, -1));
  test::ExpectTensorFloatEqual(
      y, {0, 0, 0, 4, 1, 3, 3, 9, 16, 24, 24, 36, 25, 35, 35, 49});
  auto dy = std::make_shared<Tensor>(y->Dims(), y->Dtype(), GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);
  test::ExpectTensorFloatEqual(x->grad(), {4, 8, 4, 8, 20, 24, 20, 24});
}

TEST_P(StridedMatrixTest, LinearWithTransposedWeightAndSteppedBias) {
  auto x = Range(8)->RequiresGrad();
  auto w = Range(6)->RequiresGrad();
  auto b = Range(4)->RequiresGrad();
  auto y = std::make_shared<autograd::Linear>()->Apply(
      {x->View({2, 4})->Narrow(1, 1, 3), w->View({3, 2})->Transpose(0, 1),
       b->Slice(0, 1, 4, 2)})[0];
  test::ExpectTensorFloatEqual(y, {17, 25, 41, 61});
  y->Backward(Range(4)->View({2, 2})->Transpose(0, 1));
  test::ExpectTensorFloatEqual(x->grad(), {0, 2, 6, 10, 0, 3, 11, 19});
  test::ExpectTensorFloatEqual(w->grad(), {5, 17, 6, 22, 7, 27});
  test::ExpectTensorFloatEqual(b->grad(), {0, 1, 0, 5});
}

INFINI_TRAIN_REGISTER_TEST(StridedMatrixTest);
