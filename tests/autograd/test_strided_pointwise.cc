#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/elementwise.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

using namespace infini_train;

class StridedPointwiseTest : public test::InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Values(const std::vector<int64_t> &shape,
                                 const std::vector<float> &values,
                                 DataType dtype = DataType::kFLOAT32) {
    auto x = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32,
                                      GetDevice());
    return dtype == x->Dtype() ? x : std::make_shared<Tensor>(x->To(dtype));
  }
};

TEST_P(StridedPointwiseTest, CastAndFillRespectOffsetAndHoles) {
  auto base = Values({2, 4}, {0, 1, 2, 3, 4, 5, 6, 7});
  auto view = base->Slice(1, 1, 4, 2)->Transpose(0, 1);
  auto cast = std::make_shared<Tensor>(view->To(DataType::kINT64));
  view->Fill(-1.0f);
  test::ExpectTensorFloatEqual(base, {0, -1, 2, -1, 4, -1, 6, -1});
  test::ExpectTensorFloatEqual(
      std::make_shared<Tensor>(cast->To(DataType::kFLOAT32)), {1, 5, 3, 7});
}

TEST_P(StridedPointwiseTest, UnaryReadsInputAndGradientIndependently) {
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6})->Transpose(0, 1);
  auto grad =
      Values({3, 4}, {1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0})->Slice(1, 0, 4, 2);
  auto power = std::make_shared<autograd::Pow>(2.0f);
  auto output = power->Apply({x});
  test::ExpectTensorNear(output[0], {1, 16, 4, 25, 9, 36}, 1e-5f);
  auto dx = power->Backward({grad});
  test::ExpectTensorNear(dx[0], {2, 16, 12, 40, 30, 72}, 1e-5f);
}

TEST_P(StridedPointwiseTest, ImplicitBroadcastAndExplicitExpandGradients) {
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6})->Transpose(0, 1);
  auto b = Values({4}, {0, 2, 0, 3})->Slice(0, 1, 4, 2);
  auto mul = std::make_shared<autograd::Mul>();
  auto output = mul->Apply({x, b});
  test::ExpectTensorFloatEqual(output[0], {2, 12, 4, 15, 6, 18});
  auto gradients = mul->Backward({x});
  test::ExpectTensorFloatEqual(gradients[0], {2, 12, 4, 15, 6, 18});
  test::ExpectTensorFloatEqual(gradients[1], {14, 77});

  // Expand has its own backward reduction. The product must return all six
  // logical contributions, even though its operand has only two values.
  auto expanded_mul = std::make_shared<autograd::Mul>();
  expanded_mul->Apply({x, b->Expand({3, 2})});
  auto expanded_gradients = expanded_mul->Backward({x});
  test::ExpectTensorFloatEqual(expanded_gradients[1], {1, 16, 4, 25, 9, 36});
}

TEST_P(StridedPointwiseTest, BFloat16BroadcastReductions) {
  SKIP_CPU();
  constexpr auto dtype = DataType::kBFLOAT16;
  auto x = Values({2, 3}, {1, 2, 3, 4, 5, 6}, dtype)->Transpose(0, 1);
  auto columns = Values({4}, {0, 2, 0, 3}, dtype)->Slice(0, 1, 4, 2);
  auto rows = Values({3, 2}, {0, 2, 0, 3, 0, 4}, dtype)->Slice(1, 1, 2);
  auto gradient = [&](const std::shared_ptr<Tensor> &b) {
    auto mul = std::make_shared<autograd::Mul>();
    mul->Apply({x, b});
    return std::make_shared<Tensor>(
        mul->Backward({x})[1]->To(DataType::kFLOAT32));
  };
  test::ExpectTensorFloatEqual(gradient(columns), {14, 77});
  test::ExpectTensorFloatEqual(gradient(rows), {17, 29, 45});
}

INFINI_TRAIN_REGISTER_TEST(StridedPointwiseTest);
