#include <stdint.h>

#include <initializer_list>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/checkpoint.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class LeafBackwardTest : public InfiniTrainTest {};
TEST_P(LeafBackwardTest, RepeatedAccumulationPreservesCaller) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32,
                                    GetDevice(), true);
  auto dy = std::make_shared<Tensor>(x->Dims(), x->Dtype(), GetDevice());
  dy->Fill(3.0f);
  x->Backward(dy);
  x->Backward(dy);
  ASSERT_TRUE(x->grad());
  ExpectTensorFloatEqual(x->grad(), 6.0f);
  ExpectTensorFloatEqual(dy, 3.0f);
  if (IsAccelerator()) return;
  EXPECT_DEATH(x->Backward(), "scalar");
  EXPECT_DEATH(x->Backward(dy->View({1, 2})), "shape");
  EXPECT_DEATH(
      x->Backward(std::make_shared<Tensor>(dy->To(DataType::kBFLOAT16))),
      "dtype");
}
TEST_P(LeafBackwardTest, IdentityCheckpointLeavesInputIntact) {
  for (bool reentrant : {false, true}) {
    auto x = std::make_shared<Tensor>(std::vector<int64_t>{},
                                      DataType::kFLOAT32, GetDevice(), true);
    auto y = utils::checkpoint::Checkpoint([](const auto &xs) { return xs; },
                                           {x}, reentrant)[0];
    EXPECT_TRUE(x->is_leaf());
    EXPECT_FALSE(x->grad_fn());
    EXPECT_TRUE(x->SharesStorageWith(*y));
    if (reentrant) EXPECT_NE(x.get(), y.get());
    y->Backward();
    ASSERT_TRUE(x->grad());
    ExpectTensorFloatEqual(x->grad(), 1.0f);
  }
}
INFINI_TRAIN_REGISTER_TEST(LeafBackwardTest);
}  // namespace
}  // namespace infini_train::test
