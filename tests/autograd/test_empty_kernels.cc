#include <stdint.h>

#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
class EmptyKernelTest : public InfiniTrainTest {};
TEST_P(EmptyKernelTest, EmptyBroadcastRepeatAndGradient) {
  auto x = std::make_shared<Tensor>(std::vector<int64_t>{2, 0},
                                    DataType::kFLOAT32, GetDevice(), true);
  auto b = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT32,
                                    GetDevice(), true);
  auto y = x->Add(x)->Add(b)->RepeatInterleave(2, 1);
  EXPECT_EQ(y->NumElements(), 0);
  y->Backward(y->Detach());
  ASSERT_TRUE(x->grad());
  EXPECT_EQ(x->grad()->NumElements(), 0);
  ExpectTensorFloatEqual(b->grad(), 0.0f);
}
TEST_P(EmptyKernelTest, ReductionReadsColumns) {
  const float data[] = {1, 2, 3, 4, 5, 6};
  auto x = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 3},
                                    DataType::kFLOAT32, GetDevice());
  ExpectTensorFloatEqual(x->Sum(0), {5, 7, 9});
  if (IsAccelerator()) return;
  EXPECT_DEATH(x->Add(x->View({3, 2})), "broadcast");
  auto bf = std::make_shared<Tensor>(x->To(DataType::kBFLOAT16));
  EXPECT_DEATH(bf->Sum(1), "kFLOAT32");
  EXPECT_DEATH(bf->Neg(), "kFLOAT32");
}
INFINI_TRAIN_REGISTER_TEST(EmptyKernelTest);
}  // namespace
}  // namespace infini_train::test
