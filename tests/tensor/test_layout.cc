#include <stdint.h>

#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
static_assert(!std::is_copy_constructible_v<TensorBuffer>);
class LayoutTest : public InfiniTrainTest {};

TEST_P(LayoutTest, StridesAndContiguousRuns) {
  TensorLayout layout({2, 3, 4});
  auto sliced = layout.Slice({0, 0, 1}, {2, 3, 4}, {1, 1, 2});
  EXPECT_EQ(sliced.offset, 1);
  EXPECT_EQ(sliced.View({-1})->strides, Shape{2});
  EXPECT_EQ(sliced.OffsetAt(11), 22);
  EXPECT_FALSE(sliced.Permute({1, 0, -1}).View({12}));
  EXPECT_TRUE(TensorLayout({1, 4}).Expand({8, 4}).HasBroadcast());
  EXPECT_DEATH(TensorLayout({std::numeric_limits<int64_t>::max(), 2}),
               "overflow");
  EXPECT_DEATH(TensorLayout({0, 2}).View({0, -1}), "Ambiguous");
}

TEST_P(LayoutTest, CopyMoveDetachAndRebind) {
  auto x =
      std::make_shared<Tensor>(Shape{4}, DataType::kFLOAT32, GetDevice(), true);
  x->set_grad(x->Detach());
  auto copy = *x;
  EXPECT_EQ(copy.grad().get(), x->grad().get());
  auto detached = x->Detach();
  EXPECT_FALSE(detached->requires_grad());
  EXPECT_FALSE(detached->grad());
  Tensor moved(std::move(copy));
  copy = Tensor({6}, DataType::kFLOAT32, GetDevice());
  const auto old = detached->Version();
  moved.SetData(copy, sizeof(float));
  EXPECT_GT(detached->Version(), old);
  EXPECT_EQ(moved.StorageOffset(), 1);
  EXPECT_EQ(moved.VersionCounter(), copy.VersionCounter());
  EXPECT_NE(detached->VersionCounter(), copy.VersionCounter());
}

TEST_P(LayoutTest, OverlappingFlatCopiesUseSnapshot) {
  float data[] = {1, 2, 3, 4};
  Tensor x(data, {4}, DataType::kFLOAT32, GetDevice());
  Tensor src(x, 0, {3}), dst(x, sizeof(float), {3});
  dst.CopyFrom(src);
  ExpectTensorFloatEqual(x.Detach(), {1, 1, 2, 3});
}
INFINI_TRAIN_REGISTER_TEST(LayoutTest);
}  // namespace
}  // namespace infini_train::test
