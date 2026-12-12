#include <stdint.h>

#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/layout_feedback.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "tests/common/test_utils.h"

namespace infini_train::test {
namespace {
using Shape = std::vector<int64_t>;
thread_local std::vector<LayoutEvent> events;
void ObserveLayout(const LayoutEvent &event) { events.push_back(event); }

class ViewStrideTest : public InfiniTrainTest {
 protected:
  std::shared_ptr<Tensor> Range(const Shape &shape) {
    std::vector<float> data(
        std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>()));
    std::iota(data.begin(), data.end(), 0.0f);
    return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32,
                                    GetDevice());
  }
};

TEST_P(ViewStrideTest, ComposedAliasesKeepStorageAlive) {
  auto x = Range({2, 3, 4});
  auto y = x->Permute({1, 0, -1})->Narrow(0, -2, 2)->Slice(-1, 1, 4, 2);
  EXPECT_EQ(y->Dims(), (Shape{2, 2, 2}));
  EXPECT_EQ(y->Strides(), (Shape{4, 12, 2}));
  EXPECT_EQ(y->StorageOffset(), 5);
  EXPECT_EQ(y->DataPtr(), static_cast<float *>(x->DataPtr()) + 5);
  EXPECT_TRUE(y->SharesStorageWith(*x));
  EXPECT_FALSE(y->IsContiguous());
  auto detached = y->Detach();
  EXPECT_EQ(detached->Strides(), y->Strides());
  x.reset();
  y.reset();
  ExpectTensorFloatEqual(detached, {5, 7, 17, 19, 9, 11, 21, 23});
}

TEST_P(ViewStrideTest, ViewAndReshapeBoundaries) {
  auto x = Range({2, 6});
  EXPECT_EQ(x->Contiguous().get(), x.get());
  auto y = x->Slice(-1, 0, 6, 2)->View({-1});
  EXPECT_TRUE(y->SharesStorageWith(*x));
  EXPECT_EQ(y->Stride(0), 2);
  auto transposed = x->Transpose(0, 1);
  auto flat = transposed->Reshape({12});
  EXPECT_TRUE(flat->IsContiguous());
  EXPECT_FALSE(flat->SharesStorageWith(*x));
  ExpectTensorFloatEqual(flat, {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11});
  auto narrow = x->Narrow(1, 1, 4)->View({2, 2, 2});
  EXPECT_EQ(narrow->Strides(), (Shape{6, 2, 1}));
  EXPECT_TRUE(narrow->Unsqueeze(1)->Squeeze(1)->SharesStorageWith(*x));
}

TEST_P(ViewStrideTest, EmptyAndScalar) {
  auto x = Range({2, 4});
  auto empty = x->Slice(1, 3, 1);
  EXPECT_TRUE(empty->IsContiguous());
  EXPECT_EQ(empty->View({0, 1})->NumElements(), 0);
  EXPECT_EQ(empty->Chunk(3, 1).size(), 3);
  auto scalar = x->Narrow(0, 1, 1)->Narrow(1, 0, 1)->View({});
  EXPECT_EQ(scalar->NumElements(), 1);
  EXPECT_TRUE(scalar->Expand({2, 3})->HasInternalOverlap());
  ExpectTensorFloatEqual(scalar->Expand({2, 3}), 4.0f);
}

TEST_P(ViewStrideTest, WritesAndOverlappingCopies) {
  auto x = Range({2, 4});
  x->Narrow(1, 1, 3)->CopyFrom(x->Narrow(1, 0, 3));
  ExpectTensorFloatEqual(x, {0, 0, 1, 2, 4, 4, 5, 6});
  x->Slice(1, 1, 4, 2)->Fill(-1.0f);
  ExpectTensorFloatEqual(x, {0, -1, 1, -1, 4, -1, 5, -1});
  x->Narrow(1, 2, 1)->Expand({2, 4})->Fill(9.0f);
  ExpectTensorFloatEqual(x, {0, -1, 9, -1, 4, -1, 9, -1});
}

TEST_P(ViewStrideTest, ExpandAndPermuteBackward) {
  auto x = Range({2, 1})->RequiresGrad();
  auto y = x->Expand({2, -1, 3})->Permute({1, 2, 0})->Contiguous();
  y->Backward(Range({2, 3, 2}));
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {15, 51});
}

TEST_P(ViewStrideTest, UnusedOutputsAndRepeatedEdges) {
  auto x = Range({2, 5})->RequiresGrad();
  auto parts = x->Chunk(3, -1);
  ASSERT_EQ(parts.size(), 3);
  EXPECT_EQ(parts.back()->Dims(), (Shape{2, 1}));
  auto unused = parts[0]->Neg();
  auto y = parts[1] + parts[1];
  auto dy = Range({2, 2})->Transpose(0, 1);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {0, 0, 0, 4, 0, 0, 0, 2, 6, 0});
  ExpectTensorFloatEqual(dy, {0, 2, 1, 3});
}

TEST_P(ViewStrideTest, SplitPromotesMixedPrecisionGradients) {
  auto x = Range({2, 5})->RequiresGrad();
  auto split = std::make_shared<autograd::Split>(Shape{2, 1, 2}, 1);
  split->Apply({x});
  auto left = std::make_shared<Tensor>(Range({2, 2})->To(DataType::kBFLOAT16));
  auto dx = split->Backward({left, nullptr, Range({2, 2})->Transpose(0, 1)})[0];
  ASSERT_EQ(dx->Dtype(), DataType::kFLOAT32);
  ExpectTensorFloatEqual(dx, {0, 1, 0, 0, 2, 2, 3, 0, 1, 3});
}

TEST_P(ViewStrideTest, OverlappingSlicesAndOptimizer) {
  auto x = Range({2, 4})->RequiresGrad();
  optimizers::SGD optimizer(std::vector<std::shared_ptr<Tensor>>{x}, 0.5f);
  auto a = x->Narrow(1, 0, 2);
  auto b = x->Slice(1, 1, 4, 2);
  auto y = a + b;
  auto dy = Range({2, 2});
  dy->Fill(1.0f);
  y->Backward(dy);
  ASSERT_NE(x->grad(), nullptr);
  ExpectTensorFloatEqual(x->grad(), {1, 2, 0, 1, 1, 2, 0, 1});
  optimizer.Step();
  ExpectTensorFloatEqual(b, {0, 2.5f, 4, 6.5f});
}

TEST_P(ViewStrideTest, FeedbackAndForcedWriteback) {
  auto x = Range({2, 4});
  events.clear();
  SetLayoutMode(LayoutMode::kForceContiguous);
  SetLayoutObserver(ObserveLayout);
  auto y = x->Slice(1, 1, 4, 2);
  EXPECT_TRUE(events.empty());
  y->Fill(42.0f);
  SetLayoutObserver(nullptr);
  SetLayoutMode(LayoutMode::kAuto);
  ASSERT_EQ(events.size(), 1);
  EXPECT_EQ(events[0].op, "Fill");
  EXPECT_EQ(events[0].offset, 1);
  EXPECT_EQ(events[0].strides, (Shape{4, 2}));
  EXPECT_EQ(events[0].reason, "forced");
  EXPECT_EQ(events[0].copied_bytes, 4 * sizeof(float));
  ExpectTensorFloatEqual(x, {0, 42, 2, 42, 4, 42, 6, 42});
}

TEST_P(ViewStrideTest, RejectsInvalidLayoutsAndStaleSavedData) {
  if (IsAccelerator())
    GTEST_SKIP() << "Death tests run before CUDA initialization";
  auto x = Range({2, 3})->RequiresGrad();
  EXPECT_DEATH(x->Transpose(0, 1)->View({6}), "incompatible");
  EXPECT_DEATH(x->Slice(0, 0, 1, 0), "positive");
  EXPECT_DEATH(x->Permute({0, 0}), "Duplicate");
  EXPECT_DEATH(x->View({-1, -1}), "inferred");
  EXPECT_DEATH(x->Narrow(0, 0, 1)->Expand({2, 3})->CopyFrom(x), "expanded");
  EXPECT_DEATH(
      {
        SetLayoutMode(LayoutMode::kStrict);
        x->Transpose(0, 1)->Neg();
      },
      "dense kernel");
  auto y = x->Pow(2);
  EXPECT_DEATH(
      {
        x->SetData(*Range({6}), 0);
        y->Backward(Range({2, 3}));
      },
      "modified in-place");
  x->Detach()->Slice(0, 0, 1)->Fill(0.0f);
  EXPECT_DEATH(y->Backward(Range({2, 3})), "modified in-place");
}
TEST_P(ViewStrideTest, LongAndMultiAxisBFloatExpand) {
  auto x = std::make_shared<Tensor>(Shape{1}, DataType::kBFLOAT16, GetDevice(),
                                    true);
  auto y = x->Expand({131072});
  auto dy = std::make_shared<Tensor>(y->Dims(), y->Dtype(), GetDevice());
  dy->Fill(1.0f);
  y->Backward(dy);
  ASSERT_EQ(x->grad()->Dtype(), DataType::kBFLOAT16);
  ExpectTensorFloatEqual(x->grad()->To(DataType::kFLOAT32).Detach(), 131072.0f);
  auto z = std::make_shared<Tensor>(Shape{1, 2, 1}, DataType::kBFLOAT16,
                                    GetDevice(), true);
  auto expanded = z->Expand({4, 2, 512});
  auto upstream =
      std::make_shared<Tensor>(expanded->Dims(), z->Dtype(), GetDevice());
  upstream->Fill(1.0f);
  expanded->Backward(upstream);
  ExpectTensorFloatEqual(z->grad()->To(DataType::kFLOAT32).Detach(), 2048.0f);
}

TEST_P(ViewStrideTest, EmptyViewsAndPartialSplit) {
  auto x = Range({2, 4})->RequiresGrad();
  auto empty = x->Slice(1, 3, 3);
  auto out = empty->Add(empty)->RepeatInterleave(3, -1);
  out->Backward(out->Detach());
  ExpectTensorFloatEqual(x->grad(), 0.0f);
  auto parts = x->Split(Shape{1, 0, 1, 1, 1}, 1);
  auto ones = Range({2, 1});
  ones->Fill(1.0f);
  parts[2]->Backward(ones);
  ExpectTensorFloatEqual(x->grad(), {0, 1, 0, 0, 0, 1, 0, 0});
  auto zero = x->Split(Shape{0, 4}, 1)[0];
  zero->Backward(zero->Detach());
  ExpectTensorFloatEqual(x->grad(), {0, 1, 0, 0, 0, 1, 0, 0});
}

TEST_P(ViewStrideTest, CrossDeviceLogicalCopies) {
  const float values[] = {0, 1, 2, 3, 4, 5, 6, 7};
  auto host = std::make_shared<Tensor>(values, Shape{2, 4}, DataType::kFLOAT32);
  auto target = Range({2, 4});
  target->Slice(1, 0, 4, 2)->CopyFrom(host->Slice(1, 1, 4, 2)->Transpose(0, 1));
  host->Fill(-1.0f);
  host->Slice(1, 1, 4, 2)->CopyFrom(target->Slice(1, 0, 4, 2));
  ExpectTensorFloatEqual(host, {-1, 1, -1, 5, -1, 3, -1, 7});
}

TEST_P(ViewStrideTest, ContiguousLeafAndAdamWriteback) {
  auto base = Range({2, 4});
  auto x = base->Slice(1, 0, 4, 2)->Detach()->RequiresGrad();
  auto dy = Range({2, 2});
  dy->Fill(1.0f);
  dy->RequiresGrad()->Contiguous()->Backward(x->Detach());
  ExpectTensorFloatEqual(dy->grad(), {0, 2, 4, 6});
  x->Backward(dy->Detach());
  optimizers::Adam opt(std::vector<std::shared_ptr<Tensor>>{x}, 0.1f);
  opt.Step();
  ExpectTensorNear(base, {-0.1f, 1, 1.9f, 3, 3.9f, 5, 5.9f, 7}, 1e-5f);
  auto zero = x->Slice(0, 0, 0)->Detach()->RequiresGrad();
  zero->Backward(zero->Detach());
  optimizers::Adam(std::vector<std::shared_ptr<Tensor>>{zero}).Step();
}

INFINI_TRAIN_REGISTER_TEST(ViewStrideTest);
}  // namespace
}  // namespace infini_train::test
