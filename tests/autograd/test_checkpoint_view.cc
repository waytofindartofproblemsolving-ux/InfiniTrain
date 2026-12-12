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
class CheckpointViewTest : public InfiniTrainTest {};

std::vector<std::shared_ptr<Tensor>> Square(
    const std::vector<std::shared_ptr<Tensor>> &inputs) {
  return {inputs[0]->Pow(2.0f)};
}

TEST_P(CheckpointViewTest, ReplayPreservesStrideAndStorageOffset) {
  for (bool reentrant : {false, true}) {
    const float data[] = {0, 1, 2, 3, 4, 5, 6, 7};
    auto base = std::make_shared<Tensor>(data, std::vector<int64_t>{2, 4},
                                         DataType::kFLOAT32, GetDevice());
    base->RequiresGrad();
    auto view = base->Slice(1, 1, 4, 2)->Transpose(0, 1);
    auto output = utils::checkpoint::Checkpoint(Square, {view}, reentrant)[0];
    ExpectTensorFloatEqual(output, {1, 25, 9, 49});
    auto grad =
        std::make_shared<Tensor>(view->Dims(), view->Dtype(), GetDevice());
    grad->Fill(1.0f);
    output->Backward(grad);
    ASSERT_NE(base->grad(), nullptr);
    ExpectTensorFloatEqual(base->grad(), {0, 2, 0, 6, 0, 10, 0, 14});
  }
}

TEST_P(CheckpointViewTest, ReplayRejectsWritesThroughAnotherAlias) {
  if (IsAccelerator()) GTEST_SKIP() << "Death tests use CPU only";
  for (bool reentrant : {false, true}) {
    auto base = std::make_shared<Tensor>(std::vector<int64_t>{2, 2},
                                         DataType::kFLOAT32, GetDevice(), true);
    base->Fill(1.0f);
    auto view = base->Transpose(0, 1);
    auto output = utils::checkpoint::Checkpoint(Square, {view}, reentrant)[0];
    base->Narrow(0, 0, 1)->Fill(2.0f);
    EXPECT_DEATH(output->Backward(base->Detach()),
                 "Checkpoint input was modified");
  }
}

INFINI_TRAIN_REGISTER_TEST(CheckpointViewTest);
}  // namespace
}  // namespace infini_train::test
