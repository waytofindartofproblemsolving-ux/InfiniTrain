#include <stdint.h>

#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/precision_check_config.h"

namespace infini_train::test {
TEST(PrecisionStatsTest, ConvertsLowPrecisionAndBooleanValues) {
  auto &env = utils::PrecisionCheckEnv::Instance();
  const auto previous = env.GetConfig();
  utils::PrecisionCheckConfig config;
  config.level = utils::PrecisionCheckLevel::kFunction;
  config.output_path =
      ::testing::TempDir() + "infinitrain-stats-" +
      ::testing::UnitTest::GetInstance()->current_test_info()->name();
  env.Init(config);
  const float data[] = {1, 0, 1, 0};
  Tensor input(data, {4}, DataType::kFLOAT32);
  for (auto dtype : {DataType::kBFLOAT16, DataType::kBOOL}) {
    auto x = std::make_shared<Tensor>(input.To(dtype));
    x->View({2, 2});
  }
  int matching = 0;
  for (const auto &file :
       std::filesystem::directory_iterator(env.GetOutputPath())) {
    std::ifstream log(file.path());
    std::string line;
    while (std::getline(log, line))
      if (line.find("mean=0.5 [1, 0, 1, 0]") != std::string::npos) ++matching;
  }
  env.Init(previous);
  EXPECT_EQ(matching, 4);
}
}  // namespace infini_train::test
