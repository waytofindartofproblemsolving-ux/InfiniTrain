cmake_minimum_required(VERSION 3.28)
project(cuda_view_microbench LANGUAGES CXX)

# Use the same benchmark source for two independent InfiniTrain checkouts.
set(INFINITRAIN_SOURCE_DIR "" CACHE PATH "InfiniTrain checkout to benchmark")
if(NOT EXISTS "${INFINITRAIN_SOURCE_DIR}/infini_train/include/tensor.h")
  message(FATAL_ERROR "Pass -DINFINITRAIN_SOURCE_DIR=/path/to/InfiniTrain")
endif()
set(USE_CUDA ON)
add_subdirectory("${INFINITRAIN_SOURCE_DIR}" framework EXCLUDE_FROM_ALL)
add_executable(cuda_view_microbench cuda_view_microbench.cc)
set_target_properties(cuda_view_microbench PROPERTIES CXX_EXTENSIONS OFF)
target_compile_definitions(cuda_view_microbench PRIVATE "$<TARGET_PROPERTY:infini_train,COMPILE_DEFINITIONS>")
target_link_libraries(cuda_view_microbench PRIVATE InfiniTrain::infini_train_executable)
