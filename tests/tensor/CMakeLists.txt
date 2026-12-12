# ==========================================================================
# Tensor tests
# ==========================================================================
#
# File layout:
#   tests/tensor/*.cc            shared tests (compiled for all configured devices)
#   tests/tensor/cpu_only/*.cc   CPU-only tests (test_tensor_cpu_only target)

# Shared parameterized tests - produces one target per configured test device.
file(GLOB TENSOR_SHARED_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/test_*.cc)
infini_train_add_test_suite(test_tensor SOURCES ${TENSOR_SHARED_SOURCES})

# Run scripts/compare_tensor_views.py against this standalone exporter.
add_executable(export_tensor_views export_tensor_views.cc)
link_infini_train_exe(export_tensor_views)

# CPU-only tests — independent target.
file(GLOB TENSOR_CPU_ONLY_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/cpu_only/test_*.cc)
if(TENSOR_CPU_ONLY_SOURCES)
  infini_train_add_test(test_tensor_cpu_only
    SOURCES ${TENSOR_CPU_ONLY_SOURCES}
    LABELS cpu
  )
endif()
