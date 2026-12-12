#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infini_train {
class Tensor;

enum class TensorAccess { kRead, kWrite, kReadWrite };

// Roles are positional, including non-tensor arguments. Omitted slots are
// read-only. Keep the descriptor cheap to copy with a KernelFunction.
class KernelLayout {
 public:
  explicit KernelLayout(bool strided = false,
                        std::initializer_list<TensorAccess> roles = {});
  static KernelLayout ForRegistration(std::string_view name, bool strided);
  TensorAccess Access(size_t index) const;
  bool strided;

 private:
  uint64_t writes_ = 0;
  uint64_t outputs_ = 0;
};

enum class LayoutMode { kAuto, kForceContiguous, kStrict };

struct LayoutEvent {
  std::string op;
  size_t argument;
  std::string device;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
  int64_t offset;
  std::string reason;
  size_t copied_bytes;
};

using LayoutObserver = void (*)(const LayoutEvent &);
void SetLayoutObserver(LayoutObserver observer);
void SetLayoutMode(LayoutMode mode);
bool ForceContiguous();
std::shared_ptr<Tensor> MaterializeInput(const std::shared_ptr<Tensor> &input,
                                         std::string_view op, size_t argument,
                                         std::string_view reason);

std::shared_ptr<Tensor> MaterializeOutput(const std::shared_ptr<Tensor> &input,
                                          std::string_view op, size_t argument,
                                          std::string_view reason);

// Arguments belong to the invocation, never to the caller. Write targets
// use a temporary only if the kernel cannot directly update their layout.
class LayoutCall {
 public:
  LayoutCall(std::string_view name, const KernelLayout &layout);
  void Prepare(std::shared_ptr<Tensor> &tensor, size_t index);
  void Prepare(std::vector<std::shared_ptr<Tensor>> &tensors, size_t index);
  template <class T>
  void Prepare(T &, size_t) {}
  void Commit();

 private:
  std::string_view name_;
  const KernelLayout &layout_;
  std::vector<std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>>
      writes_;
};
}  // namespace infini_train
