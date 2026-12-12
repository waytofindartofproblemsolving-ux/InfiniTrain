#include "infini_train/include/layout_feedback.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/device.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/tensor_layout.h"

namespace infini_train {
namespace {
LayoutMode ReadMode() {
  const char *value = std::getenv("INFINITRAIN_LAYOUT_MODE");
  if (!value) return LayoutMode::kAuto;
  const std::string_view mode(value);
  if (mode == "force_contiguous") return LayoutMode::kForceContiguous;
  if (mode == "strict") return LayoutMode::kStrict;
  CHECK_EQ(mode, "auto") << "Invalid INFINITRAIN_LAYOUT_MODE";
  return LayoutMode::kAuto;
}

thread_local LayoutMode mode = ReadMode();
thread_local LayoutObserver observer = nullptr;

// No global lock or device synchronization. Summaries are per worker and
// emitted only when explicitly requested, including during model runs.
struct LayoutSummary {
  struct Counts {
    size_t calls = 0;
    size_t bytes = 0;
  };
  using Key = std::tuple<std::string, size_t, std::string, std::string>;
  std::map<Key, Counts> stats;
  ~LayoutSummary() {
    for (const auto &[key, counts] : stats) {
      const auto &[op, argument, device, reason] = key;
      std::fprintf(stderr, "[layout] %s %s[%zu] %s calls=%zu bytes=%zu\n",
                   device.c_str(), op.c_str(), argument, reason.c_str(),
                   counts.calls, counts.bytes);
    }
  }
};

void Report(const Tensor &t, std::string_view op, size_t argument,
            std::string_view reason, size_t bytes) {
  static const bool summarize = [] {
    const char *value = std::getenv("INFINITRAIN_LAYOUT_FEEDBACK");
    return value && std::string_view(value) == "1";
  }();
  if (summarize) {
    thread_local LayoutSummary summary;
    auto &counts = summary.stats[LayoutSummary::Key(
        op, argument, t.GetDevice().ToString(), reason)];
    ++counts.calls;
    counts.bytes += bytes;
  }
  if (observer) {
    observer({std::string(op), argument, t.GetDevice().ToString(), t.Dims(),
              t.Strides(), t.StorageOffset(), std::string(reason), bytes});
  }
}

}  // namespace

KernelLayout::KernelLayout(bool supports_strides,
                           std::initializer_list<TensorAccess> roles)
    : strided(supports_strides) {
  CHECK_LE(roles.size(), 64);
  size_t index = 0;
  for (auto role : roles) {
    const auto bit = uint64_t{1} << index++;
    if (role != TensorAccess::kRead) writes_ |= bit;
    if (role == TensorAccess::kWrite) outputs_ |= bit;
  }
}

KernelLayout KernelLayout::ForRegistration(std::string_view name,
                                           bool strided) {
  using enum TensorAccess;
  if (name == "Fill") return KernelLayout(strided, {kWrite});
  if (name == "AccumulateGrad")
    return KernelLayout(strided, {kRead, kRead, kReadWrite});
  if (name == "AdamAccumulateGrad")
    return KernelLayout(strided, {kRead, kReadWrite, kReadWrite, kReadWrite});
  return KernelLayout(strided);
}

TensorAccess KernelLayout::Access(size_t index) const {
  if (index >= 64 || !(writes_ & (uint64_t{1} << index)))
    return TensorAccess::kRead;
  return outputs_ & (uint64_t{1} << index) ? TensorAccess::kWrite
                                           : TensorAccess::kReadWrite;
}

void SetLayoutObserver(LayoutObserver value) { observer = value; }
void SetLayoutMode(LayoutMode value) { mode = value; }
bool ForceContiguous() { return mode == LayoutMode::kForceContiguous; }

std::shared_ptr<Tensor> MaterializeInput(const std::shared_ptr<Tensor> &input,
                                         std::string_view op, size_t argument,
                                         std::string_view reason) {
  if (!input || input->IsContiguous()) return input;
  Report(*input, op, argument, reason, input->SizeInBytes());
  CHECK(mode != LayoutMode::kStrict)
      << op << " argument " << argument << ": " << reason;
  auto copy = std::make_shared<Tensor>(input->Dims(), input->Dtype(),
                                       input->GetDevice());
  copy->CopyFrom(input);
  return copy;
}

std::shared_ptr<Tensor> MaterializeOutput(const std::shared_ptr<Tensor> &output,
                                          std::string_view op, size_t argument,
                                          std::string_view reason) {
  if (!output || output->IsContiguous()) return output;
  CHECK(!output->HasInternalOverlap()) << "Overlapping write in " << op;
  Report(*output, op, argument, reason, output->SizeInBytes());
  CHECK(mode != LayoutMode::kStrict)
      << op << " argument " << argument << ": " << reason;
  return std::make_shared<Tensor>(output->Dims(), output->Dtype(),
                                  output->GetDevice());
}

LayoutCall::LayoutCall(std::string_view name, const KernelLayout &layout)
    : name_(name), layout_(layout) {}

void LayoutCall::Prepare(std::shared_ptr<Tensor> &tensor, size_t index) {
  if (!tensor) return;
  const auto role = layout_.Access(index);
  const bool write = role != TensorAccess::kRead;
  if (write) {
    CHECK(!tensor->HasInternalOverlap()) << "Overlapping write in " << name_;
  }
  const bool contiguous = tensor->IsContiguous();
  if (contiguous || (layout_.strided && !ForceContiguous() &&
                     tensor->Dims().size() <= kMaxStridedDims)) {
    // Fallback writes update the destination version in Commit via CopyFrom.
    if (write) tensor->MarkModified();
    if (!contiguous) Report(*tensor, name_, index, "strided dispatch", 0);
    return;
  }
  auto prepare =
      role == TensorAccess::kWrite ? MaterializeOutput : MaterializeInput;
  auto dense = prepare(tensor, name_, index,
                       ForceContiguous() ? "forced"
                       : layout_.strided ? "rank limit"
                                         : "dense kernel");
  if (write) writes_.emplace_back(tensor, dense);
  tensor = std::move(dense);
}

void LayoutCall::Prepare(std::vector<std::shared_ptr<Tensor>> &tensors,
                         size_t index) {
  for (auto &t : tensors) Prepare(t, index);
}

void LayoutCall::Commit() {
  for (auto &[dst, src] : writes_) dst->CopyFrom(src);
}
}  // namespace infini_train
