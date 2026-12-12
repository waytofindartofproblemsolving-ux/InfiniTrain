#pragma once

#include <cstddef>
#include <map>
#include <ostream>
#include <string>
#include <string_view>
#include <type_traits>  // IWYU pragma: keep
#include <utility>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/device.h"
#include "infini_train/include/layout_feedback.h"
#ifdef PROFILE_MODE
#include "infini_train/include/profiler.h"
#endif

namespace infini_train {

class KernelFunction {
 public:
  template <typename FuncT>
  explicit KernelFunction(FuncT &&func, KernelLayout layout = KernelLayout())
      : func_ptr_(reinterpret_cast<void *>(func)), layout_(layout) {}

  // TODO(dcj): support auto-deduction of return type and parameter types
  template <typename RetT, class... ArgsT>
  RetT Call(ArgsT... args) const {
#ifdef PROFILE_MODE
    const auto &ctx = GetProfileContext();
    Profiler::Instance().StartRecord(ctx.name, ctx.device);
#endif

    LayoutCall layout(name_, layout_);
    size_t index = 0;
    (layout.Prepare(args, index++), ...);
    using FuncT = RetT (*)(ArgsT...);
    auto fn = reinterpret_cast<FuncT>(func_ptr_);

    if constexpr (std::is_void_v<RetT>) {
      fn(std::forward<ArgsT>(args)...);
      layout.Commit();
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return;
    } else {
      RetT ret = fn(std::forward<ArgsT>(args)...);
      layout.Commit();
#ifdef PROFILE_MODE
      Profiler::Instance().EndRecord(ctx.name, ctx.device);
#endif
      return ret;
    }
  }

 private:
  friend class Dispatcher;
  void *func_ptr_ = nullptr;
  std::string_view name_;
  KernelLayout layout_;
};

class Dispatcher {
 public:
  using KeyT = std::pair<Device::DeviceType, std::string>;

  static Dispatcher &Instance();

  bool HasKernel(const KeyT &key) const;

  const KernelFunction &GetKernel(KeyT key) const;

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel, bool strided = false) {
    Register(key, std::forward<FuncT>(kernel),
             KernelLayout::ForRegistration(key.second, strided));
  }

  template <typename FuncT>
  void Register(const KeyT &key, FuncT &&kernel, KernelLayout layout) {
    CHECK(!key_to_kernel_map_.contains(key))
        << "Kernel already registered: " << key.second
        << " on device: " << static_cast<int>(key.first);
    // Map keys are stable for the lifetime of registered kernels.
    auto it = key_to_kernel_map_.try_emplace(key, kernel, layout).first;
    it->second.name_ = it->first.second;
  }

  template <typename RetT, class... ArgsT>
  RetT Call(KeyT key, ArgsT... args) const {
    const auto &kernel = this->GetKernel(key);
#ifdef PROFILE_MODE
    SetProfileContext(key.second, key.first);
#endif
    return kernel.Call<RetT>(std::forward<ArgsT>(args)...);
  }

 private:
  std::map<KeyT, KernelFunction> key_to_kernel_map_;
};

}  // namespace infini_train

#define REGISTER_KERNEL_IMPL(device, kernel_name, kernel_func, strided)   \
  [[maybe_unused]] static const bool CAT(                                 \
      infini_train_kernel_,                                               \
      CAT(kernel_name, CAT(_registered_, __COUNTER__))) = []() {          \
    infini_train::Dispatcher::Instance().Register({device, #kernel_name}, \
                                                  kernel_func, strided);  \
    return true;                                                          \
  }();

#define REGISTER_KERNEL(device, kernel_name, kernel_func) \
  REGISTER_KERNEL_IMPL(device, kernel_name, kernel_func, false)
#define REGISTER_STRIDED_KERNEL(device, kernel_name, kernel_func) \
  REGISTER_KERNEL_IMPL(device, kernel_name, kernel_func, true)
