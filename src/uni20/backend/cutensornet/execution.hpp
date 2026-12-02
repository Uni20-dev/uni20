#pragma once

#include "owner_thread.hpp"
#include <cutensornet.h>
#include <uni20/backend/cuda/resource_pool.hpp>
#include <uni20/backend/cuda/runtime.hpp>

#include <cstdint>
#include <functional>
#include <span>
#include <utility>

namespace uni20::cutensornet
{
namespace detail
{
/// Lives on the owner thread, including device selection and vendor cleanup.
class NativeHandle {
  public:
    explicit NativeHandle(int device);
    ~NativeHandle();
    NativeHandle(NativeHandle const&) = delete;
    NativeHandle& operator=(NativeHandle const&) = delete;
    [[nodiscard]] cutensornetHandle_t get() const noexcept { return handle_; }

  private:
    cuda::ScopedDevice device_;
    cutensornetHandle_t handle_{};
};
} // namespace detail

/// \brief Reusable cuTensorNet context with a dedicated host thread.
class Handle {
  public:
    explicit Handle(int device) : owner_(device) {}

    /// \brief Run a sequence of provider calls in one blocking hand-off.
    /// \details Nested calls on this owner execute inline. Exceptions propagate to the caller.
    ///          The native handle is borrowed for the callback and must stay on this thread.
    /// \throws std::logic_error if invoked from a different handle's owner thread.
    /// \note Retain the lease and all GPU resources until any submitted device work completes.
    template <class F> decltype(auto) invoke(F&& function) const
    {
      return owner_.invoke([&](detail::NativeHandle& native) -> decltype(auto) {
        return std::invoke(std::forward<F>(function), native.get());
      });
    }

    /// \brief Query the loaded cuTensorNet version on the owner thread.
    [[nodiscard]] std::size_t version() const;

    /// \brief Query cuTensorNet for the storage size in bytes of a dense column-major descriptor.
    [[nodiscard]] std::size_t tensor_storage_bytes(std::span<std::int64_t const> extents, cudaDataType_t type) const;

  private:
    mutable detail::OwnerThread<detail::NativeHandle> owner_;
};

using HandlePool = cuda::ResourcePool<Handle>;
/// \brief Return the lazy handle pool owned by these device resources.
/// \details Use pool.acquire() for synchronous code or co_await cuda::acquire_resource(pool) in a CudaTask.
[[nodiscard]] HandlePool& handle_pool(cuda::DeviceResources& resources);
} // namespace uni20::cutensornet
