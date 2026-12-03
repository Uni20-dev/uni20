#pragma once

#include <uni20/async/async.hpp>
#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/tensor/tensor.hpp>

namespace uni20::detail
{
template <class T>
concept StreamAllocatableCudaTensor =
    std::same_as<tensor_storage_policy_t<T>, CudaStorage> &&
    requires(T& out, tensor_extents_t<T> extents, CudaStorage::StreamAllocation alloc) {
      { out.storage().resources() } -> std::same_as<cuda::DeviceResources&>;
      T(uninitialized, alloc, extents);
      out.replace(uninitialized, extents, alloc);
    };

template <StreamAllocatableCudaTensor T, TensorView Input>
cuda::DeviceResources& cuda_output_resources(async::shared_storage<T>& storage, Input const& input)
{
  if (storage.constructed()) return storage->storage().resources();
  if constexpr (cuda::BufferMdspec<tensor_mdspec_t<Input>>)
    if (mdspec_of(input).data_descriptor()) return source_allocation_context(input);
  if constexpr (std::constructible_from<T, tensor_extents_t<T> const&>)
    return cuda::device_resources();
  else
    throw async::buffer_write_uninitialized{};
}

// Release the allocation lease before dispatch chooses its own backend and stream.
template <class T>
async::CudaTask co_allocate_cuda_output(async::shared_storage<T>& storage, tensor_extents_t<T> extents,
                                        cuda::DeviceResources& resources)
{
  co_await cuda::set_device(resources.device());
  cuda::Stream stream;
  if (!has_zero_extent(extents)) stream = co_await cuda::acquire_stream(resources.streams());
  CudaStorage::StreamAllocation allocation{resources, stream};
  if (storage.constructed())
    storage->replace(uninitialized, extents, allocation);
  else
    storage.emplace(uninitialized, allocation, extents);
}
} // namespace uni20::detail
