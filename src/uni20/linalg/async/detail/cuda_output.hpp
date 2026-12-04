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
template <class Out, class Extents>
async::CudaTask co_allocate_cuda_output_on_device(Out& out, Extents extents, cuda::DeviceResources& resources)
{
  co_await cuda::set_device(resources.device());
  cuda::Stream stream;
  if (!has_zero_extent(extents)) stream = co_await cuda::acquire_stream(resources.streams());
  CudaStorage::StreamAllocation allocation{resources, stream};
  if constexpr (requires { out.constructed(); })
  {
    if (out.constructed())
      out->replace(uninitialized, extents, allocation);
    else
      out.emplace(uninitialized, allocation, extents);
  }
  else
    out.replace(uninitialized, extents, allocation);
}

template <class Out, class Extents>
async::CudaTask co_allocate_cuda_output(Out& out, Extents extents, cuda::DeviceResources& resources)
{
  auto task = co_allocate_cuda_output_on_device(out, extents, resources);
  async::cuda_promise(task.handle()).bind_device(resources.device().ordinal());
  return task;
}
} // namespace uni20::detail
