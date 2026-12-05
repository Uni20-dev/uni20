#pragma once

#include <limits>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/runtime.hpp>

namespace uni20::cuda
{
/// \brief Temporary device storage whose last use is enqueued on the supplied stream.
/// \pre The stream outlives the allocation. All uses are ordered on this stream.
template <class T> class StreamAllocation {
  public:
    StreamAllocation(cuda::Stream const& stream, std::size_t size, bool memory_pools_supported)
        : stream_(&stream), stream_ordered_(memory_pools_supported)
    {
      if (size == 0) return;
      CHECK(size <= std::numeric_limits<std::size_t>::max() / sizeof(T), size, sizeof(T));
      cuda::ScopedDevice guard(stream.device());
      if (stream_ordered_)
        cuda::check(cudaMallocAsync(reinterpret_cast<void**>(&data_), size * sizeof(T), stream.native_handle()),
                    "cudaMallocAsync CUDA workspace", stream.device());
      else
        cuda::check(cudaMalloc(reinterpret_cast<void**>(&data_), size * sizeof(T)), "cudaMalloc CUDA workspace",
                    stream.device());
    }

    StreamAllocation(StreamAllocation const&) = delete;
    StreamAllocation& operator=(StreamAllocation const&) = delete;
    ~StreamAllocation() noexcept
    {
      if (data_ == nullptr || detail::fatal_error_latched(stream_->device())) return;
      try
      {
        cuda::ScopedDevice guard(stream_->device());
        auto const status = stream_ordered_ ? cudaFreeAsync(data_, stream_->native_handle()) : cudaFree(data_);
        detail::check_cleanup(status, stream_ordered_ ? "cudaFreeAsync CUDA workspace" : "cudaFree CUDA workspace",
                              stream_->device());
      }
      catch (...)
      {
        PANIC("CUDA device selection failed while freeing CUDA workspace", stream_->device());
      }
    }

    [[nodiscard]] T* data() const noexcept { return data_; }

  private:
    cuda::Stream const* stream_ = nullptr;
    T* data_ = nullptr;
    bool stream_ordered_ = false;
};
} // namespace uni20::cuda
