#pragma once

#include <uni20/backend/cuda/buffer.hpp>

namespace uni20::linalg::detail::cusolver_backend
{
/// \brief Wait for submitted work before returning host storage to its owner, including on error.
/// \pre Borrowed host objects outlive this call and the stream's device is current.
template <class Submit> void submit_with_host_memory(cuda::Stream const& stream, Submit submit)
{
  try
  {
    submit();
    stream.synchronize();
  }
  catch (...)
  {
    cuda::detail::check_cuda_cleanup(cudaStreamSynchronize(stream.native_handle()), "drain cuSOLVER host memory",
                                     stream.device());
    throw;
  }
}
} // namespace uni20::linalg::detail::cusolver_backend
