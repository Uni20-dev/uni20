#pragma once

#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/runtime.hpp>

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
    // Borrowed host storage must stay alive if a terminal fault prevents the drain.
    cuda::detail::hold_for_fatal_report(stream.device());
    cuda::detail::check_cleanup(cudaStreamSynchronize(stream.native_handle()), "drain cuSOLVER host memory",
                                stream.device());
    throw;
  }
}
} // namespace uni20::linalg::detail::cusolver_backend
