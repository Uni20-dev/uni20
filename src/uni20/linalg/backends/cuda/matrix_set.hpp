#pragma once
#include <uni20/linalg/backends/cuda/affine_layout.hpp>
#include <uni20/linalg/backends/cuda/elementwise_arithmetic.hpp>
#include <uni20/linalg/backends/cuda/reference_job.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>

namespace uni20::linalg
{
namespace detail::cuda_reference
{
template <class S> struct MatrixSetJob : ReferenceJob
{
    cuda::CudaBufferView<S> output;
    S diag, off;
    MatrixRegion region;
    MatrixLayout layout{};
    void submit(cuda::Stream const& stream) const
    {
      cuda::ScopedDevice guard(stream.device());
      auto w = output.buffer().write_synchronized_with(stream);
      enqueue_matrix_set(layout, w.data() + output.element_offset(), diag, off, region, stream.native_handle(),
                         stream.device());
      cuda::AccessCompletion(stream).release(w);
    }
};
template <class M, class S> auto prepare_matrix_set(M& m, S diagonal, S off, MatrixRegion region)
{
  MatrixSetJob<S> job{{}, m.data_descriptor(), diagonal, off, region};
  if (!m.extent(0) || !m.extent(1)) return job;
  if (!m.mapping().is_unique())
  {
    job.attempt = KernelAttempt::unsupported_layout;
    return job;
  }
  uni20::detail::validate_cuda_descriptor_range(m);
  job.layout = matrix_layout(m);
  job.resources = &job.output.buffer().resources();
  return job;
}
} // namespace detail::cuda_reference
template <class M, class S>
consteval auto kernel_accepts_types(CudaReferenceBackend, matrix_set_op const&, M&, S const&, S const&)
{
  using namespace detail::cuda_reference;
  if constexpr (AffineInput<M, S, 2> && supports_elementwise_arithmetic<S> && is_raw_mutable_cuda_mdspec<M>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class Admission, class M, class S>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend, matrix_set_op const& op, M& m,
                                               S diag, S off)
{
  using namespace detail::cuda_reference;
  return admit_reference(admission, prepare_matrix_set(m, diag, off, op.region));
}
} // namespace uni20::linalg
