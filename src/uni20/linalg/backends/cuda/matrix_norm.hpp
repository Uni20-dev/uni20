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
template <class S> struct MatrixNormJob : ReferenceJob
{
    using R = make_real_t<S>;
    cuda::CudaBufferView<S const> matrix;
    cuda::CudaBufferView<R> result;
    R* host = nullptr;
    MatrixNorm kind{};
    MatrixLayout layout{};

    void submit(cuda::Stream const& stream) const
    {
      cuda::ScopedDevice guard(stream.device());
      std::optional<cuda::CudaBuffer<R>> temporary;
      if (host) temporary.emplace(*resources, 1, stream);
      auto& dest = host ? *temporary : result.buffer();
      auto write = dest.write_synchronized_with(stream);
      auto* out = write.data() + (host ? 0 : result.element_offset());
      std::optional<cuda::ReadAccess<S>> read;
      S const* input = nullptr;
      if (layout.rows && layout.columns)
      {
        if constexpr (std::same_as<S, R>)
          if (&dest == &matrix.buffer()) input = write.data();
        if (!input)
        {
          read.emplace(matrix.buffer().read_synchronized_with(stream));
          input = read->data();
        }
        input += matrix.element_offset();
      }
      enqueue_matrix_norm<R, Complex<S> ? 2 : 1>(layout, reinterpret_cast<R const*>(input), out, kind,
                                                 stream.native_handle(), stream.device());
      if (host)
      {
        cuda::check(cudaMemcpyAsync(host, out, sizeof(R), cudaMemcpyDeviceToHost, stream.native_handle()),
                    "copy requested matrix norm", stream.device());
        cuda::check(cudaStreamSynchronize(stream.native_handle()), "wait for requested matrix norm", stream.device());
      }
      cuda::AccessCompletion done(stream);
      done.release(write);
      if (read) done.release(*read);
    }
};
template <class O, class M> auto prepare_matrix_norm(O& out, M& m, MatrixNorm kind)
{
  using S = typename M::value_type;
  using R = make_real_t<S>;
  MatrixNormJob<S> job{};
  job.matrix = m.data_descriptor();
  job.kind = kind;
  if (m.extent(0) && m.extent(1))
  {
    uni20::detail::validate_cuda_descriptor_range(m);
    job.layout = matrix_layout(m);
  }
  if constexpr (std::same_as<O, R>)
  {
    if (!m.extent(0) || !m.extent(1))
    {
      out = R{};
      return job;
    }
    job.host = &out;
    job.resources = &job.matrix.buffer().resources();
  }
  else
  {
    uni20::detail::validate_cuda_descriptor_range(out);
    job.result = out.data_descriptor().offset_by(uni20::detail::mapping_origin(out.mapping()));
    job.resources = &job.result.buffer().resources();
    if (job.matrix && job.result.buffer().device() != job.matrix.buffer().device())
    {
      job.attempt = KernelAttempt::incompatible_devices;
      return job;
    }
  }
  return job;
}
template <class O, class R>
concept NormDestination = std::same_as<O, R> || (MutableRankedMdspecLike<O, 0> && is_raw_mutable_cuda_mdspec<O> &&
                                                 uni20::detail::StorageSpanMapping<typename O::mapping_type> &&
                                                 std::same_as<typename O::value_type, R>);
} // namespace detail::cuda_reference
template <class O, RankedMdspecLike<2> M>
consteval auto kernel_accepts_types(CudaReferenceBackend, matrix_norm_op const&, O&, M&)
{
  using S = typename M::value_type;
  using namespace detail::cuda_reference;
  if constexpr (supports_elementwise_arithmetic<S> && AffineInput<M, S, 2> && NormDestination<O, make_real_t<S>>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}
template <class Admission, class O, class M>
typename Admission::result_type prepare_kernel(Admission admission, CudaReferenceBackend, matrix_norm_op const& op,
                                               O& out, M& m)
{
  using namespace detail::cuda_reference;
  return admit_reference(admission, prepare_matrix_norm(out, m, op.kind));
}
} // namespace uni20::linalg
