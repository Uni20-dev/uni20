#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief BLAS backend adapter for operation-tag GEMM dispatch.
 */

#include <uni20/config.hpp>
#if UNI20_HAS_MPLAPACK_MPREAL
#include "mpfr.hpp"
#endif

#if UNI20_BACKEND_BLAS
#if UNI20_HAS_BLIS_GEMM
#include <uni20/backend/blas/blis/operations.hpp>
#endif
#include <uni20/linalg/blas/gemm.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/matrix_product_shape.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>
#include <uni20/tensor/layout.hpp>
#include <uni20/tensor/output.hpp>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace uni20::linalg
{
namespace detail::blas_backend
{

template <class OutputTensor>
using output_mdspec_t = std::remove_cvref_t<decltype(uni20::mdspec_of(std::declval<OutputTensor&>()))>;

template <class OutputTensor> using output_mdspan_t = uni20::host_write_mdspan_t<output_mdspec_t<OutputTensor>>;

template <class OutputTensor, class LhsMdspan, class RhsMdspan>
concept HostAssignProductAccess = uni20::HostWritableMdspec<output_mdspec_t<OutputTensor>> &&
                                  uni20::HostReadableMdspec<LhsMdspan> && uni20::HostReadableMdspec<RhsMdspan>;

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
consteval bool gemm_mdspan_types_compatible()
{
  using output_span = uni20::host_write_mdspan_t<OutputMdspan>;
  using lhs_span = uni20::host_read_mdspan_t<LhsMdspan>;
  using rhs_span = uni20::host_read_mdspan_t<RhsMdspan>;
  return requires(output_span& output, Scalar alpha, lhs_span& lhs, rhs_span& rhs) {
    { uni20::linalg::blas::try_gemm(output, alpha, lhs, rhs, alpha) } -> std::same_as<KernelAttempt>;
  };
}

template <class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
consteval bool assign_product_types_compatible()
{
  using output_span = std::remove_cvref_t<decltype(uni20::mdspec_of(std::declval<OutputTensor&>()))>;
  return gemm_mdspan_types_compatible<output_span, Scalar, LhsMdspan, RhsMdspan>();
}

#if UNI20_HAS_BLIS_GEMM
template <class S>
void execute_strided_gemm(bool conj_a, bool conj_b, blas::MatrixStrides c, S* output, S alpha, blas::MatrixStrides a,
                          S const* lhs, blas::MatrixStrides b, S const* rhs, S beta, bool tile = true)
{
  auto call = [&](std::size_t i, std::size_t j, blas_int m, blas_int n) {
    ::uni20::blas::blis::Operations<S>::strided_gemm(
        conj_a, conj_b, m, n, a.cols, alpha, lhs + i * a.row_stride, a.row_stride, a.col_stride, rhs + j * b.col_stride,
        b.row_stride, b.col_stride, beta, output + i * c.row_stride + j * c.col_stride, c.row_stride, c.col_stride);
  };
  if (tile)
    blas::detail::for_each_gemm_tile<S>(c.rows, c.cols, a.cols, call);
  else
    call(0, 0, c.rows, c.cols);
}

// AOCL 6.0, one thread on fracton. For conj(A) B, copy plus GEMM won at
// orders 8 through 192 and for narrow outputs. Typed BLIS won at 256 and
// above, including short reductions. Use the same choice for output probes.
template <class Scalar, class C, class A, class B, class Invoke>
KernelAttempt try_strided_gemm(KernelAttempt attempt, C const& c, A const& a, B const& b, Invoke invoke)
{
  if constexpr (::uni20::detail::has_builtin_blas_real_backend_v<Scalar> ||
                ::uni20::detail::has_builtin_blas_complex_backend_v<Scalar>)
  {
    if (attempt == KernelAttempt::unsupported_layout ||
        (attempt == KernelAttempt::unsupported_transform && c.extent(0) >= 256 && c.extent(1) >= 256))
    {
      auto cs = blas::try_matrix_strides(c);
      auto as = blas::try_matrix_strides(a);
      auto bs = blas::try_matrix_strides(b);
      if (cs && as && bs)
      {
        invoke(*cs, *as, *bs);
        return KernelAttempt::success;
      }
    }
  }
  return attempt;
}
#endif

template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires uni20::HostWritableMdspec<OutputMdspan> && uni20::HostReadableMdspec<LhsMdspan> &&
           uni20::HostReadableMdspec<RhsMdspan>
KernelAttempt try_gemm(OutputMdspan& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta)
{
  auto output_access = acquire_host_write_access_sync(output);
  auto lhs_access = acquire_host_read_access_sync(lhs);
  auto rhs_access = acquire_host_read_access_sync(rhs);
  auto output_span = output_access.mdspan();
  auto lhs_span = lhs_access.mdspan();
  auto rhs_span = rhs_access.mdspan();
  auto attempt = uni20::linalg::blas::try_gemm(output_span, alpha, lhs_span, rhs_span, beta);
#if UNI20_HAS_BLIS_GEMM
  return try_strided_gemm<Scalar>(attempt, output_span, lhs_span, rhs_span, [&](auto c, auto a, auto b) {
    execute_strided_gemm<Scalar>(mdspan_needs_conjugation_v<decltype(lhs_span)>,
                                 mdspan_needs_conjugation_v<decltype(rhs_span)>, c, output_span.data_handle(), alpha, a,
                                 lhs_span.data_handle(), b, rhs_span.data_handle(), beta);
  });
#else
  return attempt;
#endif
}

template <class OutputTensor>
auto prepared_output_mapping(typename output_mdspan_t<OutputTensor>::extents_type const& extents) ->
    typename output_mdspan_t<OutputTensor>::mapping_type
{
  using output_span = output_mdspan_t<OutputTensor>;
  using storage_policy = uni20::tensor_storage_policy_t<OutputTensor>;
  if constexpr (requires { typename storage_policy::default_mapping_builder; })
  {
    using builder_type = typename storage_policy::default_mapping_builder;
    if constexpr (uni20::layout::mapping_builder_for<builder_type, typename output_span::layout_type,
                                                     typename output_span::extents_type>)
    {
      return builder_type{}(extents);
    }
  }
  return uni20::layout::make_mapping<typename output_span::layout_type>(extents);
}

template <class OutputTensor>
concept PreparedOutputProbeAvailable =
    std::default_initializable<typename output_mdspan_t<OutputTensor>::accessor_type> &&
    requires(typename output_mdspan_t<OutputTensor>::extents_type const& extents) {
      {
        prepared_output_mapping<OutputTensor>(extents)
      } -> std::same_as<typename output_mdspan_t<OutputTensor>::mapping_type>;
    };

template <class OutputTensor>
  requires PreparedOutputProbeAvailable<OutputTensor>
auto prepared_output_probe(matrix_product_extents const& shape)
{
  using output_span = output_mdspan_t<OutputTensor>;
  auto const extents = uni20::convert_tensor_extents<typename output_span::extents_type>(shape);
  using probe = uni20::mdspec<typename output_span::element_type, typename output_span::extents_type,
                              typename output_span::layout_type, typename output_span::accessor_type, std::nullptr_t>;
  return probe{nullptr, prepared_output_mapping<OutputTensor>(extents), typename output_span::accessor_type{}};
}

template <class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
KernelAttempt probe_assign_product(matrix_product_extents const& shape, LhsMdspan& lhs, RhsMdspan& rhs)
{
  if constexpr (!PreparedOutputProbeAvailable<OutputTensor>)
  {
    return KernelAttempt::unsupported_layout;
  }
  else
  {
    auto output_span = prepared_output_probe<OutputTensor>(shape);
    auto attempt = uni20::linalg::blas::probe_gemm<Scalar>(output_span, lhs, rhs);
#if UNI20_HAS_BLIS_GEMM
    return try_strided_gemm<Scalar>(attempt, output_span, lhs, rhs, [](auto, auto, auto) {});
#else
    return attempt;
#endif
  }
}

} // namespace detail::blas_backend

/// \brief Report BLAS eligibility for host-accessible mdspec GEMM operands.
template <uni20::MutableRankedMdspecLike<2> OutputMdspan, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires BlasScalar<Scalar> && uni20::HostWritableMdspec<OutputMdspan> && uni20::HostReadableMdspec<LhsMdspan> &&
           uni20::HostReadableMdspec<RhsMdspan>
consteval auto kernel_accepts_types(BlasBackend const&, gemm_op const&, OutputMdspan&, Scalar const&, LhsMdspan&,
                                    RhsMdspan&, Scalar const&)
{
  if constexpr (detail::blas_backend::gemm_mdspan_types_compatible<OutputMdspan, Scalar, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

// Overload resolution: select the native BLAS implementation alongside the binary80 overload.
/// \brief Resolve host access and invoke the BLAS GEMM adapter.
template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
  requires BlasScalar<Scalar>
KernelAttempt try_kernel(BlasBackend, gemm_op const&, OutputMdspan& output, Scalar alpha, LhsMdspan& lhs,
                         RhsMdspan& rhs, Scalar beta)
{
  return detail::blas_backend::try_gemm(output, alpha, lhs, rhs, beta);
}

/// \brief Report BLAS eligibility for replaceable-output tensor matrix products.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires BlasScalar<Scalar> && detail::blas_backend::HostAssignProductAccess<OutputTensor, LhsMdspan, RhsMdspan>
consteval auto kernel_accepts_types(BlasBackend const&, assign_product_op const&, OutputTensor&, Scalar const&,
                                    LhsMdspan&, RhsMdspan&)
{
  if constexpr (detail::blas_backend::assign_product_types_compatible<OutputTensor, Scalar, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

// Overload resolution: select the native BLAS implementation alongside the binary80 overload.
/// \brief Probe and lower a replaceable-output tensor matrix product to BLAS GEMM.
/// \details A mismatched output is represented by prospective mdspec metadata
///          during the BLAS runtime probe. Input mappings and accessor state are
///          inspected without acquiring host access. The real output is prepared
///          only after every instance, layout, and transform check succeeds.
template <class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
  requires BlasScalar<Scalar>
KernelAttempt try_kernel(BlasBackend, assign_product_op const&, OutputTensor& output, Scalar alpha, LhsMdspan& lhs,
                         RhsMdspan& rhs)
{
  auto const shape = detail::matrix_product_shape(lhs, rhs);
  if (uni20::tensor_extents_equal(output.extents(), shape))
  {
    auto output_span = uni20::mdspec_of(output);
    return detail::blas_backend::try_gemm(output_span, alpha, lhs, rhs, Scalar{});
  }

  if constexpr (!uni20::ResizableTensorOutput<OutputTensor>)
  {
    return KernelAttempt::unsupported_shape;
  }

  KernelAttempt const probe = detail::blas_backend::probe_assign_product<OutputTensor, Scalar>(shape, lhs, rhs);
  if (!kernel_attempt_succeeded(probe)) return probe;

  uni20::prepare_output(output, shape);
  auto output_span = uni20::mdspec_of(output);
  KernelAttempt const attempt = detail::blas_backend::try_gemm(output_span, alpha, lhs, rhs, Scalar{});
  CHECK(kernel_attempt_succeeded(attempt));
  return attempt;
}

/// \brief Report BLAS eligibility for a deferred Tensor matrix-product output.
template <uni20::MutableRankedTensorView<2> OutputTensor, class Scalar, uni20::RankedMdspecLike<2> LhsMdspan,
          uni20::RankedMdspecLike<2> RhsMdspan>
  requires BlasScalar<Scalar> && detail::blas_backend::HostAssignProductAccess<OutputTensor, LhsMdspan, RhsMdspan> &&
           requires(async::shared_storage<OutputTensor>& storage, detail::matrix_product_extents const& shape) {
             uni20::prepare_output(storage, shape);
           }
consteval auto kernel_accepts_types(BlasBackend const&, assign_product_op const&, async::shared_storage<OutputTensor>&,
                                    Scalar const&, LhsMdspan&, RhsMdspan&)
{
  if constexpr (detail::blas_backend::assign_product_types_compatible<OutputTensor, Scalar, LhsMdspan, RhsMdspan>())
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

// Overload resolution: select the native BLAS implementation alongside the binary80 overload.
/// \brief Probe BLAS GEMM before constructing or resizing a deferred host output.
template <class OutputTensor, class Scalar, class LhsMdspan, class RhsMdspan>
  requires BlasScalar<Scalar>
KernelAttempt try_kernel(BlasBackend backend, assign_product_op const&,
                         async::shared_storage<OutputTensor>& output_storage, Scalar alpha, LhsMdspan& lhs,
                         RhsMdspan& rhs)
{
  if (output_storage.constructed()) return try_kernel(backend, assign_product_op{}, *output_storage, alpha, lhs, rhs);

  auto const shape = detail::matrix_product_shape(lhs, rhs);
  KernelAttempt const probe = detail::blas_backend::probe_assign_product<OutputTensor, Scalar>(shape, lhs, rhs);
  if (!kernel_attempt_succeeded(probe)) return probe;

  auto& output = uni20::prepare_output(output_storage, shape);
  auto output_span = uni20::mdspec_of(output);
  KernelAttempt const attempt = detail::blas_backend::try_gemm(output_span, alpha, lhs, rhs, Scalar{});
  CHECK(kernel_attempt_succeeded(attempt));
  return attempt;
}

} // namespace uni20::linalg

#endif // UNI20_BACKEND_BLAS
