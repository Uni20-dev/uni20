#pragma once

/**
 * \file tridiagonal_eigen.hpp
 * \ingroup linalg
 * \brief LAPACK backend for real symmetric tridiagonal eigensystems.
 */

#include "common.hpp"
#if UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
#include "packed_decomposition_capabilities.hpp"
#include <uni20/linalg/backends/packed_matrix.hpp>
#endif
#include <uni20/backend/blas/blas_int.hpp>
#include <uni20/backend/lapack/lapack.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>

#include <algorithm>
#include <concepts>
#include <span>
#include <type_traits>
#include <vector>

namespace uni20::linalg
{
/// \brief Real scalar types with a configured symmetric tridiagonal eigensolver.
template <class S>
concept TridiagonalEigenReal = uni20::LapackReal<S>
#if UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
                               || (Real<S> && packed_detail::EighScalar<S>)
#endif
    ;

namespace lapack_detail
{

/// \brief Report compile-time eligibility for resolved LAPACK tridiagonal eigensystem dispatch.
template <TridiagonalEigenReal Scalar, uni20::MutableRankedStridedMdspanLike<2> EigenvectorMdspan>
consteval auto tridiagonal_eigen_acceptance()
{
  using vector_scalar = std::remove_cv_t<typename EigenvectorMdspan::element_type>;
  if constexpr (std::same_as<vector_scalar, Scalar> && uni20::DefaultAccessorMdspanLike<EigenvectorMdspan>)
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Compute a real symmetric tridiagonal eigensystem through `sterf` or `steqr`.
template <class Scalar, uni20::MutableRankedStridedMdspanLike<2> EigenvectorMdspan>
KernelAttempt try_tridiagonal_eigen(symmetric_tridiagonal_eigen_op const& op, std::span<Scalar> diagonal,
                                    std::span<Scalar> subdiagonal, EigenvectorMdspan& eigenvectors)
{
  std::size_t const n = diagonal.size();
  CHECK(subdiagonal.size() + 1 == n || (n == 0 && subdiagonal.empty()));
  CHECK(!op.compute_vectors || (static_cast<std::size_t>(eigenvectors.extent(0)) == n &&
                                static_cast<std::size_t>(eigenvectors.extent(1)) == n));

  blas_int const order = uni20::blas::try_blas_int(n);
  if (!uni20::blas::is_valid_blas_int(order))
  {
    return KernelAttempt::unsupported_shape;
  }
  if (order == 0)
  {
    return KernelAttempt::success;
  }

  Scalar dummy{};
  Scalar* e = subdiagonal.empty() ? &dummy : subdiagonal.data();
  if (!op.compute_vectors)
  {
    uni20::lapack::sterf(order, diagonal.data(), e);
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(eigenvectors);
  if (!matrix)
  {
    return KernelAttempt::unsupported_layout;
  }

  CHECK_EQUAL(matrix->rows, order);
  CHECK_EQUAL(matrix->cols, order);
  auto const twice_order = lapack_detail::try_size_product(2, n);
  if (!twice_order)
  {
    return KernelAttempt::unsupported_shape;
  }
  std::size_t const work_size = std::max<std::size_t>(1, *twice_order - 2);
  std::vector<Scalar> work(work_size, Scalar{});
  uni20::lapack::steqr('I', order, diagonal.data(), e, matrix->data, matrix->leading_dimension, work.data());
  return KernelAttempt::success;
}
} // namespace lapack_detail

/// \brief Report eligibility for a host-accessible mdspec tridiagonal eigensystem.
template <TridiagonalEigenReal Scalar, uni20::MutableRankedStridedMdspecLike<2> EigenvectorMdspan, class... P>
  requires uni20::HostWritableMdspec<EigenvectorMdspan> &&
           ((has_runtime_precision_v<Scalar> && sizeof...(P) == 1 && (std::same_as<P, Precision> && ...)) ||
            (!has_runtime_precision_v<Scalar> && sizeof...(P) == 0))
consteval auto kernel_accepts_types(LapackBackend const&, symmetric_tridiagonal_eigen_op const&, std::span<Scalar>&,
                                    std::span<Scalar>&, EigenvectorMdspan&, P...)
{
  using vector_span = uni20::host_write_mdspan_t<EigenvectorMdspan>;
  constexpr auto acceptance = lapack_detail::tridiagonal_eigen_acceptance<Scalar, vector_span>();
  if constexpr (acceptance == KernelTypeAcceptance::no)
    return kernel_types_no;
  else
    return kernel_types_maybe;
}

/// \brief Resolve host access and run LAPACK tridiagonal eigenanalysis.
template <class Scalar, class EigenvectorMdspan, class... P>
KernelAttempt try_kernel(LapackBackend, symmetric_tridiagonal_eigen_op const& operation, std::span<Scalar> diagonal,
                         std::span<Scalar> subdiagonal, EigenvectorMdspan& eigenvectors, P... precision)
{
#if UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
  if constexpr (packed_detail::EighScalar<Scalar>)
  {
    // Use the same packed provider as dense eigh. Only the upper triangle is read.
    auto const p = packed_detail::working_precision<Scalar>(precision...);
    auto const n = diagonal.size();
    if (!n) return KernelAttempt::success;
    DenseMatrix<Scalar> work(n, n, p);
    for (std::size_t i = 0; i < n; ++i)
    {
      work[i, i] = scalar_at_precision<Scalar>(diagonal[i], p);
      if (i) work[i - 1, i] = scalar_at_precision<Scalar>(subdiagonal[i - 1], p);
    }
    // The original entries can carry more bits than the returned eigenvalues.
    if constexpr (has_runtime_precision_v<Scalar>)
      for (auto& entry : diagonal)
        entry.reset(p);
    mplapack::eigh(n, packed_detail::values(work), diagonal, operation.compute_vectors, 'U', p);
    if (operation.compute_vectors)
    {
      auto access = acquire_host_write_access_sync(eigenvectors);
      auto span = access.mdspan();
      packed_detail::unpack(work, span);
    }
    return KernelAttempt::success;
  }
  else
#endif
  {
    auto access = acquire_host_write_access_sync(eigenvectors);
    auto span = access.mdspan();
    return lapack_detail::try_tridiagonal_eigen(operation, diagonal, subdiagonal, span);
  }
}

} // namespace uni20::linalg
