#pragma once

#include <uni20/linalg/backends/lapack/self_adjoint_eigh.hpp>

#include <memory>

namespace uni20::linalg
{
namespace lapack_detail
{

// For COMPZ='I', STEDC needs at most n^2 + 4n + 1 real and 5n + 3 integer
// entries. The real bound also covers the separate n-by-n eigenvector array.
constexpr auto try_stedc_workspace(std::size_t n)
{
  auto const linear = try_lapack_workspace_size(n, 4, 1);
  return linear ? try_lapack_workspace_size(n, n, *linear) : std::nullopt;
}

// Match SYEVD/HEEVD scaling before reduction. Only the specified triangle is input.
template <uni20::LapackScalar S> auto scale_eigh_triangle(blas::BlasWritableMatrix<S> a, char uplo)
{
  using R = make_real_t<S>;
  R scratch{};
  auto const norm = [&] {
    if constexpr (uni20::LapackReal<S>)
      return uni20::lapack::lansy('M', uplo, a.rows, a.data, a.leading_dimension, &scratch);
    else
      return uni20::lapack::lanhe('M', uplo, a.rows, a.data, a.leading_dimension, &scratch);
  }();
  R const small = numeric_limits<R>::min() / numeric_limits<R>::epsilon();
  R const lower = math::sqrt(small);
  R const upper = math::sqrt(R{1} / small);
  if (norm == R{} || (norm >= lower && norm <= upper)) return R{1};
  R const scale = (norm < lower ? lower : upper) / norm;
  auto const n = static_cast<std::size_t>(a.rows);
  for (std::size_t j = 0; j < n; ++j)
  {
    auto* column = a.data + j * a.leading_dimension;
    auto const end = uplo == 'U' ? j + 1 : n;
    for (std::size_t i = uplo == 'U' ? 0 : j; i < end; ++i)
      column[i] *= scale;
  }
  return scale;
}

template <class Values, class Vectors, class Matrix>
KernelAttempt try_selected_eigh(selected_self_adjoint_eigh_op const& op, Values& values, Vectors& vectors,
                                Matrix& matrix)
{
  using scalar = typename Matrix::value_type;
  using real = uni20::make_real_t<scalar>;
  auto const n = static_cast<std::size_t>(matrix.extent(0));
  auto const order = uni20::blas::try_blas_int(n);
  if (!uni20::blas::is_valid_blas_int(order)) return KernelAttempt::unsupported_shape;
  auto const [first, last] = op.indices;
  CHECK(0 <= first && first <= last && std::cmp_less_equal(last, n));
  auto const count = static_cast<std::size_t>(last - first);
  CHECK(std::cmp_equal(matrix.extent(1), n));
  CHECK(std::cmp_equal(values.extent(0), count));
  CHECK(std::cmp_equal(vectors.extent(0), n));
  CHECK(std::cmp_equal(vectors.extent(1), count));
  if (count == 0) return KernelAttempt::success;

  auto a = blas::try_lapack_writable_matrix(matrix);
  auto z = blas::try_lapack_writable_matrix(vectors);
  auto w = blas::try_lapack_writable_vector(values);
  if (!a || !z || !w) return KernelAttempt::unsupported_layout;
  auto const lwork = try_stedc_workspace(n);
  auto const liwork = try_lapack_workspace_size(n, 5, 3);
  if (!lwork || !liwork) return KernelAttempt::unsupported_shape;
  auto const uplo = lapack_triangle(op.triangle);
  auto const k = static_cast<blas_int>(count);
  std::vector<real> d(n), e(n);
  std::vector<scalar> tau(n);
  auto reduce = [&](scalar* work, blas_int size) {
    if constexpr (uni20::LapackReal<scalar>)
      uni20::lapack::sytrd(uplo, order, a->data, a->leading_dimension, d.data(), e.data(), tau.data(), work, size);
    else
      uni20::lapack::hetrd(uplo, order, a->data, a->leading_dimension, d.data(), e.data(), tau.data(), work, size);
  };
  auto back_transform = [&](scalar* work, blas_int size) {
    if constexpr (uni20::LapackReal<scalar>)
      uni20::lapack::ormtr('L', uplo, 'N', order, k, a->data, a->leading_dimension, tau.data(), z->data,
                           z->leading_dimension, work, size);
    else
      uni20::lapack::unmtr('L', uplo, 'N', order, k, a->data, a->leading_dimension, tau.data(), z->data,
                           z->leading_dimension, work, size);
  };
  scalar reduce_query{}, transform_query{};
  reduce(&reduce_query, -1);
  back_transform(&transform_query, -1);
  auto const size = std::max(workspace_size(reduce_query), workspace_size(transform_query));
  auto work = std::make_unique_for_overwrite<scalar[]>(size);
  auto const scale = scale_eigh_triangle(*a, uplo);
  reduce(work.get(), size);

  // Inverse iteration can lose orthogonality for small eigenvalues even with INFO = 0.
  // Solve the real tridiagonal problem completely, then apply Q only to the requested columns.
  auto basis = std::make_unique_for_overwrite<real[]>(n * n);
  auto real_work = std::make_unique_for_overwrite<real[]>(*lwork);
  std::vector<blas_int> iwork(*liwork);
  uni20::lapack::stedc('I', order, d.data(), e.data(), basis.get(), order, real_work.get(), *lwork, iwork.data(),
                       *liwork);
  for (std::size_t j = 0; j < count; ++j)
  {
    w->data[j] = d[first + j] / scale;
    std::copy_n(basis.get() + (first + j) * n, n, z->data + j * z->leading_dimension);
  }
  back_transform(work.get(), size);
  return KernelAttempt::success;
}

} // namespace lapack_detail

/// \brief Identify host descriptors supported by the selected LAPACK eigensolver.
template <uni20::MutableRankedStridedMdspecLike<1> Values, uni20::MutableRankedStridedMdspecLike<2> Vectors,
          uni20::MutableRankedStridedMdspecLike<2> Matrix>
  requires uni20::HostWritableMdspec<Values> && uni20::HostWritableMdspec<Vectors> && uni20::HostWritableMdspec<Matrix>
consteval auto kernel_accepts_types(LapackBackend const&, selected_self_adjoint_eigh_op const&, Values&, Vectors&,
                                    Matrix&)
{
  using value_span = uni20::host_write_mdspan_t<Values>;
  using vector_span = uni20::host_write_mdspan_t<Vectors>;
  using matrix_span = uni20::host_write_mdspan_t<Matrix>;
  if constexpr (std::same_as<typename vector_span::value_type, typename matrix_span::value_type> &&
                uni20::DefaultAccessorMdspanLike<vector_span> &&
                lapack_detail::self_adjoint_eigh_acceptance<value_span, matrix_span>() != KernelTypeAcceptance::no)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Compute compact selected eigenpairs into distinct column-major host outputs.
template <class Values, class Vectors, class Matrix>
KernelAttempt try_kernel(LapackBackend, selected_self_adjoint_eigh_op const& op, Values& values, Vectors& vectors,
                         Matrix& matrix)
{
  return lapack_detail::with_host_write_mdspans(
      [&](auto& w, auto& z, auto& a) { return lapack_detail::try_selected_eigh(op, w, z, a); }, values, vectors,
      matrix);
}

} // namespace uni20::linalg
