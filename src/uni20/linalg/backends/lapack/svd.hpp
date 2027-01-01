#pragma once

/**
 * \file svd.hpp
 * \ingroup linalg
 * \brief LAPACK backend for exact dense singular value decompositions.
 */

#include "common.hpp"

#include <uni20/backend/blas/blas_int.hpp>
#include <uni20/backend/lapack/lapack.hpp>
#include <uni20/common/trace.hpp>
#include <uni20/config.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/blas/mdspan_matrix.hpp>
#include <uni20/linalg/blas/mdspan_vector.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/concepts.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::linalg
{
namespace lapack_detail
{
template <class Operation>
concept SvdOperation =
    std::same_as<std::remove_cvref_t<Operation>, singular_values_op> ||
    std::same_as<std::remove_cvref_t<Operation>, svd_left_op> ||
    std::same_as<std::remove_cvref_t<Operation>, svd_right_op> || std::same_as<std::remove_cvref_t<Operation>, svd_op>;

inline char svd_job(SvdVectorExtent extent)
{
  switch (extent)
  {
    case SvdVectorExtent::Reduced:
      return 'S';
    case SvdVectorExtent::Full:
      return 'A';
  }
  PANIC("invalid SvdVectorExtent", std::to_underlying(extent));
}

template <class MatrixMdspan> void set_identity(MatrixMdspan&& matrix)
{
  using scalar_type = std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>;
  for (std::size_t row = 0; row < static_cast<std::size_t>(matrix.extent(0)); ++row)
  {
    for (std::size_t column = 0; column < static_cast<std::size_t>(matrix.extent(1)); ++column)
    {
      matrix[row, column] = row == column ? scalar_type{1} : scalar_type{};
    }
  }
}

template <class SingularValueMdspan, class MatrixMdspan> consteval bool svd_base_types_supported()
{
  using matrix_scalar = std::remove_cv_t<typename MatrixMdspan::element_type>;
  using singular_value_scalar = std::remove_cv_t<typename SingularValueMdspan::element_type>;
  return uni20::LapackScalar<matrix_scalar> && uni20::LapackReal<singular_value_scalar> &&
         std::same_as<singular_value_scalar, uni20::make_real_t<matrix_scalar>> &&
         uni20::DefaultAccessorMdspanLike<SingularValueMdspan> && uni20::DefaultAccessorMdspanLike<MatrixMdspan>;
}

template <class FactorMdspan, class MatrixMdspan> consteval bool svd_factor_types_supported()
{
  using matrix_scalar = std::remove_cv_t<typename MatrixMdspan::element_type>;
  using factor_scalar = std::remove_cv_t<typename FactorMdspan::element_type>;
  return std::same_as<factor_scalar, matrix_scalar> && uni20::DefaultAccessorMdspanLike<FactorMdspan>;
}

template <uni20::LapackScalar Scalar, class MatrixHandle, class ValueHandle>
KernelAttempt call_gesvd(char jobu, char jobvt, std::size_t rank,
                         uni20::linalg::blas::BlasWritableMatrix<Scalar, MatrixHandle> const& matrix,
                         uni20::linalg::blas::BlasWritableVector<uni20::make_real_t<Scalar>, ValueHandle> const& values,
                         Scalar* left, blas_int left_leading_dimension, Scalar* right, blas_int right_leading_dimension)
{
  using real_type = uni20::make_real_t<Scalar>;
  Scalar work_query{};
  if constexpr (uni20::LapackReal<Scalar>)
  {
    uni20::lapack::gesvd(jobu, jobvt, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension, values.data,
                         left, left_leading_dimension, right, right_leading_dimension, &work_query, -1);
    blas_int const lwork = workspace_size(work_query);
    std::vector<Scalar> work(static_cast<std::size_t>(lwork), Scalar{});
    uni20::lapack::gesvd(jobu, jobvt, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension, values.data,
                         left, left_leading_dimension, right, right_leading_dimension, work.data(), lwork);
  }
  else
  {
    auto const rwork_size = try_size_product(5, rank);
    if (!rwork_size)
    {
      return KernelAttempt::unsupported_shape;
    }
    std::vector<real_type> rwork(std::max<std::size_t>(1, *rwork_size), real_type{});
    uni20::lapack::gesvd(jobu, jobvt, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension, values.data,
                         left, left_leading_dimension, right, right_leading_dimension, &work_query, -1, rwork.data());
    blas_int const lwork = workspace_size(work_query);
    std::vector<Scalar> work(static_cast<std::size_t>(lwork), Scalar{});
    uni20::lapack::gesvd(jobu, jobvt, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension, values.data,
                         left, left_leading_dimension, right, right_leading_dimension, work.data(), lwork,
                         rwork.data());
  }
  return KernelAttempt::success;
}

// GESVD rotates rows of VT. A byte stride divisible by a large power of two
// can concentrate those accesses in a few cache sets. Use an odd number of
// cache lines per column for the affected providers and types.
template <uni20::LapackScalar Scalar>
constexpr std::optional<blas_int> gesvd_padded_stride(std::size_t rank, std::size_t cols, std::size_t rows,
                                                      blas_int ldvt)
{
#if defined(UNI20_BLAS_VENDOR_OPENBLAS)
  constexpr std::size_t period = uni20::Complex<Scalar> ? 4096 : 1024;
#elif defined(UNI20_BLAS_VENDOR_BLIS)
  constexpr std::size_t period = 1024;
#else
  constexpr std::size_t period = 0;
#endif
  if constexpr (period != 0 && (uni20::detail::has_builtin_lapack_real_backend_v<Scalar> ||
                                uni20::detail::has_builtin_lapack_complex_backend_v<Scalar>))
  {
    // Very wide matrices can reduce to a square problem before the rotations.
    if (rank >= 128 && cols / 2 < rank && ldvt % (period / sizeof(Scalar)) == 0)
    {
      constexpr std::size_t line = 64 / sizeof(Scalar);
      return try_lapack_workspace_size(((rows + line - 1) / line) | 1, line);
    }
  }
  return std::nullopt;
}

template <uni20::LapackScalar Scalar, class MatrixHandle, class ValueHandle>
KernelAttempt run_gesvd(char jobu, char jobvt, std::size_t rank,
                        uni20::linalg::blas::BlasWritableMatrix<Scalar, MatrixHandle> const& matrix,
                        uni20::linalg::blas::BlasWritableVector<uni20::make_real_t<Scalar>, ValueHandle> const& values,
                        Scalar* left, blas_int left_leading_dimension, Scalar* right, blas_int right_leading_dimension)
{
  bool const overwrite = jobvt == 'O';
  auto const cols = static_cast<std::size_t>(matrix.cols);
  auto const rows = jobvt == 'A' ? cols : rank;
  auto const ldvt = overwrite ? matrix.leading_dimension : right_leading_dimension;
  auto const padded = gesvd_padded_stride<Scalar>(rank, cols, rows, ldvt);
  if (jobvt == 'N' || !padded)
    return call_gesvd(jobu, jobvt, rank, matrix, values, left, left_leading_dimension, right, right_leading_dimension);

  // For JOBVT='O', ask for a separate reduced factor and put it back in
  // the input allocation only after the provider has finished using A.
  auto const stride = static_cast<std::size_t>(*padded);
  auto const size = try_size_product(stride, cols);
  if (!size) return KernelAttempt::unsupported_shape;
  std::vector<Scalar> scratch(*size);
  auto const result = call_gesvd(jobu, overwrite ? 'S' : jobvt, rank, matrix, values, left, left_leading_dimension,
                                 scratch.data(), *padded);
  if (result != KernelAttempt::success) return result;
  auto* destination = overwrite ? matrix.data : right;
  for (std::size_t j = 0; j < cols; ++j)
    std::copy_n(scratch.data() + j * stride, rows, destination + j * ldvt);
  return result;
}

struct GesddAuxiliaryWorkspace
{
    std::size_t integer_work;
    std::size_t real_work;
};

/// \brief Validate the documented GESDD workspace bounds for full or reduced vectors.
/// \details Validate LWORK before querying the provider. Complex RWORK offsets are
///          also formed in LAPACK integers, even though no LRWORK is passed.
template <uni20::LapackScalar Scalar>
constexpr std::optional<GesddAuxiliaryWorkspace> try_gesdd_workspace(bool full, std::size_t rank, std::size_t largest)
{
  auto const iwork = try_lapack_workspace_size(rank, 8);
  if (!iwork) return std::nullopt;
  GesddAuxiliaryWorkspace result{.integer_work = static_cast<std::size_t>(*iwork), .real_work = 0};
  if constexpr (uni20::LapackReal<Scalar>)
  {
    auto const coefficient = try_lapack_workspace_size(rank, 4, full ? 6 : 7);
    if (!coefficient || !try_lapack_workspace_size(rank, static_cast<std::size_t>(*coefficient), full ? largest : 0))
      return std::nullopt;
  }
  else
  {
    auto const coefficient = try_lapack_workspace_size(rank, 1, full ? 2 : 3);
    if (!coefficient || !try_lapack_workspace_size(rank, static_cast<std::size_t>(*coefficient), full ? largest : 0))
      return std::nullopt;

    auto const square = try_lapack_workspace_size(rank, 5, 5);
    auto const rank_term = try_lapack_workspace_size(rank, 2, 1);
    if (!square || !rank_term) return std::nullopt;
    auto const rectangle = try_lapack_workspace_size(largest, 2, static_cast<std::size_t>(*rank_term));
    if (!rectangle) return std::nullopt;
    auto const rwork = try_lapack_workspace_size(rank, static_cast<std::size_t>(std::max(*square, *rectangle)));
    if (!rwork) return std::nullopt;
    result.real_work = static_cast<std::size_t>(*rwork);
  }
  return result;
}

// Only the solve can request a retry. The workspace query and illegal
// arguments always use the checked LAPACK error boundary.
struct GesddNonconvergence
{
    blas_int info;
};

inline void check_gesdd_solve(blas_int info, bool recover_nonconvergence)
{
  if (info > 0 && recover_nonconvergence) throw GesddNonconvergence{info};
  uni20::lapack::detail::check_convergence("gesdd", info);
}

template <uni20::LapackScalar Scalar, class Matrix, class Values>
KernelAttempt run_gesdd(char job, std::size_t rank, Matrix const& matrix, Values const& values, Scalar* left,
                        blas_int ldu, Scalar* right, blas_int ldvt, bool recover_nonconvergence = false)
{
  using Real = uni20::make_real_t<Scalar>;
  auto const largest = static_cast<std::size_t>(std::max(matrix.rows, matrix.cols));
  auto const auxiliary = try_gesdd_workspace<Scalar>(job == 'A', rank, largest);
  if (!auxiliary) return KernelAttempt::unsupported_shape;
  std::vector<blas_int> iwork(auxiliary->integer_work);
  std::vector<Real> rwork(auxiliary->real_work);
  auto run = [&](Scalar* work, blas_int lwork) {
    if constexpr (uni20::LapackReal<Scalar>)
      return uni20::lapack::unchecked::gesdd(job, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension,
                                             values.data, left, ldu, right, ldvt, work, lwork, iwork.data());
    else
      return uni20::lapack::unchecked::gesdd(job, matrix.rows, matrix.cols, matrix.data, matrix.leading_dimension,
                                             values.data, left, ldu, right, ldvt, work, lwork, rwork.data(),
                                             iwork.data());
  };
  Scalar query{};
  uni20::lapack::detail::check_convergence("gesdd", run(&query, -1));
  auto const lwork = workspace_size(query);
  std::vector<Scalar> work(static_cast<std::size_t>(lwork));
  check_gesdd_solve(run(work.data(), lwork), recover_nonconvergence);
  return KernelAttempt::success;
}

/// \brief Allocate the unrequested factor of a one-sided `gesdd` job, only for a shape `run_gesdd` accepts.
/// \return The zero-filled `rows x cols` storage, or an empty optional, with nothing allocated, when the
///         workspace bounds refuse the shape.
template <uni20::LapackScalar Scalar>
std::optional<std::vector<Scalar>> try_gesdd_scratch(bool full, std::size_t rank, std::size_t largest, std::size_t rows,
                                                     std::size_t cols)
{
  if (!try_gesdd_workspace<Scalar>(full, rank, largest)) return std::nullopt;
  return std::vector<Scalar>(rows * cols);
}

template <class SingularValueMdspan, class MatrixMdspan>
KernelAttempt try_singular_values_kernel(char jobu, char jobvt, SingularValueMdspan&& singular_values,
                                         MatrixMdspan&& matrix_work)
{
  using matrix_scalar = std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>;
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  CHECK_EQUAL(static_cast<std::size_t>(singular_values.extent(0)), rank);
  if (rank == 0)
  {
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(matrix_work);
  auto values = uni20::linalg::blas::try_lapack_writable_vector(singular_values);
  if (!matrix || !values)
  {
    return KernelAttempt::unsupported_layout;
  }

  blas_int const k = uni20::blas::try_blas_int(rank);
  if (!uni20::blas::is_valid_blas_int(k))
  {
    return KernelAttempt::unsupported_shape;
  }
  CHECK_EQUAL(values->size, k);
  return run_gesvd(jobu, jobvt, rank, *matrix, *values, static_cast<matrix_scalar*>(matrix->data), 1,
                   static_cast<matrix_scalar*>(matrix->data), 1);
}
} // namespace lapack_detail

namespace lapack_detail
{
/// \brief Report compile-time eligibility for resolved LAPACK singular values.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(singular_values_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Compute exact singular values through LAPACK `gesvd`.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(singular_values_op const&, SingularValueMdspan& singular_values, MatrixMdspan& matrix_work)
{
  return try_singular_values_kernel('N', 'N', singular_values, matrix_work);
}

/// \brief Report compile-time eligibility for resolved LAPACK left singular vectors.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> LeftMdspan, uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_left_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<LeftMdspan>, std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>() &&
                lapack_detail::svd_factor_types_supported<LeftMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Report compile-time eligibility for resolved input-overwriting LAPACK left singular vectors.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_left_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Compute singular values and left singular vectors through LAPACK `gesvd` or, for
///        `SvdDriver::DivideAndConquer`, `gesdd`.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> LeftMdspan, uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_left_op const& op, SingularValueMdspan& singular_values, LeftMdspan& left_singular_vectors,
                      MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default && op.driver != SvdDriver::DivideAndConquer)
  {
    return KernelAttempt::unsupported_instance;
  }
  CHECK(!op.overwrite_input);
  using matrix_scalar = std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>;
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = op.left == SvdVectorExtent::Full ? rows : rank;
  CHECK_EQUAL(static_cast<std::size_t>(singular_values.extent(0)), rank);
  CHECK_EQUAL(static_cast<std::size_t>(left_singular_vectors.extent(0)), rows);
  CHECK_EQUAL(static_cast<std::size_t>(left_singular_vectors.extent(1)), left_cols);
  if (rank == 0)
  {
    set_identity(left_singular_vectors);
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(matrix_work);
  auto values = uni20::linalg::blas::try_lapack_writable_vector(singular_values);
  auto left = uni20::linalg::blas::try_lapack_writable_matrix(left_singular_vectors);
  if (!matrix || !values || !left)
  {
    return KernelAttempt::unsupported_layout;
  }

  blas_int const k = uni20::blas::try_blas_int(rank);
  blas_int const left_columns = uni20::blas::try_blas_int(left_cols);
  if (!uni20::blas::is_valid_blas_int(k) || !uni20::blas::is_valid_blas_int(left_columns))
  {
    return KernelAttempt::unsupported_shape;
  }
  CHECK_EQUAL(values->size, k);
  CHECK_EQUAL(left->rows, matrix->rows);
  CHECK_EQUAL(left->cols, left_columns);
  if (op.driver == SvdDriver::DivideAndConquer)
  {
    // gesdd always computes both factors; the right factor goes to scratch and is dropped.
    // 'A' only when the left factor is wider than the rank, by sizes as in the svd_op kernel's `reduced` rule.
    bool const full = left->cols != k;
    blas_int const scratch_rows = full ? matrix->cols : k;
    auto scratch = try_gesdd_scratch<matrix_scalar>(full, rank, std::max(rows, cols),
                                                    static_cast<std::size_t>(scratch_rows), cols);
    if (!scratch) return KernelAttempt::unsupported_shape;
    return run_gesdd(full ? 'A' : 'S', rank, *matrix, *values, left->data, left->leading_dimension, scratch->data(),
                     scratch_rows);
  }
  return run_gesvd(svd_job(op.left), 'N', rank, *matrix, *values, left->data, left->leading_dimension,
                   static_cast<matrix_scalar*>(matrix->data), 1);
}

/// \brief Compute reduced left singular vectors in the matrix input allocation.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_left_op const& op, SingularValueMdspan& singular_values, MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default) return KernelAttempt::unsupported_instance;
  CHECK(op.overwrite_input);
  CHECK(op.left == SvdVectorExtent::Reduced);
  return try_singular_values_kernel('O', 'N', singular_values, matrix_work);
}

/// \brief Report compile-time eligibility for resolved LAPACK right singular vectors.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> RightAdjointMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_right_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<RightAdjointMdspan>, std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>() &&
                lapack_detail::svd_factor_types_supported<RightAdjointMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Report compile-time eligibility for resolved input-overwriting LAPACK right singular vectors.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_right_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Compute singular values and right singular vectors through LAPACK `gesvd` or, for
///        `SvdDriver::DivideAndConquer`, `gesdd`.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> RightAdjointMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_right_op const& op, SingularValueMdspan& singular_values,
                      RightAdjointMdspan& right_singular_vectors_adjoint, MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default && op.driver != SvdDriver::DivideAndConquer)
  {
    return KernelAttempt::unsupported_instance;
  }
  CHECK(!op.overwrite_input);
  using matrix_scalar = std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>;
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const right_rows = op.right == SvdVectorExtent::Full ? cols : rank;
  CHECK_EQUAL(static_cast<std::size_t>(singular_values.extent(0)), rank);
  CHECK_EQUAL(static_cast<std::size_t>(right_singular_vectors_adjoint.extent(0)), right_rows);
  CHECK_EQUAL(static_cast<std::size_t>(right_singular_vectors_adjoint.extent(1)), cols);
  if (rank == 0)
  {
    set_identity(right_singular_vectors_adjoint);
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(matrix_work);
  auto values = uni20::linalg::blas::try_lapack_writable_vector(singular_values);
  auto right = uni20::linalg::blas::try_lapack_writable_matrix(right_singular_vectors_adjoint);
  if (!matrix || !values || !right)
  {
    return KernelAttempt::unsupported_layout;
  }

  blas_int const k = uni20::blas::try_blas_int(rank);
  blas_int const right_rows_blas = uni20::blas::try_blas_int(right_rows);
  if (!uni20::blas::is_valid_blas_int(k) || !uni20::blas::is_valid_blas_int(right_rows_blas))
  {
    return KernelAttempt::unsupported_shape;
  }
  CHECK_EQUAL(values->size, k);
  CHECK_EQUAL(right->rows, right_rows_blas);
  CHECK_EQUAL(right->cols, matrix->cols);
  if (op.driver == SvdDriver::DivideAndConquer)
  {
    // gesdd always computes both factors; the left factor goes to scratch and is dropped.
    // 'A' only when the right factor is taller than the rank, by sizes as in the svd_op kernel's `reduced` rule.
    bool const full = right->rows != k;
    blas_int const scratch_cols = full ? matrix->rows : k;
    auto scratch = try_gesdd_scratch<matrix_scalar>(full, rank, std::max(rows, cols), rows,
                                                    static_cast<std::size_t>(scratch_cols));
    if (!scratch) return KernelAttempt::unsupported_shape;
    return run_gesdd(full ? 'A' : 'S', rank, *matrix, *values, scratch->data(), matrix->rows, right->data,
                     right->leading_dimension);
  }
  return run_gesvd('N', svd_job(op.right), rank, *matrix, *values, static_cast<matrix_scalar*>(matrix->data), 1,
                   right->data, right->leading_dimension);
}

/// \brief Compute reduced right singular vectors in the matrix input allocation.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_right_op const& op, SingularValueMdspan& singular_values, MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default) return KernelAttempt::unsupported_instance;
  CHECK(op.overwrite_input);
  CHECK(op.right == SvdVectorExtent::Reduced);
  return try_singular_values_kernel('N', 'O', singular_values, matrix_work);
}

/// \brief Report compile-time eligibility for resolved LAPACK exact SVD.
template <
    uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan, uni20::MutableRankedStridedMdspanLike<2> LeftMdspan,
    uni20::MutableRankedStridedMdspanLike<2> RightAdjointMdspan, uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_op const&, std::type_identity<SingularValueMdspan>, std::type_identity<LeftMdspan>,
                              std::type_identity<RightAdjointMdspan>, std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>() &&
                lapack_detail::svd_factor_types_supported<LeftMdspan, MatrixMdspan>() &&
                lapack_detail::svd_factor_types_supported<RightAdjointMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Report compile-time eligibility for a resolved input-overwriting LAPACK exact SVD.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> OtherFactorMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
consteval auto svd_acceptance(svd_op const&, std::type_identity<SingularValueMdspan>,
                              std::type_identity<OtherFactorMdspan>, std::type_identity<MatrixMdspan>)
{
  if constexpr (lapack_detail::svd_base_types_supported<SingularValueMdspan, MatrixMdspan>() &&
                lapack_detail::svd_factor_types_supported<OtherFactorMdspan, MatrixMdspan>())
  {
    return kernel_types_maybe;
  }
  else
  {
    return kernel_types_no;
  }
}

/// \brief Compute an exact dense SVD through LAPACK `gesvd` or, for `SvdDriver::DivideAndConquer`, `gesdd`.
/// \details `matrix_work` is destroyed. The returned right factor is the
///          transpose for real scalars and the conjugate transpose for complex
///          scalars, matching LAPACK's `VT` output. Every other driver is declined
///          as `unsupported_instance`.
template <
    uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan, uni20::MutableRankedStridedMdspanLike<2> LeftMdspan,
    uni20::MutableRankedStridedMdspanLike<2> RightAdjointMdspan, uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_op const& op, SingularValueMdspan& singular_values, LeftMdspan& left_singular_vectors,
                      RightAdjointMdspan& right_singular_vectors_adjoint, MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default && op.driver != SvdDriver::DivideAndConquer)
    return KernelAttempt::unsupported_instance;
  CHECK(op.overwrite == SvdOverwrite::None);
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  std::size_t const left_cols = op.left == SvdVectorExtent::Full ? rows : rank;
  std::size_t const right_rows = op.right == SvdVectorExtent::Full ? cols : rank;

  CHECK_EQUAL(static_cast<std::size_t>(singular_values.extent(0)), rank);
  CHECK_EQUAL(static_cast<std::size_t>(left_singular_vectors.extent(0)), rows);
  CHECK_EQUAL(static_cast<std::size_t>(left_singular_vectors.extent(1)), left_cols);
  CHECK_EQUAL(static_cast<std::size_t>(right_singular_vectors_adjoint.extent(0)), right_rows);
  CHECK_EQUAL(static_cast<std::size_t>(right_singular_vectors_adjoint.extent(1)), cols);
  if (rank == 0)
  {
    set_identity(left_singular_vectors);
    set_identity(right_singular_vectors_adjoint);
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(matrix_work);
  auto values = uni20::linalg::blas::try_lapack_writable_vector(singular_values);
  auto left = uni20::linalg::blas::try_lapack_writable_matrix(left_singular_vectors);
  auto right = uni20::linalg::blas::try_lapack_writable_matrix(right_singular_vectors_adjoint);
  if (!matrix || !values || !left || !right)
  {
    return KernelAttempt::unsupported_layout;
  }

  blas_int const k = uni20::blas::try_blas_int(rank);
  blas_int const left_columns = uni20::blas::try_blas_int(left_cols);
  blas_int const right_rows_blas = uni20::blas::try_blas_int(right_rows);
  if (!uni20::blas::is_valid_blas_int(k) || !uni20::blas::is_valid_blas_int(left_columns) ||
      !uni20::blas::is_valid_blas_int(right_rows_blas))
  {
    return KernelAttempt::unsupported_shape;
  }

  CHECK_EQUAL(values->size, k);
  CHECK_EQUAL(left->rows, matrix->rows);
  CHECK_EQUAL(left->cols, left_columns);
  CHECK_EQUAL(right->rows, right_rows_blas);
  CHECK_EQUAL(right->cols, matrix->cols);
  if (op.driver == SvdDriver::DivideAndConquer)
  {
    bool const reduced = left_cols == rank && right_rows == rank;
    if (!reduced && (left_cols != rows || right_rows != cols)) return KernelAttempt::unsupported_instance;
    return run_gesdd(reduced ? 'S' : 'A', rank, *matrix, *values, left->data, left->leading_dimension, right->data,
                     right->leading_dimension, op.recover_nonconvergence);
  }
  return run_gesvd(svd_job(op.left), svd_job(op.right), rank, *matrix, *values, left->data, left->leading_dimension,
                   right->data, right->leading_dimension);
}

/// \brief Compute an exact dense SVD with one reduced factor overwriting the input allocation.
template <uni20::MutableRankedStridedMdspanLike<1> SingularValueMdspan,
          uni20::MutableRankedStridedMdspanLike<2> OtherFactorMdspan,
          uni20::MutableRankedStridedMdspanLike<2> MatrixMdspan>
KernelAttempt try_svd(svd_op const& op, SingularValueMdspan& singular_values, OtherFactorMdspan& other_factor,
                      MatrixMdspan& matrix_work)
{
  if (op.driver != SvdDriver::Default) return KernelAttempt::unsupported_instance;
  using matrix_scalar = std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>;
  std::size_t const rows = static_cast<std::size_t>(matrix_work.extent(0));
  std::size_t const cols = static_cast<std::size_t>(matrix_work.extent(1));
  std::size_t const rank = std::min(rows, cols);
  CHECK_EQUAL(static_cast<std::size_t>(singular_values.extent(0)), rank);

  char jobu = 'N';
  char jobvt = 'N';
  bool const overwrite_left = op.overwrite == SvdOverwrite::Left;
  if (overwrite_left)
  {
    CHECK(op.left == SvdVectorExtent::Reduced);
    std::size_t const right_rows = op.right == SvdVectorExtent::Full ? cols : rank;
    CHECK_EQUAL(static_cast<std::size_t>(other_factor.extent(0)), right_rows);
    CHECK_EQUAL(static_cast<std::size_t>(other_factor.extent(1)), cols);
    jobu = 'O';
    jobvt = svd_job(op.right);
  }
  else
  {
    CHECK(op.overwrite == SvdOverwrite::Right);
    CHECK(op.right == SvdVectorExtent::Reduced);
    std::size_t const left_cols = op.left == SvdVectorExtent::Full ? rows : rank;
    CHECK_EQUAL(static_cast<std::size_t>(other_factor.extent(0)), rows);
    CHECK_EQUAL(static_cast<std::size_t>(other_factor.extent(1)), left_cols);
    jobu = svd_job(op.left);
    jobvt = 'O';
  }

  if (rank == 0)
  {
    set_identity(other_factor);
    return KernelAttempt::success;
  }

  auto matrix = uni20::linalg::blas::try_lapack_writable_matrix(matrix_work);
  auto values = uni20::linalg::blas::try_lapack_writable_vector(singular_values);
  auto other = uni20::linalg::blas::try_lapack_writable_matrix(other_factor);
  if (!matrix || !values || !other)
  {
    return KernelAttempt::unsupported_layout;
  }

  blas_int const k = uni20::blas::try_blas_int(rank);
  if (!uni20::blas::is_valid_blas_int(k))
  {
    return KernelAttempt::unsupported_shape;
  }
  CHECK_EQUAL(values->size, k);

  matrix_scalar* left = static_cast<matrix_scalar*>(matrix->data);
  blas_int left_leading_dimension = 1;
  matrix_scalar* right = static_cast<matrix_scalar*>(matrix->data);
  blas_int right_leading_dimension = 1;
  if (overwrite_left)
  {
    CHECK_EQUAL(other->cols, matrix->cols);
    right = other->data;
    right_leading_dimension = other->leading_dimension;
  }
  else
  {
    CHECK_EQUAL(other->rows, matrix->rows);
    left = other->data;
    left_leading_dimension = other->leading_dimension;
  }
  return run_gesvd(jobu, jobvt, rank, *matrix, *values, left, left_leading_dimension, right, right_leading_dimension);
}
} // namespace lapack_detail

/// \brief Report eligibility for host-accessible mdspec SVD operands.
template <lapack_detail::SvdOperation Operation, uni20::MutableStridedMdspecLike... Mdspans>
  requires(LapackScalar<typename Mdspans::value_type> && ...) && (uni20::HostWritableMdspec<Mdspans> && ...) &&
          requires {
            lapack_detail::svd_acceptance(Operation{}, std::type_identity<uni20::host_write_mdspan_t<Mdspans>>{}...);
          }
consteval auto kernel_accepts_types(LapackBackend const&, Operation const&, Mdspans&...)
{
  constexpr auto acceptance =
      lapack_detail::svd_acceptance(Operation{}, std::type_identity<uni20::host_write_mdspan_t<Mdspans>>{}...);
  if constexpr (acceptance == KernelTypeAcceptance::no)
    return kernel_types_no;
  else
    return kernel_types_maybe;
}

// Overload resolution: limit the variadic native SVD implementation to SVD operation tags.
/// \brief Resolve host access and run a LAPACK SVD operation.
template <lapack_detail::SvdOperation Operation, class... Mdspans>
KernelAttempt try_kernel(LapackBackend, Operation const& operation, Mdspans&... mdspans)
{
  return lapack_detail::with_host_write_mdspans(
      [&](auto&... spans) { return lapack_detail::try_svd(operation, spans...); }, mdspans...);
}

} // namespace uni20::linalg

#if UNI20_HAS_MPLAPACK_MPREAL || UNI20_HAS_MPLAPACK_FLOAT80
#include "decompositions_packed.hpp"
#endif
