#pragma once

#include <uni20/common/trace.hpp>
#include <uni20/linalg/backends/lapack/svd.hpp>
#include <uni20/linalg/ops/svd.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace uni20::linalg::lapack_detail
{
struct LeadingSvdPlan
{
    blas_int bidiagonal_rows;
    blas_int bidiagonal_columns;
    std::size_t integer_work;
    std::size_t real_work;
};

// BDSDC with explicit vectors needs 3r² + 4r real and 8r integer entries.
// Its real bound also covers each r-by-r singular vector array.
constexpr std::optional<LeadingSvdPlan> try_leading_svd_plan(std::size_t m, std::size_t n)
{
  auto const rank = std::min(m, n);
  auto const longest = std::max(m, n);
  if (!std::in_range<blas_int>(longest)) return std::nullopt;
  auto const iwork = try_lapack_workspace_size(rank, 8);
  auto const coefficient = try_lapack_workspace_size(rank, 3, 4);
  if (!iwork || !coefficient) return std::nullopt;
  auto const work = try_lapack_workspace_size(rank, *coefficient);
  if (!work) return std::nullopt;
  // GEBRD queries (rows + columns) * block size. After QR or LQ both
  // dimensions are rank, and the outer reflector work depends only on
  // rank and the requested count. The coefficient check above bounds 3r.
  bool const compress = longest >= 3 * rank;
  return LeadingSvdPlan{static_cast<blas_int>(compress ? rank : m), static_cast<blas_int>(compress ? rank : n),
                        static_cast<std::size_t>(*iwork), static_cast<std::size_t>(*work)};
}

// For a triangular factor the outputs are submatrices of the final U and
// Vh. Preserve the leading dimension of U even when only its top rows are used.
template <class T> auto bidiagonal_svd(LeadingSvdPlan const& plan, T* a, blas_int k, T* u, blas_int ldu, T* vh)
{
  using R = make_real_t<T>;
  auto const m = plan.bidiagonal_rows;
  auto const n = plan.bidiagonal_columns;
  auto const rank = std::min(m, n);
  auto const r = static_cast<std::size_t>(rank);
  std::vector<R> d(r), e(r);
  std::vector<T> tauq(r), taup(r);
  auto reduce = [&](T* work, blas_int size) {
    uni20::lapack::gebrd(m, n, a, m, d.data(), e.data(), tauq.data(), taup.data(), work, size);
  };
  auto apply = [&](char factor, char side, char trans, blas_int rows, blas_int cols, blas_int reflectors, T* tau,
                   T* output, blas_int ld, T* work, blas_int size) {
    if constexpr (Complex<T>)
      uni20::lapack::unmbr(factor, side, trans, rows, cols, reflectors, a, m, tau, output, ld, work, size);
    else
      uni20::lapack::ormbr(factor, side, trans, rows, cols, reflectors, a, m, tau, output, ld, work, size);
  };
  // A = Q B P†. The reflector counts refer to the original dimensions of A.
  auto apply_q = [&](T* work, blas_int size) { apply('Q', 'L', 'N', m, k, n, tauq.data(), u, ldu, work, size); };
  auto apply_ph = [&](T* work, blas_int size) {
    apply('P', 'R', Complex<T> ? 'C' : 'T', k, n, m, taup.data(), vh, k, work, size);
  };
  T reduction{}, left{}, right{};
  reduce(&reduction, -1);
  apply_q(&left, -1);
  apply_ph(&right, -1);
  auto const size = std::max({workspace_size(reduction), workspace_size(left), workspace_size(right)});
  auto work = std::make_unique_for_overwrite<T[]>(size);

  reduce(work.get(), size);

  auto ub = std::make_unique_for_overwrite<R[]>(r * r);
  auto vtb = std::make_unique_for_overwrite<R[]>(r * r);
  auto real_work = std::make_unique_for_overwrite<R[]>(plan.real_work);
  std::vector<blas_int> iwork(plan.integer_work);
  char const uplo = m >= n ? 'U' : 'L';

  // BDSDC can lift tiny or zero entries to its splitting tolerance.
  // Use its vectors, but get the entire spectrum from the original bidiagonal
  // with values-only BDSQR (dqds). Its 4r scratch fits in BDSDC's workspace.
  auto values = d;
  auto off_diagonal = e;
  R unused{};
  uni20::lapack::bdsqr(uplo, rank, 0, 0, 0, values.data(), off_diagonal.data(), &unused, 1, &unused, 1, &unused, 1,
                       real_work.get());
  blas_int iq{};
  uni20::lapack::bdsdc(uplo, 'I', rank, d.data(), e.data(), ub.get(), rank, vtb.get(), rank, &unused, &iq,
                       real_work.get(), iwork.data());
  auto const count = static_cast<std::size_t>(k);
  for (std::size_t j = 0; j < count; ++j)
    std::copy_n(ub.get() + j * r, r, u + j * ldu);
  for (std::size_t j = 0; j < r; ++j)
    std::copy_n(vtb.get() + j * r, count, vh + j * count);
  apply_q(work.get(), size);
  apply_ph(work.get(), size);
  return values;
}

// Keep the spectrum for the omitted weight. Transform only the leading
// vectors from the real bidiagonal basis back to the original sector.
template <class T> auto leading_svd(ColumnMajorTensor<T, 2> a, std::size_t count)
{
  using R = make_real_t<T>;
  auto const m = uni20::blas::checked_blas_int(a.extent(0));
  auto const n = uni20::blas::checked_blas_int(a.extent(1));
  auto const k = uni20::blas::checked_blas_int(count);
  auto const rank = std::min(m, n);
  auto const plan = try_leading_svd_plan(m, n);
  if (!plan) throw std::length_error("partial SVD workspace exceeds LAPACK integer range");

  // Match GESDD's range for reduction. Undo the scaling on all singular values.
  R const lower = math::sqrt(numeric_limits<R>::min()) / numeric_limits<R>::epsilon();
  R const upper = R{1} / lower;
  R scratch{};
  R const norm = uni20::lapack::lange('M', m, n, a.data(), m, &scratch);
  ERROR_IF(!uni20::isfinite(norm), "Partial SVD requires a finite sector norm", norm);
  R const scale = norm == R{} ? R{1} : std::clamp(norm, lower, upper) / norm;
  if (scale != R{1})
    for (index_type i = 0; i < a.size(); ++i)
      a.data()[i] *= scale;

  // Zero extension is required for the outer Q on a tall U or a wide Vh.
  ColumnMajorTensor<T, 2> u(m, k), vh(k, n);
  auto solve = [&](T* matrix) { return bidiagonal_svd(*plan, matrix, k, u.data(), m, vh.data()); };
  std::vector<R> d;
  if (m == plan->bidiagonal_rows && n == plan->bidiagonal_columns)
    d = solve(a.data());
  else
  {
    bool const tall = m > n;
    std::vector<T> tau(rank);
    auto factor = [&](T* work, blas_int size) {
      if (tall)
        uni20::lapack::geqrf(m, n, a.data(), m, tau.data(), work, size);
      else
        uni20::lapack::gelqf(m, n, a.data(), m, tau.data(), work, size);
    };
    // A = Q R gives U = Q U_R. A = L Q gives Vh = Vh_L Q, including
    // for complex inputs where neither application conjugates Q.
    auto apply_q = [&](T* work, blas_int size) {
      if (tall)
      {
        if constexpr (Complex<T>)
          uni20::lapack::unmqr('L', 'N', m, k, rank, a.data(), m, tau.data(), u.data(), m, work, size);
        else
          uni20::lapack::ormqr('L', 'N', m, k, rank, a.data(), m, tau.data(), u.data(), m, work, size);
      }
      else
      {
        if constexpr (Complex<T>)
          uni20::lapack::unmlq('R', 'N', k, n, rank, a.data(), m, tau.data(), vh.data(), k, work, size);
        else
          uni20::lapack::ormlq('R', 'N', k, n, rank, a.data(), m, tau.data(), vh.data(), k, work, size);
      }
    };
    T reduction{}, rotation{};
    factor(&reduction, -1);
    apply_q(&rotation, -1);
    auto const size = std::max(workspace_size(reduction), workspace_size(rotation));
    auto work = std::make_unique_for_overwrite<T[]>(size);
    factor(work.get(), size);
    ColumnMajorTensor<T, 2> triangle(rank, rank);
    for (std::size_t j = 0; j < static_cast<std::size_t>(rank); ++j)
    {
      auto const first = tall ? 0 : j;
      auto const length = tall ? j + 1 : rank - j;
      std::copy_n(a.data() + j * m + first, length, triangle.data() + j * rank + first);
    }
    d = solve(triangle.data());
    apply_q(work.get(), size);
  }

  if (scale != R{1})
    for (auto& value : d)
      value /= scale;
  ColumnMajorTensor<R, 1> values(uninitialized, k);
  std::copy_n(d.data(), count, values.data());
  return std::pair{SvdResult{std::move(u), std::move(values), std::move(vh)}, std::move(d)};
}
} // namespace uni20::linalg::lapack_detail
