#pragma once

#include <uni20/common/trace.hpp>
#include <uni20/linalg/backends/lapack/svd.hpp>
#include <uni20/linalg/ops/svd.hpp>

#include <algorithm>
#include <functional>
#include <memory>
#include <optional>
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
  if (rank == 0 || !std::in_range<blas_int>(longest)) return std::nullopt;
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

// Keep the reflectors and original bidiagonal for a later, possibly empty, prefix.
// A tall or wide sector also owns the outer QR or LQ reflectors.
template <class T> struct SvdReduction
{
    using R = make_real_t<T>;
    LeadingSvdPlan plan;
    ColumnMajorTensor<T, 2> matrix;
    std::optional<ColumnMajorTensor<T, 2>> triangle;
    std::vector<T> tau, tauq, taup;
    std::vector<R> diagonal, off_diagonal, spectrum;

    T* reflectors() { return triangle ? triangle->data() : matrix.data(); }
};

template <class T> SvdReduction<T> reduce_svd(ColumnMajorTensor<T, 2> a, LeadingSvdPlan plan)
{
  using R = make_real_t<T>;
  auto const m = uni20::blas::checked_blas_int(a.extent(0));
  auto const n = uni20::blas::checked_blas_int(a.extent(1));
  auto const rank = std::min(m, n);
  auto const r = static_cast<std::size_t>(rank);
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

  SvdReduction<T> state{.plan = plan,
                        .matrix = std::move(a),
                        .triangle = {},
                        .tau = {},
                        .tauq = std::vector<T>(r),
                        .taup = std::vector<T>(r),
                        .diagonal = std::vector<R>(r),
                        .off_diagonal = std::vector<R>(r),
                        .spectrum = {}};
  if (m != plan.bidiagonal_rows || n != plan.bidiagonal_columns)
  {
    bool const tall = m > n;
    state.tau.resize(r);
    auto factor = [&](T* work, blas_int size) {
      if (tall)
        uni20::lapack::geqrf(m, n, state.matrix.data(), m, state.tau.data(), work, size);
      else
        uni20::lapack::gelqf(m, n, state.matrix.data(), m, state.tau.data(), work, size);
    };
    T query{};
    factor(&query, -1);
    auto const size = workspace_size(query);
    auto work = std::make_unique_for_overwrite<T[]>(size);
    factor(work.get(), size);
    auto& triangle = state.triangle.emplace(rank, rank);
    for (std::size_t j = 0; j < static_cast<std::size_t>(rank); ++j)
    {
      auto const first = tall ? 0 : j;
      auto const length = tall ? j + 1 : rank - j;
      std::copy_n(state.matrix.data() + j * m + first, length, triangle.data() + j * rank + first);
    }
  }

  auto const rows = plan.bidiagonal_rows, cols = plan.bidiagonal_columns;
  auto reduce = [&](T* work, blas_int size) {
    uni20::lapack::gebrd(rows, cols, state.reflectors(), rows, state.diagonal.data(), state.off_diagonal.data(),
                         state.tauq.data(), state.taup.data(), work, size);
  };
  T query{};
  reduce(&query, -1);
  auto const size = workspace_size(query);
  auto work = std::make_unique_for_overwrite<T[]>(size);
  reduce(work.get(), size);

  // BDSDC can lift tiny or zero entries to its splitting tolerance. Run
  // values-only BDSQR (dqds) on a copy and keep its entire spectrum.
  state.spectrum = state.diagonal;
  auto e = state.off_diagonal;
  auto real_work = std::make_unique_for_overwrite<R[]>(4 * r);
  R unused{};
  uni20::lapack::bdsqr(rows >= cols ? 'U' : 'L', rank, 0, 0, 0, state.spectrum.data(), e.data(), &unused, 1, &unused, 1,
                       &unused, 1, real_work.get());
  if (scale != R{1})
    for (auto& value : state.spectrum)
      value /= scale;
  // BDSQR can round a tied pair into ascending order. Assign local ranks
  // in descending order so a global cut always retains a local prefix.
  if (!std::ranges::is_sorted(state.spectrum, std::greater<>{})) std::ranges::sort(state.spectrum, std::greater<>{});
  return state;
}

// For a triangular factor the outputs are submatrices of the final U and
// Vh. Preserve the leading dimension of U even when only its top rows are used.
template <class T> void bidiagonal_vectors(SvdReduction<T>& state, blas_int k, T* u, blas_int ldu, T* vh)
{
  using R = make_real_t<T>;
  auto const& plan = state.plan;
  auto* a = state.reflectors();
  auto const m = plan.bidiagonal_rows;
  auto const n = plan.bidiagonal_columns;
  auto const rank = std::min(m, n);
  auto const r = static_cast<std::size_t>(rank);
  auto apply = [&](char factor, char side, char trans, blas_int rows, blas_int cols, blas_int reflectors, T* tau,
                   T* output, blas_int ld, T* work, blas_int size) {
    if constexpr (Complex<T>)
      uni20::lapack::unmbr(factor, side, trans, rows, cols, reflectors, a, m, tau, output, ld, work, size);
    else
      uni20::lapack::ormbr(factor, side, trans, rows, cols, reflectors, a, m, tau, output, ld, work, size);
  };
  // A = Q B P†. The reflector counts refer to the original dimensions of A.
  auto apply_q = [&](T* work, blas_int size) { apply('Q', 'L', 'N', m, k, n, state.tauq.data(), u, ldu, work, size); };
  auto apply_ph = [&](T* work, blas_int size) {
    apply('P', 'R', Complex<T> ? 'C' : 'T', k, n, m, state.taup.data(), vh, k, work, size);
  };
  T left{}, right{};
  apply_q(&left, -1);
  apply_ph(&right, -1);
  auto const size = std::max(workspace_size(left), workspace_size(right));
  auto work = std::make_unique_for_overwrite<T[]>(size);
  auto ub = std::make_unique_for_overwrite<R[]>(r * r);
  auto vtb = std::make_unique_for_overwrite<R[]>(r * r);
  auto real_work = std::make_unique_for_overwrite<R[]>(plan.real_work);
  std::vector<blas_int> iwork(plan.integer_work);
  char const uplo = m >= n ? 'U' : 'L';

  R unused{};
  blas_int iq{};
  uni20::lapack::bdsdc(uplo, 'I', rank, state.diagonal.data(), state.off_diagonal.data(), ub.get(), rank, vtb.get(),
                       rank, &unused, &iq, real_work.get(), iwork.data());
  auto const count = static_cast<std::size_t>(k);
  for (std::size_t j = 0; j < count; ++j)
    std::copy_n(ub.get() + j * r, r, u + j * ldu);
  for (std::size_t j = 0; j < r; ++j)
    std::copy_n(vtb.get() + j * r, count, vh + j * count);
  apply_q(work.get(), size);
  apply_ph(work.get(), size);
}

// BDSDC overwrites the bidiagonal. Consume the reduction even for an empty cut.
template <class T> auto transform_svd(SvdReduction<T> state, std::size_t count)
{
  using R = make_real_t<T>;
  auto& a = state.matrix;
  auto const m = uni20::blas::checked_blas_int(a.extent(0));
  auto const n = uni20::blas::checked_blas_int(a.extent(1));
  auto const k = uni20::blas::checked_blas_int(count);
  auto const rank = std::min(m, n);
  CHECK(k <= rank);
  // Zero extension is required for the outer Q on a tall U or a wide Vh.
  ColumnMajorTensor<T, 2> u(m, k), vh(k, n);
  ColumnMajorTensor<R, 1> values(uninitialized, k);
  if (k)
  {
    std::copy_n(state.spectrum.data(), count, values.data());
    bidiagonal_vectors(state, k, u.data(), m, vh.data());
  }
  if (k && state.triangle)
  {
    bool const tall = m > n;
    auto& tau = state.tau;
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
    T rotation{};
    apply_q(&rotation, -1);
    auto const size = workspace_size(rotation);
    auto work = std::make_unique_for_overwrite<T[]>(size);
    apply_q(work.get(), size);
  }
  return SvdResult{std::move(u), std::move(values), std::move(vh)};
}

} // namespace uni20::linalg::lapack_detail
