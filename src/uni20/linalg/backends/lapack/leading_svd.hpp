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
struct BdsdcWorkspace
{
    std::size_t integer_work;
    std::size_t real_work;
};

// BDSDC with explicit vectors needs 3r² + 4r real and 8r integer entries.
// Its real bound also covers each r-by-r singular vector array.
constexpr std::optional<BdsdcWorkspace> try_bdsdc_workspace(std::size_t rank)
{
  auto const iwork = try_lapack_workspace_size(rank, 8);
  auto const coefficient = try_lapack_workspace_size(rank, 3, 4);
  if (!iwork || !coefficient) return std::nullopt;
  auto const work = try_lapack_workspace_size(rank, *coefficient);
  if (!work) return std::nullopt;
  return BdsdcWorkspace{static_cast<std::size_t>(*iwork), static_cast<std::size_t>(*work)};
}

// Keep the spectrum for the omitted weight. Only the leading singular
// vectors need to be transformed out of the real bidiagonal basis.
template <class T> auto leading_svd(ColumnMajorTensor<T, 2> a, std::size_t count)
{
  using R = make_real_t<T>;
  auto const m = uni20::blas::checked_blas_int(a.extent(0));
  auto const n = uni20::blas::checked_blas_int(a.extent(1));
  auto const k = uni20::blas::checked_blas_int(count);
  auto const rank = std::min(m, n);
  auto const r = static_cast<std::size_t>(rank);
  auto const workspace = try_bdsdc_workspace(r);
  if (!workspace) throw std::length_error("bdsdc sector workspace exceeds LAPACK integer range");
  std::vector<R> d(r), e(r);
  std::vector<T> tauq(r), taup(r);
  // The tall U or wide Vh needs a zero extension before applying the reflectors.
  ColumnMajorTensor<T, 2> u(m, k), vh(k, n);
  auto reduce = [&](T* work, blas_int size) {
    uni20::lapack::gebrd(m, n, a.data(), m, d.data(), e.data(), tauq.data(), taup.data(), work, size);
  };
  auto apply = [&](char factor, char side, char trans, blas_int rows, blas_int cols, blas_int reflectors, T* tau,
                   T* output, T* work, blas_int size) {
    if constexpr (Complex<T>)
      uni20::lapack::unmbr(factor, side, trans, rows, cols, reflectors, a.data(), m, tau, output, rows, work, size);
    else
      uni20::lapack::ormbr(factor, side, trans, rows, cols, reflectors, a.data(), m, tau, output, rows, work, size);
  };
  // A = Q B P†. The reflector counts refer to the original dimensions of A.
  auto apply_q = [&](T* work, blas_int size) { apply('Q', 'L', 'N', m, k, n, tauq.data(), u.data(), work, size); };
  auto apply_ph = [&](T* work, blas_int size) {
    apply('P', 'R', Complex<T> ? 'C' : 'T', k, n, m, taup.data(), vh.data(), work, size);
  };
  T reduction{}, left{}, right{};
  reduce(&reduction, -1);
  apply_q(&left, -1);
  apply_ph(&right, -1);
  auto const size = std::max({workspace_size(reduction), workspace_size(left), workspace_size(right)});
  auto work = std::make_unique_for_overwrite<T[]>(size);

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
  reduce(work.get(), size);

  auto ub = std::make_unique_for_overwrite<R[]>(r * r);
  auto vtb = std::make_unique_for_overwrite<R[]>(r * r);
  auto real_work = std::make_unique_for_overwrite<R[]>(workspace->real_work);
  std::vector<blas_int> iwork(workspace->integer_work);
  R q{};
  blas_int iq{};
  uni20::lapack::bdsdc(m >= n ? 'U' : 'L', 'I', rank, d.data(), e.data(), ub.get(), rank, vtb.get(), rank, &q, &iq,
                       real_work.get(), iwork.data());
  if (scale != R{1})
    for (auto& value : d)
      value /= scale;
  for (std::size_t j = 0; j < count; ++j)
    std::copy_n(ub.get() + j * r, r, u.data() + j * m);
  for (std::size_t j = 0; j < r; ++j)
    std::copy_n(vtb.get() + j * r, count, vh.data() + j * count);
  apply_q(work.get(), size);
  apply_ph(work.get(), size);
  ColumnMajorTensor<R, 1> values(uninitialized, k);
  std::copy_n(d.data(), count, values.data());
  return std::pair{SvdResult{std::move(u), std::move(values), std::move(vh)}, std::move(d)};
}
} // namespace uni20::linalg::lapack_detail
