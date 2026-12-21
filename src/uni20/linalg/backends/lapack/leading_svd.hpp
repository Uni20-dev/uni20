#pragma once

#include <uni20/linalg/backends/lapack/svd.hpp>
#include <uni20/linalg/ops/svd.hpp>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

namespace uni20::linalg::lapack_detail
{
struct GesvdxAuxiliaryWorkspace
{
    std::size_t integer_work;
    std::size_t real_work;
};

// Bound offsets before the provider computes them in LAPACK integers. The
// query supplies WORK, but never sizes the auxiliary arrays.
template <uni20::LapackScalar T>
constexpr std::optional<GesvdxAuxiliaryWorkspace> try_gesvdx_workspace(std::size_t rank, std::size_t largest)
{
  auto const iwork = try_lapack_workspace_size(rank, 12);
  if (!iwork) return std::nullopt;
  GesvdxAuxiliaryWorkspace result{.integer_work = static_cast<std::size_t>(*iwork), .real_work = 0};
  if constexpr (Complex<T>)
  {
    // The bidiagonal solver also needs linear scratch for small sectors.
    auto const coefficient = try_lapack_workspace_size(rank, 17, 40);
    if (!coefficient || !try_lapack_workspace_size(rank, 3, largest)) return std::nullopt;
    auto const rwork = try_lapack_workspace_size(rank, *coefficient);
    if (!rwork) return std::nullopt;
    result.real_work = static_cast<std::size_t>(*rwork);
  }
  else
  {
    // Cover both direct reduction and the QR/LQ path of real GESVDX.
    auto const coefficient = try_lapack_workspace_size(rank, 3, 20);
    if (!coefficient || !try_lapack_workspace_size(rank, *coefficient) ||
        !try_lapack_workspace_size(rank, 4, largest))
      return std::nullopt;
  }
  return result;
}

// The leading `count` singular triplets, or nothing when the provider does not deliver them.
// GESVDX reports an internal failure for some inputs with exact zero singular values, for
// example rank-one single-precision matrices with OpenBLAS. The caller then uses the full SVD.
template <class T>
auto leading_svd(ColumnMajorTensor<T, 2> const& input, std::size_t count)
    -> std::optional<SvdResult<ColumnMajorTensor<T, 2>, ColumnMajorTensor<make_real_t<T>, 1>, ColumnMajorTensor<T, 2>>>
{
  using R = make_real_t<T>;
  auto const m = uni20::blas::checked_blas_int(input.extent(0));
  auto const n = uni20::blas::checked_blas_int(input.extent(1));
  auto const k = uni20::blas::checked_blas_int(count);
  auto const r = static_cast<std::size_t>(std::min(m, n));
  auto const workspace = try_gesvdx_workspace<T>(r, std::max(m, n));
  if (!workspace) throw std::length_error("gesvdx sector workspace exceeds LAPACK integer range");
  auto a = input;
  ColumnMajorTensor<T, 2> u(uninitialized, m, k), vh(uninitialized, k, n);
  ColumnMajorTensor<R, 1> values(uninitialized, k);
  // LAPACK documents min(m, n) entries for S. The bidiagonal solver works on a
  // tridiagonal matrix of twice that order and, when the bidiagonal matrix
  // splits on an exact zero, uses S for all of its eigenvalues. OpenBLAS then
  // writes up to 2 min(m, n) entries, whatever the number requested.
  std::vector<R> s(2 * r), real_work(workspace->real_work);
  std::vector<blas_int> iwork(workspace->integer_work);
  blas_int found{};
  auto solve = [&](T* work, blas_int size) {
    auto call = [&](auto... extra) {
      return uni20::lapack::unchecked::gesvdx('V', 'V', 'I', m, n, a.data(), m, R{}, R{}, 1, k, found, s.data(),
                                              u.data(), m, vh.data(), k, work, size, extra..., iwork.data());
    };
    blas_int const info = [&] {
      if constexpr (Complex<T>)
        return call(real_work.data());
      else
        return call();
    }();
    uni20::lapack::detail::check_invalid_argument("gesvdx", info);
    return info;
  };
  T query{};
  if (solve(&query, -1) != 0) return std::nullopt;
  auto const size = workspace_size(query);
  std::vector<T> work(size);
  if (solve(work.data(), size) != 0 || found != k) return std::nullopt;
  std::copy_n(s.begin(), count, values.data());
  return SvdResult{std::move(u), std::move(values), std::move(vh)};
}
} // namespace uni20::linalg::lapack_detail