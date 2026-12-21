#pragma once

#include <uni20/linalg/backends/lapack/svd.hpp>
#include <uni20/linalg/ops/svd.hpp>

namespace uni20::linalg::lapack_detail
{
// GESVDX uses full-length scratch for S even when only a few vectors are requested.
// The workspace query covers WORK alone. Bound integer products before the query.
template <class T> auto leading_svd(ColumnMajorTensor<T, 2> const& input, std::size_t count)
{
  using R = make_real_t<T>;
  auto const m = uni20::blas::checked_blas_int(input.extent(0));
  auto const n = uni20::blas::checked_blas_int(input.extent(1));
  auto const k = uni20::blas::checked_blas_int(count);
  auto const r = static_cast<std::size_t>(std::min(m, n));
  auto const integer_size = try_lapack_workspace_size(r, 12);
  // Complex GESVDX specifies 17*r*r real workspace entries. Reserve the
  // additional linear scratch used by the bidiagonal solver for small r.
  auto const bound = try_lapack_workspace_size(r, 17);
  if (!integer_size || !bound || !try_lapack_workspace_size(r, *bound, 40 * r))
    throw std::length_error("gesvdx sector workspace exceeds LAPACK integer range");
  auto a = input;
  ColumnMajorTensor<T, 2> u(uninitialized, m, k), vh(uninitialized, k, n);
  ColumnMajorTensor<R, 1> values(uninitialized, k);
  std::vector<R> s(r), real_work;
  std::vector<blas_int> iwork(*integer_size);
  if constexpr (Complex<T>) real_work.resize(r * (*bound + 40));
  blas_int found{};
  auto solve = [&](T* work, blas_int size) {
    auto call = [&](auto... extra) {
      uni20::lapack::gesvdx('V', 'V', 'I', m, n, a.data(), m, R{}, R{}, 1, k, found, s.data(), u.data(), m, vh.data(),
                            k, work, size, extra..., iwork.data());
    };
    if constexpr (Complex<T>)
      call(real_work.data());
    else
      call();
  };
  T query{};
  solve(&query, -1);
  auto const size = workspace_size(query);
  std::vector<T> work(size);
  solve(work.data(), size);
  if (found != k) throw std::runtime_error("gesvdx returned an unexpected sector rank");
  std::copy_n(s.begin(), count, values.data());
  return SvdResult{std::move(u), std::move(values), std::move(vh)};
}
} // namespace uni20::linalg::lapack_detail