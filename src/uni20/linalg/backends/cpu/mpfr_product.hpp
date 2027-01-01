#pragma once

#include <uni20/config.hpp>
#include <uni20/linalg/backends/cpu/product_operand.hpp>
#if UNI20_HAS_MPREAL
#include <uni20/linalg/blas/gemm_tiles.hpp>
#include <uni20/linalg/cpu/product_arithmetic.hpp>
#include <uni20/linalg/dispatch.hpp>
#include <uni20/linalg/operation_tags.hpp>
#if !UNI20_BACKEND_BLAS && UNI20_HAS_MPLAPACK_MPREAL
#include <uni20/storage/host_storage.hpp>
#endif
#include <uni20/tensor/access.hpp>

#include <algorithm>
#include <utility>
#include <vector>

namespace uni20::linalg
{
#if !UNI20_BACKEND_BLAS && UNI20_HAS_MPLAPACK_MPREAL
template <> struct backend_selector_default<gemm_op, HostStorage>
{
    static constexpr auto select(gemm_op, HostStorage::backend_selector_type)
    {
      return backend_list{LapackBackend{}, CpuTilingBackend{}, BlasBackend{}, CpuReferenceBackend{}};
    }
};
#endif

namespace detail
{
template <class Span> decltype(auto) product_entry(Span& span, std::size_t row, std::size_t col)
{
  if constexpr (Span::rank() == 1)
    return span[row];
  else
    return span[row, col];
}

template <bool Tile = true, class C, class S, class A, class B>
void mpfr_product(C c, S const& alpha, A a, B b, S const& beta, Precision p)
{
  std::size_t const m = a.extent(0), k = a.extent(1);
  std::size_t const n = B::rank() == 1 ? 1 : b.extent(1);
  ERROR_IF(a.extent(1) != b.extent(0) || a.extent(0) != c.extent(0) || (C::rank() == 2 && b.extent(1) != c.extent(1)),
           "Product operand shapes do not agree");
  if (!m || !n) return;
  auto const scale = k == 0 ? S(p) : alpha.at(p);
  auto const old = beta.at(p);
  bool const read_output = old != S{};
  bool const unit_beta = read_output && old == S{1};
  if (scale == S{})
  {
    if (unit_beta) return;
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t i = 0; i < m; ++i)
      {
        auto& out = product_entry(c, i, j);
        out = read_output ? old * out.at(p) : S(p);
      }
    return;
  }
  auto tile = [&](std::size_t row, std::size_t col, std::size_t rows, std::size_t cols) {
    cpu::detail::ProductArithmetic<S, true> arithmetic(p);
    // Keep a short panel of independent dot products so a column-major
    // matrix is read in contiguous runs. Each dot retains its reduction order.
    constexpr std::size_t panel = 32;
    std::vector<S> sums;
    sums.reserve(std::min(panel, rows));
    for (std::size_t i = row; i < row + rows; i += panel)
    {
      auto const count = std::min(panel, row + rows - i);
      for (std::size_t j = col; j < col + cols; ++j)
      {
        sums.clear();
        for (std::size_t r = 0; r < count; ++r)
          sums.emplace_back(p);
        for (std::size_t l = 0; l < k; ++l)
        {
          auto const& value = arithmetic.right_factor(product_entry(b, l, j));
          for (std::size_t r = 0; r < count; ++r)
            arithmetic.add_product(sums[r], a[i + r, l], value);
        }
        for (std::size_t r = 0; r < count; ++r)
        {
          auto& out = product_entry(c, i + r, j);
          arithmetic.finish_dot(sums[r]);
          sums[r] *= scale;
          if (read_output)
          {
            auto previous = arithmetic.read(out);
            // Multiplying by (1, 0) can turn the finite component of an infinite value into NaN.
            if (!unit_beta) previous *= old;
            sums[r] += previous;
          }
          out = std::move(sums[r]);
        }
      }
    }
  };
  if constexpr (Tile)
    if (blas::detail::extended_gemm_runner(m, n, k)) return blas::detail::execute_mpfr_product(m, n, tile);
  tile(0, 0, m, n);
}
} // namespace detail

/// \brief Tile ordinary MPFR and MPC arrays, including borrowed stored digits.
/// \details Custom accessors retain their logical element-wise or provider path.
template <class Op, cpu::detail::MpfrScalar S, MutableMdspecLike C, RankedMdspecLike<2> A, MdspecLike B>
  requires((std::same_as<Op, gemm_op> && C::rank() == 2 && B::rank() == 2) ||
           (std::same_as<Op, gemv_op> && C::rank() == 1 && B::rank() == 1)) &&
          HostWritableMdspec<C> && HostReadableMdspec<A> && HostReadableMdspec<B> &&
          std::same_as<typename C::value_type, S> && std::same_as<typename A::value_type, S> &&
          std::same_as<typename B::value_type, S>
consteval auto kernel_accepts_types(CpuTilingBackend, Op const&, C&, S const&, A&, B&, S const&, Precision)
{
  using L = decltype(cpu::detail::product_operand<S>(std::declval<host_read_mdspan_t<A>>()));
  using R = decltype(cpu::detail::product_operand<S>(std::declval<host_read_mdspan_t<B>>()));
  if constexpr (DefaultAccessorMdspanLike<host_write_mdspan_t<C>> && DefaultAccessorMdspanLike<L> &&
                DefaultAccessorMdspanLike<R>)
    return kernel_types_maybe;
  else
    return kernel_types_no;
}

/// \brief Dispatch an in-place product at finite precision with one accumulator per active row.
template <class Op, class C, class S, class A, class B>
KernelAttempt try_kernel(CpuTilingBackend, Op const&, C& c, S const& alpha, A& a, B& b, S const& beta, Precision p)
{
  if (p.is_exact()) return KernelAttempt::unsupported_instance;
  auto ca = acquire_host_write_access_sync(c);
  if (!ca.mdspan().mapping().is_unique()) return KernelAttempt::unsupported_instance;
  auto aa = acquire_host_read_access_sync(a);
  auto ba = acquire_host_read_access_sync(b);
  detail::mpfr_product(ca.mdspan(), alpha, cpu::detail::product_operand<S>(aa.mdspan()),
                       cpu::detail::product_operand<S>(ba.mdspan()), beta, p);
  return KernelAttempt::success;
}
} // namespace uni20::linalg
#endif
