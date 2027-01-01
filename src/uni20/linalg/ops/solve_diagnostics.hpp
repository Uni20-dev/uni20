#pragma once

/**
 * \file solve_diagnostics.hpp
 * \brief Preserving host residual and backward-error evaluation at explicit precision.
 */

#include <algorithm>
#include <type_traits>
#include <uni20/core/math.hpp>
#include <uni20/linalg/cpu/product_arithmetic.hpp>
#include <uni20/linalg/refinement_info.hpp>
#include <uni20/tensor/access.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/reshape.hpp>
#include <uni20/tensor/tensor.hpp>
#include <vector>

namespace uni20::linalg
{
/// \brief Recomputed residual and per-RHS diagnostics, published together only on success.
template <RealOrComplex S> struct SolveDiagnosticsResult
{
    SolveInfo info = {};
    std::optional<DenseMatrix<S>> residual = {};
    std::vector<SolveError<make_real_t<S>>> columns = {};
};

namespace refinement_detail
{
template <class T>
concept HostMatrix =
    RankedTensorView<T, 2> && HostReadableMdspec<tensor_mdspec_t<T const&>> && RealOrComplex<tensor_element_t<T>>;

template <RealOrComplex To, RealOrComplex From>
  requires(Complex<To> == Complex<From>)
To convert(From const& value, Precision p)
{
  // Each role rounds directly from the stored digits, including both
  // components when crossing between native complex and MPC.
  return uni20::detail::convert_tensor_element<To, From, true>{p}(value);
}

// Visit logical entries under a host lease, in increasing column order
// within each row. Check stored and converted values on the first pass.
template <RealOrComplex To, HostMatrix A, class Visit>
  requires(Complex<To> == Complex<tensor_element_t<A>>)
void visit_converted(A const& input, Precision p, Visit&& visit, SolveInfo* info = nullptr)
{
  using From = tensor_element_t<A>;
  auto descriptor = mdspec_of(input);
  auto access = acquire_host_read_access_sync(descriptor);
  auto values = access.mdspan();
  // Borrow ordinary scalar references. A proxy can require explicit conversion.
  using Read = std::conditional_t<std::same_as<typename decltype(values)::reference, From const&>, From const&, From>;
  auto entry = [&](std::size_t i, std::size_t j) {
    Read value(values[i, j]);
    if (info && !uni20::isfinite(value))
    {
      info->status = SolveStatus::nonfinite_input;
      return false;
    }
    auto converted = convert<To>(value, p);
    if (info && !uni20::isfinite(converted))
    {
      info->status = SolveStatus::nonfinite_result;
      return false;
    }
    visit(i, j, std::move(converted));
    return true;
  };
  std::size_t const rows = input.extent(0);
  std::size_t columns = input.extent(1);
  bool rows_inner = true;
  if constexpr (AffineMdspanLike<decltype(values)>)
  {
    auto magnitude = [](typename decltype(values)::index_type stride) {
      auto const steps = static_cast<std::size_t>(stride);
      return stride < 0 ? std::size_t{0} - steps : steps;
    };
    rows_inner = magnitude(values.stride(0)) <= magnitude(values.stride(1));
  }
  if (rows_inner)
  {
    for (std::size_t j = 0; j < columns; ++j)
      for (std::size_t i = 0; i < rows; ++i)
        if (!entry(i, j)) return;
  }
  else
  {
    // Preserve the first error in column-major order. Only an earlier
    // column in a later row can take precedence over a failed entry.
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < columns; ++j)
        if (!entry(i, j))
        {
          columns = j;
          break;
        }
  }
}

template <RealOrComplex To, HostMatrix A>
  requires(Complex<To> == Complex<tensor_element_t<A>>)
std::optional<DenseMatrix<To>> pack(A const& input, Precision p, SolveInfo& info)
{
  DenseMatrix<To> output(uninitialized, input.extent(0), input.extent(1), p);
  visit_converted<To>(
      input, p, [&](std::size_t i, std::size_t j, To&& value) { output[i, j] = std::move(value); }, &info);
  if (!info.succeeded()) return {};
  return output;
}

// Store -x transposed so that all right-hand sides of a row are contiguous.
// Its allocation becomes the column-major residual once the products finish.
template <RealOrComplex S, HostMatrix X>
std::optional<DenseMatrix<S>> pack_negative_transpose(X const& x, Precision p, SolveInfo& info)
{
  DenseMatrix<S> output(uninitialized, x.extent(1), x.extent(0), p);
  visit_converted<S>(x, p, [&](std::size_t i, std::size_t j, S const& value) { output[j, i] = -value; }, &info);
  if (!info.succeeded()) return {};
  return output;
}

// Validate A before the RHS and factor conversions. Norm overflow remains
// a diagnostic failure, checked only after all conversions and the solve.
template <RealOrComplex S, HostMatrix A> make_real_t<S> coefficient_norm(A const& a, Precision p, SolveInfo& info)
{
  using R = make_real_t<S>;
  std::vector<R> sums(a.extent(0), scalar_at_precision<R>(0, p));
  visit_converted<S>(a, p, [&](std::size_t i, std::size_t, S const& value) { sums[i] += math::abs(value); }, &info);
  return *std::max_element(sums.begin(), sums.end());
}

template <RealOrComplex S> auto product_arithmetic(Precision p)
{
  using Arithmetic = cpu::detail::ProductArithmetic<S, true>;
  if constexpr (has_runtime_precision_v<S>)
    return Arithmetic{p};
  else
    return Arithmetic{};
}

template <RealOrComplex S, HostMatrix A>
SolveDiagnosticsResult<S> evaluate(A const& a, make_real_t<S> const& a_norm, DenseMatrix<S> const& b,
                                   DenseMatrix<S> negative_xt, Precision p)
{
  using R = make_real_t<S>;
  auto const zero = scalar_at_precision<R>(0, p);
  auto const szero = scalar_at_precision<S>(0, p);
  std::size_t const n = a.extent(0), count = b.extent(1);
  SolveDiagnosticsResult<S> result;
  if (!uni20::isfinite(a_norm))
  {
    result.info.status = SolveStatus::nonfinite_result;
    return result;
  }
  DenseMatrix<S, RowMajor> residual(uninitialized, n, count, p);
  DenseMatrix<R, RowMajor> denominator(uninitialized, n, count, p), x_abs(uninitialized, n, count, p);
  std::vector<R> b_norm(count, zero), x_norm(count, zero);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < count; ++j)
    {
      residual[i, j] = b[i, j];
      denominator[i, j] = math::abs(b[i, j]);
      b_norm[j] = std::max(b_norm[j], denominator[i, j]);
      x_abs[i, j] = math::abs(negative_xt[j, i]);
      x_norm[j] = std::max(x_norm[j], x_abs[i, j]);
    }

  // Share each coefficient and its magnitude across all right-hand sides.
  auto product = product_arithmetic<S>(p);
  auto scale = product_arithmetic<R>(p);
  visit_converted<S>(a, p, [&](std::size_t i, std::size_t k, S const& value) {
    R const magnitude = math::abs(value);
    for (std::size_t j = 0; j < count; ++j)
    {
      product.add_product(residual[i, j], value, negative_xt[j, k]);
      scale.add_product(denominator[i, j], magnitude, x_abs[k, j]);
    }
  });

  auto output = std::move(negative_xt);
  reshape_inplace(output, n, count);
  for (std::size_t j = 0; j < count; ++j)
  {
    R r_norm = zero, componentwise = zero;
    for (std::size_t i = 0; i < n; ++i)
    {
      product.finish_dot(residual[i, j]);
      R magnitude = math::abs(residual[i, j]);
      if (!uni20::isfinite(magnitude) || !uni20::isfinite(denominator[i, j]))
      {
        result.info.status = SolveStatus::nonfinite_result;
        return result;
      }
      r_norm = std::max(r_norm, magnitude);
      // A zero denominator means an identically zero row contribution, so its
      // residual is zero as well. Define that 0/0 contribution to be zero.
      R ratio = denominator[i, j] == 0 ? zero : R(magnitude / denominator[i, j]);
      if (denominator[i, j] == 0 && residual[i, j] != szero)
      {
        result.info.status = SolveStatus::nonfinite_result;
        return result;
      }
      componentwise = std::max(componentwise, ratio);
      output[i, j] = std::move(residual[i, j]);
    }
    R denominator_norm = a_norm * x_norm[j] + b_norm[j];
    if (!uni20::isfinite(denominator_norm))
    {
      result.info.status = SolveStatus::nonfinite_result;
      return result;
    }
    R normwise = denominator_norm == 0 ? zero : R(r_norm / denominator_norm);
    result.columns.push_back({r_norm, normwise, componentwise});
  }
  result.residual.emplace(std::move(output));
  return result;
}
} // namespace refinement_detail

/// \brief Evaluate b - A*x and normwise/componentwise backward error in scalar S at p.
/// \details Requires square A and matching rank-two RHS/solution shapes. All
///          inputs are preserved and may have different scalar types of the same
///          real/complex kind. Logical host accessors are respected. Conversion,
///          products, sums and complex magnitudes use p. Nonfinite conversion or
///          arithmetic, including diagnostic denominator overflow, is recoverable
///          failure, with no published residual or columns. Zero RHS columns and
///          zero-order systems do not read numerical values. These diagnostics
///          are not certified bounds and can be optimistic near underflow.
template <RealOrComplex S, refinement_detail::HostMatrix A, refinement_detail::HostMatrix B,
          refinement_detail::HostMatrix X>
  requires(Complex<S> == Complex<tensor_element_t<A>> && Complex<S> == Complex<tensor_element_t<B>> &&
           Complex<S> == Complex<tensor_element_t<X>>)
[[nodiscard]] SolveDiagnosticsResult<S> solve_diagnostics_with_info(A const& a, B const& b, X const& x, Precision p)
{
  require_precision<S>(p);
  (void)p.bit_count();
  ERROR_IF(a.extent(0) != a.extent(1) || b.extent(0) != a.extent(0) || x.extent(0) != a.extent(1) ||
               x.extent(1) != b.extent(1),
           "solve diagnostics require square A and matching RHS/solution shapes");
  SolveDiagnosticsResult<S> result;
  if (a.extent(0) == 0 || b.extent(1) == 0)
  {
    auto zero = scalar_at_precision<make_real_t<S>>(0, p);
    result.residual.emplace(a.extent(0), b.extent(1), p);
    result.columns.assign(b.extent(1), {zero, zero, zero});
    return result;
  }
  auto a_norm = refinement_detail::coefficient_norm<S>(a, p, result.info);
  if (!result.info.succeeded()) return result;
  auto bv = refinement_detail::pack<S>(b, p, result.info);
  if (!bv) return result;
  auto xv = refinement_detail::pack_negative_transpose<S>(x, p, result.info);
  if (!xv) return result;
  result = refinement_detail::evaluate(a, a_norm, *bv, std::move(*xv), p);
  if (!result.info.succeeded()) result.columns.clear();
  return result;
}
} // namespace uni20::linalg
