#pragma once

/**
 * \file gemm.hpp
 * \ingroup linalg
 * \brief Accessor-respecting reference CPU GEMM for resolved mdspans.
 */

#include <uni20/common/trace.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/cpu/product_arithmetic.hpp>
#include <uni20/mdspan/concepts.hpp>

#include <concepts>
#include <type_traits>

namespace uni20::linalg::cpu
{

/// \brief Report whether resolved mdspans support reference CPU GEMM expressions.
template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
concept GemmCompatible =
    uni20::MutableRankedMdspanLike<OutputMdspan, 2> && uni20::Scalar<Scalar> && uni20::RankedMdspanLike<LhsMdspan, 2> &&
    uni20::RankedMdspanLike<RhsMdspan, 2> &&
    std::same_as<std::remove_cv_t<typename std::remove_cvref_t<OutputMdspan>::element_type>, Scalar> &&
    (!has_runtime_precision_v<Scalar> ||
     (std::same_as<std::remove_cv_t<typename std::remove_cvref_t<LhsMdspan>::element_type>, Scalar> &&
      std::same_as<std::remove_cv_t<typename std::remove_cvref_t<RhsMdspan>::element_type>, Scalar>)) &&
    requires(OutputMdspan& output, LhsMdspan& lhs, RhsMdspan& rhs,
             typename std::remove_cvref_t<OutputMdspan>::index_type index,
             typename std::remove_cvref_t<LhsMdspan>::index_type inner, Scalar value) {
      static_cast<Scalar>(output.operator[](index, index));
      static_cast<Scalar>(lhs.operator[](index, inner));
      static_cast<Scalar>(rhs.operator[](inner, index));
      output.operator[](index, index) = value;
      value += value * value;
      { value == Scalar{} } -> std::convertible_to<bool>;
    };

/// \brief Execute reference CPU GEMM on resolved mdspans.
template <class OutputMdspan, uni20::Scalar Scalar, class LhsMdspan, class RhsMdspan>
  requires GemmCompatible<OutputMdspan, Scalar, LhsMdspan, RhsMdspan>
void gemm(OutputMdspan&& output, Scalar const& alpha_value, LhsMdspan&& lhs, RhsMdspan&& rhs, Scalar const& beta_value,
          detail::ProductArithmetic<Scalar> arithmetic = {})
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  using index_type = typename output_type::index_type;
  // The contracted axis belongs to the inputs, so its bound uses their index type, not the output's.
  using inner_index_type = typename std::remove_cvref_t<LhsMdspan>::index_type;

  CHECK_EQUAL(lhs.extent(1), rhs.extent(0));
  CHECK_EQUAL(output.extent(0), lhs.extent(0));
  CHECK_EQUAL(output.extent(1), rhs.extent(1));

  index_type const rows = static_cast<index_type>(output.extent(0));
  index_type const cols = static_cast<index_type>(output.extent(1));
  inner_index_type const inner = lhs.extent(1);

  auto const alpha = arithmetic.read(alpha_value);
  auto const beta = arithmetic.read(beta_value);
  bool const unit_beta = arithmetic.is_unit(beta);
  if (alpha == Scalar{} || inner == 0)
  {
    if (unit_beta) return;

    for (index_type row = 0; row < rows; ++row)
    {
      for (index_type col = 0; col < cols; ++col)
      {
        if (beta == Scalar{})
          output[row, col] = arithmetic.zero();
        else
          output[row, col] = beta * arithmetic.read(output[row, col]);
      }
    }
    return;
  }

  for (index_type row = 0; row < rows; ++row)
  {
    for (index_type col = 0; col < cols; ++col)
    {
      auto product = arithmetic.zero();
      for (inner_index_type k = 0; k < inner; ++k)
      {
        arithmetic.add_product(product, lhs[row, k], rhs[k, col]);
      }

      if (beta == Scalar{})
      {
        output[row, col] = alpha * product;
      }
      else if (unit_beta)
      {
        output[row, col] = arithmetic.read(output[row, col]) + alpha * product;
      }
      else
      {
        output[row, col] = beta * arithmetic.read(output[row, col]) + alpha * product;
      }
    }
  }
}

} // namespace uni20::linalg::cpu
