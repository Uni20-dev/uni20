#pragma once

/**
 * \file gemv.hpp
 * \ingroup linalg
 * \brief Accessor-respecting reference CPU GEMV for resolved mdspans.
 */

#include <uni20/common/trace.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/cpu/product_arithmetic.hpp>
#include <uni20/mdspan/concepts.hpp>

#include <concepts>
#include <type_traits>

namespace uni20::linalg::cpu
{

/// \brief Report whether resolved mdspans support reference CPU GEMV expressions.
template <class OutputMdspan, class Scalar, class MatrixMdspan, class InputMdspan>
concept GemvCompatible =
    uni20::MutableRankedMdspanLike<OutputMdspan, 1> && uni20::Scalar<Scalar> &&
    uni20::RankedMdspanLike<MatrixMdspan, 2> && uni20::RankedMdspanLike<InputMdspan, 1> &&
    std::same_as<std::remove_cv_t<typename std::remove_cvref_t<OutputMdspan>::element_type>, Scalar> &&
    (!has_runtime_precision_v<Scalar> ||
     (std::same_as<std::remove_cv_t<typename std::remove_cvref_t<MatrixMdspan>::element_type>, Scalar> &&
      std::same_as<std::remove_cv_t<typename std::remove_cvref_t<InputMdspan>::element_type>, Scalar>)) &&
    requires(OutputMdspan& output, MatrixMdspan& matrix, InputMdspan& input,
             typename std::remove_cvref_t<OutputMdspan>::index_type index,
             typename std::remove_cvref_t<InputMdspan>::index_type inner, Scalar value) {
      static_cast<Scalar>(output.operator[](index));
      static_cast<Scalar>(matrix.operator[](index, inner));
      static_cast<Scalar>(input.operator[](inner));
      output.operator[](index) = value;
      value += value * value;
      { value == Scalar{} } -> std::convertible_to<bool>;
    };

/// \brief Execute reference CPU GEMV on resolved mdspans.
template <class OutputMdspan, uni20::Scalar Scalar, class MatrixMdspan, class InputMdspan>
  requires GemvCompatible<OutputMdspan, Scalar, MatrixMdspan, InputMdspan>
void gemv(OutputMdspan&& output, Scalar const& alpha_value, MatrixMdspan&& matrix, InputMdspan&& input,
          Scalar const& beta_value, detail::ProductArithmetic<Scalar> arithmetic = {})
{
  using output_type = std::remove_cvref_t<OutputMdspan>;
  using index_type = typename output_type::index_type;
  // The contracted axis belongs to the inputs, so its bound uses their index type, not the output's.
  using inner_index_type = typename std::remove_cvref_t<InputMdspan>::index_type;

  CHECK_EQUAL(matrix.extent(1), input.extent(0));
  CHECK_EQUAL(output.extent(0), matrix.extent(0));

  index_type const rows = static_cast<index_type>(output.extent(0));
  inner_index_type const inner = input.extent(0);

  auto const alpha = inner == 0 ? arithmetic.zero() : arithmetic.read(alpha_value);
  auto const beta = arithmetic.read(beta_value);
  bool const unit_beta = arithmetic.is_unit(beta);
  for (index_type row = 0; row < rows; ++row)
  {
    auto product = arithmetic.zero();
    if (alpha != Scalar{})
      for (inner_index_type col = 0; col < inner; ++col)
        arithmetic.add_product(product, matrix[row, col], input[col]);
    if (beta == Scalar{})
      output[row] = alpha * product;
    else if (unit_beta)
      output[row] = arithmetic.read(output[row]) + alpha * product;
    else
      output[row] = beta * arithmetic.read(output[row]) + alpha * product;
  }
}

} // namespace uni20::linalg::cpu
