#pragma once

/**
 * \file contract.hpp
 * \ingroup linalg
 * \brief Accessor-respecting reference CPU tensor contraction.
 */

#include <uni20/common/trace.hpp>
#include <uni20/core/scalar_concepts.hpp>
#include <uni20/linalg/contraction_axes.hpp>
#include <uni20/linalg/cpu/product_arithmetic.hpp>
#include <uni20/mdspan/concepts.hpp>
#include <uni20/mdspan/diagonal_accessor.hpp>
#include <uni20/tensor/output.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace uni20::linalg::cpu
{
namespace detail
{

template <class Span, class Scalar, std::size_t... Axis>
consteval bool contraction_input_expressions(std::index_sequence<Axis...>)
{
  using span_type = std::remove_cvref_t<Span>;
  return requires(Span& span, typename span_type::index_type index) {
    static_cast<Scalar>(span.operator[](((void)Axis, index)...));
  };
}

template <class Span, class Scalar, std::size_t... Axis>
consteval bool contraction_output_expressions(std::index_sequence<Axis...>)
{
  using span_type = std::remove_cvref_t<Span>;
  return requires(Span& span, typename span_type::index_type index, Scalar value) {
    static_cast<Scalar>(span.operator[](((void)Axis, index)...));
    span.operator[](((void)Axis, index)...) = value;
  };
}

template <class Span, class Scalar>
concept ReadableDiagonalComponents =
    uni20::DiagonalMdspecLike<Span> &&
    uni20::RankedMdspanLike<decltype(diagonal_components(std::declval<std::remove_cvref_t<Span> const&>())), 1> &&
    contraction_input_expressions<decltype(diagonal_components(std::declval<std::remove_cvref_t<Span> const&>())),
                                  Scalar>(std::make_index_sequence<1>{});

template <class OutputMdspan, class LhsMdspan, class RhsMdspan, std::size_t LhsRank, std::size_t RhsRank,
          std::size_t ContractedRank>
consteval bool contraction_preserves_output_structure()
{
  constexpr std::size_t output_rank = ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank;
  if constexpr (!uni20::DiagonalMdspecLike<OutputMdspan> || output_rank <= 1)
    return true;
  else if constexpr (LhsRank == 0)
    return uni20::DiagonalMdspecLike<RhsMdspan>;
  else if constexpr (RhsRank == 0)
    return uni20::DiagonalMdspecLike<LhsMdspan>;
  else
    return ContractedRank > 0 && uni20::DiagonalMdspecLike<LhsMdspan> && uni20::DiagonalMdspecLike<RhsMdspan>;
}

template <class Span, std::size_t Rank, std::size_t... Axis>
constexpr decltype(auto) element_at(Span& span, std::array<uni20::index_type, Rank> const& indices,
                                    std::index_sequence<Axis...>)
{
  using index_type = typename std::remove_cvref_t<Span>::index_type;
  return span.operator[](static_cast<index_type>(indices[Axis])...);
}

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan, std::size_t LhsRank, std::size_t RhsRank,
          std::size_t ContractedRank, class Arithmetic = ProductArithmetic<Scalar>>
class ContractionLoop {
  public:
    using axes_type = ContractionAxes<LhsRank, RhsRank, ContractedRank>;
    static constexpr std::size_t output_rank = axes_type::output_rank;

    ContractionLoop(OutputMdspan& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta,
                    axes_type const& axes, Arithmetic arithmetic)
        : output_(output), alpha_(alpha), lhs_(lhs), rhs_(rhs), beta_(beta), axes_(axes),
          arithmetic_(std::move(arithmetic))
    {}

    void run() { this->loop_output(0); }

    // Decode only the free indices. Each tile owns whole dot products and
    // follows the same contracted-axis order as the serial loop.
    void run_slice(std::size_t first, std::size_t count)
    {
      for (std::size_t i = first; i < first + count; ++i)
      {
        auto ordinal = i;
        for (std::size_t axis = 0; axis < output_rank; ++axis)
        {
          auto const extent = static_cast<std::size_t>(output_.extent(axis));
          this->set_index(axis, static_cast<index_type>(ordinal % extent));
          ordinal /= extent;
        }
        this->evaluate_output_element();
      }
    }

  private:
    void set_index(std::size_t axis, index_type index)
    {
      output_indices_[axis] = index;
      if (axis < axes_type::lhs_surviving_rank)
        lhs_indices_[axes_.lhs_surviving[axis]] = index;
      else
        rhs_indices_[axes_.rhs_surviving[axis - axes_type::lhs_surviving_rank]] = index;
    }

    void loop_output(std::size_t axis)
    {
      if (axis == output_rank)
      {
        this->evaluate_output_element();
        return;
      }

      auto const extent = static_cast<uni20::index_type>(output_.extent(axis));
      for (uni20::index_type index = 0; index < extent; ++index)
      {
        this->set_index(axis, index);
        this->loop_output(axis + 1);
      }
    }

    void evaluate_output_element()
    {
      auto product = arithmetic_.zero();
      if (alpha_ != Scalar{}) this->accumulate_contracted(0, product);
      arithmetic_.finish_dot(product);

      auto&& output_value = element_at(output_, output_indices_, std::make_index_sequence<output_rank>{});
      if (beta_ == Scalar{})
        output_value = alpha_ * product;
      else if (unit_beta_)
        output_value = arithmetic_.read(output_value) + alpha_ * product;
      else
        output_value = beta_ * arithmetic_.read(output_value) + alpha_ * product;
    }

    void accumulate_contracted(std::size_t axis, Scalar& product)
    {
      if (axis == ContractedRank)
      {
        arithmetic_.add_product(product, element_at(lhs_, lhs_indices_, std::make_index_sequence<LhsRank>{}),
                                element_at(rhs_, rhs_indices_, std::make_index_sequence<RhsRank>{}));
        return;
      }

      auto const lhs_axis = axes_.lhs_contracted[axis];
      auto const rhs_axis = axes_.rhs_contracted[axis];
      auto const extent = static_cast<uni20::index_type>(lhs_.extent(lhs_axis));
      for (uni20::index_type index = 0; index < extent; ++index)
      {
        lhs_indices_[lhs_axis] = index;
        rhs_indices_[rhs_axis] = index;
        this->accumulate_contracted(axis + 1, product);
      }
    }

    OutputMdspan& output_;
    Scalar alpha_;
    LhsMdspan& lhs_;
    RhsMdspan& rhs_;
    Scalar beta_;
    axes_type const& axes_;
    [[no_unique_address]] Arithmetic arithmetic_;
    std::array<uni20::index_type, output_rank> output_indices_{};
    std::array<uni20::index_type, LhsRank> lhs_indices_{};
    std::array<uni20::index_type, RhsRank> rhs_indices_{};
    bool unit_beta_ = arithmetic_.is_unit(beta_);
};

template <class OutputMdspan, class Scalar, class Product>
void contract_matrix_elements(OutputMdspan& output, Scalar alpha, Scalar beta,
                              ProductArithmetic<Scalar> const& arithmetic, Product&& product_at)
{
  bool const unit_beta = arithmetic.is_unit(beta);
  for (uni20::index_type row = 0; row < static_cast<uni20::index_type>(output.extent(0)); ++row)
  {
    for (uni20::index_type column = 0; column < static_cast<uni20::index_type>(output.extent(1)); ++column)
    {
      auto product = arithmetic.zero();
      if (alpha != Scalar{}) product = product_at(row, column);

      std::array<uni20::index_type, 2> const output_indices{row, column};
      auto&& output_value = element_at(output, output_indices, std::make_index_sequence<2>{});
      if (beta == Scalar{})
        output_value = alpha * product;
      else if (unit_beta)
        output_value = arithmetic.read(output_value) + alpha * product;
      else
        output_value = beta * arithmetic.read(output_value) + alpha * product;
    }
  }
}

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
void contract_two_diagonal_matrices(OutputMdspan& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta,
                                    ProductArithmetic<Scalar> const& arithmetic)
{
  auto const lhs_components = diagonal_components(lhs);
  auto const rhs_components = diagonal_components(rhs);
  bool const unit_beta = arithmetic.is_unit(beta);
  auto scale_output = [&](auto&& value) {
    if (beta == Scalar{})
      value = arithmetic.zero();
    else if (unit_beta)
      value = arithmetic.read(value);
    else
      value = beta * arithmetic.read(value);
  };
  auto update_components = [&](auto output_components) {
    auto const extent = std::min({static_cast<uni20::index_type>(output_components.extent(0)),
                                  static_cast<uni20::index_type>(lhs_components.extent(0)),
                                  static_cast<uni20::index_type>(rhs_components.extent(0))});
    for (uni20::index_type index = 0; index < static_cast<uni20::index_type>(output_components.extent(0)); ++index)
      scale_output(output_components[index]);
    if (alpha == Scalar{}) return;
    for (uni20::index_type index = 0; index < extent; ++index)
      output_components[index] =
          arithmetic.read(output_components[index]) +
          alpha * arithmetic.read(lhs_components[index]) * arithmetic.read(rhs_components[index]);
  };

  if constexpr (uni20::MutableDiagonalMdspecLike<OutputMdspan>)
  {
    update_components(diagonal_components(output));
  }
  else
  {
    for (uni20::index_type row = 0; row < static_cast<uni20::index_type>(output.extent(0)); ++row)
    {
      for (uni20::index_type column = 0; column < static_cast<uni20::index_type>(output.extent(1)); ++column)
      {
        std::array<uni20::index_type, 2> const indices{row, column};
        scale_output(element_at(output, indices, std::make_index_sequence<2>{}));
      }
    }
    auto const extent =
        std::min({static_cast<uni20::index_type>(output.extent(0)), static_cast<uni20::index_type>(output.extent(1)),
                  static_cast<uni20::index_type>(lhs_components.extent(0)),
                  static_cast<uni20::index_type>(rhs_components.extent(0))});
    if (alpha == Scalar{}) return;
    for (uni20::index_type index = 0; index < extent; ++index)
      output[index, index] = arithmetic.read(output[index, index]) +
                             alpha * arithmetic.read(lhs_components[index]) * arithmetic.read(rhs_components[index]);
  }
}

template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan>
void contract_diagonal_matrices(OutputMdspan& output, Scalar alpha, LhsMdspan& lhs, RhsMdspan& rhs, Scalar beta,
                                ContractionAxes<2, 2, 1> const& axes, ProductArithmetic<Scalar> const& arithmetic)
{
  if constexpr (ReadableDiagonalComponents<LhsMdspan, Scalar> && ReadableDiagonalComponents<RhsMdspan, Scalar>)
  {
    contract_two_diagonal_matrices(output, alpha, lhs, rhs, beta, arithmetic);
  }
  else if constexpr (ReadableDiagonalComponents<LhsMdspan, Scalar>)
  {
    auto const components = diagonal_components(lhs);
    contract_matrix_elements(
        output, alpha, beta, arithmetic, [&](uni20::index_type row, uni20::index_type column) -> Scalar {
          if (row >= static_cast<uni20::index_type>(components.extent(0))) return arithmetic.zero();
          std::array<uni20::index_type, 2> rhs_indices{};
          rhs_indices[axes.rhs_contracted[0]] = row;
          rhs_indices[axes.rhs_surviving[0]] = column;
          return arithmetic.read(components[static_cast<typename decltype(components)::index_type>(row)]) *
                 arithmetic.read(element_at(rhs, rhs_indices, std::make_index_sequence<2>{}));
        });
  }
  else
  {
    auto const components = diagonal_components(rhs);
    contract_matrix_elements(
        output, alpha, beta, arithmetic, [&](uni20::index_type row, uni20::index_type column) -> Scalar {
          if (column >= static_cast<uni20::index_type>(components.extent(0))) return arithmetic.zero();
          std::array<uni20::index_type, 2> lhs_indices{};
          lhs_indices[axes.lhs_surviving[0]] = row;
          lhs_indices[axes.lhs_contracted[0]] = column;
          return arithmetic.read(element_at(lhs, lhs_indices, std::make_index_sequence<2>{})) *
                 arithmetic.read(components[static_cast<typename decltype(components)::index_type>(column)]);
        });
  }
}

} // namespace detail

/// \brief Report whether resolved mdspans support reference contraction expressions.
template <class OutputMdspan, class Scalar, class LhsMdspan, class RhsMdspan, std::size_t LhsRank, std::size_t RhsRank,
          std::size_t ContractedRank>
concept ContractionCompatible =
    uni20::MutableRankedMdspanLike<OutputMdspan, ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank> &&
    uni20::Scalar<Scalar> && uni20::RankedMdspanLike<LhsMdspan, LhsRank> &&
    uni20::RankedMdspanLike<RhsMdspan, RhsRank> &&
    std::same_as<std::remove_cv_t<typename std::remove_cvref_t<OutputMdspan>::element_type>, Scalar> &&
    detail::contraction_output_expressions<OutputMdspan, Scalar>(
        std::make_index_sequence<ContractionAxes<LhsRank, RhsRank, ContractedRank>::output_rank>{}) &&
    detail::contraction_input_expressions<LhsMdspan, Scalar>(std::make_index_sequence<LhsRank>{}) &&
    detail::contraction_input_expressions<RhsMdspan, Scalar>(std::make_index_sequence<RhsRank>{}) &&
    detail::contraction_preserves_output_structure<OutputMdspan, LhsMdspan, RhsMdspan, LhsRank, RhsRank,
                                                   ContractedRank>() &&
    requires(Scalar value) {
      value += value * value;
      { value == Scalar{} } -> std::convertible_to<bool>;
      { value != Scalar{} } -> std::convertible_to<bool>;
    };

/// \brief Execute a fixed-output pairwise contraction over resolved host mdspans.
/// \details Rank-two contractions with a generalized-diagonal operand read its
///          rank-one stored components directly. The general correctness path
///          evaluates every operand through its accessor and supports rank-zero
///          operands, outer products, empty contracted extents, and arbitrary
///          mdspan mappings.
template <class OutputMdspan, uni20::Scalar Scalar, class LhsMdspan, class RhsMdspan, std::size_t LhsRank,
          std::size_t RhsRank, std::size_t ContractedRank>
  requires ContractionCompatible<OutputMdspan, Scalar, LhsMdspan, RhsMdspan, LhsRank, RhsRank, ContractedRank>
void contract(OutputMdspan& output, Scalar const& alpha_value, LhsMdspan& lhs, RhsMdspan& rhs, Scalar const& beta_value,
              ContractionAxes<LhsRank, RhsRank, ContractedRank> const& axes,
              detail::ProductArithmetic<Scalar> arithmetic = {})
{
  DEBUG_PRECONDITION(uni20::tensor_extents_equal(output.extents(), contraction_output_extents(lhs, rhs, axes)),
                     "contraction output extents do not match the surviving input axes");

  auto const alpha = arithmetic.read(alpha_value);
  auto const beta = arithmetic.read(beta_value);
  if constexpr (LhsRank == 2 && RhsRank == 2 && ContractedRank == 1 &&
                (detail::ReadableDiagonalComponents<LhsMdspan, Scalar> ||
                 detail::ReadableDiagonalComponents<RhsMdspan, Scalar>))
  {
    detail::contract_diagonal_matrices(output, alpha, lhs, rhs, beta, axes, arithmetic);
  }
  else
  {
    detail::ContractionLoop<OutputMdspan, Scalar, LhsMdspan, RhsMdspan, LhsRank, RhsRank, ContractedRank> loop{
        output, alpha, lhs, rhs, beta, axes, std::move(arithmetic)};
    loop.run();
  }
}

} // namespace uni20::linalg::cpu
