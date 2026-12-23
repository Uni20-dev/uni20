// dense_hotrg_replay.hpp -- saved half steps of a dense HOTRG flow, and their replay with impurities.
//
// A flow of dense_hotrg.hpp takes two half steps per round, y then x.  A saved step is what a replay
// needs of one of them: its axis, its isometry U[a, b, k] and the norm its coarse tensor was divided
// by.  The replay starts from the vertex again, rebuilds the pure tensor T from the saved steps and
// carries impurity tensors S_i beside it with the same isometries and norms.  For two sites X, Y
// joined along the step's axis, with E(X) = exchange_axes(X),
//
//   A(X, Y) = apply_isometry(X, Y, U, axis::y)          for a y step
//   A(X, Y) = apply_isometry(E(X), E(Y), U, axis::x)    for an x step
//
//   S_i <- ( A(S_i, T) + A(T, S_i) ) / (2 norm)         for every impurity, with T before the step
//   T   <-   A(T, T) / norm
//
// An impurity is the block with one of its sites replaced.  The coarse block has twice the sites, so
// the replaced one sits in either half with equal weight: hence the average over the two places.
// The sum over the places of the replaced site is this average times the number of sites.
//
// Tensors are on the host.
#pragma once

#include "dense_hotrg.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace uni20::examples::dense_hotrg
{

/// \brief One half step of a flow, as a replay needs it.
template <uni20::Real R> struct saved_step
{
    axis along;   ///< the axis of the step
    tensor3<R> U; ///< the isometry [a, b, k] of the step
    R norm;       ///< the factor the coarse tensor was divided by
};

/// \brief A step observer of `flow` that appends each step to a list.
template <uni20::Real R> struct step_saver
{
    std::vector<saved_step<R>>* steps; ///< the list appended to; it must outlive the flow

    /// \brief Append the axis, isometry and norm of `step`, taken along `along`.
    void operator()(axis along, step_result<R, host_place> const& step) const
    {
      steps->push_back({along, step.U, step.norm});
    }
};

/// \brief The pure tensor and the impurities carried beside it.
template <uni20::Real R> struct carried
{
    tensor4<R> pure;                    ///< the coarse tensor, divided by every norm so far
    std::vector<tensor4<R>> impurities; ///< each with the extents of `pure`, divided by the same norms
    R initial_norm;                     ///< the factor the vertex and the impurities were divided by
};

/// \brief The state before the first step: the vertex and the impurities divided by the largest
///        modulus of the vertex, as `flow` normalizes its input.
/// \throws std::invalid_argument if the vertex is zero or not finite, or if the extents of an impurity
///         differ from those of the vertex.
template <uni20::Real R>
[[nodiscard]] carried<R> start(scaled_tensor<R> const& unit, std::vector<tensor4<R>> impurities = {})
{
  R norm = uni20::scalar_at_precision<R>(0, uni20::precision_of(unit.tensor));
  for (auto const& value : unit.tensor.storage())
  {
    detail::require(uni20::isfinite(value), "start: the vertex must be finite");
    norm = std::max(norm, uni20::math::abs(value));
  }
  detail::require(norm > 0, "start: the vertex is zero");
  for (auto const& impurity : impurities)
    for (std::size_t i = 0; i < 4; ++i)
      detail::require(impurity.extent(i) == unit.tensor.extent(i),
                      "start: an impurity and the vertex differ in extents");

  carried<R> state{.pure = unit.tensor, .impurities = std::move(impurities), .initial_norm = norm};
  // Divide directly, as flow does: the reciprocal of a tiny finite norm could overflow.
  auto const normalize = [&](tensor4<R>& t) {
    for (auto& value : t.storage())
      value /= norm;
  };
  normalize(state.pure);
  for (auto& impurity : state.impurities)
    normalize(impurity);
  return state;
}

/// \brief Apply one saved step to the pure tensor and to every impurity.
/// \details Costs one update contraction for the pure tensor and two for each impurity.  The saved
///          norm is used, not recomputed, and the pure tensor is scaled as the engine scales it.
/// \throws std::invalid_argument if the norm is not positive and finite, or if the isometry does not
///         fit the tensors.
template <uni20::Real R> void advance(carried<R>& state, saved_step<R> const& step)
{
  detail::require(uni20::isfinite(step.norm) && step.norm > 0, "advance: a positive finite norm required");
  auto const join = [&](tensor4<R> const& upper, tensor4<R> const& lower) -> tensor4<R> {
    if (step.along == axis::y) return apply_isometry(upper, lower, step.U, axis::y);
    return apply_isometry(exchange_axes(upper), exchange_axes(lower), step.U, axis::x);
  };
  R const factor = R(1 / step.norm);
  for (auto& impurity : state.impurities)
  {
    tensor4<R> sum = join(impurity, state.pure);
    tensor4<R> const other = join(state.pure, impurity);
    auto term = other.storage().begin();
    for (auto& value : sum.storage())
      value = R(value) + R(*term++);
    scale(sum, R(factor / 2));
    impurity = std::move(sum);
  }
  tensor4<R> pure = join(state.pure, state.pure);
  scale(pure, factor);
  state.pure = std::move(pure);
}

/// \brief `start`, then `advance` over the steps in order.
/// \throws std::invalid_argument as `start` and `advance` do.
template <uni20::Real R>
[[nodiscard]] carried<R> replay(scaled_tensor<R> const& unit, std::vector<saved_step<R>> const& steps,
                                std::vector<tensor4<R>> impurities = {})
{
  carried<R> state = start(unit, std::move(impurities));
  for (auto const& step : steps)
    advance(state, step);
  return state;
}

/// \brief torus_trace(impurities[which]) / torus_trace(pure): the expectation value on the block
///        closed on itself in both directions.
/// \throws std::invalid_argument if there is no impurity `which`, or if the pure trace is zero or not
///         finite.
template <uni20::Real R> [[nodiscard]] R expectation(carried<R> const& state, std::size_t which)
{
  detail::require(which < state.impurities.size(), "expectation: no such impurity");
  R const pure = torus_trace(state.pure);
  detail::require(uni20::isfinite(pure) && pure != 0,
                  "expectation: the trace of the pure tensor is zero or not finite");
  return torus_trace(state.impurities[which]) / pure;
}

} // namespace uni20::examples::dense_hotrg
