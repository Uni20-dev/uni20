// abelian_hotrg_replay.hpp -- saved half steps of a block HOTRG flow, and their replay with impurities.
//
// A flow of abelian_hotrg.hpp takes two half steps per round, y then x.  A saved step is what a replay
// needs of one of them: its axis, its isometry W : (r1, r2) <- (k) and the norm its coarse tensor was
// divided by.  The replay starts from the vertex again, rebuilds the pure tensor T from the saved steps
// and carries impurity tensors S_i beside it with the same isometries and norms.  For two sites joined
// along the step's axis, X above Y in a y step and X to the right of Y in an x step, with
// E(X) = exchange_axes(X),
//
//   A(X, Y) = apply_isometry(X, Y, W)                for a y step
//   A(X, Y) = E( apply_isometry(E(X), E(Y), W) )     for an x step
//
//   S_i <- ( A(S_i, T) + A(T, S_i) ) / (2 norm)      for every impurity, with T before the step
//   T   <-   A(T, T) / norm
//
// An impurity is the block with one of its sites replaced.  The coarse block has twice the sites, so
// the replaced one sits in either half with equal weight: hence the average over the two places.
// The sum over the places of the replaced site is this average times the number of sites.
//
// An impurity has the symmetry and the four spaces of the vertex, so it carries no charge.
//
// Tensors are on the host.
#pragma once

#include "abelian_hotrg.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace uni20::examples::abelian_hotrg
{

/// \brief One half step of a flow, as a replay needs it.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
struct saved_step
{
    axis along;                           ///< The axis of the step.
    isometry_tensor<R, Storage> isometry; ///< W : (r1, r2) <- (k) of the step, for x with the axes exchanged.
    R norm;                               ///< The factor the coarse tensor was divided by.
};

/// \brief A step observer of `flow` that appends each step to a list.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
  requires cut_scalar<R>
struct step_saver
{
    std::vector<saved_step<R, Storage>>* steps; ///< The list appended to; it must outlive the flow.

    /// \brief Append the axis, a copy of the isometry and the norm of `step`, taken along `along`.
    void operator()(axis along, step_result<R, Storage> const& step, R const& norm) const
    {
      steps->push_back({along, step.isometry, norm});
    }
};

/// \brief The pure tensor and the impurities carried beside it.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>> struct carried
{
    site_tensor<R, Storage> pure;                    ///< The coarse tensor, divided by every norm so far.
    std::vector<site_tensor<R, Storage>> impurities; ///< Each over the spaces of `pure`, divided by the same norms.
    R initial_norm; ///< The Frobenius norm the vertex and the impurities were divided by.
};

/// \brief The state before the first step: the vertex and the impurities divided by the Frobenius norm of
///        the vertex, as `flow` normalizes its input.
/// \details An impurity is given with the prefactor of the vertex taken out, the same factor
///          exp(unit.log_prefactor).  One with another prefactor gives an expectation value that is off by
///          the ratio of the two, and `start` cannot see it.
/// \throws std::invalid_argument If the norm of the vertex is not positive and finite, or if an impurity
///         differs from the vertex in symmetry or in one of its spaces, the leg label of a space included.
template <uni20::Real R, class Storage>
[[nodiscard]] carried<R, Storage> start(scaled_vertex<R, Storage> const& unit,
                                        std::vector<site_tensor<R, Storage>> impurities = {})
{
  auto const& vertex = unit.tensor;
  R const norm = detail::frobenius_norm(vertex);
  detail::require(norm > R(0) && uni20::isfinite(norm), "start: the vertex must have a positive finite Frobenius norm");
  for (auto const& impurity : impurities)
    detail::require(impurity.symmetry() == vertex.symmetry() && impurity.codomain() == vertex.codomain() &&
                        impurity.domain() == vertex.domain(),
                    "start: an impurity and the vertex differ in symmetry or spaces");

  carried<R, Storage> state{.pure = vertex, .impurities = std::move(impurities), .initial_norm = norm};
  detail::divide(state.pure, norm);
  for (auto& impurity : state.impurities)
    detail::divide(impurity, norm);
  return state;
}

/// \brief Apply one saved step to the pure tensor and to every impurity.
/// \details Costs one update contraction for the pure tensor and two for each impurity.  Every new tensor
///          is built before the state changes: a call that throws leaves the state as it was.
///
///          The saved norm is used, not recomputed, and the tensors are divided by it as the flow divides
///          its own.  On the machine and build that saved the steps, this rebuilds the tensor of the flow
///          to rounding.  With steps saved on another machine or on a device, the scale of the pure tensor
///          drifts from that of the flow by a rounding difference that doubles at every half step.
///          Expectation values are ratios and do not see it, until the scale leaves the range of the
///          element type; `expectation` then throws.
///
///          The replay takes host tensors, so the step observer of a flow on a device has to copy each
///          isometry to the host with `uni20::to_host` before it saves the step, which `step_saver` does not do.
/// \throws std::invalid_argument If the norm is not positive and finite, or, from the contraction of the
///         library, if the isometry does not fit the tensors in symmetry or spaces.
template <uni20::Real R, class Storage> void advance(carried<R, Storage>& state, saved_step<R, Storage> const& step)
{
  using site = site_tensor<R, Storage>;
  detail::require(step.norm > R(0) && uni20::isfinite(step.norm), "advance: a positive finite norm required");
  auto const join = [&step](site const& first, site const& second) -> site {
    if (step.along == axis::y) return apply_isometry(first, second, step.isometry);
    return exchange_axes(apply_isometry(exchange_axes(first), exchange_axes(second), step.isometry));
  };
  std::vector<site> impurities;
  impurities.reserve(state.impurities.size());
  for (auto const& impurity : state.impurities)
  {
    // The library's sum of two block tensors carries no working precision; the copy gives it that of the pure tensor.
    site sum = [&]() -> site {
      auto total = uni20::add(join(impurity, state.pure), join(state.pure, impurity));
      if constexpr (uni20::has_runtime_precision_v<R>)
        return owned(total, detail::precision_of(state.pure));
      else
        return total;
    }();
    detail::divide(sum, R(2 * step.norm));
    impurities.push_back(std::move(sum));
  }
  site pure = join(state.pure, state.pure);
  detail::divide(pure, step.norm);

  state.pure = std::move(pure);
  state.impurities = std::move(impurities);
}

/// \brief `start`, then `advance` over the steps in order.
/// \throws std::invalid_argument As `start` and `advance`.
template <uni20::Real R, class Storage>
[[nodiscard]] carried<R, Storage> replay(scaled_vertex<R, Storage> const& unit,
                                         std::vector<saved_step<R, Storage>> const& steps,
                                         std::vector<site_tensor<R, Storage>> impurities = {})
{
  carried<R, Storage> state = start(unit, std::move(impurities));
  for (auto const& step : steps)
    advance(state, step);
  return state;
}

/// \brief torus_trace(impurities[which]) / torus_trace(pure): the expectation value on the block closed on
///        itself in both directions.
/// \details A pure trace below the smallest normal number carries fewer digits, and so does the ratio, so it is
///          refused as a zero is.  An element type without a smallest normal number, mpreal, has no such numbers,
///          and only a zero is refused.
/// \throws std::invalid_argument If there is no impurity `which`, if the pure trace is not finite, if it is
///         smaller in modulus than the smallest normal number of the element type or, for a type without one, is
///         zero, or if the quotient is not finite.
template <uni20::Real R, class Storage> [[nodiscard]] R expectation(carried<R, Storage> const& state, std::size_t which)
{
  detail::require(which < state.impurities.size(), "expectation: no such impurity");
  R const pure = torus_trace(state.pure);
  if constexpr (requires { uni20::numeric_limits<R>::min(); })
    detail::require(uni20::isfinite(pure) && uni20::math::abs(pure) >= uni20::numeric_limits<R>::min(),
                    "expectation: the trace of the pure tensor is below the normal numbers or not finite");
  else
    detail::require(uni20::isfinite(pure) && pure != R(0),
                    "expectation: the trace of the pure tensor is zero or not finite");
  R const value = torus_trace(state.impurities[which]) / pure;
  detail::require(uni20::isfinite(value), "expectation: the quotient of the two traces is not finite");
  return value;
}

} // namespace uni20::examples::abelian_hotrg
