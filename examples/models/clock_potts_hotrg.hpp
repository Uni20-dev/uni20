// clock_potts_hotrg.hpp -- the Z(q) clock and Potts example on u1_hotrg.hpp: the vertex of the
// selected model, and the readers of its temperature and its ring levels that the executable and its
// checks share.
//
// The block vertex comes from clock_model.hpp or potts_model.hpp: T : (l, d) <- (u, r) with
// q_u + q_r = q_l + q_d mod q, one 1 x 1 block per conserving key, and the element
// sqrt(lambda_u lambda_r lambda_l lambda_d) of the bond Fourier weights lambda.
#pragma once

#include "clock_model.hpp"
#include "dense_hotrg.hpp"
#include "potts_model.hpp"
#include "u1_hotrg.hpp"

#include <uni20/core/math_constants.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/core/scalar_io.hpp>

#include <algorithm>
#include <concepts>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{

/// \brief The dense engine's model selector: clock or Potts.
using model = uni20::examples::dense_hotrg::model;

/// \brief The name of a model, "clock" or "potts".
[[nodiscard]] inline char const* model_name(model which) { return which == model::potts ? "potts" : "clock"; }

/// \brief The Z(q) block vertex of the clock or Potts model at coupling K, from the model's module.
/// \throws std::invalid_argument As clock_model::block_vertex and potts_model::block_vertex.
template <uni20::Real R> [[nodiscard]] u1_hotrg::scaled_vertex<R> block_vertex(model which, int q, R const& K)
{
  return which == model::potts ? uni20::examples::potts_model::block_vertex<R>(q, K)
                               : uni20::examples::clock_model::block_vertex<R>(q, K);
}

/// \brief K = 1 / T for a decimal temperature T > 0 in coupling units (J = 1), parsed at precision p.
/// \throws std::invalid_argument If the text is not a finite positive decimal number; the message
///         contains the text.
template <uni20::Real R> [[nodiscard]] R coupling(std::string const& temperature, uni20::Precision p)
{
  auto const refuse = [&] {
    return std::invalid_argument("temperature must be a finite positive decimal number, got \"" + temperature + "\"");
  };
  R value;
  try
  {
    if constexpr (requires { uni20::parse_real<R>(std::string_view(temperature), p); })
      value = uni20::parse_real<R>(std::string_view(temperature), p);
    else
      value = uni20::parse_real<R>(std::string_view(temperature));
  }
  catch (std::exception const&)
  {
    throw refuse();
  }
  if (!uni20::isfinite(value) || !(value > 0)) throw refuse();
  return uni20::scalar_at_precision<R>(1, p) / value;
}

/// \brief The scaling dimension X = (m / 2 pi) ln |lambda_0 / lambda| of a level of the ring of m tensors.
/// \details `vacuum` is the leading charge-0 level lambda_0 of the same ring.  Near degeneracy the
///          relative gap keeps the digits that the difference of two logarithms loses.  Empty if
///          either modulus is zero or not a number, or if X is not finite.
template <uni20::Real R> [[nodiscard]] std::optional<R> scaling_dimension(R const& vacuum, R const& level, int blocks)
{
  using uni20::math::abs;
  R const top = abs(vacuum), value = abs(level);
  if (!(top > R(0) && value > R(0))) return std::nullopt;
  R const gap = top - value;
  R const log_ratio =
      abs(gap) <= value / R(2) ? uni20::math::log1p(gap / value) : uni20::math::log(top) - uni20::math::log(value);
  R const x = R(blocks) * log_ratio / (R(2) * uni20::pi<R>);
  return uni20::isfinite(x) ? std::optional<R>(x) : std::nullopt;
}

/// \brief The leading levels of one charge sector of a ring, with the solver's account of them.
template <uni20::Real R> struct sector_levels
{
    std::vector<R> eigenvalues = {}; ///< Real parts, in descending order of modulus.
    std::optional<R> residual = {};  ///< Largest Ritz residual over the largest modulus; none on one tensor.
    bool converged = true;           ///< Every level met the solver's tolerance; a dense sector always does.
};

/// \brief The leading `count` levels of the ring of `blocks` coarse tensors in every charge sector, by residue.
/// \details The ring of one tensor is diagonalized whole (u1_hotrg::ring_levels).  The rings of
///          two and three tensors are read by Arnoldi (u1_hotrg::block_ring_levels) at zero ring
///          momentum, without a twist, with a basis of `krylov_dimension` vectors, raised to
///          `count + 2` if smaller; 0 takes the solver's default, max(20, 6 count + 8) within the
///          sector.  The engine's default basis of 8 is sized for two well-separated leading levels:
///          it can stop on closely spaced third and fourth levels before they converge.
/// \throws std::invalid_argument As u1_hotrg::block_ring_levels, for `blocks` other than 1, 2 or 3.
template <uni20::Real R>
  requires uni20::LapackReal<R>
[[nodiscard]] std::vector<sector_levels<R>> read_ring_levels(u1_hotrg::site_tensor<R> const& t, int blocks, int q,
                                                             u1_hotrg::idx count, u1_hotrg::idx krylov_dimension)
{
  std::vector<sector_levels<R>> levels(static_cast<std::size_t>(q));
  if (blocks == 1)
  {
    auto const ring = u1_hotrg::ring_levels(t);
    for (int charge = 0; charge < q; ++charge)
    {
      auto const found = ring.eigenvalues.find(charge);
      if (found == ring.eigenvalues.end()) continue;
      auto values = found->second;
      std::ranges::sort(values, [](R const& x, R const& y) { return uni20::math::abs(x) > uni20::math::abs(y); });
      if (values.size() > count) values.resize(count);
      levels[static_cast<std::size_t>(charge)].eigenvalues = std::move(values);
    }
    return levels;
  }
  u1_hotrg::ring_options const options{
      .count = count, .krylov_dimension = krylov_dimension, .momentum = u1_hotrg::ring_momentum::zero};
  for (int charge = 0; charge < q; ++charge)
  {
    auto ring = u1_hotrg::block_ring_levels(t, blocks, charge, false, options);
    levels[static_cast<std::size_t>(charge)] = {std::move(ring.eigenvalues), ring.residual, ring.converged};
  }
  return levels;
}

} // namespace uni20::examples::clock_potts_hotrg
