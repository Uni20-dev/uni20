// clock_potts_hotrg.hpp -- the clock and Potts example on the Z(q) block engine abelian_hotrg.hpp and the
// dense engine dense_hotrg.hpp: the vertices of the selected model, the readers of its temperature,
// field and ring levels, and the dense run in a field, which the executable and its checks share.
//
// The block vertex comes from clock_model.hpp or potts_model.hpp: T : (l, d) <- (u, r) with
// q_u + q_r = q_l + q_d mod q, one 1 x 1 block per conserving key, and the element
// sqrt(lambda_u lambda_r lambda_l lambda_d) of the bond Fourier weights lambda.
//
// The dense run starts from the spin-basis vertex in an external field h and carries the impurity
// tensors of the magnetization and of the energy in step with the flow (dense_hotrg_replay.hpp).
#pragma once

#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"
#include "clock_model.hpp"
#include "dense_hotrg.hpp"
#include "dense_hotrg_replay.hpp"
#include "potts_model.hpp"

#include <uni20/core/math_constants.hpp>
#include <uni20/core/runtime_precision.hpp>
#include <uni20/core/scalar_io.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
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
template <uni20::Real R> [[nodiscard]] abelian_hotrg::scaled_vertex<R> block_vertex(model which, int q, R const& K)
{
  return which == model::potts ? uni20::examples::potts_model::block_vertex<R>(q, K)
                               : uni20::examples::clock_model::block_vertex<R>(q, K);
}

/// \brief The dense spin-basis vertex of the clock or Potts model at coupling K in the field h, from
///        the model's module.
/// \throws std::invalid_argument As clock_model::spin_vertex and potts_model::spin_vertex.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::scaled_tensor<R> spin_vertex(model which, int q, R const& K, R const& h)
{
  return which == model::potts ? uni20::examples::potts_model::spin_vertex<R>(q, K, h)
                               : uni20::examples::clock_model::spin_vertex<R>(q, K, h);
}

/// \brief The impurity of the order parameter, with the prefactor of spin_vertex(which, q, K, h).
/// \throws std::invalid_argument As clock_model::spin_magnetization and potts_model::spin_magnetization.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::tensor4<R> spin_magnetization(model which, int q, R const& K, R const& h)
{
  return which == model::potts ? uni20::examples::potts_model::spin_magnetization<R>(q, K, h)
                               : uni20::examples::clock_model::spin_magnetization<R>(q, K, h);
}

/// \brief The impurity of the energy per site in units of J, with the prefactor of
///        spin_vertex(which, q, K, h).
/// \throws std::invalid_argument As clock_model::spin_energy and potts_model::spin_energy.
template <uni20::Real R> [[nodiscard]] dense_hotrg::tensor4<R> spin_energy(model which, int q, R const& K, R const& h)
{
  return which == model::potts ? uni20::examples::potts_model::spin_energy<R>(q, K, h)
                               : uni20::examples::clock_model::spin_energy<R>(q, K, h);
}

namespace detail
{
/// \brief The value of a decimal text at precision p; empty if it is not a finite decimal number.
template <uni20::Real R> [[nodiscard]] std::optional<R> finite_decimal(std::string const& text, uni20::Precision p)
{
  try
  {
    R value;
    if constexpr (requires { uni20::parse_real<R>(std::string_view(text), p); })
      value = uni20::parse_real<R>(std::string_view(text), p);
    else
      value = uni20::parse_real<R>(std::string_view(text));
    return uni20::isfinite(value) ? std::optional<R>(std::move(value)) : std::nullopt;
  }
  catch (std::exception const&)
  {
    return std::nullopt;
  }
}
} // namespace detail

/// \brief K = 1 / T for a decimal temperature T > 0 in coupling units (J = 1), parsed at precision p.
/// \throws std::invalid_argument If the text is not a finite positive decimal number; the message
///         contains the text.
template <uni20::Real R> [[nodiscard]] R coupling(std::string const& temperature, uni20::Precision p)
{
  auto const value = detail::finite_decimal<R>(temperature, p);
  if (!value || !(*value > 0))
    throw std::invalid_argument("temperature must be a finite positive decimal number, got \"" + temperature + "\"");
  return uni20::scalar_at_precision<R>(1, p) / *value;
}

/// \brief The field h in units of J for a decimal text of either sign, parsed at precision p.
/// \throws std::invalid_argument If the text is not a finite decimal number; the message contains the text.
template <uni20::Real R> [[nodiscard]] R field(std::string const& text, uni20::Precision p)
{
  auto value = detail::finite_decimal<R>(text, p);
  if (!value) throw std::invalid_argument("field must be a finite decimal number, got \"" + text + "\"");
  return *std::move(value);
}

/// \brief One round of a dense run.
template <uni20::Real R> struct dense_round
{
    int log2_width;   ///< The block has width 2^log2_width.
    std::size_t bond; ///< The larger kept extent of the round's two isometries.
    R discarded_y;    ///< Discarded fraction of the Gram trace of the y step.
    R discarded_x;    ///< Discarded fraction of the Gram trace of the x step.
    R lnz;            ///< ln Z per site of the block closed on itself in both directions.
    R magnetization;  ///< The order parameter m on the same block.
    R energy;         ///< The energy per site u in units of J on the same block, the field term included.
};

/// \brief What a dense run reports once.
template <uni20::Real R> struct dense_summary
{
    R unit_lnz;  ///< ln Z of one site closed on itself in both directions.
    R log_scale; ///< The logarithmic prefactor of the vertex.
};

/// \brief Run the dense flow in the spin basis and carry the two impurities in step with it.
/// \details `on_round(dense_round<R> const&)` is called once per round.  The flow takes the `svd` cut,
///          with `clusters` placing it near a tied cluster, so with ClusterMode::Keep the bond can exceed
///          `bond`.  Only the two steps of the current round are held.
/// \throws std::invalid_argument As spin_vertex, spin_magnetization, spin_energy and dense_hotrg::flow,
///         and if the trace of a coarse tensor is zero or not finite.
template <uni20::Real R, class OnRound>
dense_summary<R> dense_run(model which, int q, R const& K, R const& h, std::size_t bond, int rounds,
                           uni20::linalg::ClusterPolicy<R> const& clusters, OnRound&& on_round)
{
  auto const vertex = spin_vertex(which, q, K, h);
  auto state = dense_hotrg::start(vertex, {spin_magnetization(which, q, K, h), spin_energy(which, q, K, h)});
  std::vector<dense_hotrg::saved_step<R>> steps;
  auto const record = dense_hotrg::flow(
      vertex, bond, rounds,
      [&](dense_hotrg::flow_record<R> const& flow, auto const&) {
        std::size_t kept = 0;
        for (auto const& step : steps)
        {
          kept = std::max<std::size_t>(kept, step.U.extent(2));
          dense_hotrg::advance(state, step);
        }
        steps.clear();
        on_round(dense_round<R>{.log2_width = flow.log2_width.back(),
                                .bond = kept,
                                .discarded_y = flow.discarded_y.back(),
                                .discarded_x = flow.discarded_x.back(),
                                .lnz = flow.lnz.back(),
                                .magnetization = dense_hotrg::expectation(state, 0),
                                .energy = dense_hotrg::expectation(state, 1)});
      },
      dense_hotrg::cut_method::svd, {}, clusters, dense_hotrg::step_saver<R>{&steps});
  return {.unit_lnz = record.unit_lnz, .log_scale = vertex.log_scale};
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
/// \details The ring of one tensor is diagonalized whole (abelian_hotrg::ring_levels).  The rings of
///          two and three tensors are read by Arnoldi (abelian_hotrg::block_ring_levels) at zero ring
///          momentum, without a twist, with a basis of `krylov_dimension` vectors, raised to
///          `count + 2` if smaller; 0 takes the solver's default, max(20, 6 count + 8) within the
///          sector.  The engine's default basis of 8 is sized for two well-separated leading levels:
///          it can stop on closely spaced third and fourth levels before they converge.  A residue becomes
///          the engine's charge through the tensor's charge_group.
/// \throws std::invalid_argument As abelian_hotrg::block_ring_levels, for `blocks` other than 1, 2 or 3, and
///         as charge_labels::charge_group::of.
template <uni20::Real R>
  requires uni20::LapackReal<R>
[[nodiscard]] std::vector<sector_levels<R>> read_ring_levels(abelian_hotrg::site_tensor<R> const& t, int blocks, int q,
                                                             abelian_hotrg::idx count,
                                                             abelian_hotrg::idx krylov_dimension)
{
  std::vector<sector_levels<R>> levels(static_cast<std::size_t>(q));
  auto const group = charge_labels::charge_group::of(t.symmetry());
  if (blocks == 1)
  {
    auto const ring = group.by_label(abelian_hotrg::ring_levels(t).eigenvalues);
    for (int charge = 0; charge < q; ++charge)
    {
      auto const found = ring.find(charge);
      if (found == ring.end()) continue;
      auto values = found->second;
      std::ranges::sort(values, [](R const& x, R const& y) { return uni20::math::abs(x) > uni20::math::abs(y); });
      if (values.size() > count) values.resize(count);
      levels[static_cast<std::size_t>(charge)].eigenvalues = std::move(values);
    }
    return levels;
  }
  abelian_hotrg::ring_options const options{
      .count = count, .krylov_dimension = krylov_dimension, .momentum = abelian_hotrg::ring_momentum::zero};
  for (int charge = 0; charge < q; ++charge)
  {
    auto ring = abelian_hotrg::block_ring_levels(t, blocks, group.qnum(charge), abelian_hotrg::charge_sign{}, options);
    levels[static_cast<std::size_t>(charge)] = {std::move(ring.eigenvalues), ring.residual, ring.converged};
  }
  return levels;
}

} // namespace uni20::examples::clock_potts_hotrg
