// clock_potts_hotrg.hpp -- the clock and Potts example on the block engine abelian_hotrg.hpp: the readers
// of its temperature, field and ring levels, and the measured run that carries impurities, which the
// executable and its checks share.
//
// The caller passes the model tensors, which this header does not build.
//
// The measured run takes a vertex and carries the impurity tensors of the magnetization and of the energy
// in step with the flow (abelian_hotrg_replay.hpp).
#pragma once

#include "abelian_hotrg.hpp"
#include "abelian_hotrg_replay.hpp"
#include "charge_labels.hpp"
#include "dense_tensors.hpp"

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

/// \brief One round of a measured run.
template <uni20::Real R> struct measured_round
{
    int log2_width;   ///< The block has width 2^log2_width.
    std::size_t bond; ///< The larger number of states the round's two cuts kept.
    R discarded_y;    ///< Discarded fraction of the Gram trace of the y step.
    R discarded_x;    ///< Discarded fraction of the Gram trace of the x step.
    R lnz;            ///< ln Z per site of the block closed on itself in both directions.
    R magnetization;  ///< The order parameter m on the same block.
    R energy;         ///< The energy per site u in units of J on the same block, the field term included.
};

/// \brief Run the block flow of `vertex` and carry the two impurities in step with it.
/// \details `vertex`, `magnetization` and `energy` are the tensors of one model in one basis, and the impurities
///          carry the prefactor of the vertex.  The tensors may have any symmetry the engine takes.  An impurity
///          carries no charge, so with Z(q) the energy has a tensor to pass and the order parameter has none.
///          `rule` is the cut of every half step.  `on_round(measured_round<R> const&)` is called once per
///          round.  No step is kept: the impurities take each isometry while the flow still holds it.
/// \throws std::invalid_argument As abelian_hotrg::start, abelian_hotrg::flow and abelian_hotrg::expectation.
template <uni20::Real R, class OnRound>
  requires abelian_hotrg::cut_scalar<R>
abelian_hotrg::flow_record<R>
measured_run(abelian_hotrg::scaled_vertex<R> const& vertex, abelian_hotrg::site_tensor<R> magnetization,
             abelian_hotrg::site_tensor<R> energy, abelian_hotrg::cut_rule const& rule, int rounds, OnRound&& on_round)
{
  auto state = abelian_hotrg::start(vertex, {std::move(magnetization), std::move(energy)});
  auto tensor = vertex.tensor;
  return abelian_hotrg::flow(
      tensor, vertex.log_prefactor, {.rule = rule}, rounds,
      [&](abelian_hotrg::flow_record<R> const& flow, auto const&) {
        on_round(measured_round<R>{
            .log2_width = flow.log2_width.back(),
            .bond = static_cast<std::size_t>(std::max(flow.cut_y.back().bond(), flow.cut_x.back().bond())),
            .discarded_y = flow.cut_y.back().discarded,
            .discarded_x = flow.cut_x.back().discarded,
            .lnz = flow.lnz.back(),
            .magnetization = abelian_hotrg::expectation(state, 0),
            .energy = abelian_hotrg::expectation(state, 1)});
      },
      [&](abelian_hotrg::axis along, abelian_hotrg::step_result<R> const& step, R const& norm) {
        abelian_hotrg::advance(state, {along, step.isometry, norm});
      });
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
  R const x = R(blocks) * log_ratio / (R(2) * dense_tensors::detail::pi_value<R>(uni20::precision_of(vacuum)));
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
///         as charge_labels::charge_group::of; or, for `blocks` other than 1, if the element type is not a
///         `uni20::LapackReal`, which the Arnoldi rings need.
template <uni20::Real R, class Storage>
[[nodiscard]] std::vector<sector_levels<R>> read_ring_levels(abelian_hotrg::site_tensor<R, Storage> const& t,
                                                             int blocks, int q, abelian_hotrg::idx count,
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
  if constexpr (uni20::LapackReal<R>)
  {
    abelian_hotrg::ring_options const options{
        .count = count, .krylov_dimension = krylov_dimension, .momentum = abelian_hotrg::ring_momentum::zero};
    for (int charge = 0; charge < q; ++charge)
    {
      auto ring =
          abelian_hotrg::block_ring_levels(t, blocks, group.qnum(charge), abelian_hotrg::charge_sign{}, options);
      levels[static_cast<std::size_t>(charge)] = {std::move(ring.eigenvalues), ring.residual, ring.converged};
    }
    return levels;
  }
  else
    throw std::invalid_argument("the rings of two and three tensors need fp32, fp64 or fp128");
}

} // namespace uni20::examples::clock_potts_hotrg
