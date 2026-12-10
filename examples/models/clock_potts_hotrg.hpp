// clock_potts_hotrg.hpp -- the Z(q) clock and Potts vertex as a block tensor, for abelian_hotrg.hpp.
//
// The block form of dense_hotrg::vertex: T : (l, d) <- (u, r) with q_u + q_r = q_l + q_d mod q, one
// 1 x 1 block per conserving key, and the element sqrt(lambda_u lambda_r lambda_l lambda_d) of the
// bond Fourier weights lambda of dense_hotrg::bond_weights.
#pragma once

#include "abelian_hotrg.hpp"
#include "dense_hotrg.hpp"

#include <uni20/core/runtime_precision.hpp>
#include <uni20/core/scalar_io.hpp>

#include <concepts>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{

/// \brief The dense engine's model selector: clock or Potts.
using model = uni20::examples::dense_hotrg::model;

/// \brief The name of the Z(q) factor.
inline constexpr char const* charge_name = "Q";

/// \brief The name of a model, "clock" or "potts".
[[nodiscard]] inline char const* model_name(model which) { return which == model::potts ? "potts" : "clock"; }

/// \brief The block form of dense_hotrg::vertex for the Z(q) clock or Potts model at coupling K.
/// \details T : (l, d) <- (u, r) with q_u + q_r = q_l + q_d mod q has the element
///          sqrt(lambda_u lambda_r lambda_l lambda_d) in one 1 x 1 block per conserving key.  The
///          physical vertex is exp(log_prefactor) times the tensor, with log_prefactor = 2K.
/// \throws std::invalid_argument As dense_hotrg::bond_weights, for q < 2 or K not finite and positive.
template <uni20::Real R> [[nodiscard]] abelian_hotrg::scaled_vertex<R> zn_vertex(model which, int q, R const& K)
{
  auto const lambda = uni20::examples::dense_hotrg::bond_weights(which, q, K);
  R const log_prefactor = 2 * K;
  abelian_hotrg::detail::require(uni20::isfinite(log_prefactor),
                                 "zn_vertex: the log prefactor is not representable at this scalar's exponent range");
  uni20::symmetry::Symmetry const symmetry{std::string(charge_name) + ":Z(" + std::to_string(q) + ")"};
  auto const group = abelian_hotrg::charge_group::of(symmetry);
  std::vector<uni20::BlockSector> sectors;
  for (int n = 0; n < q; ++n)
    sectors.push_back({group.qnum(n), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = abelian_hotrg::site_tensor<R>;
  using Complete = uni20::BlockTensor<R, typename Tensor::codomain_type, typename Tensor::domain_type,
                                      uni20::PackedCompleteBlockStorage<>>;
  auto const domain = uni20::Domain{vertical, horizontal};
  auto const codomain = uni20::Codomain{horizontal, vertical};
  auto const p = uni20::precision_of(K);
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Tensor t(symmetry, codomain, domain, std::move(keys), p);

  auto const cv = abelian_hotrg::charges_of(vertical), ch = abelian_hotrg::charges_of(horizontal);
  auto weight = [&](int charge) -> R const& { return lambda[static_cast<std::size_t>(charge)]; };
  for (auto const& key : t.stored_keys())
  {
    R const element = uni20::math::sqrt(weight(cv[key.coordinate(2)]) * weight(ch[key.coordinate(3)]) *
                                        weight(ch[key.coordinate(0)]) * weight(cv[key.coordinate(1)]));
    t.block(key)[0, 0, 0, 0] = element;
  }
  return {std::move(t), log_prefactor};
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

} // namespace uni20::examples::clock_potts_hotrg
