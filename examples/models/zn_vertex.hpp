// zn_vertex.hpp -- a Z(q) vertex built from a list of bond Fourier weights, as a block tensor for
// u1_hotrg.hpp and as a dense spin-basis tensor for dense_hotrg.hpp.
//
// The weights lambda_0 .. lambda_{q-1} are those of dense_hotrg::bond_weights: the bond matrix
// W(s - s') of the model has the eigenvalues sqrt(q) lambda_m.  The physical vertex is
// exp(log_prefactor) times the tensor.
#pragma once

#include "dense_hotrg.hpp"
#include "u1_hotrg.hpp"

#include <uni20/core/runtime_precision.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::zn_vertex
{

/// \brief The name of the Z(q) factor.
inline constexpr char const* charge_name = "Q";

namespace detail
{
template <uni20::Real R> void require_weights(int q, std::vector<R> const& lambda, R const& log_prefactor)
{
  if (q < 2) throw std::invalid_argument("zn_vertex: q must be at least 2");
  if (lambda.size() != static_cast<std::size_t>(q)) throw std::invalid_argument("zn_vertex: one bond weight per state");
  if (!uni20::isfinite(log_prefactor))
    throw std::invalid_argument("zn_vertex: the log prefactor is not representable at this scalar's exponent range");
  for (R const& value : lambda)
    if (!(value >= 0)) throw std::invalid_argument("zn_vertex: a bond weight is negative or not a number");
}
} // namespace detail

/// \brief The charge-basis block vertex of the bond weights.
/// \details T : (l, d) <- (u, r) with q_u + q_r = q_l + q_d mod q has the element
///          sqrt(lambda_u lambda_r lambda_l lambda_d) in one 1 x 1 block per conserving key.  The
///          working precision is that of log_prefactor.
/// \throws std::invalid_argument If q < 2, lambda does not have q entries, a weight is negative or
///         not a number, or log_prefactor is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] u1_hotrg::scaled_vertex<R, Storage> block_from_weights(int q, std::vector<R> const& lambda,
                                                                     R const& log_prefactor)
{
  detail::require_weights(q, lambda, log_prefactor);
  uni20::symmetry::Symmetry const symmetry{std::string(charge_name) + ":Z(" + std::to_string(q) + ")"};
  auto const group = u1_hotrg::charge_group::of(symmetry);
  std::vector<uni20::BlockSector> sectors;
  for (int n = 0; n < q; ++n)
    sectors.push_back({group.qnum(n), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = u1_hotrg::site_tensor<R, Storage>;
  using Complete = uni20::BlockTensor<R, typename Tensor::codomain_type, typename Tensor::domain_type,
                                      uni20::PackedCompleteBlockStorage<>>;
  auto const domain = uni20::Domain{vertical, horizontal};
  auto const codomain = uni20::Codomain{horizontal, vertical};
  auto const p = uni20::precision_of(log_prefactor);
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Tensor t(symmetry, codomain, domain, std::move(keys), p);

  auto const cv = u1_hotrg::charges_of(vertical), ch = u1_hotrg::charges_of(horizontal);
  auto weight = [&](int charge) -> R const& { return lambda[static_cast<std::size_t>(charge)]; };
  for (auto const& key : t.stored_keys())
  {
    R const element = uni20::math::sqrt(weight(cv[key.coordinate(2)]) * weight(ch[key.coordinate(3)]) *
                                        weight(ch[key.coordinate(0)]) * weight(cv[key.coordinate(1)]));
    t.block(key)[0, 0, 0, 0] = element;
  }
  return {std::move(t), log_prefactor};
}

/// \brief The dense spin-basis vertex of the bond weights, in the layout [u, l, r, d].
/// \details T[a,b,c,e] = sum_s M(s-a) M(s-b) M(s-c) M(s-e), with the differences taken mod q and
///
///              M(d) = (1/q) sum_m sqrt(sqrt(q) lambda_m) cos(2 pi m d / q),
///
///          the symmetric square root of the bond matrix W(s - s') for weights with
///          lambda_m = lambda_{q-m}.  The unitary Fourier transform of T, on u and l and its
///          conjugate on r and d, is the dense charge-basis vertex.  The working precision is that
///          of log_prefactor.
/// \throws std::invalid_argument If q < 2, lambda does not have q entries, a weight is negative or
///         not a number, or log_prefactor is not finite.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::scaled_tensor<R> spin_from_weights(int q, std::vector<R> const& lambda,
                                                              R const& log_prefactor)
{
  detail::require_weights(q, lambda, log_prefactor);
  auto const p = uni20::precision_of(log_prefactor);
  R const one = uni20::scalar_at_precision<R>(1, p);
  R const zero = uni20::scalar_at_precision<R>(0, p);
  R const root_q = uni20::math::sqrt(uni20::scalar_at_precision<R>(q, p));

  std::vector<R> root_bond(static_cast<std::size_t>(q), zero);
  for (int m = 0; m < q; ++m)
  {
    R const root = uni20::math::sqrt(root_q * lambda[static_cast<std::size_t>(m)]);
    for (int d = 0; d < q; ++d)
      root_bond[static_cast<std::size_t>(d)] += root * uni20::math::cospi(2 * (one * ((m * d) % q) / q));
  }
  for (R& value : root_bond)
    value /= q;

  dense_hotrg::tensor4<R> t(q, q, q, q, p);
  auto bond = [&](dense_hotrg::idx s, dense_hotrg::idx leg) -> R const& {
    return root_bond[static_cast<std::size_t>((s - leg + q) % q)];
  };
  for (dense_hotrg::idx a = 0; a < q; ++a)
    for (dense_hotrg::idx b = 0; b < q; ++b)
      for (dense_hotrg::idx c = 0; c < q; ++c)
        for (dense_hotrg::idx e = 0; e < q; ++e)
        {
          R sum = zero;
          for (dense_hotrg::idx s = 0; s < q; ++s)
            sum += bond(s, a) * bond(s, b) * bond(s, c) * bond(s, e);
          t[a, b, c, e] = sum;
        }
  return {std::move(t), log_prefactor};
}

} // namespace uni20::examples::zn_vertex
