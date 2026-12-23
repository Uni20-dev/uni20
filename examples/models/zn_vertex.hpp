// zn_vertex.hpp -- a Z(q) vertex built from a list of bond Fourier weights, as a block tensor for
// u1_hotrg.hpp and as a dense spin-basis tensor for dense_hotrg.hpp; and the dense vertex in an
// external field with its one-site impurity tensors, in the spin and in the charge basis.
//
// The weights lambda_0 .. lambda_{q-1} are those of dense_hotrg::bond_weights: the bond matrix
// W(s - s') of the model has the eigenvalues sqrt(q) lambda_m, with exp(K) taken out of each bond.
// The physical vertex is exp(log_prefactor) times the tensor.
//
// A field h (in units of J) adds the term -h c(s) to E / J at each site.  The list c, `coupling`
// below, is the model's; so is the list x of an impurity, `observable` below, the value of a one-site
// quantity in the state s.  With
//
//   shift = max over s of h c(s),    w(s) = exp(K (h c(s) - shift)),
//
// the largest site weight is exactly 1 for either sign of h, and the prefactor is 2K + K shift.  An
// impurity is the vertex with w(s) x(s) in the place of w(s), and shares the vertex's prefactor.
// Both lists must be even, c(s) = c(q - s); the charge-basis tensors are real only then.  The builders
// do not check it.  A field breaks Z(q), so these forms are dense and have no block tensor.
#pragma once

#include "dense_hotrg.hpp"
#include "u1_hotrg.hpp"

#include <uni20/core/runtime_precision.hpp>

#include <algorithm>
#include <array>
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
inline void require_states(int q)
{
  if (q < 2) throw std::invalid_argument("zn_vertex: q must be at least 2");
}

template <uni20::Real R> void require_weights(int q, std::vector<R> const& lambda, R const& log_prefactor)
{
  require_states(q);
  if (lambda.size() != static_cast<std::size_t>(q)) throw std::invalid_argument("zn_vertex: one bond weight per state");
  if (!uni20::isfinite(log_prefactor))
    throw std::invalid_argument("zn_vertex: the log prefactor is not representable at this scalar's exponent range");
  for (R const& value : lambda)
    if (!(value >= 0)) throw std::invalid_argument("zn_vertex: a bond weight is negative or not a number");
}

// cos(2 pi k / q) for k >= 0.
template <uni20::Real R> R cosine(int k, int q, R const& one) { return uni20::math::cospi(2 * (one * (k % q) / q)); }

// The function of the state difference d with the Fourier weights mu_m: (1/q) sum_m mu_m cos(2 pi m d / q).
template <uni20::Real R> std::vector<R> from_fourier_weights(int q, std::vector<R> const& mu, uni20::Precision p)
{
  R const one = uni20::scalar_at_precision<R>(1, p);
  std::vector<R> values(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(0, p));
  for (int m = 0; m < q; ++m)
    for (int d = 0; d < q; ++d)
      values[static_cast<std::size_t>(d)] += mu[static_cast<std::size_t>(m)] * cosine(m * d, q, one);
  for (R& value : values)
    value /= q;
  return values;
}

// M(d), the symmetric square root of the bond matrix.
template <uni20::Real R> std::vector<R> bond_root(int q, std::vector<R> const& lambda, uni20::Precision p)
{
  R const root_q = uni20::math::sqrt(uni20::scalar_at_precision<R>(q, p));
  std::vector<R> mu;
  for (R const& weight : lambda)
    mu.push_back(uni20::math::sqrt(root_q * weight));
  return from_fourier_weights(q, mu, p);
}

// T[a,b,c,e] = sum_s site(s) A(s-a) B(s-b) C(s-c) E(s-e), the differences mod q, for the bond roots
// {A, B, C, E} of the legs u, l, r, d.
template <uni20::Real R>
dense_hotrg::tensor4<R> sum_over_states(int q, std::vector<R> const& site,
                                        std::array<std::vector<R> const*, 4> const& roots, uni20::Precision p)
{
  dense_hotrg::tensor4<R> t(q, q, q, q, p);
  auto bond = [&](std::size_t axis, dense_hotrg::idx s, dense_hotrg::idx leg) -> R const& {
    return (*roots[axis])[static_cast<std::size_t>((s - leg + q) % q)];
  };
  for (dense_hotrg::idx a = 0; a < q; ++a)
    for (dense_hotrg::idx b = 0; b < q; ++b)
      for (dense_hotrg::idx c = 0; c < q; ++c)
        for (dense_hotrg::idx e = 0; e < q; ++e)
        {
          R sum = uni20::scalar_at_precision<R>(0, p);
          for (dense_hotrg::idx s = 0; s < q; ++s)
            sum += site[static_cast<std::size_t>(s)] * bond(0, s, a) * bond(1, s, b) * bond(2, s, c) * bond(3, s, e);
          t[a, b, c, e] = sum;
        }
  return t;
}

// T[u,l,r,d] = site(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d), for the Fourier
// weights `site` of a site factor.  The product under the root is taken in the order of
// dense_hotrg::vertex, so that site = delta(n, 0) gives that vertex exactly.
template <uni20::Real R>
dense_hotrg::tensor4<R> charge_product(int q, std::vector<R> const& site, std::vector<R> const& lambda,
                                       uni20::Precision p)
{
  dense_hotrg::tensor4<R> t(q, q, q, q, p);
  auto weight = [&](dense_hotrg::idx charge) -> R const& { return lambda[static_cast<std::size_t>(charge)]; };
  for (dense_hotrg::idx u = 0; u < q; ++u)
    for (dense_hotrg::idx l = 0; l < q; ++l)
      for (dense_hotrg::idx r = 0; r < q; ++r)
        for (dense_hotrg::idx d = 0; d < q; ++d)
        {
          auto const excess = static_cast<std::size_t>(((u + l - r - d) % q + q) % q);
          t[u, l, r, d] = site[excess] * uni20::math::sqrt(weight(u) * weight(l) * weight(r) * weight(d));
        }
  return t;
}

template <uni20::Real R> void require_finite_entries(std::vector<R> const& list, char const* message)
{
  for (R const& value : list)
    if (!uni20::isfinite(value)) throw std::invalid_argument(message);
}

// The site weights w(s) in the field h, the prefactor 2K + K shift they go with, and the exponents
// h c(s) - shift = d ln w(s) / dK, of which the largest is exactly 0 and none is positive.
template <uni20::Real R> struct field_weights
{
    std::vector<R> weight;
    R log_prefactor;
    std::vector<R> exponent;
};

template <uni20::Real R>
field_weights<R> weights_in_field(int q, std::vector<R> const& coupling, R const& K, R const& h)
{
  require_states(q);
  if (coupling.size() != static_cast<std::size_t>(q))
    throw std::invalid_argument("zn_vertex: one field coupling per state");
  require_finite_entries(coupling, "zn_vertex: a field coupling is not finite");
  if (!uni20::isfinite(K) || !(K > 0)) throw std::invalid_argument("zn_vertex: K must be finite and positive");
  if (!uni20::isfinite(h)) throw std::invalid_argument("zn_vertex: the field is not finite");
  // The products are stored before the shift is taken from them.  In exp(K * (h * value - shift)) the
  // compiler may fuse h * value with the subtraction, which leaves a rounding error at the maximum.
  std::vector<R> exponent;
  for (R const& value : coupling)
    exponent.push_back(h * value);
  R const shift = *std::max_element(exponent.begin(), exponent.end());
  std::vector<R> weight;
  for (R& value : exponent)
  {
    value -= shift;
    weight.push_back(uni20::math::exp(K * value));
  }
  return {std::move(weight), 2 * K + K * shift, std::move(exponent)};
}

// w(s) x(s).
template <uni20::Real R>
std::vector<R> weighted_observable(int q, std::vector<R> weight, std::vector<R> const& observable)
{
  if (observable.size() != static_cast<std::size_t>(q))
    throw std::invalid_argument("zn_vertex: one value of the observable per state");
  require_finite_entries(observable, "zn_vertex: a value of the observable is not finite");
  for (std::size_t s = 0; s < weight.size(); ++s)
    weight[s] *= observable[s];
  return weight;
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
  std::vector<R> const site(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(1, p));
  auto const root = detail::bond_root(q, lambda, p);
  return {detail::sum_over_states(q, site, {&root, &root, &root, &root}, p), log_prefactor};
}

/// \brief The dense spin-basis vertex in the field h, in the layout [u, l, r, d].
/// \details T[a,b,c,e] = sum_s w(s) M(s-a) M(s-b) M(s-c) M(s-e), with M as in spin_from_weights, the
///          site weight w(s) = exp(K (h c(s) - shift)) of the coupling c, shift = max over s of h c(s),
///          and log_scale = 2K + K shift.  At h = 0 it is spin_from_weights(q, lambda, 2K) exactly.
///          lambda are the bond weights at K.  c must be even in s, which is not checked.  The working
///          precision is that of K.
/// \throws std::invalid_argument If q < 2, lambda or coupling does not have q entries, a weight is
///         negative or not a number, K is not finite and positive, or h, an entry of coupling or the
///         prefactor is not finite.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::scaled_tensor<R> spin_in_field(int q, std::vector<R> const& lambda,
                                                          std::vector<R> const& coupling, R const& K, R const& h)
{
  auto const site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const p = uni20::precision_of(K);
  auto const root = detail::bond_root(q, lambda, p);
  return {detail::sum_over_states(q, site.weight, {&root, &root, &root, &root}, p), site.log_prefactor};
}

/// \brief The dense charge-basis vertex in the field h, in the layout [u, l, r, d].
/// \details T[u,l,r,d] = w^(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d), with
///          w^(n) = (1/q) sum_s w(s) cos(2 pi n s / q) and w and log_scale as in spin_in_field, of which
///          it is the unitary Fourier transform.  At h = 0 w^(n) is delta(n, 0) exactly, and the
///          tensor is dense_hotrg::vertex element for element.  c must be even in s, which is not
///          checked.  The working precision is that of K.
/// \throws std::invalid_argument As spin_in_field.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::scaled_tensor<R> charge_in_field(int q, std::vector<R> const& lambda,
                                                            std::vector<R> const& coupling, R const& K, R const& h)
{
  auto const site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const p = uni20::precision_of(K);
  std::vector<R> transform;
  if (h == 0)
  {
    transform.assign(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(0, p));
    transform.front() = uni20::scalar_at_precision<R>(1, p);
  }
  else
    transform = detail::from_fourier_weights(q, site.weight, p);
  return {detail::charge_product(q, transform, lambda, p), site.log_prefactor};
}

/// \brief The dense spin-basis impurity of a one-site observable, in the layout [u, l, r, d].
/// \details sum_s w(s) x(s) M(s-a) M(s-b) M(s-c) M(s-e): spin_in_field with the observable x at the
///          site.  Its prefactor is that of spin_in_field at the same K and h.  c and x must be even in
///          s, which is not checked.
/// \throws std::invalid_argument As spin_in_field, or if observable does not have q finite entries.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::tensor4<R> spin_site_impurity(int q, std::vector<R> const& lambda,
                                                         std::vector<R> const& coupling,
                                                         std::vector<R> const& observable, R const& K, R const& h)
{
  auto site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const weight = detail::weighted_observable(q, std::move(site.weight), observable);
  auto const p = uni20::precision_of(K);
  auto const root = detail::bond_root(q, lambda, p);
  return detail::sum_over_states(q, weight, {&root, &root, &root, &root}, p);
}

/// \brief The dense charge-basis impurity of a one-site observable, in the layout [u, l, r, d].
/// \details (w x)^(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d), the unitary Fourier
///          transform of spin_site_impurity, with the prefactor of charge_in_field at the same K and h.
///          The transform (w x)^ is the cosine sum at every field, h = 0 included.  c and x must be
///          even in s, which is not checked.
/// \throws std::invalid_argument As spin_site_impurity.
template <uni20::Real R>
[[nodiscard]] dense_hotrg::tensor4<R> charge_site_impurity(int q, std::vector<R> const& lambda,
                                                           std::vector<R> const& coupling,
                                                           std::vector<R> const& observable, R const& K, R const& h)
{
  auto site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const weight = detail::weighted_observable(q, std::move(site.weight), observable);
  auto const p = uni20::precision_of(K);
  return detail::charge_product(q, detail::from_fourier_weights(q, weight, p), lambda, p);
}

} // namespace uni20::examples::zn_vertex
