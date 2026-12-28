// zn_vertex.hpp -- a Z(q) vertex built from a list of bond Fourier weights, as a block tensor for
// abelian_hotrg.hpp and as a dense tensor in the spin or the charge basis of dense_tensors.hpp; the block
// impurity of the energy at zero field; and the dense vertex in an external field with its one-site
// impurity tensors, in the spin and in the charge basis.
//
// The weights lambda_0 .. lambda_{q-1} are those of bond_weights of a model (clock_model.hpp,
// potts_model.hpp): the bond matrix W(s - s') of the model has the eigenvalues sqrt(q) lambda_m, with
// exp(K) taken out of each bond.  The physical vertex is exp(log_prefactor) times the tensor.
//
// A field h (in units of J) adds the term -h c(s) to E / J at each site.  The list c, `coupling`
// below, is the model's; so is the list x of an impurity, `observable` below, the value of a one-site
// quantity in the state s.  With
//
//   shift = max over s of h c(s),    w(s) = exp(K (h c(s) - shift)),
//
// the largest site weight is exactly 1 for either sign of h, and the prefactor is 2K + K shift.  An
// impurity is the vertex with w(s) x(s) in the place of w(s), and shares the vertex's prefactor.
// The energy impurity is minus the derivative of the vertex in K, its prefactor included, and takes the
// derivatives of the bond weights as a further list, `lambda_derivative`.
// Both lists c and x must be even, c(s) = c(q - s); the charge-basis tensors are real only then.  The builders
// do not check it.  A field breaks Z(q), so the forms in a field are dense and have no block tensor.
#pragma once

#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"
#include "dense_tensors.hpp"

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

// The conditions the bond weights of a model put on their arguments.
template <uni20::Real R> void require_states_and_coupling(int q, R const& K)
{
  require_states(q);
  if (!uni20::isfinite(K) || !(K > 0)) throw std::invalid_argument("zn_vertex: K must be finite and positive");
  if (uni20::precision_of(K).is_exact()) throw std::invalid_argument("zn_vertex: K has no finite working precision");
}

template <uni20::Real R> void require_finite_entries(std::vector<R> const& list, char const* message)
{
  for (R const& value : list)
    if (!uni20::isfinite(value)) throw std::invalid_argument(message);
}

template <uni20::Real R> void require_weights(int q, std::vector<R> const& lambda, R const& log_prefactor)
{
  require_states(q);
  if (lambda.size() != static_cast<std::size_t>(q)) throw std::invalid_argument("zn_vertex: one bond weight per state");
  if (!uni20::isfinite(log_prefactor))
    throw std::invalid_argument("zn_vertex: the log prefactor is not representable at this scalar's exponent range");
  for (R const& value : lambda)
    if (!(value >= 0)) throw std::invalid_argument("zn_vertex: a bond weight is negative or not a number");
  require_finite_entries(lambda, "zn_vertex: a bond weight is not finite");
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

// M'(d) = dM(d)/dK, for the derivatives lambda'_m of the bond weights: d mu_m / dK = sqrt(q) lambda'_m / (2 mu_m).
template <uni20::Real R>
std::vector<R> bond_root_derivative(int q, std::vector<R> const& lambda, std::vector<R> const& lambda_derivative,
                                    uni20::Precision p)
{
  R const root_q = uni20::math::sqrt(uni20::scalar_at_precision<R>(q, p));
  std::vector<R> mu_derivative;
  for (std::size_t m = 0; m < lambda.size(); ++m)
    mu_derivative.push_back(root_q * lambda_derivative[m] / (2 * uni20::math::sqrt(root_q * lambda[m])));
  return from_fourier_weights(q, mu_derivative, p);
}

// T[a,b,c,e] = sum_s site(s) A(s-a) B(s-b) C(s-c) E(s-e), the differences mod q, for the bond roots
// {A, B, C, E} of the legs u, l, r, d.
template <uni20::Real R>
dense_tensors::tensor4<R> sum_over_states(int q, std::vector<R> const& site,
                                          std::array<std::vector<R> const*, 4> const& roots, uni20::Precision p)
{
  dense_tensors::tensor4<R> t(q, q, q, q, p);
  auto bond = [&](std::size_t axis, dense_tensors::idx s, dense_tensors::idx leg) -> R const& {
    return (*roots[axis])[static_cast<std::size_t>((s - leg + q) % q)];
  };
  for (dense_tensors::idx a = 0; a < q; ++a)
    for (dense_tensors::idx b = 0; b < q; ++b)
      for (dense_tensors::idx c = 0; c < q; ++c)
        for (dense_tensors::idx e = 0; e < q; ++e)
        {
          R sum = uni20::scalar_at_precision<R>(0, p);
          for (dense_tensors::idx s = 0; s < q; ++s)
            sum += site[static_cast<std::size_t>(s)] * bond(0, s, a) * bond(1, s, b) * bond(2, s, c) * bond(3, s, e);
          t[a, b, c, e] = sum;
        }
  return t;
}

// T[u,l,r,d] = site(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d), for the Fourier
// weights `site` of a site factor.  The product under the root is taken in the order u, l, r, d.
template <uni20::Real R>
dense_tensors::tensor4<R> charge_product(int q, std::vector<R> const& site, std::vector<R> const& lambda,
                                         uni20::Precision p)
{
  dense_tensors::tensor4<R> t(q, q, q, q, p);
  auto weight = [&](dense_tensors::idx charge) -> R const& { return lambda[static_cast<std::size_t>(charge)]; };
  for (dense_tensors::idx u = 0; u < q; ++u)
    for (dense_tensors::idx l = 0; l < q; ++l)
      for (dense_tensors::idx r = 0; r < q; ++r)
        for (dense_tensors::idx d = 0; d < q; ++d)
        {
          auto const excess = static_cast<std::size_t>(((u + l - r - d) % q + q) % q);
          t[u, l, r, d] = site[excess] * uni20::math::sqrt(weight(u) * weight(l) * weight(r) * weight(d));
        }
  return t;
}

// The site weights w(s) in the field h, the prefactor 2K + K shift they go with, the exponents
// h c(s) - shift = d ln w(s) / dK, of which the largest is exactly 0 and none is positive, and the shift.
template <uni20::Real R> struct field_weights
{
    std::vector<R> weight;
    R log_prefactor;
    std::vector<R> exponent;
    R shift;
};

template <uni20::Real R>
field_weights<R> weights_in_field(int q, std::vector<R> const& coupling, R const& K, R const& h)
{
  require_states_and_coupling(q, K);
  if (coupling.size() != static_cast<std::size_t>(q))
    throw std::invalid_argument("zn_vertex: one field coupling per state");
  require_finite_entries(coupling, "zn_vertex: a field coupling is not finite");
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
  return {std::move(weight), 2 * K + K * shift, std::move(exponent), shift};
}

// delta(n, 0), the Fourier weights of site weights that are all 1.
template <uni20::Real R> std::vector<R> delta_transform(int q, uni20::Precision p)
{
  std::vector<R> transform(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(0, p));
  transform.front() = uni20::scalar_at_precision<R>(1, p);
  return transform;
}

// The Fourier weights w^(n) of the site weights; delta(n, 0) exactly at h = 0, where every w(s) is 1.
template <uni20::Real R>
std::vector<R> site_transform(int q, field_weights<R> const& site, R const& h, uni20::Precision p)
{
  if (h != 0) return from_fourier_weights(q, site.weight, p);
  return delta_transform<R>(q, p);
}

// w'(s) = dw(s)/dK = (h c(s) - shift) w(s), which is 0 for every s at h = 0.  A weight that is 0 has an
// exponent that may be infinite, and the derivative 0.
template <uni20::Real R> std::vector<R> weight_derivatives(field_weights<R> const& site)
{
  std::vector<R> derivative = site.weight;
  for (std::size_t s = 0; s < derivative.size(); ++s)
    if (derivative[s] != 0) derivative[s] *= site.exponent[s];
  return derivative;
}

// What the energy asks of the bond weights beyond require_weights: it divides by them.
template <uni20::Real R>
void require_differentiable_weights(std::vector<R> const& lambda, std::vector<R> const& lambda_derivative)
{
  if (lambda_derivative.size() != lambda.size())
    throw std::invalid_argument("zn_vertex: one derivative of a bond weight per state");
  require_finite_entries(lambda_derivative, "zn_vertex: a derivative of a bond weight is not finite");
  for (R const& value : lambda)
    if (value == 0) throw std::invalid_argument("zn_vertex: the energy needs bond weights that are not zero");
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

// g_m = lambda'_m / (2 lambda_m), what the root of the weight of one leg contributes to d/dK in the
// charge basis, for lists require_differentiable_weights accepts.
template <uni20::Real R>
std::vector<R> root_weight_rates(std::vector<R> const& lambda, std::vector<R> const& lambda_derivative)
{
  std::vector<R> g;
  for (std::size_t m = 0; m < lambda.size(); ++m)
    g.push_back(lambda_derivative[m] / (2 * lambda[m]));
  require_finite_entries(g, "zn_vertex: a bond weight is too small for the energy in the charge basis");
  return g;
}

// The charges of the legs u, r, l, d of a key of T : (l, d) <- (u, r), for the charges of the vertical
// space (u, d) and of the horizontal space (l, r).
template <class Key>
std::array<std::size_t, 4> leg_charges(Key const& key, std::vector<int> const& vertical,
                                       std::vector<int> const& horizontal)
{
  auto const charge = [](std::vector<int> const& charges, auto coordinate) {
    return static_cast<std::size_t>(charges[coordinate]);
  };
  return {charge(vertical, key.coordinate(2)), charge(horizontal, key.coordinate(3)),
          charge(horizontal, key.coordinate(0)), charge(vertical, key.coordinate(1))};
}
} // namespace detail

/// \brief The charge-basis block vertex of the bond weights.
/// \details T : (l, d) <- (u, r) with q_u + q_r = q_l + q_d mod q has the element
///          sqrt(lambda_u lambda_r lambda_l lambda_d) in one 1 x 1 block per conserving key.  The
///          working precision is that of log_prefactor.
/// \throws std::invalid_argument If q < 2, lambda does not have q entries, a weight is negative or
///         not finite, or log_prefactor is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::scaled_vertex<R, Storage> block_from_weights(int q, std::vector<R> const& lambda,
                                                                          R const& log_prefactor)
{
  detail::require_weights(q, lambda, log_prefactor);
  uni20::symmetry::Symmetry const symmetry{std::string(charge_name) + ":Z(" + std::to_string(q) + ")"};
  auto const group = charge_labels::charge_group::of(symmetry);
  std::vector<uni20::BlockSector> sectors;
  for (int n = 0; n < q; ++n)
    sectors.push_back({group.qnum(n), 1});
  uni20::BlockSpace const vertical(symmetry, sectors, "y");
  uni20::BlockSpace const horizontal(symmetry, sectors, "x");

  using Tensor = abelian_hotrg::site_tensor<R, Storage>;
  using Complete = uni20::BlockTensor<R, typename Tensor::codomain_type, typename Tensor::domain_type,
                                      uni20::PackedCompleteBlockStorage<>>;
  auto const domain = uni20::Domain{vertical, horizontal};
  auto const codomain = uni20::Codomain{horizontal, vertical};
  auto const p = uni20::precision_of(log_prefactor);
  auto keys = Complete(symmetry, codomain, domain, p).legal_block_keys();
  Tensor t(symmetry, codomain, domain, std::move(keys), p);

  auto const cv = charge_labels::charges_of(vertical), ch = charge_labels::charges_of(horizontal);
  for (auto const& key : t.stored_keys())
  {
    auto const [u, r, l, d] = detail::leg_charges(key, cv, ch);
    R const element = uni20::math::sqrt(lambda[u] * lambda[r] * lambda[l] * lambda[d]);
    t.block(key)[0, 0, 0, 0] = element;
  }
  return {std::move(t), log_prefactor};
}

/// \brief The dense charge-basis vertex of the bond weights, in the layout [u, l, r, d].
/// \details T[u,l,r,d] = delta(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d).  The
///          working precision is that of log_prefactor.
/// \throws std::invalid_argument If q < 2, lambda does not have q entries, a weight is negative or
///         not finite, or log_prefactor is not finite.
template <uni20::Real R>
[[nodiscard]] dense_tensors::scaled_tensor<R> charge_from_weights(int q, std::vector<R> const& lambda,
                                                                  R const& log_prefactor)
{
  detail::require_weights(q, lambda, log_prefactor);
  auto const p = uni20::precision_of(log_prefactor);
  return {detail::charge_product(q, detail::delta_transform<R>(q, p), lambda, p), log_prefactor};
}

/// \brief The Z(q) block impurity of the energy per site in units of J, at zero field.
/// \details T : (l, d) <- (u, r), in the spaces and keys of block_from_weights, has the element
///
///              -(g_u + g_r + g_l + g_d + 2) sqrt(lambda_u lambda_r lambda_l lambda_d),
///              g_m = lambda'_m / (2 lambda_m),
///
///          which is minus the derivative in K of the vertex, its prefactor included; the 2 is the
///          derivative of the log prefactor 2K.  It is the mirror image (to_dense_reference) of
///          charge_energy_impurity at h = 0, and it shares the prefactor of block_from_weights at 2K.
///          lambda_derivative are the derivatives d lambda_m / dK at K.  The working precision is
///          that of K.
/// \throws std::invalid_argument As block_from_weights with the log prefactor 2K, or if a bond weight
///         is zero, lambda_derivative does not have q finite entries, or a g_m is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::site_tensor<R, Storage>
block_energy_impurity(int q, std::vector<R> const& lambda, std::vector<R> const& lambda_derivative, R const& K)
{
  auto t = block_from_weights<R, Storage>(q, lambda, 2 * K).tensor;
  detail::require_differentiable_weights(lambda, lambda_derivative);
  auto const g = detail::root_weight_rates(lambda, lambda_derivative);
  auto const cv = charge_labels::charges_of(t.domain().template space<0>());
  auto const ch = charge_labels::charges_of(t.domain().template space<1>());
  for (auto const& key : t.stored_keys())
  {
    auto const [u, r, l, d] = detail::leg_charges(key, cv, ch);
    t.block(key)[0, 0, 0, 0] *= -(g[u] + g[r] + g[l] + g[d] + 2);
  }
  return t;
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
///         not finite, or log_prefactor is not finite.
template <uni20::Real R>
[[nodiscard]] dense_tensors::scaled_tensor<R> spin_from_weights(int q, std::vector<R> const& lambda,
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
///         negative or not finite, K is not finite and positive, or h, an entry of coupling or the
///         prefactor is not finite.
template <uni20::Real R>
[[nodiscard]] dense_tensors::scaled_tensor<R> spin_in_field(int q, std::vector<R> const& lambda,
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
///          tensor is that of charge_from_weights(q, lambda, 2K) element for element.  c must be even in
///          s, which is not checked.  The working precision is that of K.
/// \throws std::invalid_argument As spin_in_field.
template <uni20::Real R>
[[nodiscard]] dense_tensors::scaled_tensor<R> charge_in_field(int q, std::vector<R> const& lambda,
                                                              std::vector<R> const& coupling, R const& K, R const& h)
{
  auto const site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const p = uni20::precision_of(K);
  return {detail::charge_product(q, detail::site_transform(q, site, h, p), lambda, p), site.log_prefactor};
}

/// \brief The dense spin-basis impurity of a one-site observable, in the layout [u, l, r, d].
/// \details sum_s w(s) x(s) M(s-a) M(s-b) M(s-c) M(s-e): spin_in_field with the observable x at the
///          site.  Its prefactor is that of spin_in_field at the same K and h.  c and x must be even in
///          s, which is not checked.
/// \throws std::invalid_argument As spin_in_field, or if observable does not have q finite entries.
template <uni20::Real R>
[[nodiscard]] dense_tensors::tensor4<R> spin_site_impurity(int q, std::vector<R> const& lambda,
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
[[nodiscard]] dense_tensors::tensor4<R> charge_site_impurity(int q, std::vector<R> const& lambda,
                                                             std::vector<R> const& coupling,
                                                             std::vector<R> const& observable, R const& K, R const& h)
{
  auto site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  auto const weight = detail::weighted_observable(q, std::move(site.weight), observable);
  auto const p = uni20::precision_of(K);
  return detail::charge_product(q, detail::from_fourier_weights(q, weight, p), lambda, p);
}

/// \brief The dense spin-basis impurity of the energy per site in units of J, in the layout [u, l, r, d].
/// \details The energy per site is u = - d(ln Z / N) / dK at fixed h and includes the field term.  With
///          T = spin_in_field at K and h, the impurity is
///
///              En = - (dT/dK + (2 + shift) T),
///              dT/dK = sum_s w'(s) M M M M + sum_s w(s) (M' M M M + M M' M M + M M M' M + M M M M'),
///
///          with w'(s) = (h c(s) - shift) w(s) and M' = dM/dK, the legs in the order of spin_in_field.
///          Its prefactor is that of spin_in_field at the same K and h.  lambda_derivative are the
///          derivatives d lambda_m / dK at K.  c must be even in s, which is not checked.
/// \throws std::invalid_argument As spin_in_field, or if a bond weight is zero or lambda_derivative does
///         not have q finite entries.
template <uni20::Real R>
[[nodiscard]] dense_tensors::tensor4<R> spin_energy_impurity(int q, std::vector<R> const& lambda,
                                                             std::vector<R> const& lambda_derivative,
                                                             std::vector<R> const& coupling, R const& K, R const& h)
{
  auto const site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  detail::require_differentiable_weights(lambda, lambda_derivative);
  auto const p = uni20::precision_of(K);
  auto const root = detail::bond_root(q, lambda, p);
  auto const root_derivative = detail::bond_root_derivative(q, lambda, lambda_derivative, p);

  // The terms with M on every leg: the site factor -(w'(s) + (2 + shift) w(s)).
  auto site_term = detail::weight_derivatives(site);
  for (std::size_t s = 0; s < site_term.size(); ++s)
    site_term[s] = -(site_term[s] + (2 + site.shift) * site.weight[s]);
  auto energy = detail::sum_over_states(q, site_term, {&root, &root, &root, &root}, p);
  for (std::size_t leg = 0; leg < 4; ++leg)
  {
    std::array<std::vector<R> const*, 4> roots{&root, &root, &root, &root};
    roots[leg] = &root_derivative;
    auto const bond_term = detail::sum_over_states(q, site.weight, roots, p);
    for (dense_tensors::idx a = 0; a < q; ++a)
      for (dense_tensors::idx b = 0; b < q; ++b)
        for (dense_tensors::idx c = 0; c < q; ++c)
          for (dense_tensors::idx e = 0; e < q; ++e)
            energy[a, b, c, e] -= bond_term[a, b, c, e];
  }
  return energy;
}

/// \brief The dense charge-basis impurity of the energy per site in units of J, in the layout [u, l, r, d].
/// \details The unitary Fourier transform of spin_energy_impurity.  With T = charge_in_field at K and h it is
///
///              En = - (dT/dK + (2 + shift) T),
///              dT/dK = (w')^(u + l - r - d mod q) sqrt(lambda_u lambda_l lambda_r lambda_d)
///                      + T (g_u + g_l + g_r + g_d),      g_m = lambda'_m / (2 lambda_m),
///
///          with the prefactor of charge_in_field.  At h = 0 it is exactly zero wherever
///          u + l - r - d is not a multiple of q.  c must be even in s, which is not checked.
/// \throws std::invalid_argument As spin_energy_impurity, or if a g_m is not finite.
template <uni20::Real R>
[[nodiscard]] dense_tensors::tensor4<R> charge_energy_impurity(int q, std::vector<R> const& lambda,
                                                               std::vector<R> const& lambda_derivative,
                                                               std::vector<R> const& coupling, R const& K, R const& h)
{
  auto const site = detail::weights_in_field(q, coupling, K, h);
  detail::require_weights(q, lambda, site.log_prefactor);
  detail::require_differentiable_weights(lambda, lambda_derivative);
  auto const p = uni20::precision_of(K);
  auto const vertex = detail::charge_product(q, detail::site_transform(q, site, h, p), lambda, p);
  // (w')^ is exactly 0 at h = 0: every term of the cosine sum is.
  auto energy =
      detail::charge_product(q, detail::from_fourier_weights(q, detail::weight_derivatives(site), p), lambda, p);
  auto const g = detail::root_weight_rates(lambda, lambda_derivative);
  auto const leg = [&](dense_tensors::idx charge) -> R const& { return g[static_cast<std::size_t>(charge)]; };
  for (dense_tensors::idx u = 0; u < q; ++u)
    for (dense_tensors::idx l = 0; l < q; ++l)
      for (dense_tensors::idx r = 0; r < q; ++r)
        for (dense_tensors::idx d = 0; d < q; ++d)
        {
          R const rate = leg(u) + leg(l) + leg(r) + leg(d) + (2 + site.shift);
          energy[u, l, r, d] = -(energy[u, l, r, d] + vertex[u, l, r, d] * rate);
        }
  return energy;
}

} // namespace uni20::examples::zn_vertex
