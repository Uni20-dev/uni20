// potts_model.hpp -- the q-state Potts model as a vertex tensor.
//
// The bond energy between neighbouring states s, s' = 0 .. q-1 is -J delta(s, s'), and K = J / T.
// The model's initial tensor is given in three forms:
//
//   spin_vertex    dense, in the spin basis;
//   charge_vertex  dense, in the charge basis, the Fourier transform of spin_vertex;
//   block_vertex   the Z(q) block tensor, in the charge basis.
//
// Each comes with the logarithmic prefactor 2K.  The Ising model is the clock model at q = 2
// (clock_model.hpp), which is also this model at q = 2 and twice the coupling, up to a constant.
//
// The dense forms also take an external field h, in units of J.  It adds -h delta(s, 0) to E / J at
// each site: the field acts on the state of index 0, which a positive h favours and a negative h
// disfavours.  The order parameter is m = (q <delta(s, 0)> - 1) / (q - 1), whose impurity tensors are
// spin_magnetization and charge_magnetization.  In a field the prefactor is 2K + K shift, with
// shift = max over s of h delta(s, 0) = max(h, 0).  A field breaks Z(q), so block_vertex has none.
//
// The energy per site in units of J, u = <E> / (N J), includes the field term; its impurity tensors are
// spin_energy and charge_energy, and block_energy, the Z(q) block tensor at zero field.  There is no block
// magnetization: with Z(q) kept the order parameter carries a charge, and its expectation value is zero.
#pragma once

#include "abelian_hotrg.hpp"
#include "dense_tensors.hpp"
#include "zn_vertex.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace uni20::examples::potts_model
{

/// \brief The bond Fourier weights with exp(K) factored out, for ferromagnetic K > 0.
/// \details lambda_0 = (1 + (q-1) exp(-K)) / sqrt(q) and lambda_m = (1 - exp(-K)) / sqrt(q) for m > 0.
///          The 1/sqrt(q) makes the contracted vertex network the partition function.
/// \throws std::invalid_argument For q < 2, K not finite and positive, or a weight that is not
///         resolved at the working precision.
template <uni20::Real R> [[nodiscard]] std::vector<R> bond_weights(int q, R const& K)
{
  zn_vertex::detail::require_states_and_coupling(q, K);
  auto const p = uni20::precision_of(K);
  R const one = uni20::scalar_at_precision<R>(1, p);
  R const root = uni20::math::sqrt(uni20::scalar_at_precision<R>(q, p));
  std::vector<R> lambda(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(0, p));
  for (int m = 0; m < q; ++m)
    lambda[static_cast<std::size_t>(m)] =
        (m == 0 ? one + (q - 1) * uni20::math::exp(-K) : -uni20::math::expm1(-K)) / root;
  for (R const& value : lambda)
    if (!uni20::isfinite(value) || !(value >= 0))
      throw std::invalid_argument("potts_model: bond Fourier weight unresolved at the working precision");
  return lambda;
}

/// \brief The derivatives d lambda_m / dK of bond_weights(q, K).
/// \throws std::invalid_argument For q < 2 or K not finite and positive.
template <uni20::Real R> [[nodiscard]] std::vector<R> bond_weight_derivatives(int q, R const& K)
{
  zn_vertex::detail::require_states_and_coupling(q, K);
  R const root = uni20::math::sqrt(uni20::scalar_at_precision<R>(q, uni20::precision_of(K)));
  R const change = uni20::math::exp(-K) / root;
  std::vector<R> derivative(static_cast<std::size_t>(q), change);
  derivative.front() = -(q - 1) * change;
  return derivative;
}

/// \brief The closed-form critical coupling J / Tc at precision p, ln(1 + sqrt(q)).
template <uni20::Real R> [[nodiscard]] R critical_coupling(int q, uni20::Precision p)
{
  R const one = uni20::scalar_at_precision<R>(1, p);
  return uni20::math::log1p(uni20::math::sqrt(one * q));
}

/// \brief The charge-basis Z(q) block vertex, T : (l, d) <- (u, r) (zn_vertex::block_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::scaled_vertex<R, Storage> block_vertex(int q, R const& K)
{
  return zn_vertex::block_from_weights<R, Storage>(q, bond_weights(q, K), 2 * K);
}

/// \brief The Z(q) block impurity of the energy per site in units of J at zero field, with the
///        prefactor of block_vertex(q, K) (zn_vertex::block_energy_impurity).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite or a bond weight is too small
///         to divide by.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::site_tensor<R, Storage> block_energy(int q, R const& K)
{
  return zn_vertex::block_energy_impurity<R, Storage>(q, bond_weights(q, K), bond_weight_derivatives(q, K), K);
}

/// \brief The dense charge-basis vertex in the layout [u, l, r, d] (zn_vertex::charge_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R> [[nodiscard]] dense_tensors::scaled_tensor<R> charge_vertex(int q, R const& K)
{
  return zn_vertex::charge_from_weights<R>(q, bond_weights(q, K), 2 * K);
}

/// \brief The dense spin-basis vertex in the layout [u, l, r, d] (zn_vertex::spin_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R> [[nodiscard]] dense_tensors::scaled_tensor<R> spin_vertex(int q, R const& K)
{
  return zn_vertex::spin_from_weights<R>(q, bond_weights(q, K), 2 * K);
}

/// \brief What the field multiplies in the state s, c(s) = delta(s, 0), at precision p.
/// \throws std::invalid_argument For q < 2.
template <uni20::Real R> [[nodiscard]] std::vector<R> field_coupling(int q, uni20::Precision p)
{
  zn_vertex::detail::require_states(q);
  std::vector<R> delta(static_cast<std::size_t>(q), uni20::scalar_at_precision<R>(0, p));
  delta.front() = uni20::scalar_at_precision<R>(1, p);
  return delta;
}

/// \brief The order parameter in the state s, o(s) = (q delta(s, 0) - 1) / (q - 1), at precision p.
/// \throws std::invalid_argument For q < 2.
template <uni20::Real R> [[nodiscard]] std::vector<R> order_parameter(int q, uni20::Precision p)
{
  zn_vertex::detail::require_states(q);
  R const one = uni20::scalar_at_precision<R>(1, p);
  std::vector<R> order(static_cast<std::size_t>(q), -one / (q - 1));
  order.front() = one;
  return order;
}

/// \brief The dense spin-basis vertex in the field h, layout [u, l, r, d] (zn_vertex::spin_in_field).
/// \details At h = 0 it is the two-argument form exactly.
/// \throws std::invalid_argument As bond_weights, or if h or the prefactor is not finite.
template <uni20::Real R> [[nodiscard]] dense_tensors::scaled_tensor<R> spin_vertex(int q, R const& K, R const& h)
{
  return zn_vertex::spin_in_field<R>(q, bond_weights(q, K), field_coupling<R>(q, uni20::precision_of(K)), K, h);
}

/// \brief The dense charge-basis vertex in the field h, layout [u, l, r, d] (zn_vertex::charge_in_field).
/// \details At h = 0 it is the two-argument form exactly.
/// \throws std::invalid_argument As spin_vertex.
template <uni20::Real R> [[nodiscard]] dense_tensors::scaled_tensor<R> charge_vertex(int q, R const& K, R const& h)
{
  return zn_vertex::charge_in_field<R>(q, bond_weights(q, K), field_coupling<R>(q, uni20::precision_of(K)), K, h);
}

/// \brief The spin-basis impurity of the order parameter, with the prefactor of spin_vertex(q, K, h).
/// \throws std::invalid_argument As spin_vertex.
template <uni20::Real R> [[nodiscard]] dense_tensors::tensor4<R> spin_magnetization(int q, R const& K, R const& h)
{
  auto const p = uni20::precision_of(K);
  return zn_vertex::spin_site_impurity<R>(q, bond_weights(q, K), field_coupling<R>(q, p), order_parameter<R>(q, p), K,
                                          h);
}

/// \brief The charge-basis impurity of the order parameter, with the prefactor of charge_vertex(q, K, h).
/// \throws std::invalid_argument As spin_vertex.
template <uni20::Real R> [[nodiscard]] dense_tensors::tensor4<R> charge_magnetization(int q, R const& K, R const& h)
{
  auto const p = uni20::precision_of(K);
  return zn_vertex::charge_site_impurity<R>(q, bond_weights(q, K), field_coupling<R>(q, p), order_parameter<R>(q, p), K,
                                            h);
}

/// \brief The spin-basis impurity of the energy per site in units of J, with the prefactor of
///        spin_vertex(q, K, h) (zn_vertex::spin_energy_impurity).
/// \throws std::invalid_argument As spin_vertex, or if a bond weight is zero.
template <uni20::Real R> [[nodiscard]] dense_tensors::tensor4<R> spin_energy(int q, R const& K, R const& h)
{
  return zn_vertex::spin_energy_impurity<R>(q, bond_weights(q, K), bond_weight_derivatives(q, K),
                                            field_coupling<R>(q, uni20::precision_of(K)), K, h);
}

/// \brief The charge-basis impurity of the energy per site in units of J, with the prefactor of
///        charge_vertex(q, K, h) (zn_vertex::charge_energy_impurity).
/// \details At h = 0 it is exactly zero wherever u + l - r - d is not a multiple of q.
/// \throws std::invalid_argument As spin_energy, or if a bond weight is too small to divide by.
template <uni20::Real R> [[nodiscard]] dense_tensors::tensor4<R> charge_energy(int q, R const& K, R const& h)
{
  return zn_vertex::charge_energy_impurity<R>(q, bond_weights(q, K), bond_weight_derivatives(q, K),
                                              field_coupling<R>(q, uni20::precision_of(K)), K, h);
}

} // namespace uni20::examples::potts_model
