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
#pragma once

#include "dense_hotrg.hpp"
#include "u1_hotrg.hpp"
#include "zn_vertex.hpp"

#include <vector>

namespace uni20::examples::potts_model
{

/// \brief The bond Fourier weights with exp(K) factored out, as dense_hotrg::bond_weights.
/// \throws std::invalid_argument For q < 2, K not finite and positive, or a weight that is not
///         resolved at the working precision.
template <uni20::Real R> [[nodiscard]] std::vector<R> bond_weights(int q, R const& K)
{
  return dense_hotrg::bond_weights(dense_hotrg::model::potts, q, K);
}

/// \brief The closed-form critical coupling J / Tc at precision p, ln(1 + sqrt(q)).
template <uni20::Real R> [[nodiscard]] R critical_coupling(int q, uni20::Precision p)
{
  return dense_hotrg::critical_coupling<R>(dense_hotrg::model::potts, q, p);
}

/// \brief The charge-basis Z(q) block vertex, T : (l, d) <- (u, r) (zn_vertex::block_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] u1_hotrg::scaled_vertex<R, Storage> block_vertex(int q, R const& K)
{
  return zn_vertex::block_from_weights<R, Storage>(q, bond_weights(q, K), 2 * K);
}

/// \brief The dense charge-basis vertex in the layout [u, l, r, d], as dense_hotrg::vertex.
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R> [[nodiscard]] dense_hotrg::scaled_tensor<R> charge_vertex(int q, R const& K)
{
  return dense_hotrg::vertex<R>(dense_hotrg::model::potts, q, K);
}

/// \brief The dense spin-basis vertex in the layout [u, l, r, d] (zn_vertex::spin_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R> [[nodiscard]] dense_hotrg::scaled_tensor<R> spin_vertex(int q, R const& K)
{
  return zn_vertex::spin_from_weights<R>(q, bond_weights(q, K), 2 * K);
}

} // namespace uni20::examples::potts_model
