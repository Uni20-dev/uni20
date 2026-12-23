// clock_model.hpp -- the q-state clock model as a vertex tensor.
//
// The bond energy between neighbouring states s, s' = 0 .. q-1 is -J cos(2 pi (s - s') / q), and
// K = J / T.  The model's initial tensor is given in three forms: the dense tensor in the spin basis
// (spin_vertex), its Fourier transform, the dense tensor in the charge basis (charge_vertex), and the
// charge-basis Z(q) block tensor (block_vertex).  Each comes with the logarithmic prefactor 2K.  The
// Ising model is the clock model at q = 2.
#pragma once

#include "zn_vertex.hpp"

#include <vector>

namespace uni20::examples::clock_model
{

/// \brief The bond Fourier weights with exp(K) factored out, as dense_hotrg::bond_weights.
/// \throws std::invalid_argument For q < 2, K not finite and positive, or a weight that is not
///         resolved at the working precision.
template <uni20::Real R> [[nodiscard]] std::vector<R> bond_weights(int q, R const& K)
{
  return dense_hotrg::bond_weights(dense_hotrg::model::clock, q, K);
}

/// \brief The closed-form critical coupling J / Tc at precision p, known for q = 2, 3 and 4.
/// \throws std::invalid_argument For any other q.
template <uni20::Real R> [[nodiscard]] R critical_coupling(int q, uni20::Precision p)
{
  return dense_hotrg::critical_coupling<R>(dense_hotrg::model::clock, q, p);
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
  return dense_hotrg::vertex<R>(dense_hotrg::model::clock, q, K);
}

/// \brief The dense spin-basis vertex in the layout [u, l, r, d] (zn_vertex::spin_from_weights).
/// \throws std::invalid_argument As bond_weights, or if 2K is not finite.
template <uni20::Real R> [[nodiscard]] dense_hotrg::scaled_tensor<R> spin_vertex(int q, R const& K)
{
  return zn_vertex::spin_from_weights<R>(q, bond_weights(q, K), 2 * K);
}

} // namespace uni20::examples::clock_model
