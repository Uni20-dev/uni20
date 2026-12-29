// empty_symmetry.hpp -- a dense vertex as a block tensor over Symmetry::trivial(), for abelian_hotrg.hpp.
//
// The block engine takes a tensor without symmetry as one block of the neutral charge.  The caller
// chooses the basis by the dense tensor it passes: the tensor is taken as it is, in the layout
// [u, l, r, d] of dense_tensors.hpp.
//
// No leg is mirrored, so a truncated flow of a tensor that is not left-right symmetric may keep other
// states than dense_hotrg, whose isometry comes from the other pair of legs.
#pragma once

#include "abelian_hotrg.hpp"
#include "dense_tensors.hpp"

#include <cstddef>
#include <stdexcept>

namespace uni20::examples
{

/// \brief The dense tensor t[u, l, r, d] as the single block of T : (l, d) <- (u, r), at precision p.
/// \details block[l, d, u, r] = t[u, l, r, d].  Each leg has one sector of the neutral charge; the
///          label is "y" for u and d and "x" for l and r.
/// \throws std::invalid_argument If u and d, or l and r, differ in dimension, or a leg has dimension zero.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::site_tensor<R, Storage> with_empty_symmetry(dense_tensors::tensor4<R> const& t,
                                                                         uni20::Precision p)
{
  auto const nv = t.extent(0), nh = t.extent(1);
  if (t.extent(3) != nv) throw std::invalid_argument("empty_symmetry: u and d differ in dimension");
  if (t.extent(2) != nh) throw std::invalid_argument("empty_symmetry: l and r differ in dimension");

  auto const symmetry = uni20::symmetry::Symmetry::trivial();
  auto const neutral = uni20::symmetry::QNum::identity(symmetry);
  uni20::BlockSpace const vertical(symmetry, {{neutral, static_cast<std::size_t>(nv)}}, "y");
  uni20::BlockSpace const horizontal(symmetry, {{neutral, static_cast<std::size_t>(nh)}}, "x");
  abelian_hotrg::site_tensor<R, Storage> out(symmetry, uni20::Codomain{horizontal, vertical},
                                             uni20::Domain{vertical, horizontal}, {uni20::BlockKey<4>{{0, 0, 0, 0}}},
                                             p);
  auto block = out.block_by_ordinal(0);
  for (dense_tensors::idx l = 0; l < nh; ++l)
    for (dense_tensors::idx d = 0; d < nv; ++d)
      for (dense_tensors::idx u = 0; u < nv; ++u)
        for (dense_tensors::idx r = 0; r < nh; ++r)
          block[l, d, u, r] = t[u, l, r, d];
  return out;
}

/// \brief The vertex with its log_scale as the log prefactor, at the working precision of log_scale.
/// \throws std::invalid_argument As the form for a tensor.
template <uni20::Real R, class Storage = uni20::PackedSparseBlockStorage<>>
[[nodiscard]] abelian_hotrg::scaled_vertex<R, Storage>
with_empty_symmetry(dense_tensors::scaled_tensor<R> const& vertex)
{
  return {with_empty_symmetry<R, Storage>(vertex.tensor, uni20::precision_of(vertex.log_scale)), vertex.log_scale};
}

} // namespace uni20::examples
