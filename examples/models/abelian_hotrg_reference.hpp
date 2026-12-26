// abelian_hotrg_reference.hpp -- dense reference projections for checking abelian_hotrg.hpp.
//
// Everything here LEAVES the symmetry-aware path.  A site tensor is expanded to one dense array
// over its full leg bases, and Grams, partition functions and ring spectra are computed from that
// array by plain loops over the definition.  These are terminal diagnostics for small tensors:
// the XY and clock/Potts examples' `--check` and tests/models/test_u1_hotrg.cpp and
// test_zn_hotrg.cpp compare the block-tensor engine against them, and nothing computed here is put
// back into a block tensor.  Charges are integer labels here, summed and twisted through the tensor's
// `charge_group` (charge_labels.hpp); the engine takes the charge itself and the twist as a sign per charge.
#pragma once

#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <span>
#include <vector>

namespace uni20::examples::abelian_hotrg::reference
{

/// \brief A four-leg tensor as one dense array over the full leg bases, row-major.
template <uni20::Real R> struct dense_site
{
    std::array<idx, 4> n{};
    std::vector<R> data;

    [[nodiscard]] R& at(idx a, idx b, idx c, idx e) { return data[((a * n[1] + b) * n[2] + c) * n[3] + e]; }
    [[nodiscard]] R const& at(idx a, idx b, idx c, idx e) const { return data[((a * n[1] + b) * n[2] + c) * n[3] + e]; }
};

/// \brief The first dense index of every sector of a space, with the total dimension last.
[[nodiscard]] inline std::vector<idx> offsets(uni20::BlockSpace const& space)
{
  std::vector<idx> out;
  idx total = 0;
  for (auto const& sector : space.sectors())
  {
    out.push_back(total);
    total += sector.dim;
  }
  out.push_back(total);
  return out;
}

/// \brief The charge of every dense index of a space, sectors in the space's own order.
[[nodiscard]] inline std::vector<int> dense_charges(uni20::BlockSpace const& space)
{
  auto const g = charge_labels::charge_group::of(space.symmetry());
  std::vector<int> out;
  for (auto const& sector : space.sectors())
    out.insert(out.end(), sector.dim, g.label(sector.q));
  return out;
}

/// \brief Expand a site tensor to the dense engine's array [u, l, r, d] of its mirror image.
/// \details The site tensor's right leg r becomes the dense l and its left leg l the dense r, so
///          the dense left pair is the right pair that the block engine truncates.  Blocks the
///          tensor does not store are zero.  Leaves the symmetry-aware path: the result carries
///          no sector structure.
template <uni20::Real R> [[nodiscard]] dense_site<R> to_dense_reference(site_tensor<R> const& t)
{
  std::array<std::vector<idx>, 4> const off{
      offsets(t.domain().template space<0>()), offsets(t.domain().template space<1>()),
      offsets(t.codomain().template space<0>()), offsets(t.codomain().template space<1>())};
  dense_site<R> out;
  for (idx a = 0; a < 4; ++a)
    out.n[a] = off[a].back();
  out.data.assign(out.n[0] * out.n[1] * out.n[2] * out.n[3], R(0));
  for (auto const& key : t.stored_keys())
  {
    auto const block = t.block(key);
    for (idx i = 0; i < static_cast<idx>(block.extent(2)); ++i)
      for (idx j = 0; j < static_cast<idx>(block.extent(3)); ++j)
        for (idx k = 0; k < static_cast<idx>(block.extent(0)); ++k)
          for (idx m = 0; m < static_cast<idx>(block.extent(1)); ++m)
            out.at(off[0][key.coordinate(2)] + i, off[1][key.coordinate(3)] + j, off[2][key.coordinate(0)] + k,
                   off[3][key.coordinate(1)] + m) =
                block[static_cast<uni20::index_type>(k), static_cast<uni20::index_type>(m),
                      static_cast<uni20::index_type>(i), static_cast<uni20::index_type>(j)];
  }
  return out;
}

/// \brief The Gram of the fused dense left pair of two tensors stacked along y, by its definition:
///        theta[l1, l2, m1, m2] = sum T[u, l1, r, s] T[u, m1, r, s'] T[s, l2, r2, e] T[s', m2, r2, e].
template <uni20::Real R> [[nodiscard]] dense_site<R> gram_reference(dense_site<R> const& d)
{
  idx const nv = d.n[0], nh = d.n[1];
  dense_site<R> out;
  out.n = {nh, nh, nh, nh};
  out.data.assign(nh * nh * nh * nh, R(0));
  for (idx l1 = 0; l1 < nh; ++l1)
    for (idx m1 = 0; m1 < nh; ++m1)
      for (idx u = 0; u < nv; ++u)
        for (idx r = 0; r < nh; ++r)
          for (idx s = 0; s < nv; ++s)
            for (idx sp = 0; sp < nv; ++sp)
            {
              R const upper = d.at(u, l1, r, s) * d.at(u, m1, r, sp);
              if (upper == R(0)) continue;
              for (idx l2 = 0; l2 < nh; ++l2)
                for (idx m2 = 0; m2 < nh; ++m2)
                {
                  R lower = R(0);
                  for (idx r2 = 0; r2 < nh; ++r2)
                    for (idx e = 0; e < nv; ++e)
                      lower += d.at(s, l2, r2, e) * d.at(sp, m2, r2, e);
                  out.at(l1, l2, m1, m2) += upper * lower;
                }
            }
  return out;
}

/// \brief The partition function of two tensors stacked along y on a 1 x 2 torus.
template <uni20::Real R> [[nodiscard]] R column_torus_reference(dense_site<R> const& d)
{
  R sum = R(0);
  for (idx u = 0; u < d.n[0]; ++u)
    for (idx l1 = 0; l1 < d.n[1]; ++l1)
      for (idx l2 = 0; l2 < d.n[1]; ++l2)
        for (idx s = 0; s < d.n[0]; ++s)
          sum += d.at(u, l1, l1, s) * d.at(s, l2, l2, u);
  return sum;
}

/// \brief The partition function of four tensors on a 2 x 2 torus, summed over its eight bonds.
template <uni20::Real R> [[nodiscard]] R square_torus_reference(dense_site<R> const& d)
{
  idx const nv = d.n[0], nh = d.n[1];
  R z = R(0);
  // Top row:    site (0, 0) = T[a, f, g, c], site (0, 1) = T[b, g, f, e].
  // Bottom row: site (1, 0) = T[c, h, k, a], site (1, 1) = T[e, k, h, b].
  for (idx a = 0; a < nv; ++a)
    for (idx b = 0; b < nv; ++b)
      for (idx c = 0; c < nv; ++c)
        for (idx e = 0; e < nv; ++e)
          for (idx f = 0; f < nh; ++f)
            for (idx g = 0; g < nh; ++g)
            {
              R const top = d.at(a, f, g, c) * d.at(b, g, f, e);
              if (top == R(0)) continue;
              R bottom = R(0);
              for (idx h = 0; h < nh; ++h)
                for (idx k = 0; k < nh; ++k)
                  bottom += d.at(c, h, k, a) * d.at(e, k, h, b);
              z += top * bottom;
            }
  return z;
}

/// \brief The sum of T[u, x, x, u] with (-1)^q of the horizontal leg: the pi-twisted 1 x 1 torus.
/// \throws std::invalid_argument If the charge group has no twist.
template <uni20::Real R> [[nodiscard]] R twisted_trace_reference(site_tensor<R> const& t)
{
  auto const g = charge_labels::charge_group::of(t.symmetry());
  detail::require(g.has_twist(), "twisted_trace_reference: the charge group has no twist");
  auto const d = to_dense_reference(t);
  auto const charges = dense_charges(t.domain().template space<1>());
  R sum = R(0);
  for (idx u = 0; u < d.n[0]; ++u)
    for (idx x = 0; x < d.n[1]; ++x)
      sum += (g.twist_flips(charges[x]) ? R(-1) : R(1)) * d.at(u, x, x, u);
  return sum;
}

/// \brief Every eigenvalue of one charge sector of the ring of `blocks` tensors, by a dense matrix.
/// \details The transfer matrix of a periodic strip `blocks` tensors wide, with (-1)^q on the
///          closing bond when `twist` is set, assembled element by element over the states of
///          the given total charge and diagonalized whole.  Real parts, in descending order of
///          modulus.  With `zero_momentum` the matrix is P_0 M, with P_0 = (1/m) sum_j S^j and
///          (S v)[x1, ..., xm] = s(x1) v[x2, ..., xm, x1] built as a signed permutation of the
///          states: its nonzero eigenvalues are the levels of zero ring momentum.  Leaves the
///          symmetry-aware path; for small bonds only.
/// \throws std::invalid_argument If `twist` is set and the charge group has no twist.
template <uni20::Real R>
[[nodiscard]] std::vector<R> ring_levels_reference(site_tensor<R> const& t, int blocks, int charge, bool twist,
                                                   bool zero_momentum = false)
{
  using uni20::math::abs;
  auto const g = charge_labels::charge_group::of(t.symmetry());
  detail::require(!twist || g.has_twist(), "ring_levels_reference: the charge group has no twist");
  auto const p = detail::precision_of(t);
  auto const d = to_dense_reference(t);
  idx const nv = d.n[0], nh = d.n[1];
  auto const vertical = dense_charges(t.domain().template space<0>());
  auto const horizontal = dense_charges(t.domain().template space<1>());

  // The label of the requested charge, reduced as charge_group::qnum reduces it for the engine.
  int const wanted = g.add(g.identity(), charge);
  std::vector<std::vector<idx>> states;
  std::vector<idx> digits(static_cast<idx>(blocks), 0);
  while (true)
  {
    int total = g.identity();
    for (idx i : digits)
      total = g.add(total, vertical[i]);
    if (total == wanted) states.push_back(digits);
    idx position = digits.size();
    while (position > 0 && ++digits[position - 1] == nv)
      digits[--position] = 0;
    if (position == 0) break;
  }
  if (states.empty()) return {};

  // A_{i j}[a, b] = T[i, a, b, j]; an element is the trace of the signed product around the ring.
  auto slice = [&](idx i, idx j, idx a, idx b) -> R const& { return d.at(i, a, b, j); };
  auto const m = static_cast<uni20::index_type>(states.size());
  uni20::Tensor<R, 2> ring(m, m, p);
  std::vector<R> product(nh * nh, R(0)), next(nh * nh, R(0));
  for (uni20::index_type row = 0; row < m; ++row)
    for (uni20::index_type column = 0; column < m; ++column)
    {
      auto const& up = states[static_cast<idx>(row)];
      auto const& down = states[static_cast<idx>(column)];
      for (idx a = 0; a < nh; ++a)
        for (idx b = 0; b < nh; ++b)
          product[a * nh + b] = slice(up[0], down[0], a, b);
      for (idx site = 1; site < up.size(); ++site)
      {
        std::fill(next.begin(), next.end(), R(0));
        for (idx a = 0; a < nh; ++a)
          for (idx b = 0; b < nh; ++b)
          {
            R const left = product[a * nh + b];
            if (left == R(0)) continue;
            for (idx c = 0; c < nh; ++c)
              next[a * nh + c] += left * slice(up[site], down[site], b, c);
          }
        product.swap(next);
      }
      R trace = R(0);
      for (idx a = 0; a < nh; ++a)
        trace += (twist && g.twist_flips(horizontal[a]) ? R(-1) : R(1)) * product[a * nh + a];
      ring[row, column] = trace;
    }

  if (zero_momentum)
  {
    std::map<std::vector<idx>, uni20::index_type> position;
    for (uni20::index_type row = 0; row < m; ++row)
      position[states[static_cast<idx>(row)]] = row;
    std::vector<uni20::index_type> shifted(states.size());
    std::vector<R> sign(states.size(), R(1));
    for (idx row = 0; row < states.size(); ++row)
    {
      auto moved = states[row];
      std::rotate(moved.begin(), moved.begin() + 1, moved.end());
      shifted[row] = position.at(moved);
      if (twist && g.twist_flips(vertical[states[row][0]])) sign[row] = R(-1);
    }
    // (S A)[row, column] = sign[row] A[shifted[row], column]; the sum over the powers of S.
    uni20::Tensor<R, 2> power(m, m, p), next(m, m, p), sum(m, m, p);
    for (uni20::index_type row = 0; row < m; ++row)
      for (uni20::index_type column = 0; column < m; ++column)
      {
        power[row, column] = ring[row, column];
        sum[row, column] = ring[row, column];
      }
    for (int j = 1; j < blocks; ++j)
    {
      for (uni20::index_type row = 0; row < m; ++row)
        for (uni20::index_type column = 0; column < m; ++column)
          next[row, column] = sign[static_cast<idx>(row)] * power[shifted[static_cast<idx>(row)], column];
      for (uni20::index_type row = 0; row < m; ++row)
        for (uni20::index_type column = 0; column < m; ++column)
        {
          power[row, column] = next[row, column];
          sum[row, column] += next[row, column];
        }
    }
    for (uni20::index_type row = 0; row < m; ++row)
      for (uni20::index_type column = 0; column < m; ++column)
        ring[row, column] = sum[row, column] / R(blocks);
  }

  using complex = uni20::complex<R>;
  std::vector<complex> values(states.size(), complex(R(0)));
  uni20::Tensor<complex, 2> unused(1, 1, p);
  uni20::linalg::nonsymmetric_eigen(ring, std::span<complex>(values), unused, false, p);
  std::vector<R> out;
  for (auto const& value : values)
    out.push_back(value.real());
  std::sort(out.begin(), out.end(), [](R const& x, R const& y) { return abs(x) > abs(y); });
  return out;
}

} // namespace uni20::examples::abelian_hotrg::reference
