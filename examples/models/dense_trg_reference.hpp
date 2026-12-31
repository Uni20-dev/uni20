// dense_trg_reference.hpp -- definitions by plain loops for checking dense_trg.hpp.
//
// Everything here is the DEFINITION of something dense_trg.hpp computes with matrix products,
// written as a sum over tensor entries or over spin configurations: the two pieces of a cut
// multiplied back, the plaquette of four pieces term by term, the partition function of four site
// tensors on a 2 x 2 torus and of the two coarse tensors that replace them, that of one site tensor
// on a small torus of any width and height, and ln Z of a small torus summed over every spin
// configuration.  `ising_trg_example --check` and tests/models/test_dense_trg.cpp compare the
// engine against them.  For small tensors only: nothing here is a matrix product, and nothing
// computed here is put back into the flow.
#pragma once

#include "dense_trg.hpp"

#include <cstdint>

namespace uni20::examples::dense_trg::reference
{

/// \brief A tensor with no symmetry of any kind, entries in (-0.4, 1), the same for a given seed.
/// \details The entries come from a fixed linear congruential sequence, so a test that uses this
///          tensor is deterministic.  Unequal leg dimensions and the absence of a reflection
///          symmetry are what tell the four bonds of a plaquette apart; the Ising vertex cannot.
template <uni20::Real R>
[[nodiscard]] tensor4<R> generic_tensor(idx e0, idx e1, idx e2, idx e3, std::uint64_t seed, uni20::Precision p)
{
  tensor4<R> t(e0, e1, e2, e3, p);
  for (auto& value : t.storage())
  {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    // 53 bits of the state as a double in [0, 1), then mapped onto (-0.4, 1).
    // The binary64 samples define the same test data at every higher precision.
    double const sample = static_cast<double>(seed >> 11) / 9007199254740992.0 * 1.4 - 0.4;
    value = uni20::scalar_at_precision<R>(uni20::assume_exact(sample), p);
  }
  return t;
}

/// \brief How far the two pieces of a cut are from the tensor they were cut from.
template <uni20::Real R> struct cut_error
{
    R largest; ///< max |T - upper . lower| over the entries
    R squared; ///< the squared Frobenius norm of T - upper . lower
    R total;   ///< the squared Frobenius norm of T
};

/// \brief Multiply the two pieces of a cut back, entry by entry, and compare with the tensor.
/// \details Along the main diagonal T[u, l, r, d] = sum_m upper[u, l, m] lower[m, r, d]; along
///          the anti diagonal T[u, l, r, d] = sum_m upper[u, r, m] lower[m, l, d].
template <uni20::Real R>
[[nodiscard]] cut_error<R> cut_against_the_tensor(tensor4<R> const& t, tensor3<R> const& upper, tensor3<R> const& lower,
                                                  diagonal along)
{
  auto const p = uni20::precision_of(t);
  R const zero = uni20::scalar_at_precision<R>(0, p);
  cut_error<R> error{zero, zero, zero};
  // All four extents: the opposite faces of a site of a chessboard need not be equal.
  idx const k = upper.extent(2);
  for (idx up = 0; up < t.extent(0); ++up)
    for (idx left = 0; left < t.extent(1); ++left)
      for (idx right = 0; right < t.extent(2); ++right)
        for (idx down = 0; down < t.extent(3); ++down)
        {
          R sum = zero;
          for (idx bond = 0; bond < k; ++bond)
            sum += along == diagonal::main ? R(upper[up, left, bond]) * R(lower[bond, right, down])
                                           : R(upper[up, right, bond]) * R(lower[bond, left, down]);
          R const entry = t[up, left, right, down];
          R const difference = entry - sum;
          error.largest = std::max(error.largest, uni20::math::abs(difference));
          error.squared += difference * difference;
          error.total += entry * entry;
        }
  return error;
}

/// \brief One entry of the plaquette of four pieces, term by term:
///        T'[u', l', r', d'] = sum_{a, b, c, e} S2[l', a, b] S4[u', a, c] S1[c, e, r'] S3[b, e, d'].
template <uni20::Real R>
[[nodiscard]] R plaquette_entry(tensor3<R> const& s1, tensor3<R> const& s2, tensor3<R> const& s3, tensor3<R> const& s4,
                                idx up, idx left, idx right, idx down)
{
  R sum = uni20::scalar_at_precision<R>(0, uni20::precision_of(s1));
  for (idx a = 0; a < s2.extent(1); ++a)
    for (idx b = 0; b < s2.extent(2); ++b)
      for (idx c = 0; c < s1.extent(0); ++c)
        for (idx e = 0; e < s1.extent(1); ++e)
          sum += R(s2[left, a, b]) * R(s4[up, a, c]) * R(s1[c, e, right]) * R(s3[b, e, down]);
  return sum;
}

// The chessboard A B / B A of two site tensors on the 2 x 2 torus, every bond summed:
//
//        u       w                 horizontal bonds   p, q in the upper row, r, s in the lower one
//        │       │                 vertical bonds     t, u in the left column, v, w in the right one
//    q ──A── p ──B── q
//        │       │
//        t       v
//        │       │
//    s ──B── r ──A── s
//        │       │
//        u       w
/// \brief The partition function of the chessboard of `a` and `b` on the 2 x 2 torus, summed over
///        its eight bonds.
/// \pre `a.extent(2) == b.extent(1)`, `a.extent(3) == b.extent(0)`, `b.extent(3) == a.extent(0)`,
///      `b.extent(2) == a.extent(1)`.
template <uni20::Real R> [[nodiscard]] R torus_2x2(tensor4<R> const& a, tensor4<R> const& b)
{
  R sum = uni20::scalar_at_precision<R>(0, uni20::precision_of(a));
  for (idx p = 0; p < a.extent(2); ++p)
    for (idx q = 0; q < a.extent(1); ++q)
      for (idx r = 0; r < a.extent(1); ++r)
        for (idx s = 0; s < a.extent(2); ++s)
          for (idx t = 0; t < a.extent(3); ++t)
            for (idx u = 0; u < a.extent(0); ++u)
              for (idx v = 0; v < a.extent(0); ++v)
                for (idx w = 0; w < a.extent(3); ++w)
                  sum += R(a[u, q, p, t]) * R(b[w, p, q, v]) * R(b[t, s, r, u]) * R(a[v, r, s, w]);
  return sum;
}

/// \brief The partition function of four copies of a site tensor on the 2 x 2 torus.
template <uni20::Real R> [[nodiscard]] R torus_2x2(tensor4<R> const& site) { return torus_2x2(site, site); }

/// \brief The same four sites after one step: two coarse tensors on the turned torus, each the
///        only neighbour of the other in all four directions.
template <uni20::Real R> [[nodiscard]] R torus_of_two(tensor4<R> const& coarse)
{
  idx const m = coarse.extent(0), n = coarse.extent(1);
  R sum = uni20::scalar_at_precision<R>(0, uni20::precision_of(coarse));
  for (idx up = 0; up < m; ++up)
    for (idx left = 0; left < n; ++left)
      for (idx right = 0; right < n; ++right)
        for (idx down = 0; down < m; ++down)
          sum += R(coarse[up, left, right, down]) * R(coarse[down, right, left, up]);
  return sum;
}

/// \brief The partition function of one site tensor on the torus `width` sites wide and `height` sites tall.
/// \details Site (x, y) is site[v(x, y), h(x, y), h((x + 1) mod width, y), v(x, (y + 1) mod height)], summed
///          over the 2 * width * height bond indices, with the compensated (Neumaier) sum of
///          enumerated_lnz_per_site because the terms have both signs.
/// \pre `width` and `height` are positive.
/// \pre Opposite legs of `site` are equal in dimension.
template <uni20::Real R> [[nodiscard]] R torus(tensor4<R> const& site, int width, int height)
{
  auto const p = uni20::precision_of(site);
  int const sites = width * height;
  // The vertical bonds v(x, y) come first, then the horizontal bonds h(x, y).
  std::vector<idx> bond(static_cast<std::size_t>(2 * sites), 0);
  auto const at = [&](int x, int y) { return static_cast<std::size_t>(y * width + x); };
  auto const extent = [&](int b) { return site.extent(b < sites ? 0 : 1); };
  R sum = uni20::scalar_at_precision<R>(0, p), carry = sum;
  for (;;)
  {
    R term = uni20::scalar_at_precision<R>(1, p);
    for (int y = 0; y < height; ++y)
      for (int x = 0; x < width; ++x)
        term *= R(site[bond[at(x, y)], bond[sites + at(x, y)], bond[sites + at((x + 1) % width, y)],
                       bond[at(x, (y + 1) % height)]]);
    R const next = sum + term;
    carry += uni20::math::abs(sum) >= uni20::math::abs(term) ? (sum - next) + term : (term - next) + sum;
    sum = next;
    int b = 0;
    while (b < 2 * sites && ++bond[static_cast<std::size_t>(b)] == extent(b))
      bond[static_cast<std::size_t>(b++)] = 0;
    if (b == 2 * sites) break;
  }
  return sum + carry;
}

/// \brief The weights of one bond of the q-state clock model between spins that differ by
///        delta = 0 .. q - 1, divided by the largest: exp(K (cos(2 pi delta / q) - 1)).
/// \details The removed factor exp(K) per bond is 2 K per site in ln Z.
template <uni20::Real R> [[nodiscard]] std::vector<R> clock_boltzmann_weights(int q, R const& K)
{
  auto const p = uni20::precision_of(K);
  R const one = uni20::scalar_at_precision<R>(1, p);
  std::vector<R> weight;
  for (int delta = 0; delta < q; ++delta)
  {
    R const energy = uni20::math::cospi(one * (2 * delta) / q) - one;
    weight.push_back(uni20::math::exp(K * energy));
  }
  return weight;
}

/// \brief The same weights of the q-state Potts model: exp(K (delta_{delta, 0} - 1)).
template <uni20::Real R> [[nodiscard]] std::vector<R> potts_boltzmann_weights(int q, R const& K)
{
  auto const p = uni20::precision_of(K);
  R const zero = uni20::scalar_at_precision<R>(0, p), one = uni20::scalar_at_precision<R>(1, p);
  std::vector<R> weight;
  for (int delta = 0; delta < q; ++delta)
  {
    R const energy = delta == 0 ? zero : -one;
    weight.push_back(uni20::math::exp(K * energy));
  }
  return weight;
}

/// \brief ln Z per site of the L x L torus, by summing over every spin configuration.
/// \details `weight` holds the q bond weights of one of the functions above, and `K` restores the factor they leave
///          out.  The q^(L L) weights are positive and take few distinct values, so a running sum would repeat one
///          rounding error thousands of times: more than 100 epsilon in ln Z per site of the 4 x 4 Ising torus in
///          double precision.  The sum is therefore compensated (Neumaier), which keeps this reference more accurate
///          than the flow it is compared with.
template <uni20::Real R> [[nodiscard]] R enumerated_lnz_per_site(std::vector<R> const& weight, R const& K, int L)
{
  auto const p = uni20::precision_of(K);
  int const q = static_cast<int>(weight.size());
  int const sites = L * L;
  auto of = [&](int from, int to) { return weight[static_cast<std::size_t>(((from - to) % q + q) % q)]; };
  std::vector<int> spin(static_cast<std::size_t>(sites), 0);
  R z = uni20::scalar_at_precision<R>(0, p), carry = z;
  for (;;)
  {
    R w = uni20::scalar_at_precision<R>(1, p);
    for (int y = 0; y < L; ++y)
      for (int x = 0; x < L; ++x)
      {
        int const here = spin[static_cast<std::size_t>(y * L + x)];
        w *= of(here, spin[static_cast<std::size_t>(y * L + (x + 1) % L)]) *
             of(here, spin[static_cast<std::size_t>(((y + 1) % L) * L + x)]);
      }
    R const next = z + w;
    carry += z >= w ? (z - next) + w : (w - next) + z;
    z = next;
    int site = 0;
    while (site < sites && ++spin[static_cast<std::size_t>(site)] == q)
      spin[static_cast<std::size_t>(site++)] = 0;
    if (site == sites) break;
  }
  return 2 * K + uni20::math::log(z + carry) / sites;
}

/// \brief ln Z per site of the two-site torus turned by 45 degrees, which one coarse tensor
///        closes into after one step.
/// \details Each site is the other's neighbour to the right, to the left, above and below, so
///          the two spins share four bonds, two in each direction.
template <uni20::Real R> [[nodiscard]] R enumerated_lnz_per_site_of_two(std::vector<R> const& weight, R const& K)
{
  int const q = static_cast<int>(weight.size());
  R z = uni20::scalar_at_precision<R>(0, uni20::precision_of(K));
  for (int first = 0; first < q; ++first)
    for (int second = 0; second < q; ++second)
    {
      R const forward = weight[static_cast<std::size_t>(((first - second) % q + q) % q)],
              backward = weight[static_cast<std::size_t>(((second - first) % q + q) % q)];
      z += forward * forward * backward * backward;
    }
  return 2 * K + uni20::math::log(z) / 2;
}

} // namespace uni20::examples::dense_trg::reference
