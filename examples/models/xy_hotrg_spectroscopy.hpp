// Observables and crossing interpolation for the XY HOTRG example.
#pragma once
#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"
#include "dense_tensors.hpp"
#include <optional>

namespace uni20::examples::xy_hotrg
{
namespace hotrg = uni20::examples::abelian_hotrg;
using hotrg::idx;

// The quiet NaN that marks a value which was not read; an mpreal NaN carries the precision p.
template <class R> R missing([[maybe_unused]] uni20::Precision p)
{
  if constexpr (requires { R("nan", p); })
    return R("nan", p);
  else
    return uni20::numeric_limits<R>::quiet_NaN();
}

// Near degeneracy the relative gap retains digits lost by subtracting two logs.
// Away from degeneracy, separate logs also accommodate an unrepresentable ratio.
template <class R> R scaling_dimension(R vacuum, R level, int blocks)
{
  if (!(vacuum > R(0) && level > R(0))) return missing<R>(uni20::precision_of(level));
  R const gap = vacuum - level;
  R const log_ratio = uni20::math::abs(gap) <= level / R(2) ? uni20::math::log1p(gap / level)
                                                            : uni20::math::log(vacuum) - uni20::math::log(level);
  return R(blocks) * log_ratio / (R(2) * dense_tensors::detail::pi_value<R>(uni20::precision_of(vacuum)));
}
// The scaling dimensions the level spectroscopy reads on a ring of `blocks` tensors,
// X = (m / 2 pi) ln(lam_0 / lam) against the periodic charge-0 vacuum lam_0: one level of each
// periodic sector of charge 0, 1, 2, two of the pi-twisted charge-0 sector, one of the twisted
// charge-1 sector.  On two and three tensors the first four sectors are read at zero ring
// momentum, where these levels are and where no level is doubled; the twisted charge-1 sector
// has no such levels and is read whole.  The sectors are named by integer charge and the twist is the
// sign (-1)^q; read_sectors turns both into the engine's charges through the tensor's charge_group.
template <uni20::Real R> struct sector_levels
{
    std::vector<R> p0 = {}, p1 = {}, p2 = {}, t0 = {}, t1 = {};
    std::optional<R> residual = R(0); // Empty if any sector has an undefined relative bound.
    idx applications = 0; // ring applications spent
};

template <uni20::Real R, class Storage>
sector_levels<R> read_sectors(hotrg::site_tensor<R, Storage> const& t, int blocks,
                              idx krylov_dimension = hotrg::ring_options{}.krylov_dimension)
{
  sector_levels<R> out;
  std::vector<R> p0, p1, p2, t0, t1;
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const pi_twist = group.twist_sign();
  if (blocks == 1)
  {
    auto const periodic = group.by_label(hotrg::ring_levels(t).eigenvalues),
               twisted = group.by_label(hotrg::ring_levels(t, pi_twist).eigenvalues);
    auto top = [](std::map<int, std::vector<R>> const& ring, int q, idx count) {
      auto const found = ring.find(q);
      std::vector<R> levels = found == ring.end() ? std::vector<R>{} : found->second;
      std::sort(levels.begin(), levels.end(),
                [](R const& x, R const& y) { return uni20::math::abs(x) > uni20::math::abs(y); });
      if (levels.size() > count) levels.resize(count);
      return levels;
    };
    p0 = top(periodic, 0, 1);
    p1 = top(periodic, 1, 1);
    p2 = top(periodic, 2, 1);
    t0 = top(twisted, 0, 2);
    t1 = top(twisted, 1, 1);
  }
  else
  {
    auto read = [&](int q, bool twist, idx count) {
      auto const momentum = twist && q % 2 != 0 ? hotrg::ring_momentum::any : hotrg::ring_momentum::zero;
      auto const spectrum = hotrg::block_ring_levels(
          t, blocks, group.qnum(q), twist ? pi_twist : hotrg::charge_sign{},
          hotrg::ring_options{.count = count, .krylov_dimension = krylov_dimension, .momentum = momentum});
      out.residual = spectrum.max_residual(out.residual);
      out.applications += spectrum.applications;
      return spectrum.eigenvalues;
    };
    p0 = read(0, false, 1);
    p1 = read(1, false, 1);
    p2 = read(2, false, 1);
    t0 = read(0, true, 2);
    t1 = read(1, true, 1);
  }
  auto dimensions = [&](std::vector<R> const& levels) {
    std::vector<R> x;
    for (auto const& lam : levels)
    {
      x.push_back(p0.empty() ? missing<R>(uni20::precision_of(lam)) : scaling_dimension(p0.front(), lam, blocks));
    }
    return x;
  };
  out.p0 = dimensions(p0);
  out.p1 = dimensions(p1);
  out.p2 = dimensions(p2);
  out.t0 = dimensions(t0);
  out.t1 = dimensions(t1);
  return out;
}

// The zero of a function sampled on an ascending grid: by linear interpolation between the two
// bracketing points, and on the parabola through those two and the nearest third point.
template <class R> struct zero
{
    int changes = 0; // sign changes on the grid; the first one is located
    idx below = 0;   // grid point just below the located zero
    R linear = missing<R>(uni20::native_precision<R>()), quadratic = missing<R>(uni20::native_precision<R>());
};

template <class R> zero<R> zero_of(std::vector<R> const& x, std::vector<R> const& f)
{
  zero<R> out;
  for (idx i = 0; i < x.size(); ++i)
  {
    if (!uni20::isfinite(f[i])) continue;
    if (f[i] == R(0))
    {
      if (i && f[i - 1] == R(0)) continue;
      if (out.changes++ == 0)
      {
        out.below = i;
        out.linear = out.quadratic = x[i];
      }
      continue;
    }
    if (i + 1 == x.size() || !uni20::isfinite(f[i + 1]) || f[i + 1] == R(0) || (f[i] < R(0)) == (f[i + 1] < R(0)))
      continue;
    if (out.changes++ == 0) out.below = i;
  }
  if (out.changes == 0 || uni20::isfinite(out.linear)) return out;
  idx const i = out.below;
  out.linear = x[i] + (x[i + 1] - x[i]) * f[i] / (f[i] - f[i + 1]);
  out.quadratic = out.linear;
  bool const lower_is_closer = uni20::math::abs(f[i]) < uni20::math::abs(f[i + 1]);
  std::optional<idx> third;
  if (lower_is_closer && i > 0)
    third = i - 1;
  else if (i + 2 < x.size())
    third = i + 2;
  else if (i > 0)
    third = i - 1;
  if (!third || !uni20::isfinite(f[*third])) return out;
  std::array<idx, 3> const k{i, i + 1, *third};
  auto parabola = [&](R at) {
    R sum = R(0);
    for (idx a = 0; a < 3; ++a)
    {
      R term = f[k[a]];
      for (idx b = 0; b < 3; ++b)
        if (b != a) term *= (at - x[k[b]]) / (x[k[a]] - x[k[b]]);
      sum += term;
    }
    return sum;
  };
  R low = x[i], high = x[i + 1];
  for (int step = 0; step < uni20::numeric_limits<R>::digits() + 2; ++step)
  {
    R const middle = low + (high - low) / R(2);
    if (middle == low || middle == high) break;
    ((parabola(middle) < R(0)) == (f[i] < R(0)) ? low : high) = middle;
  }
  out.quadratic = low + (high - low) / R(2);
  return out;
}

// A sampled function at a point between two neighbouring grid points, by linear interpolation.
template <class R> R between(std::vector<R> const& x, std::vector<R> const& f, idx below, R at)
{
  if (at == x[below]) return f[below];
  return f[below] + (f[below + 1] - f[below]) * (at - x[below]) / (x[below + 1] - x[below]);
}

} // namespace uni20::examples::xy_hotrg
