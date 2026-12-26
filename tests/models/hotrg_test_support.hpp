// hotrg_test_support.hpp -- what the tests of the HOTRG engines share.
#pragma once

#include "../../examples/models/abelian_hotrg.hpp"
#include "../../examples/models/clock_model.hpp"
#include "../../examples/models/dense_hotrg.hpp"
#include "../../examples/models/potts_model.hpp"
#include "../numerics/precision_cases.hpp"
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace uni20::test::hotrg_support
{
// A model in a field: K = J / T, and h in units of J.
template <class R> struct field_point
{
    uni20::examples::dense_hotrg::model which;
    int q;
    R K;
    R h;
};

template <class R> std::string trace_name(field_point<R> const& at)
{
  return std::string(at.which == uni20::examples::dense_hotrg::model::potts ? "potts" : "clock") +
         " q=" + std::to_string(at.q) + " K=" + format_scalar(at.K) + " h=" + format_scalar(at.h);
}

// The Z(q) block vertex of a model at zero field.
template <class R, class Storage = PackedSparseBlockStorage<>>
auto block_vertex_of(uni20::examples::dense_hotrg::model which, int q, R const& K)
{
  return which == uni20::examples::dense_hotrg::model::potts
             ? uni20::examples::potts_model::block_vertex<R, Storage>(q, K)
             : uni20::examples::clock_model::block_vertex<R, Storage>(q, K);
}

// The block impurity of the energy per site u of that vertex.
template <class R, class Storage = PackedSparseBlockStorage<>>
auto block_energy_of(uni20::examples::dense_hotrg::model which, int q, R const& K)
{
  return which == uni20::examples::dense_hotrg::model::potts
             ? uni20::examples::potts_model::block_energy<R, Storage>(q, K)
             : uni20::examples::clock_model::block_energy<R, Storage>(q, K);
}

// ln Z / N, the order parameter m and the energy per site u in units of J.
template <class R> struct observables
{
    R lnz;
    R m;
    R u;
};

// A compensated sum.  A plain sum over the 65536 configurations of the 4 x 4 torus loses thousands of
// epsilon, more than the flow it is the reference for.
template <class R> struct compensated_sum
{
    R total;
    R excess; // what the additions so far put into `total` beyond the terms

    void add(R const& term)
    {
      R const corrected = term - excess;
      R const next = total + corrected;
      excess = (next - total) - corrected;
      total = next;
    }
};

// The sum over every configuration of the periodic L x L square, with two bonds per site:
//   -E / J = sum over bonds of e(s - s') + h sum over sites of c(s).
// e, c and the order parameter o are written from their definitions, not taken from the model modules.
template <class C, class R> observables<R> enumerate_torus(field_point<R> const& at, int L)
{
  auto const& [which, q, K, h] = at;
  std::vector<R> e, c, o;
  for (int s = 0; s < q; ++s)
  {
    if (which == uni20::examples::dense_hotrg::model::potts)
    {
      e.push_back(C::real(s == 0 ? 1 : 0));
      c.push_back(e.back());
      o.push_back(C::real(s == 0 ? q - 1 : -1) / C::real(q - 1));
    }
    else
    {
      e.push_back(math::cospi(C::real(2 * s) / C::real(q)));
      c.push_back(e.back());
      o.push_back(e.back());
    }
  }
  int const sites = L * L;
  std::vector<R> minus_energy, order;
  std::vector<int> spin(static_cast<std::size_t>(sites), 0);
  auto const spin_at = [&](int row, int column) { return spin[static_cast<std::size_t>((row % L) * L + column % L)]; };
  for (bool more = true; more;)
  {
    R bonds = C::real(0), field = C::real(0), moment = C::real(0);
    for (int row = 0; row < L; ++row)
      for (int column = 0; column < L; ++column)
      {
        int const s = spin_at(row, column);
        for (int const neighbour : {spin_at(row + 1, column), spin_at(row, column + 1)})
          bonds += e[static_cast<std::size_t>((s - neighbour + q) % q)];
        field += c[static_cast<std::size_t>(s)];
        moment += o[static_cast<std::size_t>(s)];
      }
    minus_energy.push_back(bonds + h * field);
    order.push_back(moment);
    // The next configuration, counting in base q.
    more = false;
    for (int& s : spin)
    {
      if (++s < q)
      {
        more = true;
        break;
      }
      s = 0;
    }
  }
  R const largest = *std::max_element(minus_energy.begin(), minus_energy.end());
  compensated_sum<R> Z{C::real(0), C::real(0)}, moment = Z, energy = Z;
  for (std::size_t i = 0; i < order.size(); ++i)
  {
    R const weight = math::exp(K * (minus_energy[i] - largest));
    Z.add(weight);
    moment.add(R(weight * order[i]));
    energy.add(R(-weight * minus_energy[i]));
  }
  R const N = C::real(sites);
  return {(K * largest + math::log(Z.total)) / N, moment.total / Z.total / N, energy.total / Z.total / N};
}

// expect_error_at_most with the name of the quantity in a failure.
template <class R> void expect_quantity_near(char const* name, R const& actual, R const& expected, R const& bound)
{
  SCOPED_TRACE(name);
  expect_error_at_most(actual, expected, bound);
}

template <class R>
void expect_observables_near(observables<R> const& actual, observables<R> const& expected, observables<R> const& bound)
{
  expect_quantity_near("ln Z / N", actual.lnz, expected.lnz, bound.lnz);
  expect_quantity_near("m", actual.m, expected.m, bound.m);
  expect_quantity_near("u", actual.u, expected.u, bound.u);
}

// The central-difference rule of test_model_vertices.cpp for a number, S = max(1, |f(x)|).
template <class C, class R, class F>
void expect_central_difference(F const& f, R const& x, R const& analytic, R const& factor)
{
  auto const error = [&](R const& d) { return R(math::abs((f(R(x + d)) - f(R(x - d))) / (2 * d) - analytic)); };
  R const d = math::pow(C::epsilon(), C::real(1) / C::real(6));
  R const full = error(d), half = error(d / 2);
  R const size = std::max(C::real(1), R(math::abs(f(x))));
  R const floor = 64 * C::epsilon() * size / d;
  EXPECT_TRUE(math::isfinite(full) && math::isfinite(half));
  EXPECT_TRUE(full <= factor * d * d) << format_scalar(full) << " at step " << format_scalar(d);
  EXPECT_TRUE(half <= full / 3 || full < floor)
      << format_scalar(half) << " after " << format_scalar(full) << ", rounding floor " << format_scalar(floor);
}

// A dense tensor in the layout [u, l, r, d] as the single block of T : (l, d) <- (u, r), over one sector
// of the neutral charge.
template <class R>
uni20::examples::abelian_hotrg::site_tensor<R> one_block(uni20::symmetry::Symmetry const& symmetry,
                                                         uni20::examples::dense_hotrg::tensor4<R> const& t, Precision p)
{
  auto const nv = t.extent(0), nh = t.extent(1);
  uni20::symmetry::QNum const neutral = uni20::symmetry::QNum::identity(symmetry);
  BlockSpace const vertical(symmetry, {{neutral, static_cast<std::size_t>(nv)}}, "y");
  BlockSpace const horizontal(symmetry, {{neutral, static_cast<std::size_t>(nh)}}, "x");
  uni20::examples::abelian_hotrg::site_tensor<R> out(symmetry, Codomain{horizontal, vertical},
                                                     Domain{vertical, horizontal}, {BlockKey<4>{{0, 0, 0, 0}}}, p);
  auto block = out.block_by_ordinal(0);
  for (index_type l = 0; l < nh; ++l)
    for (index_type d = 0; d < nv; ++d)
      for (index_type u = 0; u < nv; ++u)
        for (index_type r = 0; r < nh; ++r)
          block[l, d, u, r] = t[u, l, r, d];
  return out;
}

// (smallest kept - largest discarded) over the largest value, over every charge of a cut; 1 if nothing was
// discarded.
template <class R> R gap_over_largest(uni20::examples::abelian_hotrg::cut_record<R> const& cut)
{
  std::optional<R> smallest_kept, largest_discarded;
  R largest = R(0);
  for (auto const& [q, values] : cut.spectrum)
  {
    auto const found = cut.kept.find(q);
    uni20::examples::abelian_hotrg::idx const kept = found == cut.kept.end() ? 0 : found->second;
    if (!values.empty()) largest = std::max(largest, values.front());
    if (kept > 0) smallest_kept = std::min(smallest_kept.value_or(values[kept - 1]), values[kept - 1]);
    if (kept < values.size()) largest_discarded = std::max(largest_discarded.value_or(values[kept]), values[kept]);
  }
  if (!largest_discarded) return R(1);
  return (*smallest_kept - *largest_discarded) / largest;
}

// Whether |a - b| is at most `bound` times the larger of |a| and |b|.
template <class R> bool relatively_near(R const& a, R const& b, R const& bound)
{
  using math::abs;
  return abs(a - b) <= bound * std::max(abs(a), abs(b));
}

// Whether two site tensors have the same boundary, the same stored keys and the same elements.
template <class R>
bool same_tensor(uni20::examples::abelian_hotrg::site_tensor<R> const& a,
                 uni20::examples::abelian_hotrg::site_tensor<R> const& b)
{
  if (a.codomain() != b.codomain() || a.domain() != b.domain()) return false;
  if (!std::ranges::equal(a.stored_keys(), b.stored_keys())) return false;
  for (auto const& key : a.stored_keys())
  {
    auto const x = a.block(key), y = b.block(key);
    for (index_type l = 0; l < x.extent(0); ++l)
      for (index_type d = 0; d < x.extent(1); ++d)
        for (index_type u = 0; u < x.extent(2); ++u)
          for (index_type r = 0; r < x.extent(3); ++r)
            if (x[l, d, u, r] != y[l, d, u, r]) return false;
  }
  return true;
}

// The pairs rule with a largest bond dimension.
inline uni20::examples::abelian_hotrg::cut_rule pairs_rule(uni20::examples::abelian_hotrg::idx total)
{
  return {.kind = uni20::examples::abelian_hotrg::cut_kind::conjugate_pairs, .total = total};
}

// A schedule with one rule for every move.
inline uni20::examples::abelian_hotrg::cut_schedule every_move(uni20::examples::abelian_hotrg::cut_rule const& rule)
{
  return {.rule = rule};
}
} // namespace uni20::test::hotrg_support
