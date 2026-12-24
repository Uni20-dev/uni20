#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"
#include "u1_hotrg_reference.hpp"

#include <uni20/core/math_constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{
namespace
{
namespace hotrg = u1_hotrg;
namespace reference = u1_hotrg::reference;
namespace dense = uni20::examples::dense_hotrg;
using hotrg::idx;

constexpr double eps = std::numeric_limits<double>::epsilon();

// Arnoldi stops once every Ritz residual is at most epsilon^(3/4) of its level, block_ring_levels'
// default tolerance, 2^13 eps.  A level it reads is compared at 8 times that stop, 2^16 eps = 1.5e-11
// of the sector's leading modulus, the bound of test_zn_hotrg.cpp.
double const arnoldi_stop = std::sqrt(eps) * std::sqrt(std::sqrt(eps));
double const ring_bound = std::ldexp(eps, 16);

hotrg::cut_rule pairs_rule(idx total) { return {.kind = hotrg::cut_kind::conjugate_pairs, .total = total}; }

hotrg::cut_rule untruncated() { return {.relative_cutoff = 1e-14}; }

hotrg::cut_schedule every_move(hotrg::cut_rule const& rule) { return {.rule = rule}; }

double fraction_of_critical(model which, int q, int numerator, int denominator)
{
  return dense::critical_coupling<double>(which, q, uni20::native_precision<double>()) * numerator / denominator;
}

std::string label(model which, int q) { return std::string(model_name(which)) + " q=" + std::to_string(q); }

// The clock model on the 2 x 2 torus: the sum over the q^4 spin configurations of exp(K E), E over
// the eight bonds, in long double with compensated summation.
double enumerated_clock_torus(int q, double K)
{
  std::vector<long double> cosine;
  for (int n = 0; n < q; ++n)
    cosine.push_back(std::cos(2 * std::numbers::pi_v<long double> * n / q));
  auto bond = [&](int a, int b) { return cosine[static_cast<std::size_t>((a - b + q) % q)]; };
  long double sum = 0, compensation = 0;
  for (int s0 = 0; s0 < q; ++s0)
    for (int s1 = 0; s1 < q; ++s1)
      for (int s2 = 0; s2 < q; ++s2)
        for (int s3 = 0; s3 < q; ++s3)
        {
          long double const energy = 2 * (bond(s0, s1) + bond(s2, s3) + bond(s0, s2) + bond(s1, s3));
          long double const term = std::exp(static_cast<long double>(K) * energy) - compensation;
          long double const next = sum + term;
          compensation = (next - sum) - term;
          sum = next;
        }
  return static_cast<double>(sum);
}

idx kept_in(hotrg::cut_record<double> const& cut, int charge)
{
  auto const found = cut.kept.find(charge);
  return found == cut.kept.end() ? 0 : found->second;
}

std::map<int, idx> conjugation_breaking_counts() { return {{0, 3}, {1, 3}, {2, 2}}; }

hotrg::site_tensor<double> clock_three()
{
  return block_vertex<double>(model::clock, 3, fraction_of_critical(model::clock, 3, 9, 10)).tensor;
}

hotrg::site_tensor<double> coarse_clock(int q)
{
  auto [t, log_prefactor] = block_vertex<double>(model::clock, q, fraction_of_critical(model::clock, q, 1, 1));
  (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 2);
  return std::move(t);
}

// The two leading levels of one sector read by Arnoldi against the dense sector diagonalized whole;
// an exactly degenerate pair is read once or twice.  Returns the larger deviation over the largest
// modulus, or infinity if the solver did not converge to its stop.
double leading_ring_deviation(hotrg::site_tensor<double> const& t, int blocks, int charge, bool twist)
{
  auto const dense_any = reference::ring_levels_reference(t, blocks, charge, twist);
  auto const ring = hotrg::block_ring_levels(t, blocks, charge, twist, hotrg::ring_options{.count = 2});
  if (ring.eigenvalues.size() != 2 || dense_any.size() < 2 || ring.dimension != dense_any.size() || !ring.converged ||
      !(ring.residual <= arnoldi_stop))
    return std::numeric_limits<double>::infinity();
  double const scale = std::abs(dense_any[0]);
  double const tolerance = ring_bound * scale;
  idx next = 1;
  while (next + 1 < dense_any.size() && std::abs(dense_any[next] - dense_any[0]) <= tolerance)
    ++next;
  double const second =
      std::min(std::abs(ring.eigenvalues[1] - dense_any[1]), std::abs(ring.eigenvalues[1] - dense_any[next]));
  return std::max(std::abs(ring.eigenvalues[0] - dense_any[0]), second) / scale;
}

// X of a level of the ring of `blocks` tensors, NaN where it has none.
double scaling_dimension_of(double vacuum, double level, int blocks)
{
  return scaling_dimension(vacuum, level, blocks).value_or(std::numeric_limits<double>::quiet_NaN());
}
} // namespace

int run_checks(outputs& out)
{
  int failures = 0;
  auto checks = presentation::make_data_table(
      "Clock and Potts HOTRG reference checks", presentation::data_column<std::string>("check"),
      presentation::data_column<bool>("passed"), presentation::data_column<double>("value").scientific(3));
  out.session.attach(checks, "checks");
  auto check = [&](bool ok, std::string const& what, double value) {
    checks.append(what, ok, value);
    if (!ok) ++failures;
  };
  using std::abs;

  // The block vertex is the dense vertex, the indices of the mirror image looked up by charge.
  for (auto const& [which, q] : std::vector<std::pair<model, int>>{{model::clock, 3}, {model::potts, 4}})
  {
    double const K = 0.5;
    auto const block = block_vertex<double>(which, q, K);
    auto const expected = dense::vertex<double>(which, q, K);
    auto const mirrored = reference::to_dense_reference(block.tensor);
    auto const vertical = reference::dense_charges(block.tensor.domain().template space<0>());
    auto const horizontal = reference::dense_charges(block.tensor.domain().template space<1>());
    double worst = 0.0, largest = 0.0;
    for (idx u = 0; u < idx(q); ++u)
      for (idx l = 0; l < idx(q); ++l)
        for (idx r = 0; r < idx(q); ++r)
          for (idx d = 0; d < idx(q); ++d)
          {
            double const value = expected.tensor[vertical[u], horizontal[l], horizontal[r], vertical[d]];
            largest = std::max(largest, abs(value));
            worst = std::max(worst, abs(mirrored.at(u, l, r, d) - value));
          }
    check(mirrored.n == std::array<idx, 4>{idx(q), idx(q), idx(q), idx(q)} && worst <= 4 * eps * largest &&
              block.log_prefactor == 2 * K,
          "dense form of the block vertex = dense_hotrg::vertex, " + label(which, q), worst / largest);
  }

  // The definitions: Gram, the 1 x 2 torus of a y step, the 2 x 2 torus of a round.
  for (auto const& [which, q] : std::vector<std::pair<model, int>>{{model::clock, 3}, {model::potts, 4}})
  {
    auto [t, log_prefactor] = block_vertex<double>(which, q, fraction_of_critical(which, q, 9, 10));
    auto const d = reference::to_dense_reference(t);
    {
      auto const g = reference::to_dense_reference(hotrg::gram_y(t));
      auto const expected = reference::gram_reference(d);
      double worst = 0.0, scale = 0.0;
      for (idx i = 0; i < expected.data.size(); ++i)
      {
        worst = std::max(worst, abs(g.data[i] - expected.data[i]));
        scale = std::max(scale, abs(expected.data[i]));
      }
      check(g.n == expected.n && worst <= 32 * eps * scale, "Gram = four-tensor loop, " + label(which, q),
            worst / scale);
    }
    double const column = reference::column_torus_reference(d);
    double const step = hotrg::torus_trace(hotrg::step_y(t, untruncated()).tensor);
    check(abs(step - column) <= 128 * eps * column, "untruncated y step keeps the 1 x 2 torus, " + label(which, q),
          abs(step - column) / column);
    double const expected = log_prefactor + std::log(reference::square_torus_reference(d)) / 4.0;
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    check(abs(record.lnz.at(0) - expected) <= 64 * eps, "untruncated round keeps the 2 x 2 torus, " + label(which, q),
          abs(record.lnz.at(0) - expected));
  }

  for (int q : {3, 4})
  {
    double const K = fraction_of_critical(model::clock, q, 9, 10);
    auto [t, log_prefactor] = block_vertex<double>(model::clock, q, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    double const z = std::exp(4 * record.lnz.at(0));
    double const exact = enumerated_clock_torus(q, K);
    check(abs(z - exact) <= 128 * eps * exact, "2 x 2 torus = enumeration, " + label(model::clock, q),
          abs(z - exact) / exact);
  }

  // Onsager at q = 2, bond 8, 12 rounds.
  double const ising_critical = dense::critical_coupling<double>(model::clock, 2, uni20::native_precision<double>());
  for (auto const& [K, bound, where] :
       std::vector<std::tuple<double, double, std::string>>{{0.40, 1e-5, "K = 0.40"}, {ising_critical, 5e-5, "K_c"}})
  {
    auto [t, log_prefactor] = block_vertex<double>(model::clock, 2, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 12);
    double const exact = dense::onsager_lnz<double>(K);
    double const error = abs(record.lnz.back() - exact) / exact;
    check(error < bound, "ln Z / N = Onsager at " + where + ", bond 8, 12 rounds", error);
  }

  {
    double const K = 0.3;
    auto [four, log_four] = block_vertex<double>(model::clock, 4, K);
    auto [two, log_two] = block_vertex<double>(model::clock, 2, K / 2);
    auto const clock = hotrg::flow(four, log_four, every_move(untruncated()), 1);
    auto const ising = hotrg::flow(two, log_two, every_move(untruncated()), 1);
    double const error = abs(clock.lnz.at(0) - 2 * ising.lnz.at(0));
    check(error <= 64 * eps, "4-state clock = two Ising copies", error);
  }
  {
    double const K = 0.5;
    double const lhs = std::exp(2 * K) * hotrg::torus_trace(block_vertex<double>(model::clock, 3, K).tensor);
    double const potts_K = 3 * K / 2;
    double const rhs = std::exp(-K) * std::exp(2 * potts_K) *
                       hotrg::torus_trace(block_vertex<double>(model::potts, 3, potts_K).tensor);
    double const error = abs(lhs - rhs) / std::max(abs(lhs), abs(rhs));
    check(error <= 16 * eps, "3-state clock at K = Potts at 3K/2, minus K", error);
  }

  // The cut rules.
  {
    double const K = dense::critical_coupling<double>(model::clock, 3, uni20::native_precision<double>());
    auto [t, log_prefactor] = block_vertex<double>(model::clock, 3, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(10)), 3);
    bool equal = true;
    double worst = 0.0;
    for (idx r = 0; r < record.lnz.size(); ++r)
      for (auto const* cut : {&record.cut_y[r], &record.cut_x[r]})
      {
        equal = equal && kept_in(*cut, 1) == kept_in(*cut, 2);
        worst = std::max(worst, cut->conjugate_asymmetry);
      }
    check(equal && worst <= std::sqrt(eps), "pairs keeps D_1 = D_2 at q = 3, K_c, bond 10", worst);
  }
  {
    auto [t, log_prefactor] = block_vertex<double>(model::potts, 3, fraction_of_critical(model::potts, 3, 9, 10));
    // Split: the default keeps a tied cluster whole, so the bond can exceed 12.
    auto const record = hotrg::flow(
        t, log_prefactor,
        every_move({.kind = hotrg::cut_kind::global, .total = 12, .clusters = uni20::linalg::ClusterMode::Split}), 3);
    bool exact = record.lnz.size() == 3;
    for (idx r = 1; r < record.lnz.size(); ++r)
      exact = exact && record.cut_y[r].bond() == 12 && record.cut_x[r].bond() == 12;
    check(exact, "global keeps exactly D = 12 once the fused bond exceeds it",
          static_cast<double>(record.cut_x.back().bond()));
  }
  {
    auto const counts = conjugation_breaking_counts();
    auto const t = clock_three();
    auto const y = hotrg::step_y(t, hotrg::cut_rule{.sector_counts = counts});
    auto const x = hotrg::step_x(t, hotrg::cut_rule{.sector_counts = counts});
    check(y.cut.kept == counts && x.cut.kept == counts, "explicit C-breaking counts are kept as given",
          static_cast<double>(y.cut.bond()));
  }
  {
    double const K = dense::critical_coupling<double>(model::clock, 3, uni20::native_precision<double>());
    auto [a, a_scale] = block_vertex<double>(model::clock, 3, K);
    hotrg::cut_schedule pairs = every_move(pairs_rule(10));
    auto const first = hotrg::flow(a, a_scale, pairs, 3);
    hotrg::cut_schedule replay = every_move({.kind = hotrg::cut_kind::global, .total = 1});
    for (idx r = 0; r < first.lnz.size(); ++r)
    {
      replay.moves.push_back(first.cut_y[r].kept);
      replay.moves.push_back(first.cut_x[r].kept);
    }
    auto [b, b_scale] = block_vertex<double>(model::clock, 3, K);
    auto const second = hotrg::flow(b, b_scale, replay, 3);
    double worst = 0.0;
    for (idx r = 0; r < first.lnz.size(); ++r)
      worst = std::max(worst, abs(first.lnz[r] - second.lnz[r]));
    check(worst < 1e-14, "explicit counts replay the pairs flow, lnz", worst);
  }

  // The rings.
  {
    hotrg::cut_rule const breaking{.sector_counts = conjugation_breaking_counts()};
    auto const t = hotrg::step_x(hotrg::step_y(clock_three(), breaking).tensor, breaking).tensor;
    double worst = 0.0;
    for (int blocks : {2, 3})
      for (int charge = 0; charge < 3; ++charge)
        worst = std::max(worst, leading_ring_deviation(t, blocks, charge, false));
    check(worst <= ring_bound, "rings 2 and 3 = dense reference at Z(3), C-breaking input, every sector", worst);
    // A level read from the other sector, within the bound of its own, misses this one's bound.
    double smallest = std::numeric_limits<double>::infinity();
    for (int blocks : {1, 2, 3})
    {
      auto const one = reference::ring_levels_reference(t, blocks, 1, false);
      auto const two = reference::ring_levels_reference(t, blocks, 2, false);
      smallest = std::min(smallest, abs(one.at(0) - two.at(0)) / std::max(abs(one.at(0)), abs(two.at(0))));
    }
    check(smallest > 2 * ring_bound, "ring sectors 1 and 2 differ at Z(3), C-breaking input", smallest);
  }
  {
    auto const t = coarse_clock(4);
    double worst = 0.0;
    for (int blocks : {2, 3})
      for (int charge = 0; charge < 4; ++charge)
        for (bool twist : {false, true})
        {
          if (twist && charge % 2 != 0) continue;
          hotrg::ring_options const zero{.count = 3, .momentum = hotrg::ring_momentum::zero};
          auto const expected = reference::ring_levels_reference(t, blocks, charge, twist, true);
          auto const levels = hotrg::block_ring_levels(t, blocks, charge, twist, zero);
          if (levels.eigenvalues.size() != 3 || expected.size() < 3 || !levels.converged ||
              !(levels.residual <= arnoldi_stop))
          {
            worst = std::numeric_limits<double>::infinity();
            continue;
          }
          for (idx k = 0; k < 3; ++k)
            worst = std::max(worst, abs(levels.eigenvalues[k] - expected[k]) / abs(expected[0]));
        }
    check(worst <= ring_bound, "zero-momentum rings 2 and 3 = dense reference at Z(4)", worst);
  }
  {
    auto const odd = coarse_clock(3);
    bool refused = false;
    try
    {
      (void)hotrg::ring_levels(odd, true);
    }
    catch (std::invalid_argument const&)
    {
      refused = true;
    }
    check(refused, "twist refused at Z(3)", refused ? 1.0 : 0.0);
    auto const even = coarse_clock(4);
    double sum = 0.0;
    for (auto const& [q, values] : hotrg::ring_levels(even, true).eigenvalues)
      for (double value : values)
        sum += value;
    double const trace = hotrg::torus_trace(even);
    double const error = abs(sum - reference::twisted_trace_reference(even));
    check(error <= 64 * eps * trace, "twisted one-tensor ring sums to the signed trace at Z(4)", error / trace);
  }

  // The executable's ring reader at its default --levels and --krylov-dimension, on closely spaced
  // levels: the four leading zero-momentum levels of every charge of the ring of two tensors against
  // the dense sectors.  Split: at exactly 16 states a basis of 8 stops here, unconverged, 3.6e-5 of a
  // sector's leading level away or more.  With a tied cluster kept whole the bonds are 17, 17 and 16,
  // and a basis of 8 converges, so the check would not tell the two bases apart.
  {
    options const defaults;
    int const q = 5;
    double const K = coupling<double>("0.90592", uni20::native_precision<double>());
    auto [t, log_prefactor] = block_vertex<double>(model::clock, q, K);
    (void)hotrg::flow(
        t, log_prefactor,
        every_move({.kind = hotrg::cut_kind::global, .total = 16, .clusters = uni20::linalg::ClusterMode::Split}), 3);
    auto const ring = read_ring_levels(t, 2, q, defaults.levels, defaults.krylov_dimension);
    bool converged = true;
    double worst = 0.0;
    for (int charge = 0; charge < q; ++charge)
    {
      auto const& read = ring[static_cast<std::size_t>(charge)];
      auto const expected = reference::ring_levels_reference(t, 2, charge, false, true);
      converged = converged && read.converged && read.residual.value_or(1.0) <= arnoldi_stop;
      if (read.eigenvalues.size() != defaults.levels || expected.size() < defaults.levels)
      {
        worst = std::numeric_limits<double>::infinity();
        continue;
      }
      for (idx k = 0; k < defaults.levels; ++k)
        worst = std::max(worst, abs(read.eigenvalues[k] - expected[k]) / abs(expected[0]));
    }
    check(converged && worst <= ring_bound,
          "default reader: 4 zero-momentum levels per charge of ring 2 = dense reference, clock q=5, T = 0.90592, "
          "global with split ties, bond 16, 3 rounds",
          worst);
  }

  // 3-state Potts at K_c: exact x_sigma = 2/15 and x_epsilon = 4/5, sanity ranges only.
  {
    double const K = dense::critical_coupling<double>(model::potts, 3, uni20::native_precision<double>());
    auto [t, log_prefactor] = block_vertex<double>(model::potts, 3, K);
    (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(24)), 5);
    options const defaults;
    auto const ring = read_ring_levels(t, 2, 3, defaults.levels, defaults.krylov_dimension);
    auto const& vacuum_ring = ring.at(0).eigenvalues;
    double const vacuum = vacuum_ring.at(0);
    double const x_sigma = scaling_dimension_of(vacuum, ring.at(1).eigenvalues.at(0), 2);
    double const x_sigma_dual = scaling_dimension_of(vacuum, ring.at(2).eigenvalues.at(0), 2);
    double const x_epsilon = scaling_dimension_of(vacuum, vacuum_ring.at(1), 2);
    check(x_sigma >= 0.12 && x_sigma <= 0.15,
          "sanity range: Potts 3 at K_c, bond 24, 5 rounds, ring 2: x_sigma (charge 1) in [0.12, 0.15] (exact 2/15)",
          x_sigma);
    check(x_sigma_dual >= 0.12 && x_sigma_dual <= 0.15,
          "sanity range: Potts 3 at K_c, bond 24, 5 rounds, ring 2: x_sigma (charge 2) in [0.12, 0.15] (exact 2/15)",
          x_sigma_dual);
    check(x_epsilon >= 0.7 && x_epsilon <= 0.9,
          "sanity range: Potts 3 at K_c, bond 24, 5 rounds, ring 2: x_epsilon in [0.7, 0.9] (exact 4/5)", x_epsilon);
  }

  checks.finish({{"failed", std::to_string(failures)}});
  return failures == 0 ? 0 : 1;
}
} // namespace uni20::examples::clock_potts_hotrg
