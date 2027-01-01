#include "abelian_hotrg_reference.hpp"
#include "abelian_hotrg_replay.hpp"
#include "charge_labels.hpp"
#include "clock_model.hpp"
#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"
#include "dense_tensors.hpp"
#include "empty_symmetry.hpp"
#include "potts_model.hpp"

#include <uni20/core/math_constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{
namespace
{
namespace hotrg = abelian_hotrg;
namespace reference = abelian_hotrg::reference;
namespace dense = uni20::examples::dense_tensors;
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

double fraction(double critical, int numerator, int denominator) { return critical * numerator / denominator; }

// By state difference for a bond, by state for a site: the clock cosine or the Potts delta, from the definition.
std::vector<long double> clock_coupling(int q)
{
  std::vector<long double> coupling;
  for (int n = 0; n < q; ++n)
    coupling.push_back(std::cos(2 * std::numbers::pi_v<long double> * n / q));
  return coupling;
}

std::vector<long double> potts_coupling(int q)
{
  std::vector<long double> coupling(static_cast<std::size_t>(q), 0);
  coupling.front() = 1;
  return coupling;
}

// The Potts order parameter by state; the clock's is its coupling.
std::vector<long double> potts_order(int q)
{
  std::vector<long double> order;
  for (long double const delta : potts_coupling(q))
    order.push_back((q * delta - 1) / (q - 1));
  return order;
}

struct compensated_sum
{
    long double total = 0, compensation = 0;

    void add(long double value)
    {
      long double const term = value - compensation;
      long double const next = total + term;
      compensation = (next - total) - term;
      total = next;
    }
};

struct torus_averages
{
    double partition_function;
    double lnz; // per site
    double magnetization;
    double energy; // per site in units of J, the field term included
};

// The 2 x 2 torus in the field h: the sums over the q^4 spin configurations of exp(-K E) and of its
// products with the order parameter and with E, over the eight bonds and the four sites, in long double.
torus_averages enumerated_torus(std::vector<long double> const& coupling, std::vector<long double> const& order,
                                double K, double h)
{
  int const q = static_cast<int>(coupling.size());
  auto at = [](std::vector<long double> const& values, int n) { return values[static_cast<std::size_t>(n)]; };
  auto bond = [&](int a, int b) { return at(coupling, (a - b + q) % q); };
  compensated_sum sum, moment, energy;
  for (int s0 = 0; s0 < q; ++s0)
    for (int s1 = 0; s1 < q; ++s1)
      for (int s2 = 0; s2 < q; ++s2)
        for (int s3 = 0; s3 < q; ++s3)
        {
          long double const bonds = 2 * (bond(s0, s1) + bond(s2, s3) + bond(s0, s2) + bond(s1, s3));
          long double const sites = at(coupling, s0) + at(coupling, s1) + at(coupling, s2) + at(coupling, s3);
          long double const minus_energy = bonds + h * sites;
          long double const weight = std::exp(static_cast<long double>(K) * minus_energy);
          sum.add(weight);
          moment.add(weight * (at(order, s0) + at(order, s1) + at(order, s2) + at(order, s3)));
          energy.add(-weight * minus_energy);
        }
  return {.partition_function = static_cast<double>(sum.total),
          .lnz = static_cast<double>(std::log(sum.total) / 4),
          .magnetization = static_cast<double>(moment.total / sum.total / 4),
          .energy = static_cast<double>(energy.total / sum.total / 4)};
}

// Onsager's energy per site of the infinite Ising lattice at zero field, E / J = - sum over bonds of
// s s', for K other than the critical coupling.  The complete elliptic integral K1 is pi / (2 AGM).
template <uni20::Real R> R onsager_energy(R const& K)
{
  auto const p = uni20::precision_of(K);
  R const one = uni20::scalar_at_precision<R>(1, p);
  R const sinh = uni20::math::sinh(2 * K), cosh = uni20::math::cosh(2 * K);
  R const tanh = sinh / cosh;
  R const k = 2 * sinh / (cosh * cosh);
  R mean = one, geometric = uni20::math::sqrt((one - k) * (one + k));
  while (uni20::math::abs(mean - geometric) > 4 * uni20::numeric_limits<R>::epsilon(p) * mean)
  {
    R const next = (mean + geometric) / 2;
    geometric = uni20::math::sqrt(mean * geometric);
    mean = next;
  }
  // (2 / pi) K1(k) = 1 / AGM(1, sqrt(1 - k^2))
  return -(one + (2 * tanh * tanh - one) / mean) / tanh;
}

// Yang's spontaneous magnetization of the infinite Ising lattice, for K above the critical coupling.
template <uni20::Real R> R yang_magnetization(R const& K)
{
  R const one = uni20::scalar_at_precision<R>(1, uni20::precision_of(K));
  R const sinh = uni20::math::sinh(2 * K);
  return uni20::math::pow(R(one - one / (sinh * sinh * sinh * sinh)), R(one / 8));
}

measured_round<double> last_round(hotrg::scaled_vertex<double> const& vertex,
                                  hotrg::site_tensor<double> const& magnetization,
                                  hotrg::site_tensor<double> const& energy, idx bond, int rounds)
{
  measured_round<double> last{};
  (void)measured_run(vertex, magnetization, energy, {.total = bond}, rounds,
                     [&](measured_round<double> const& round) { last = round; });
  return last;
}

// The run without symmetry of the Ising model, the clock model at q = 2, at bond 8 after 12 rounds.
measured_round<double> last_ising_round(double K, double h)
{
  auto const precision = uni20::native_precision<double>();
  return last_round(with_empty_symmetry(clock_model::spin_vertex<double>(2, K, h)),
                    with_empty_symmetry(clock_model::spin_magnetization<double>(2, K, h), precision),
                    with_empty_symmetry(clock_model::spin_energy<double>(2, K, h), precision), 8, 12);
}

// A row of the comparison of the run without symmetry with the enumeration.
struct torus_row
{
    std::string label;
    torus_averages exact;
    hotrg::scaled_vertex<double> vertex;
    hotrg::site_tensor<double> magnetization, energy;
};

// The number of states a cut kept at a residue; the group is that of the charges the cut kept.
idx kept_in(hotrg::cut_record<double> const& cut, int charge)
{
  if (cut.kept.empty()) return 0;
  auto const group = charge_labels::charge_group::of(cut.kept.begin()->first.symmetry());
  auto const found = cut.kept.find(group.qnum(charge));
  return found == cut.kept.end() ? 0 : found->second;
}

std::map<int, idx> conjugation_breaking_counts() { return {{0, 3}, {1, 3}, {2, 2}}; }

hotrg::site_tensor<double> clock_three()
{
  double const critical = clock_model::critical_coupling<double>(3, uni20::native_precision<double>());
  return clock_model::block_vertex<double>(3, fraction(critical, 9, 10)).tensor;
}

hotrg::site_tensor<double> coarse_clock(int q)
{
  double const critical = clock_model::critical_coupling<double>(q, uni20::native_precision<double>());
  auto [t, log_prefactor] = clock_model::block_vertex<double>(q, fraction(critical, 1, 1));
  (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 2);
  return std::move(t);
}

// The two leading levels of one sector read by Arnoldi against the dense sector diagonalized whole;
// an exactly degenerate pair is read once or twice.  Returns the larger deviation over the largest
// modulus, or infinity if the solver did not converge to its stop.
double leading_ring_deviation(hotrg::site_tensor<double> const& t, int blocks, int charge, bool twist)
{
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const dense_any = reference::ring_levels_reference(t, blocks, charge, twist);
  auto const ring =
      hotrg::block_ring_levels(t, blocks, group.qnum(charge), twist ? group.twist_sign() : hotrg::charge_sign{},
                               hotrg::ring_options{.count = 2});
  if (ring.eigenvalues.size() != 2 || dense_any.size() < 2 || ring.dimension != dense_any.size() ||
      !ring.all_converged() || !(ring.max_residual().value_or(1.0) <= arnoldi_stop))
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

  auto const precision = uni20::native_precision<double>();

  // The block vertex is the dense vertex, the indices of the mirror image looked up by charge.
  double const vertex_K = 0.5;
  for (auto const& [label, q, block, expected] :
       std::vector<std::tuple<std::string, idx, hotrg::scaled_vertex<double>, dense::scaled_tensor<double>>>{
           {"clock q=3", 3, clock_model::block_vertex<double>(3, vertex_K),
            clock_model::charge_vertex<double>(3, vertex_K)},
           {"potts q=4", 4, potts_model::block_vertex<double>(4, vertex_K),
            potts_model::charge_vertex<double>(4, vertex_K)}})
  {
    auto const mirrored = reference::to_dense_reference(block.tensor);
    auto const vertical = reference::dense_charges(block.tensor.domain().template space<0>());
    auto const horizontal = reference::dense_charges(block.tensor.domain().template space<1>());
    double worst = 0.0, largest = 0.0;
    for (idx u = 0; u < q; ++u)
      for (idx l = 0; l < q; ++l)
        for (idx r = 0; r < q; ++r)
          for (idx d = 0; d < q; ++d)
          {
            double const value = expected.tensor[vertical[u], horizontal[l], horizontal[r], vertical[d]];
            largest = std::max(largest, abs(value));
            worst = std::max(worst, abs(mirrored.at(u, l, r, d) - value));
          }
    check(mirrored.n == std::array<idx, 4>{q, q, q, q} && worst <= 4 * eps * largest &&
              block.log_prefactor == 2 * vertex_K,
          "dense form of the block vertex = charge_vertex, " + label, worst / largest);
  }

  // The definitions: Gram, the 1 x 2 torus of a y step, the 2 x 2 torus of a round.
  for (auto& [label, vertex] : std::vector<std::pair<std::string, hotrg::scaled_vertex<double>>>{
           {"clock q=3", clock_model::block_vertex<double>(
                             3, fraction(clock_model::critical_coupling<double>(3, precision), 9, 10))},
           {"potts q=4", potts_model::block_vertex<double>(
                             4, fraction(potts_model::critical_coupling<double>(4, precision), 9, 10))}})
  {
    auto& [t, log_prefactor] = vertex;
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
      check(g.n == expected.n && worst <= 32 * eps * scale, "Gram = four-tensor loop, " + label, worst / scale);
    }
    double const column = reference::column_torus_reference(d);
    double const step = hotrg::torus_trace(hotrg::step_y(t, untruncated()).tensor);
    check(abs(step - column) <= 128 * eps * column, "untruncated y step keeps the 1 x 2 torus, " + label,
          abs(step - column) / column);
    double const expected = log_prefactor + std::log(reference::square_torus_reference(d)) / 4.0;
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    check(abs(record.lnz.at(0) - expected) <= 64 * eps, "untruncated round keeps the 2 x 2 torus, " + label,
          abs(record.lnz.at(0) - expected));
  }

  for (int q : {3, 4})
  {
    double const K = fraction(clock_model::critical_coupling<double>(q, precision), 9, 10);
    auto [t, log_prefactor] = clock_model::block_vertex<double>(q, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(untruncated()), 1);
    double const z = std::exp(4 * record.lnz.at(0));
    double const exact = enumerated_torus(clock_coupling(q), clock_coupling(q), K, 0.0).partition_function;
    check(abs(z - exact) <= 128 * eps * exact, "2 x 2 torus = enumeration, clock q=" + std::to_string(q),
          abs(z - exact) / exact);
  }

  // Onsager at q = 2, bond 8, 12 rounds.
  double const ising_critical = clock_model::critical_coupling<double>(2, precision);
  for (auto const& [K, bound, where] :
       std::vector<std::tuple<double, double, std::string>>{{0.40, 1e-5, "K = 0.40"}, {ising_critical, 5e-5, "K_c"}})
  {
    auto [t, log_prefactor] = clock_model::block_vertex<double>(2, K);
    auto const record = hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 12);
    double const exact = dense::onsager_lnz<double>(K);
    double const error = abs(record.lnz.back() - exact) / exact;
    check(error < bound, "ln Z / N = Onsager at " + where + ", bond 8, 12 rounds", error);
  }

  // The run without symmetry at q = 2, bond 8, 12 rounds.  Measured against the closed form of u: the central
  // difference 8.1e-8 and 7.0e-8, its own error, which falls by 4 when the step halves; the run 4.1e-4 and
  // 6.7e-4, the truncation at bond 8, settled by round 9: the bound is about three times the larger.  At
  // bond 12 the run is within 1.5e-4.
  for (auto const& [K, where] : std::vector<std::pair<double, std::string>>{{0.40, "K = 0.40"}, {0.50, "K = 0.50"}})
  {
    double const exact = onsager_energy(K);
    double const step = 1e-4;
    double const slope = (dense::onsager_lnz(K + step) - dense::onsager_lnz(K - step)) / (2 * step);
    double const difference = abs(exact + slope);
    check(difference < 1e-6, "closed form of Onsager's u = -d(ln Z / N)/dK at " + where + ", step 1e-4", difference);
    double const error = abs(last_ising_round(K, 0.0).energy - exact);
    check(error < 2e-3, "without symmetry: u = Onsager at " + where + ", bond 8, 12 rounds", error);
  }
  // The run with Z(2) at the same points, u by the replay of its isometries with the energy impurity.  Measured:
  // 4.1e-4 and 6.7e-4, the truncation at bond 8, as in the run without symmetry.
  for (auto const& [K, where] : std::vector<std::pair<double, std::string>>{{0.40, "K = 0.40"}, {0.50, "K = 0.50"}})
  {
    auto const vertex = clock_model::block_vertex<double>(2, K);
    auto [t, log_prefactor] = vertex;
    std::vector<hotrg::saved_step<double>> steps;
    (void)hotrg::flow(t, log_prefactor, every_move(pairs_rule(8)), 12, nullptr, hotrg::step_saver<double>{&steps});
    auto const carried = hotrg::replay(vertex, steps, {clock_model::block_energy<double>(2, K)});
    double const error = abs(hotrg::expectation(carried, 0) - onsager_energy(K));
    check(error < 2e-3, "block replay: u = Onsager at " + where + ", bond 8, 12 rounds", error);
  }
  // Measured: 2.2e-4, the truncation at bond 8; 9.0e-6 at bond 12.  Without a field the block has no
  // magnetization; this one is small, and it saturates the block from round 9.
  {
    double const K = 0.50;
    double const error = abs(last_ising_round(K, 1e-4).magnetization - yang_magnetization(K));
    check(error < 1e-3, "without symmetry: m = Yang at K = 0.50, h = 1e-4, bond 8, 12 rounds", error);
  }

  // The run without symmetry and without truncation, in a field.  Equal in exact arithmetic, quantities of order one.
  // Measured on macOS arm64 and Linux x86-64, in epsilon: at most 2.0 for ln Z / N, 1.25 for m and 3.0 for u; the
  // bound is more than 40 times the largest.
  double const clock_K = 0.75, clock_h = 0.2, potts_K = 1.0, potts_h = -0.2;
  auto const bare = [&](dense::tensor4<double> const& t) { return with_empty_symmetry(t, precision); };
  for (auto const& [label, exact, vertex, magnetization, energy] : std::vector<torus_row>{
           {"clock q=3, K = 0.75, h = 0.2", enumerated_torus(clock_coupling(3), clock_coupling(3), clock_K, clock_h),
            with_empty_symmetry(clock_model::spin_vertex<double>(3, clock_K, clock_h)),
            bare(clock_model::spin_magnetization<double>(3, clock_K, clock_h)),
            bare(clock_model::spin_energy<double>(3, clock_K, clock_h))},
           {"potts q=3, K = 1, h = -0.2", enumerated_torus(potts_coupling(3), potts_order(3), potts_K, potts_h),
            with_empty_symmetry(potts_model::spin_vertex<double>(3, potts_K, potts_h)),
            bare(potts_model::spin_magnetization<double>(3, potts_K, potts_h)),
            bare(potts_model::spin_energy<double>(3, potts_K, potts_h))}})
  {
    auto const run = last_round(vertex, magnetization, energy, 9, 1);
    auto const row = [&](std::string const& quantity, double value, double expected) {
      double const error = abs(value - expected);
      check(error <= 128 * eps, "without symmetry: " + quantity + " of the 2 x 2 torus = enumeration, " + label, error);
    };
    row("ln Z / N", run.lnz, exact.lnz);
    row("m", run.magnetization, exact.magnetization);
    row("u", run.energy, exact.energy);
  }

  {
    double const K = 0.3;
    auto [four, log_four] = clock_model::block_vertex<double>(4, K);
    auto [two, log_two] = clock_model::block_vertex<double>(2, K / 2);
    auto const clock = hotrg::flow(four, log_four, every_move(untruncated()), 1);
    auto const ising = hotrg::flow(two, log_two, every_move(untruncated()), 1);
    double const error = abs(clock.lnz.at(0) - 2 * ising.lnz.at(0));
    check(error <= 64 * eps, "4-state clock = two Ising copies", error);
  }
  {
    double const K = 0.5;
    double const lhs = std::exp(2 * K) * hotrg::torus_trace(clock_model::block_vertex<double>(3, K).tensor);
    double const matching_potts_K = 3 * K / 2;
    double const rhs = std::exp(-K) * std::exp(2 * matching_potts_K) *
                       hotrg::torus_trace(potts_model::block_vertex<double>(3, matching_potts_K).tensor);
    double const error = abs(lhs - rhs) / std::max(abs(lhs), abs(rhs));
    check(error <= 16 * eps, "3-state clock at K = Potts at 3K/2, minus K", error);
  }

  // The cut rules.
  {
    double const K = clock_model::critical_coupling<double>(3, precision);
    auto [t, log_prefactor] = clock_model::block_vertex<double>(3, K);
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
    auto [t, log_prefactor] =
        potts_model::block_vertex<double>(3, fraction(potts_model::critical_coupling<double>(3, precision), 9, 10));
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
    auto const t = clock_three();
    auto const counts = charge_labels::charge_group::of(t.symmetry()).by_charge(conjugation_breaking_counts());
    auto const y = hotrg::step_y(t, hotrg::cut_rule{.sector_counts = counts});
    auto const x = hotrg::step_x(t, hotrg::cut_rule{.sector_counts = counts});
    check(y.cut.kept == counts && x.cut.kept == counts, "explicit C-breaking counts are kept as given",
          static_cast<double>(y.cut.bond()));
  }
  {
    double const K = clock_model::critical_coupling<double>(3, precision);
    auto [a, a_scale] = clock_model::block_vertex<double>(3, K);
    hotrg::cut_schedule pairs = every_move(pairs_rule(10));
    auto const first = hotrg::flow(a, a_scale, pairs, 3);
    hotrg::cut_schedule replay = every_move({.kind = hotrg::cut_kind::global, .total = 1});
    for (idx r = 0; r < first.lnz.size(); ++r)
    {
      replay.moves.push_back(first.cut_y[r].kept);
      replay.moves.push_back(first.cut_x[r].kept);
    }
    auto [b, b_scale] = clock_model::block_vertex<double>(3, K);
    auto const second = hotrg::flow(b, b_scale, replay, 3);
    double worst = 0.0;
    for (idx r = 0; r < first.lnz.size(); ++r)
      worst = std::max(worst, abs(first.lnz[r] - second.lnz[r]));
    check(worst < 1e-14, "explicit counts replay the pairs flow, lnz", worst);
  }

  // The rings.
  {
    auto const unit = clock_three();
    auto const counts = charge_labels::charge_group::of(unit.symmetry()).by_charge(conjugation_breaking_counts());
    hotrg::cut_rule const breaking{.sector_counts = counts};
    auto const t = hotrg::step_x(hotrg::step_y(unit, breaking).tensor, breaking).tensor;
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
    auto const group = charge_labels::charge_group::of(t.symmetry());
    double worst = 0.0;
    for (int blocks : {2, 3})
      for (int charge = 0; charge < 4; ++charge)
        for (bool twist : {false, true})
        {
          if (twist && charge % 2 != 0) continue;
          hotrg::ring_options const zero{.count = 3, .momentum = hotrg::ring_momentum::zero};
          auto const expected = reference::ring_levels_reference(t, blocks, charge, twist, true);
          auto const levels = hotrg::block_ring_levels(t, blocks, group.qnum(charge),
                                                       twist ? group.twist_sign() : hotrg::charge_sign{}, zero);
          if (levels.eigenvalues.size() != 3 || expected.size() < 3 || !levels.all_converged() ||
              !(levels.max_residual().value_or(1.0) <= arnoldi_stop))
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
      // At odd N the group has no sign (-1)^k to give: twist_sign refuses before the engine is asked.
      (void)hotrg::ring_levels(odd, charge_labels::charge_group::of(odd.symmetry()).twist_sign());
    }
    catch (std::invalid_argument const&)
    {
      refused = true;
    }
    check(refused, "twist refused at Z(3)", refused ? 1.0 : 0.0);
    auto const even = coarse_clock(4);
    auto const group = charge_labels::charge_group::of(even.symmetry());
    double sum = 0.0;
    for (auto const& [q, values] : group.by_label(hotrg::ring_levels(even, group.twist_sign()).eigenvalues))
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
    auto [t, log_prefactor] = clock_model::block_vertex<double>(q, K);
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
      converged = converged && read.all_converged() && read.max_residual().value_or(1.0) <= arnoldi_stop;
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
    double const K = potts_model::critical_coupling<double>(3, precision);
    auto [t, log_prefactor] = potts_model::block_vertex<double>(3, K);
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
