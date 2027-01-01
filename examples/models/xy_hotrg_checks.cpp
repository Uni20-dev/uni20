#include "charge_labels.hpp"
#include "xy_hotrg_dense.hpp"
#include "xy_hotrg_output.hpp"
#include "xy_hotrg_spectroscopy.hpp"
#include "xy_model.hpp"

namespace uni20::examples::xy_hotrg
{
namespace reference = hotrg::reference;
int run_checks(outputs& out)
{
  int failures = 0;
  auto checks = presentation::make_data_table(
      "XY HOTRG reference checks", presentation::data_column<std::string>("check"),
      presentation::data_column<bool>("passed"), presentation::data_column<double>("value").scientific(3));
  out.session.attach(checks, "checks");
  auto check = [&](bool ok, std::string const& what, double value) {
    checks.append(what, ok, value);
    if (!ok) ++failures;
  };
  int const M = 2;
  double const beta = 1.0 / 0.893;
  auto const [t, log_prefactor] = xy_model::block_vertex(beta, M);
  auto const d = reference::to_dense_reference(t);
  idx const nh = d.n[1];

  {
    double sum = 0.0;
    for (int n = -M; n <= M; ++n)
      sum += uni20::math::bessel_i_scaled(n, beta);
    check(std::abs(hotrg::torus_trace(t) - sum * sum) < 1e-13 * sum * sum, "scaled torus trace = (sum of scaled I_n)^2",
          std::abs(hotrg::torus_trace(t) - sum * sum));
    check(std::abs(uni20::math::bessel_i(0, 1.0) - 1.2660658777520084) < 1e-15 &&
              std::abs(uni20::math::bessel_i(3, 2.5) - 0.47437040877803555) < 1e-15,
          "Bessel values: I_0(1), I_3(2.5)", std::abs(uni20::math::bessel_i(3, 2.5) - 0.47437040877803555));
  }

  {
    // The unmodified XY vertex is symmetric under reversal of all four axes.
    auto marked = xy_model::block_vertex(beta, 1);
    marked.tensor.block(BlockKey<4>{{0, 1, 0, 1}})[0, 0, 0, 0] = 7.0;
    auto const dense = dense_vertex(marked);
    check(dense.tensor[0, 1, 0, 1] == 7.0, "dense vertex preserves the mirrored leg order", dense.tensor[0, 1, 0, 1]);
  }
  auto const theta = hotrg::gram_y(t);
  {
    auto const g = reference::to_dense_reference(theta);
    auto const expected = reference::gram_reference(d);
    double worst = 0.0, scale = 0.0;
    for (idx i = 0; i < expected.data.size(); ++i)
    {
      worst = std::max(worst, std::abs(g.data[i] - expected.data[i]));
      scale = std::max(scale, std::abs(expected.data[i]));
    }
    check(worst < 1e-13 * scale, "Gram = four-tensor loop", worst / scale);
  }

  double const column = reference::column_torus_reference(d);
  hotrg::cut_rule const everything{.relative_cutoff = 1e-14};
  auto const full = hotrg::step_y(t, everything);
  check(std::abs(hotrg::torus_trace(full.tensor) - column) < 1e-12 * column, "untruncated y step keeps the 1 x 2 torus",
        std::abs(hotrg::torus_trace(full.tensor) - column) / column);
  check(full.cut.bond() == nh * nh && full.cut.discarded < 1e-13, "untruncated y step keeps all 25 states",
        full.cut.discarded);
  {
    double const z = reference::square_torus_reference(d);
    auto [unit, unit_scale] = xy_model::block_vertex(beta, M);
    hotrg::cut_schedule exact;
    exact.rule = everything;
    auto const record = hotrg::flow(unit, unit_scale, exact, 1);
    auto const dense = dense_hotrg::flow(dense_vertex(xy_model::block_vertex(beta, M)), nh * nh, 1);
    check(std::abs(dense.lnz[0] - record.lnz[0]) < 1e-13, "dense and block ln Z / N on the 2 x 2 torus",
          std::abs(dense.lnz[0] - record.lnz[0]));
    check(std::abs(record.lnz[0] - (log_prefactor + std::log(z) / 4.0)) < 1e-13,
          "untruncated round: ln Z / N of the 2 x 2 torus",
          std::abs(record.lnz[0] - (log_prefactor + std::log(z) / 4.0)));
  }

  auto const group = charge_labels::charge_group::of(t.symmetry());
  {
    std::map<int, idx> const counts{{0, 3}, {1, 2}, {-1, 2}, {2, 1}, {-2, 1}};
    hotrg::cut_rule rule;
    rule.sector_counts = group.by_charge(counts);
    auto const cut = hotrg::step_y(t, rule);
    double expected = 0.0;
    for (auto const& [q, count] : counts)
      for (idx k = 0; k < count; ++k)
        expected += full.cut.spectrum.at(group.qnum(q))[k];
    expected = 1.0 - expected / full.cut.trace;
    check(cut.cut.kept == rule.sector_counts && std::abs(cut.cut.discarded - expected) < 1e-13,
          "explicit D_q keeps the leading states of each sector", std::abs(cut.cut.discarded - expected));
    double const trace = hotrg::torus_trace(cut.tensor);
    check(trace > 0.0 && trace < column, "explicit D_q: the trace drops below the 1 x 2 torus", 1.0 - trace / column);
  }
  {
    hotrg::cut_rule pairs{.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
    hotrg::cut_rule global{.kind = hotrg::cut_kind::global, .total = 9};
    auto const first = hotrg::step_y(t, pairs);
    auto const second_pairs = hotrg::step_x(first.tensor, pairs);
    auto const second_global = hotrg::step_x(first.tensor, global);
    auto parallel = xy_model::block_vertex<double, ParallelPackedSparseBlockStorage<>>(beta, M);
    auto const first_parallel = hotrg::step_y(parallel.tensor, pairs);
    auto const second_parallel = hotrg::step_x(first_parallel.tensor, pairs);
    double const error = std::abs(hotrg::torus_trace(second_pairs.tensor) - hotrg::torus_trace(second_parallel.tensor));
    check(first.cut.kept == first_parallel.cut.kept && second_pairs.cut.kept == second_parallel.cut.kept &&
              error < 1e-13,
          "parallel and serial packed blocks agree on paired cuts and trace", error);
    bool symmetric = true;
    auto const paired = group.by_label(second_pairs.cut.kept);
    for (auto const& [q, count] : paired)
      symmetric = symmetric && paired.count(-q) == 1 && paired.at(-q) == count;
    check(symmetric && second_pairs.cut.bond() <= 9, "pairs rule keeps D_q = D_-q and at most D states",
          static_cast<double>(second_pairs.cut.bond()));
    check(second_global.cut.bond() >= 9, "global rule keeps at least the target when enough states are available",
          static_cast<double>(second_global.cut.bond()));
    hotrg::cut_rule bounded = pairs;
    bounded.allowed = group.within_distance(1);
    auto const narrow = hotrg::step_y(t, bounded);
    bool inside = true;
    for (auto const& [q, count] : group.by_label(narrow.cut.kept))
      inside = inside && q >= -1 && q <= 1 && count > 0;
    check(inside, "max_charge = 1 keeps only q = -1, 0, 1", static_cast<double>(narrow.cut.bond()));
  }
  {
    // A flow under the pairs rule is reproduced by feeding back its own D_q as explicit counts.
    hotrg::cut_schedule pairs;
    pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
    auto [a, a_scale] = xy_model::block_vertex(beta, M);
    auto const first = hotrg::flow(a, a_scale, pairs, 3);
    hotrg::cut_schedule replay;
    replay.rule = {.kind = hotrg::cut_kind::global, .total = 1};
    for (idx r = 0; r < first.lnz.size(); ++r)
    {
      replay.moves.push_back(first.cut_y[r].kept);
      replay.moves.push_back(first.cut_x[r].kept);
    }
    auto [b, b_scale] = xy_model::block_vertex(beta, M);
    auto const second = hotrg::flow(b, b_scale, replay, 3);
    double worst = 0.0;
    for (idx r = 0; r < first.lnz.size(); ++r)
      worst = std::max(worst, std::abs(first.lnz[r] - second.lnz[r]));
    check(worst < 1e-14, "explicit counts replay the pairs flow", worst);
    double asymmetry = 0.0;
    for (idx r = 0; r < first.lnz.size(); ++r)
      asymmetry = std::max({asymmetry, first.cut_y[r].conjugate_asymmetry, first.cut_x[r].conjugate_asymmetry});
    check(asymmetry < 1e-9, "kept +q and -q Gram eigenvalues agree along the pairs flow", asymmetry);
    auto const ring = hotrg::ring_levels(a);
    double sum = 0.0;
    for (auto const& [q, values] : group.by_label(ring.eigenvalues))
      for (double value : values)
        sum += value;
    check(std::abs(sum - hotrg::torus_trace(a)) < 1e-12 * std::abs(sum) && ring.imaginary < 1e-10,
          "ring levels sum to the torus trace and are real", std::abs(sum - hotrg::torus_trace(a)));
  }

  {
    hotrg::cut_schedule pairs;
    pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
    auto [coarse, coarse_scale] = xy_model::block_vertex(beta, M);
    (void)hotrg::flow(coarse, coarse_scale, pairs, 2);
    double const signed_trace = reference::twisted_trace_reference(coarse);
    auto const twisted = hotrg::ring_levels(coarse, group.twist_sign());
    double sum = 0.0;
    for (auto const& [q, values] : group.by_label(twisted.eigenvalues))
      for (double value : values)
        sum += value;
    check(std::abs(sum - signed_trace) < 1e-12 * std::abs(signed_trace),
          "twisted one-tensor ring: levels sum to the signed trace", std::abs(sum - signed_trace));
    auto const one = read_sectors(coarse, 1);
    check(one.t0[0] > 0.0 && one.t0[1] > one.t0[0], "the twisted charge-0 sector lies below the periodic vacuum",
          one.t0[0]);

    double worst = 0.0, residual = 0.0;
    for (int blocks : {2, 3})
      for (auto const& [q, twist] :
           std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {2, false}, {0, true}, {1, true}})
      {
        auto const dense = reference::ring_levels_reference(coarse, blocks, q, twist);
        auto const krylov =
            hotrg::block_ring_levels(coarse, blocks, group.qnum(q), twist ? group.twist_sign() : hotrg::charge_sign{},
                                     hotrg::ring_options{.count = 2});
        residual = std::max(residual, krylov.max_residual().value_or(1.0));
        // A level whose translation eigenvalue is not real is an exactly degenerate pair: every
        // level of the pi-twisted odd-charge sectors on a ring of two.  The solver starts from
        // one vector and returns such a pair once or twice, so the second level read is the
        // second dense level or the first one that differs from the leading.
        idx next = 1;
        while (next + 1 < dense.size() && std::abs(dense[next] - dense[0]) < 1e-9 * std::abs(dense[0]))
          ++next;
        worst = std::max(worst, std::abs(krylov.eigenvalues[0] - dense[0]) / std::abs(dense[0]));
        worst = std::max(
            worst, std::min(std::abs(krylov.eigenvalues[1] - dense[1]), std::abs(krylov.eigenvalues[1] - dense[next])) /
                       std::abs(dense[0]));
      }
    check(worst < 1e-9, "rings of 2 and 3 tensors: Arnoldi = dense reference, 5 sectors, 2 levels", worst);

    // At zero ring momentum no level is doubled, so the comparison is level by level.
    double worst_zero = 0.0;
    for (int blocks : {2, 3})
      for (auto const& [q, twist] : std::vector<std::pair<int, bool>>{{0, false}, {1, false}, {2, false}, {0, true}})
      {
        auto const dense = reference::ring_levels_reference(coarse, blocks, q, twist, true);
        auto const krylov =
            hotrg::block_ring_levels(coarse, blocks, group.qnum(q), twist ? group.twist_sign() : hotrg::charge_sign{},
                                     hotrg::ring_options{.count = 3, .momentum = hotrg::ring_momentum::zero});
        residual = std::max(residual, krylov.max_residual().value_or(1.0));
        for (idx level = 0; level < 3; ++level)
          worst_zero = std::max(worst_zero, std::abs(krylov.eigenvalues[level] - dense[level]) / std::abs(dense[0]));
      }
    check(worst_zero < 1e-9, "the same at zero ring momentum: 4 sectors, 3 levels, each once", worst_zero);
    check(residual < 1e-10, "Arnoldi residuals", residual);

    // The zero finder on f(x) = (x - 0.33)(x + 2), a parabola: the quadratic estimate is exact.
    std::vector<double> x, f;
    for (int i = 0; i <= 10; ++i)
    {
      x.push_back(0.1 * i);
      f.push_back((x.back() - 0.33) * (x.back() + 2.0));
    }
    auto const root = zero_of(x, f);
    check(root.changes == 1 && std::abs(root.quadratic - 0.33) < 1e-13 && std::abs(root.linear - 0.33) < 2e-3,
          "zero finder: one sign change, exact on a parabola", std::abs(root.quadratic - 0.33));
  }

  {
    std::vector<double> const grid{1, 2, 3};
    auto const sampled = zero_of(grid, std::vector<double>{2, 1, 0});
    check(sampled.changes == 1 && sampled.linear == 3 && sampled.quadratic == 3 &&
              between(grid, std::vector<double>{4, 5, 6}, sampled.below, sampled.linear) == 6,
          "crossing at the last grid temperature", sampled.linear);
    double const x = scaling_dimension(1.0, uni20::numeric_limits<double>::denorm_min(), 1);
    check(std::abs(x - 1074.0 * std::log(2.0) / (2.0 * uni20::pi<double>)) < 3e-14,
          "finite scaling dimension when the eigenvalue ratio overflows", x);
  }
  checks.finish({{"failed", std::to_string(failures)}});
  return failures == 0 ? 0 : 1;
}

} // namespace uni20::examples::xy_hotrg
