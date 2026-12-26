// ising_trg_checks.cpp -- what `ising_trg_example --check` verifies, in fp64.
//
//   A  the step against its DEFINITION, on a small tensor with unequal leg dimensions and no
//      symmetry: both cuts, the truncation, the plaquette term by term, and the 2 x 2 torus
//      before and after an untruncated step -- the test that tells the bonds of the plaquette
//      apart, which a reflection-symmetric tensor such as the Ising vertex cannot; and the same
//      torus for one step of two different tensors, the A and B sites of a chessboard; and two
//      steps rotated back against the upright tori they stand for
//   B  untruncated flows against partition functions summed over spin configurations
//   C  Onsager's free energy
//   D  every contraction of a step reaches GEMM (in a build with dispatch diagnostics)
//   E  the coarse tensor's transfer matrix against the exactly solved Ising strip
//   F  the same reading along a truncated flow, at every even step
//   G  inputs at the edge
//   H  with --execution=cuda: the step on CUDA tensors against the host, both cuts, the
//      plaquette entry by entry, one step, one step of two different tensors on the chessboard
//      2 x 2 torus, rotate_back, and flows.  Coarse tensors are not compared entry by entry after
//      a decomposition: two SVD codes may return a singular vector with either sign, which
//      changes the tensor but nothing read from it.
//
// The definitions are dense_trg_reference.hpp.  tests/models/test_dense_trg.cpp runs A, B, E
// and G, and the dispatch of the plaquette's contractions, at every configured precision.
#include "clock_model.hpp"
#include "dense_trg_reference.hpp"
#include "ising_strip_reference.hpp"
#include "ising_trg_output.hpp"
#include "potts_model.hpp"

#include <uni20/linalg/dispatch_diagnostics.hpp>

#include <cmath>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::ising_trg
{
namespace
{
namespace p = presentation;
namespace trg = dense_trg;
namespace reference = dense_trg::reference;
namespace strips = dense_hotrg::reference;
using p::data_column;
using trg::diagonal;
using trg::idx;
using trg::no_truncation;

using tensor4 = trg::tensor4<double>;
using split_result = trg::split_result<double>;
using flow_record = trg::flow_record<double>;

double critical_ising() { return clock_model::critical_coupling<double>(2, native_precision<double>()); }
double null_space() { return trg::null_space_cutoff<double>(native_precision<double>()); }
tensor4 generic(std::uint64_t seed)
{
  return reference::generic_tensor<double>(2, 3, 3, 2, seed, native_precision<double>());
}

// Two tensors that fit as the A and B sites of a chessboard, the four bonds of four dimensions.
std::pair<tensor4, tensor4> chessboard_pair()
{
  return {reference::generic_tensor<double>(2, 3, 4, 5, 20240917, native_precision<double>()),
          reference::generic_tensor<double>(5, 4, 3, 2, 20240918, native_precision<double>())};
}

strips::strip const* exact_strip(int sites, double over_tc)
{
  for (auto const& candidate : strips::strips)
    if (candidate.sites == sites && static_cast<double>(candidate.numerator) / candidate.denominator == over_tc)
      return &candidate;
  return nullptr;
}

// How well X_i can be resolved at all.  The transfer matrix holds lambda_i / lambda_0 =
// exp(-2 pi X_i), and an eigensolver returns every eigenvalue with an absolute error of order
// eps lambda_0, so the relative error of lambda_i -- and with it the error of X_i -- grows as
// exp(+2 pi X_i).  A reading is correct when it sits inside this, not inside a fixed epsilon.
// The transfer matrix of a TRG tensor is not symmetric and its untruncated flow drops a null
// space, so the allowance is wider than the HOTRG example's.
double resolution_of(double x)
{
  constexpr double eps = std::numeric_limits<double>::epsilon();
  return std::max(1e-11, 5000.0 * eps * std::exp(2.0 * std::numbers::pi * x) / (2.0 * std::numbers::pi));
}

// Compares `count` levels and returns the largest deviation as a fraction of what is resolvable.
double worst_relative_to_resolution(std::vector<double> const& X, std::span<std::string_view const> expected,
                                    std::size_t count, double* worst_absolute = nullptr)
{
  double worst = 0.0, absolute = 0.0;
  for (std::size_t i = 0; i < count; ++i)
  {
    double const gap = std::abs(X[i] - parse_real<double>(expected[i]));
    absolute = std::max(absolute, gap);
    worst = std::max(worst, gap / resolution_of(parse_real<double>(expected[i])));
  }
  if (worst_absolute) *worst_absolute = absolute;
  return worst;
}

// The largest difference relative to the largest entry of `a`; infinite if any entry of either is not
// finite, so that an unwritten or corrupted entry cannot pass.
template <class A, class B> [[maybe_unused]] double relative_difference(A const& a, B const& b)
{
  double worst = 0.0, scale = 0.0;
  auto other = b.storage().begin();
  for (auto const& value : a.storage())
  {
    double const x = static_cast<double>(value), y = static_cast<double>(*other);
    if (!std::isfinite(x) || !std::isfinite(y)) return HUGE_VAL;
    scale = std::max(scale, std::abs(x));
    worst = std::max(worst, std::abs(x - y));
    ++other;
  }
  return worst / scale;
}

// The largest difference between two lists; infinite if their lengths differ or an entry is not finite.
[[maybe_unused]] double largest_difference(std::vector<double> const& a, std::vector<double> const& b)
{
  if (a.size() != b.size()) return HUGE_VAL;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
  {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return HUGE_VAL;
    worst = std::max(worst, std::abs(a[i] - b[i]));
  }
  return worst;
}

// The backends one step dispatched to, and how many of its contractions missed GEMM.
struct dispatch_tally
{
    std::vector<std::pair<std::pair<std::string, std::string>, int>> calls;
    int contractions = 0, outside_gemm = 0;
};

template <class Tensor4> dispatch_tally backends_of_one_step(Tensor4 const& t, std::size_t D)
{
  std::vector<std::pair<std::string, std::string>> walks;
  {
    linalg::dispatch_diagnostics::scoped_sink const watch([&walks](linalg::dispatch_diagnostics::event const& e) {
      auto const selected = e.selected_backend();
      walks.emplace_back(e.operation, selected ? std::string(*selected) : std::string("NONE"));
    });
    static_cast<void>(trg::step(t, D));
  }
  dispatch_tally tally;
  for (auto const& walk : walks)
  {
    auto found =
        std::find_if(tally.calls.begin(), tally.calls.end(), [&](auto const& entry) { return entry.first == walk; });
    if (found == tally.calls.end())
      tally.calls.emplace_back(walk, 1);
    else
      ++found->second;
    if (walk.first != "contract") continue;
    ++tally.contractions;
    if (walk.second.find("gemm") == std::string::npos) ++tally.outside_gemm;
  }
  return tally;
}
} // namespace

int run_checks(options const& o, outputs& out)
{
  int failures = 0;
  auto checks = p::make_data_table("Ising TRG reference checks", data_column<std::string>("check"),
                                   data_column<bool>("passed"), data_column<double>("value").scientific(3));
  out.session.attach(checks, "checks");
  auto check = [&](bool ok, std::string const& what, double value) {
    checks.append(what, ok, value);
    if (!ok) ++failures;
  };
  auto dispatch = p::make_data_table("Backends of one step", data_column<std::string>("tensors"),
                                     data_column<std::string>("operation"), data_column<std::string>("backend"),
                                     data_column<int>("calls"));
  auto record_dispatch = [&](std::string const& where, dispatch_tally const& tally) {
    for (auto const& [walk, count] : tally.calls)
      dispatch.append(where, walk.first, walk.second, count);
  };

  // A  the step against its definition.
  {
    tensor4 const t = generic(20240917);
    split_result const main = trg::split(t, diagonal::main, no_truncation),
                       anti = trg::split(t, diagonal::anti, no_truncation);
    auto const whole_main = reference::cut_against_the_tensor(t, main.upper, main.lower, diagonal::main),
               whole_anti = reference::cut_against_the_tensor(t, anti.upper, anti.lower, diagonal::anti);
    check(main.S.size() == 6 && anti.S.size() == 6 && whole_main.largest < 1e-13 && whole_anti.largest < 1e-13,
          "A: untruncated cuts multiply back to the tensor", std::max(whole_main.largest, whole_anti.largest));
    check(main.gap == 1.0 && main.discarded == 0.0, "A: an untruncated cut discards nothing, gap 1", main.discarded);

    // A truncated cut keeps the leading singular triplets, so the squared error is the discarded weight.
    for (diagonal along : {diagonal::main, diagonal::anti})
    {
      split_result const cut = trg::split(t, along, 3);
      split_result const& whole = along == diagonal::main ? main : anti;
      auto const error = reference::cut_against_the_tensor(t, cut.upper, cut.lower, along);
      double kept = 0.0, all = 0.0;
      for (std::size_t i = 0; i < whole.S.size(); ++i)
      {
        all += whole.S[i] * whole.S[i];
        if (i < 3) kept += whole.S[i] * whole.S[i];
      }
      bool const leading =
          cut.S.size() == 3 && cut.S[0] == whole.S[0] && cut.S[1] == whole.S[1] && cut.S[2] == whole.S[2];
      double const expected_gap = (whole.S[2] - whole.S[3]) / whole.S[2];
      double const off =
          std::max({std::abs(cut.discarded - (1.0 - kept / all)), std::abs(error.squared / error.total - cut.discarded),
                    std::abs(cut.gap - expected_gap)});
      check(leading && off < 1e-13,
            std::string("A: the ") + (along == diagonal::main ? "main" : "anti") +
                " cut at bond 3 keeps the leading values",
            off);
    }

    tensor4 const coarse = trg::glue(main.upper, main.lower, anti.upper, anti.lower);
    double worst = 0.0, largest = 0.0;
    for (idx up = 0; up < coarse.extent(0); ++up)
      for (idx left = 0; left < coarse.extent(1); ++left)
        for (idx right = 0; right < coarse.extent(2); ++right)
          for (idx down = 0; down < coarse.extent(3); ++down)
          {
            double const direct =
                reference::plaquette_entry(main.upper, main.lower, anti.upper, anti.lower, up, left, right, down);
            worst = std::max(worst, std::abs(coarse[up, left, right, down] - direct));
            largest = std::max(largest, std::abs(direct));
          }
    check(worst < 1e-13 * std::max(1.0, largest), "A: three matrix products = plaquette term by term", worst);

    // An untruncated step only regroups the network, so it leaves every closed contraction as it was.
    double const before = reference::torus_2x2(t), after = reference::torus_of_two(coarse);
    check(std::abs(after - before) < 1e-12 * std::abs(before), "A: untruncated step keeps the 2 x 2 torus",
          std::abs(after - before) / std::abs(before));

    // The same step through `step`, which divides the coarse tensor by its largest modulus.
    auto const whole = trg::step(t, no_truncation);
    double normalized = 0.0;
    for (idx up = 0; up < coarse.extent(0); ++up)
      for (idx left = 0; left < coarse.extent(1); ++left)
        for (idx right = 0; right < coarse.extent(2); ++right)
          for (idx down = 0; down < coarse.extent(3); ++down)
            normalized = std::max(
                normalized, std::abs(whole.T[up, left, right, down] * whole.norm - coarse[up, left, right, down]));
    check(normalized < 1e-13 * std::max(1.0, largest) && std::abs(trg::largest_modulus(whole.T) - 1.0) < 1e-15,
          "A: step = cuts and plaquette over the largest modulus", normalized);

    // Two different tensors as the A and B sites, the four bonds of four dimensions.
    auto const [a, b] = chessboard_pair();
    auto const two = trg::step(a, b, no_truncation);
    double const chessboard = reference::torus_2x2(a, b),
                 coarsened = reference::torus_of_two(two.T) * two.norm * two.norm;
    check(std::abs(coarsened - chessboard) < 1e-12 * std::abs(chessboard),
          "A: step of two tensors keeps the chessboard 2 x 2 torus",
          std::abs(coarsened - chessboard) / std::abs(chessboard));

    // Two steps turn the frame by a quarter turn; rotated back, the tensor stands for 2 x 2 upright sites.
    tensor4 const small = reference::generic_tensor<double>(2, 2, 2, 2, 20240917, native_precision<double>());
    auto const first = trg::step(small, no_truncation);
    auto const second = trg::step(first.T, no_truncation);
    tensor4 const upright = trg::rotate_back(second.T);
    double const pair = first.norm * first.norm * second.norm, scale = pair * pair;
    double const tall = reference::torus(small, 2, 4), wide = reference::torus(small, 4, 2);
    double const off = std::max(std::abs(reference::torus(upright, 1, 2) * scale - tall) / std::abs(tall),
                                std::abs(reference::torus(upright, 2, 1) * scale - wide) / std::abs(wide));
    check(off < 1e-12, "A: a round rotated back is upright", off);
  }

  // B  untruncated flows against partition functions summed over spin configurations.
  {
    struct row
    {
        char const* name;
        trg::scaled_tensor<double> vertex;
        std::vector<double> weight;
        double K;
        int steps;
    };
    auto const clock = [](char const* name, int q, double K, int steps) {
      return row{name, clock_model::charge_vertex(q, K), reference::clock_boltzmann_weights(q, K), K, steps};
    };
    auto const potts = [](char const* name, int q, double K, int steps) {
      return row{name, potts_model::charge_vertex(q, K), reference::potts_boltzmann_weights(q, K), K, steps};
    };
    for (row const& r : {clock("Ising, K 0.30", 2, 0.30, 4), clock("Ising at K_c", 2, critical_ising(), 4),
                         clock("3-state clock, K 0.55", 3, 0.55, 2), potts("3-state Potts, K 0.9", 3, 0.9, 2),
                         clock("4-state clock, K 0.7", 4, 0.7, 2)})
    {
      flow_record const record =
          trg::flow(r.vertex, no_truncation, r.steps, nullptr, trg::split_method::svd, null_space());
      double const one_site = reference::enumerated_lnz_per_site(r.weight, r.K, 1);
      double worst = std::abs(record.unit_lnz - one_site) / one_site;
      for (int k = 1; k <= r.steps; ++k)
      {
        if (k % 2 == 1 && k != 1) continue; // an odd step's torus is turned; only the two-site one is enumerated
        double const exact = k == 1 ? reference::enumerated_lnz_per_site_of_two(r.weight, r.K)
                                    : reference::enumerated_lnz_per_site(r.weight, r.K, 1 << (k / 2));
        worst = std::max(worst, std::abs(record.lnz[static_cast<std::size_t>(k - 1)] - exact) / exact);
      }
      check(worst < 1e-13, std::string("B: ") + r.name + ": ln Z = enumerated tori", worst);
    }
  }

  // C  Onsager's free energy, bond 16, 2^24 sites.  What is left is the truncation: about 9e-7
  //    away from the critical point and 5e-6 at it.
  for (auto const& [K, bound] : {std::pair{0.40, 2e-6}, std::pair{critical_ising(), 1e-5}})
  {
    flow_record const record = trg::flow(clock_model::charge_vertex(2, K), 16, 24);
    double const exact = trg::onsager_lnz(K), error = std::abs(record.lnz.back() - exact) / exact;
    check(error < bound, std::string("C: Onsager's free energy at bond 16, ") + (K == 0.40 ? "K 0.40" : "K_c"), error);
  }

  // D  where the contractions of one step run.  A build without dispatch diagnostics has no
  //    event to read, so the check and the table need them.
  if constexpr (UNI20_ENABLE_DISPATCH_DIAGNOSTICS)
  {
    flow_record const plateau = trg::flow(clock_model::charge_vertex(2, critical_ising()), 12, 8);
    auto const tally = backends_of_one_step(plateau.T0, 12);
    record_dispatch("host", tally);
    check(tally.contractions == 3 && tally.outside_gemm == 0, "D: all 3 contractions of a step reach GEMM",
          tally.contractions);
  }

  // E  After 2n steps a coarse tensor spans 2^n rows and 2^n columns of the original lattice,
  //    so joining its two horizontal legs gives V^(2^n) for a periodic strip of 2^n sites.  Run
  //    with no truncation, its scaling dimensions must be the exactly solved strip's.
  for (int steps : {2, 4})
    for (double over_tc : {1.0, 1.2})
    {
      int const sites = 1 << (steps / 2);
      std::string const where = "E: " + std::to_string(sites) + " sites, T/Tc " + (over_tc == 1.0 ? "1" : "1.2");
      auto const* expected = exact_strip(sites, over_tc);
      if (!expected)
      {
        check(false, where + ": a tabulated strip exists", 0.0);
        continue;
      }
      flow_record const record = trg::flow(clock_model::charge_vertex(2, critical_ising() / over_tc), no_truncation,
                                           steps, nullptr, trg::split_method::svd, null_space());
      auto const spectrum = trg::ring_levels(record.T0);
      auto const X = trg::scaling_dimensions(spectrum.eigenvalues);
      std::size_t const compared = std::min(X.size(), expected->scaling_dimensions.size());
      double const relative = worst_relative_to_resolution(X, expected->scaling_dimensions, compared);
      check(spectrum.imaginary < 1e-12, where + ": real spectrum", spectrum.imaginary);
      check(compared == expected->scaling_dimensions.size() && relative < 1.0, where + ": level error over resolution",
            relative);
    }

  // F  This is how the method is used: keep the bond fixed and read the strip at every even
  //    step.  While the bond is wide enough the reading is still exact; past that the
  //    truncation shows.  Only the lowest few levels are compared: a bond of D carries D
  //    levels, against the strip's 2^n.
  auto readings = p::make_data_table(
      "Strip readings at bond 16", data_column<std::string>("t_over_tc"), data_column<int>("width"),
      data_column<double>("x1").fixed(6), data_column<double>("exact_x1").fixed(6), data_column<double>("x2").fixed(6),
      data_column<double>("exact_x2").fixed(6), data_column<double>("max_error").scientific(1));
  for (double over_tc : {1.0, 1.2})
  {
    constexpr std::size_t lowest_levels = 4;
    double exact_while_wide = 0.0, last_first = 0.0, first_at_16 = 0.0, second_at_16 = 0.0;
    int last_sites = 0;
    static_cast<void>(trg::flow(
        clock_model::charge_vertex(2, critical_ising() / over_tc), 16, 12,
        [&](flow_record const& record, tensor4 const& t) {
          int const k = record.log2_sites.back();
          if (k % 2 != 0) return;
          int const sites = 1 << (k / 2);
          auto const X = trg::scaling_dimensions(trg::ring_levels(t).eigenvalues);
          auto const* expected = exact_strip(sites, over_tc);
          if (X.size() < lowest_levels || !expected) return;
          double absolute = 0.0;
          worst_relative_to_resolution(X, expected->scaling_dimensions, lowest_levels, &absolute);
          readings.append(over_tc == 1.0 ? "1" : "1.2", sites, X[1],
                          parse_real<double>(expected->scaling_dimensions[1]), X[2],
                          parse_real<double>(expected->scaling_dimensions[2]), absolute);
          if (sites <= 4) exact_while_wide = std::max(exact_while_wide, absolute); // a bond of 16 holds 4 sites
          if (sites == 16)
          {
            first_at_16 = X[1];
            second_at_16 = X[2];
          }
          last_first = X[1];
          last_sites = sites;
        },
        trg::split_method::svd, null_space()));
    std::string const where = over_tc == 1.0 ? "F: T/Tc 1" : "F: T/Tc 1.2";
    check(exact_while_wide < 1e-8, where + ": exact strip while the bond is wide enough", exact_while_wide);
    if (over_tc == 1.0)
      check(std::abs(first_at_16 - 0.125) < 0.005 && std::abs(second_at_16 - 1.0) < 0.08,
            where + ": 16 sites near X_sigma = 1/8, X_eps = 1", first_at_16);
    else
      check(last_first > 1.0 && last_sites >= 32, where + ": X_1 grows with the width", last_first);
  }

  // G  inputs at the edge.
  {
    // A tensor that is zero unless both horizontal legs are in their first state: as a matrix
    // between its two pairs it has rank two at most, so a cut that keeps four values falls inside
    // its null space.
    tensor4 const filled = generic(2468);
    tensor4 t(2, 3, 3, 2);
    for (idx up = 0; up < 2; ++up)
      for (idx down = 0; down < 2; ++down)
        t[up, 0, 0, down] = std::abs(filled[up, 0, 0, down]) + 0.1;
    split_result const cut = trg::split(t, diagonal::main, 4);
    check(cut.S.size() == 4 && std::isfinite(cut.gap) && cut.gap >= 0.0 && cut.gap <= 1.0,
          "G: a cut inside the null space reports a finite gap", cut.gap);

    auto const record = trg::flow(clock_model::charge_vertex(2, 0.4), 1, 256);
    check(record.log2_sites.back() == 256 && std::isfinite(record.lnz.back()),
          "G: 256 steps keep log2(sites) without overflow", record.lnz.back());
  }

#if UNI20_EXAMPLE_DENSE_HOTRG_DEVICE
  // H  the step on CUDA tensors against the host.
  if (o.execution == "cuda")
  {
    using trg::device_place;
    tensor4 const t = generic(20240917);
    auto const t_device = device_place{}.upload(t);

    // Both cuts: the pieces of a CUDA tensor multiply back to it, and its singular values are the host's.
    for (diagonal along : {diagonal::main, diagonal::anti})
    {
      std::string const name = along == diagonal::main ? "main" : "anti";
      split_result const expected = trg::split(t, along, no_truncation);
      auto const got = trg::split(t_device, along, no_truncation);
      auto const error = reference::cut_against_the_tensor(t, to_host(got.upper), to_host(got.lower), along);
      double const spectrum = largest_difference(expected.S, got.S) / expected.S.front();
      check(error.largest < 1e-13 && spectrum < 1e-13, "H: " + name + " cut of a CUDA tensor multiplies back",
            std::max(error.largest, spectrum));

      split_result const kept = trg::split(t, along, 3);
      auto const kept_device = trg::split(t_device, along, 3);
      double const weight = std::abs(kept.discarded - kept_device.discarded),
                   gap = std::abs(kept.gap - kept_device.gap);
      check(kept_device.S.size() == 3 && weight < 1e-13 && gap < 1e-12,
            "H: truncated " + name + " cut: CUDA discards what the host does", std::max(weight, gap));
    }

    // The plaquette of the same four pieces, in both places.
    split_result const main = trg::split(t, diagonal::main, no_truncation),
                       anti = trg::split(t, diagonal::anti, no_truncation);
    {
      device_place const device{};
      auto const on_device = trg::glue(device.upload(main.upper), device.upload(main.lower), device.upload(anti.upper),
                                       device.upload(anti.lower));
      double const off =
          relative_difference(trg::glue(main.upper, main.lower, anti.upper, anti.lower), to_host(on_device));
      check(off < 1e-13, "H: plaquette on CUDA tensors = host", off);
    }

    // One untruncated step: the two coarse tensors close into the partition function of the 2 x 2 torus.
    {
      auto const whole = trg::step(t_device, no_truncation);
      double const before = reference::torus_2x2(t),
                   after = reference::torus_of_two(to_host(whole.T)) * whole.norm * whole.norm;
      check(std::abs(after - before) < 1e-12 * std::abs(before), "H: untruncated CUDA step keeps the 2 x 2 torus",
            std::abs(after - before) / std::abs(before));
    }
    {
      auto const [a, b] = chessboard_pair();
      auto const whole = trg::step(device_place{}.upload(a), device_place{}.upload(b), no_truncation);
      double const before = reference::torus_2x2(a, b),
                   after = reference::torus_of_two(to_host(whole.T)) * whole.norm * whole.norm;
      check(std::abs(after - before) < 1e-12 * std::abs(before),
            "H: CUDA step of two tensors keeps the chessboard 2 x 2 torus",
            std::abs(after - before) / std::abs(before));
    }
    {
      double const off = relative_difference(trg::rotate_back(t), to_host(trg::rotate_back(t_device)));
      check(off == 0.0, "H: rotate_back of a CUDA tensor = host", off);
    }

    double const K = critical_ising();
    for (std::size_t D : {std::size_t{4}, std::size_t{8}})
    {
      flow_record const expected = trg::flow(clock_model::charge_vertex(2, K), D, 12);
      flow_record const got = trg::flow<device_place>(clock_model::charge_vertex(2, K), D, 12);
      double const lnz = largest_difference(expected.lnz, got.lnz);
      double const cut = largest_difference(expected.discarded, got.discarded);
      auto const X = trg::scaling_dimensions(trg::ring_levels(expected.T0).eigenvalues),
                 Y = trg::scaling_dimensions(trg::ring_levels(got.T0).eigenvalues);
      double const levels =
          X.size() > 2 && Y.size() > 2 ? std::max(std::abs(X[1] - Y[1]), std::abs(X[2] - Y[2])) : HUGE_VAL;
      check(expected.bond_y == got.bond_y && lnz < 1e-11 && cut < 1e-9 && levels < 1e-8,
            "H: bond " + std::to_string(D) + ", 12 steps: CUDA flow = host flow", lnz);
    }
    {
      // An untruncated flow on the device against the 4 x 4 torus summed over spin configurations.
      flow_record const got = trg::flow<device_place>(clock_model::charge_vertex(2, 0.30), no_truncation, 4, nullptr,
                                                      trg::split_method::svd, null_space());
      double const exact = reference::enumerated_lnz_per_site(reference::clock_boltzmann_weights(2, 0.30), 0.30, 4),
                   gap = std::abs(got.lnz.back() - exact) / exact;
      check(got.bond_y.back() == 16 && gap < 1e-13, "H: untruncated CUDA flow = enumerated 4 x 4 torus", gap);
    }
    if constexpr (UNI20_ENABLE_DISPATCH_DIAGNOSTICS)
    {
      // Where one step on the device runs: the SVDs, the scalings by the square roots and the plaquette.
      flow_record const plateau = trg::flow(clock_model::charge_vertex(2, K), 12, 8);
      auto const tally = backends_of_one_step(device_place{}.upload(plateau.T0), 12);
      record_dispatch("cuda", tally);
      check(tally.contractions == 3 && tally.outside_gemm == 0, "H: all 3 contractions of a CUDA step reach GEMM",
            tally.contractions);
    }
    {
      // The observer of a CUDA flow sees the same record as on the host: T0 is the tensor it is given.
      bool consistent = true;
      int observed = 0;
      static_cast<void>(
          trg::flow<device_place>(clock_model::charge_vertex(2, K), 4, 3, [&](auto const& r, auto const& u) {
            consistent = consistent && &r.T0 == &u;
            ++observed;
          }));
      check(consistent && observed == 3, "H: CUDA flow observer reads the latest tensor", observed);
    }
  }
#else
  static_cast<void>(o); // validate() has refused --execution=cuda in this build
#endif

  checks.finish({{"failed", std::to_string(failures)}});
  out.additional(readings, "strip_readings");
  readings.finish();
  out.additional(dispatch, "dispatch");
  dispatch.finish();
  return failures == 0 ? 0 : 1;
}
} // namespace uni20::examples::ising_trg
