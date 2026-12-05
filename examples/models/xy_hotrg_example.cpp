// xy_hotrg_example.cpp -- HOTRG of the two-dimensional XY model on U(1) block tensors.
//
// Without arguments it runs one flow near the transition and prints, round by round, the kept
// bond dimensions, the discarded weights, ln Z per site and two scaling dimensions read from the
// coarse tensor's transfer matrix.
//
//   xy_hotrg_example [--window=M] [--bond=D] [--temperature=T] [--rounds=n]
//                    [--rule=pairs|global] [--max-charge=Q] [--counts=FILE]
//                    [--levels=k] [--block-rings=2,3] [--krylov-dimension=N] [--record=FILE]
//                    [--write-counts=FILE]
//   xy_hotrg_example --locate [--t-ref=T] [--t-min=T] [--t-max=T] [--t-step=dT] [--rings=1,2,3]
//                    [--precision=fp32|fp64|fp128] ...
//   xy_hotrg_example --check
//
// The vertex carries charges -M .. M (the Fourier window of exp(beta cos(theta))); the coarse
// bonds carry whatever charges the cut keeps.  The cut is one of
//
//   --rule=pairs     the leading D Gram eigenvalues with +q and -q taken together (default),
//   --rule=global    the leading D Gram eigenvalues whatever their charge,
//   --counts=FILE    explicit D_q: one line per move, "q:count q:count ...", moves in the order
//                    y, x, y, x, ...; moves beyond the file fall back to --rule,
//
// each restricted to |q| <= Q when --max-charge is given.
//
// --block-rings adds to the record the leading levels of the rings of two or three coarse tensors,
// read in one charge sector by Uni20's restarted Arnoldi solver; --krylov-dimension sets its basis.
// Those levels are the ones of zero ring momentum, except in the pi-twisted charge-1 sector, which
// has none.
//
// --locate finds the Berezinskii-Kosterlitz-Thouless temperature by level spectroscopy (Ueda and
// Oshikawa, Phys. Rev. B 104, 165132).  On a ring of m coarse tensors, circumference C = m L, with
// X = (m / 2 pi) ln(lam_0 / lam) against the periodic charge-0 vacuum,
//
//   W    the lowest periodic charge-2 level,
//   V    the lower of the two leading levels of the pi-twisted charge-0 sector,
//
// carry the same leading logarithmic correction on the transition line, so the zero of W - V in
// T is the estimate T*(C).  The D_q of every move are chosen once, at --t-ref, and reused at every
// temperature of the grid, which makes each level a smooth function of T.  --precision selects the
// element type of the whole calculation among those uni20::block_svd has a provider for; fp128
// needs a build with MPLAPACK.  With --counts the D_q are read from a file, so that runs in
// different precisions share one map.
//
// With --check it verifies the engine instead and exits non-zero on any failure:
//
//   A  the vertex, the Gram and the update against dense reference loops over the definition
//   B  the cut rules
//   C  the rings: the twist, and two and three tensors by Arnoldi against dense reference sectors,
//      with and without the projection on zero ring momentum; the record of a flow whose rings
//      have levels without a scaling dimension

#include "u1_hotrg.hpp"
#include "u1_hotrg_reference.hpp"

#include <uni20/core/scalar_precision.hpp>
#include <uni20/core/types.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace hotrg = uni20::examples::u1_hotrg;
namespace reference = uni20::examples::u1_hotrg::reference;
using hotrg::idx;

namespace
{

// The width after n rounds is 2^n and a ring of three has circumference 3 * 2^n.
constexpr int max_rounds = 60;

long long width_of(int log2_width) { return 1LL << log2_width; }

struct options
{
    int window = 2;
    idx bond = 9;
    double temperature = 0.893;
    int rounds = 4;
    hotrg::cut_kind kind = hotrg::cut_kind::conjugate_pairs;
    std::optional<int> max_charge = {};
    std::string counts = {};
    idx levels = 4;
    std::string record = {};
    std::string write_counts = {};
    std::vector<int> block_rings = {};
    bool locate = false;
    double t_ref = 0.893, t_min = 0.880, t_max = 0.906, t_step = 0.002;
    std::vector<int> rings = {1, 2, 3};
    idx krylov_dimension = hotrg::ring_options{}.krylov_dimension;
    std::string precision = "fp64";
    bool check = false;
    bool help = false;
};

template <class T> T number(std::string_view text, std::string_view what)
{
  T value{};
  auto const* end = text.data() + text.size();
  auto const result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("bad value for " + std::string(what) + ": " + std::string(text));
  return value;
}

std::vector<int> int_list(std::string_view text, std::string_view what)
{
  std::vector<int> out;
  while (!text.empty())
  {
    auto const comma = text.find(',');
    out.push_back(number<int>(text.substr(0, comma), what));
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  return out;
}

void usage()
{
  std::printf("%s", "Usage: xy_hotrg_example [options]\n"
                    "  --window=M          Fourier window of the vertex, charges -M .. M (default 2)\n"
                    "  --bond=D            Largest bond dimension (default 9)\n"
                    "  --temperature=T     Temperature of the flow (default 0.893)\n"
                    "  --rounds=n          Rounds; the represented width is 2^n (default 4)\n"
                    "  --rule=R            pairs|global (default pairs): keep +q and -q together, or not\n"
                    "  --max-charge=Q      Drop every sector with |q| > Q\n"
                    "  --counts=FILE       Explicit D_q, one line per move: q:count q:count ...\n"
                    "  --write-counts=FILE Write the D_q of every move in that format\n"
                    "  --levels=k          Levels printed per charge after the flow (default 4)\n"
                    "  --block-rings=2,3   Also read the rings of two and three tensors into the record\n"
                    "  --krylov-dimension=N  Arnoldi basis between restarts on those rings (default 8; 0 takes\n"
                    "                      the solver's default)\n"
                    "  --record=FILE       Write the cuts and the levels as JSON\n"
                    "  --locate            Level spectroscopy on a temperature grid, with\n"
                    "    --t-ref=T           temperature at which the D_q are chosen (default 0.893)\n"
                    "    --t-min=T --t-max=T --t-step=dT   the grid (default 0.880, 0.906, 0.002)\n"
                    "    --rings=1,2,3       ring sizes read, in coarse tensors (default 1,2,3)\n"
                    "    --precision=P       fp32|fp64|fp128 (default fp64); fp128 needs MPLAPACK\n"
                    "  --check             Verify the engine and exit non-zero on any failure\n"
                    "  -h, --help          Show this help\n");
}

options parse(int argc, char** argv)
{
  options o;
  for (int i = 1; i < argc; ++i)
  {
    std::string_view const arg = argv[i];
    auto value_of = [&](std::string_view name) -> std::optional<std::string_view> {
      if (arg.size() > name.size() && arg.starts_with(name) && arg[name.size()] == '=')
        return arg.substr(name.size() + 1);
      return std::nullopt;
    };
    if (arg == "--check")
      o.check = true;
    else if (arg == "--help" || arg == "-h")
      o.help = true;
    else if (arg == "--locate")
      o.locate = true;
    else if (auto v = value_of("--t-ref"))
      o.t_ref = number<double>(*v, "--t-ref");
    else if (auto v = value_of("--t-min"))
      o.t_min = number<double>(*v, "--t-min");
    else if (auto v = value_of("--t-max"))
      o.t_max = number<double>(*v, "--t-max");
    else if (auto v = value_of("--t-step"))
      o.t_step = number<double>(*v, "--t-step");
    else if (auto v = value_of("--rings"))
      o.rings = int_list(*v, "--rings");
    else if (auto v = value_of("--krylov-dimension"))
      o.krylov_dimension = number<idx>(*v, "--krylov-dimension");
    else if (auto v = value_of("--block-rings"))
      o.block_rings = int_list(*v, "--block-rings");
    else if (auto v = value_of("--write-counts"))
      o.write_counts = std::string(*v);
    else if (auto v = value_of("--precision"))
      o.precision = std::string(*v);
    else if (auto v = value_of("--window"))
      o.window = number<int>(*v, "--window");
    else if (auto v = value_of("--bond"))
      o.bond = number<idx>(*v, "--bond");
    else if (auto v = value_of("--temperature"))
      o.temperature = number<double>(*v, "--temperature");
    else if (auto v = value_of("--rounds"))
      o.rounds = number<int>(*v, "--rounds");
    else if (auto v = value_of("--max-charge"))
      o.max_charge = number<int>(*v, "--max-charge");
    else if (auto v = value_of("--levels"))
      o.levels = number<idx>(*v, "--levels");
    else if (auto v = value_of("--counts"))
      o.counts = std::string(*v);
    else if (auto v = value_of("--record"))
      o.record = std::string(*v);
    else if (auto v = value_of("--rule"))
    {
      if (*v == "pairs")
        o.kind = hotrg::cut_kind::conjugate_pairs;
      else if (*v == "global")
        o.kind = hotrg::cut_kind::global;
      else
        throw std::invalid_argument("--rule is pairs or global");
    }
    else
      throw std::invalid_argument("unknown option: " + std::string(arg));
  }
  if (o.window < 0 || o.bond == 0 || !(o.temperature > 0.0) || o.rounds < 0)
    throw std::invalid_argument("--window >= 0, --bond > 0, --temperature > 0 and --rounds >= 0 are required");
  if (o.rounds > max_rounds)
    throw std::invalid_argument("--rounds is at most " + std::to_string(max_rounds) +
                                ": the width 2^n and the circumference are kept in 64-bit integers");
  for (int m : o.block_rings)
    if (m != 2 && m != 3) throw std::invalid_argument("--block-rings takes 2 and 3");
  for (int m : o.rings)
    if (m < 1 || m > 3) throw std::invalid_argument("--rings takes 1, 2 and 3");
  auto repeated = [](std::vector<int> sizes) {
    std::sort(sizes.begin(), sizes.end());
    return std::adjacent_find(sizes.begin(), sizes.end()) != sizes.end();
  };
  if (repeated(o.block_rings) || repeated(o.rings))
    throw std::invalid_argument("--rings and --block-rings take each ring size once");
  if (o.locate && (!(o.t_step > 0.0) || !(o.t_max > o.t_min) || !(o.t_ref > 0.0) || !(o.t_min > 0.0)))
    throw std::invalid_argument("--locate needs 0 < --t-min < --t-max, --t-step > 0 and --t-ref > 0");
  return o;
}

// One line per move: "q:count q:count ...".
std::vector<std::map<int, idx>> read_counts(std::string const& path)
{
  std::ifstream in(path);
  if (!in) throw std::invalid_argument("cannot read the counts file " + path);
  std::vector<std::map<int, idx>> moves;
  for (std::string line; std::getline(in, line);)
  {
    std::istringstream words(line);
    std::map<int, idx> counts;
    for (std::string word; words >> word;)
    {
      auto const colon = word.find(':');
      if (colon == std::string::npos) throw std::invalid_argument("counts file: expected q:count, got " + word);
      std::string_view const view = word;
      std::string_view charge = view.substr(0, colon);
      if (!charge.empty() && charge.front() == '+') charge.remove_prefix(1);
      counts[number<int>(charge, "a charge")] = number<idx>(view.substr(colon + 1), "a count");
    }
    if (!counts.empty()) moves.push_back(std::move(counts));
  }
  return moves;
}

std::string counts_text(std::map<int, idx> const& counts)
{
  std::string out;
  for (auto const& [q, count] : counts)
    out += (out.empty() ? "" : " ") + std::string(q > 0 ? "+" : "") + std::to_string(q) + ":" + std::to_string(count);
  return out;
}

// The scaling dimensions the level spectroscopy reads on a ring of `blocks` tensors,
// X = (m / 2 pi) ln(lam_0 / lam) against the periodic charge-0 vacuum lam_0: one level of each
// periodic sector of charge 0, 1, 2, two of the pi-twisted charge-0 sector, one of the twisted
// charge-1 sector.  On two and three tensors the first four sectors are read at zero ring
// momentum, where these levels are and where no level is doubled; the twisted charge-1 sector
// has no such levels and is read whole.  The logarithm is taken in the element type and then
// rounded to double.
struct sector_levels
{
    std::vector<double> p0 = {}, p1 = {}, p2 = {}, t0 = {}, t1 = {};
    double residual = 0.0; // largest Arnoldi residual; 0 on the one-tensor ring
    idx applications = 0;  // ring applications spent
};

template <uni20::Real R>
sector_levels read_sectors(hotrg::site_tensor<R> const& t, int blocks,
                           idx krylov_dimension = hotrg::ring_options{}.krylov_dimension)
{
  sector_levels out;
  std::vector<R> p0, p1, p2, t0, t1;
  if (blocks == 1)
  {
    auto const periodic = hotrg::ring_levels(t), twisted = hotrg::ring_levels(t, true);
    auto top = [](hotrg::ring_result<R> const& ring, int q, idx count) {
      auto const found = ring.eigenvalues.find(q);
      std::vector<R> levels = found == ring.eigenvalues.end() ? std::vector<R>{} : found->second;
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
          t, blocks, q, twist,
          hotrg::ring_options{.count = count, .krylov_dimension = krylov_dimension, .momentum = momentum});
      out.residual = std::max(out.residual, static_cast<double>(spectrum.residual));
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
    std::vector<double> x;
    for (auto const& lam : levels)
    {
      bool const positive = !p0.empty() && p0[0] > R(0) && lam > R(0);
      x.push_back(positive ? blocks / (2.0 * std::numbers::pi) * static_cast<double>(uni20::math::log(p0[0] / lam))
                           : std::nan(""));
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

// A JSON number, or null where the value is not finite.  JSON has no NaN, and a level whose
// eigenvalue is not positive has no scaling dimension.
void json_number(std::FILE* out, double value)
{
  if (std::isfinite(value))
    std::fprintf(out, "%.17g", value);
  else
    std::fprintf(out, "null");
}

void write_record(std::string const& path, options const& o, hotrg::flow_record<double> const& record,
                  std::vector<hotrg::ring_result<double>> const& rings,
                  std::map<int, std::vector<sector_levels>> const& block_rings)
{
  std::FILE* out = std::fopen(path.c_str(), "w");
  if (out == nullptr) throw std::invalid_argument("cannot write the record " + path);
  auto cut = [&](char axis, hotrg::cut_record<double> const& c, bool last) {
    std::fprintf(out, "  {\"axis\": \"%c\", \"bond\": %zu, \"discarded\": ", axis, c.bond());
    json_number(out, c.discarded);
    std::fprintf(out, ", \"trace\": ");
    json_number(out, c.trace);
    std::fprintf(out, ", \"kept\": {");
    bool first = true;
    for (auto const& [q, count] : c.kept)
    {
      std::fprintf(out, "%s\"%d\": %zu", first ? "" : ", ", q, count);
      first = false;
    }
    std::fprintf(out, "}, \"spectrum\": {");
    first = true;
    for (auto const& [q, values] : c.spectrum)
    {
      std::fprintf(out, "%s\"%d\": [", first ? "" : ", ", q);
      for (idx i = 0; i < values.size(); ++i)
      {
        std::fprintf(out, "%s", i == 0 ? "" : ", ");
        json_number(out, values[i] / c.trace);
      }
      std::fprintf(out, "]");
      first = false;
    }
    std::fprintf(out, "}}%s\n", last ? "" : ",");
  };
  std::fprintf(out, "{\"window\": %d, \"bond\": %zu, \"temperature\": %.17g, \"rule\": \"%s\",\n", o.window, o.bond,
               o.temperature, o.kind == hotrg::cut_kind::global ? "global" : "pairs");
  std::fprintf(out, " \"unit_lnz\": ");
  json_number(out, record.unit_lnz);
  std::fprintf(out, ",\n \"moves\": [\n");
  for (idx r = 0; r < record.lnz.size(); ++r)
  {
    cut('y', record.cut_y[r], false);
    cut('x', record.cut_x[r], r + 1 == record.lnz.size());
  }
  std::fprintf(out, " ],\n \"rounds\": [\n");
  for (idx r = 0; r < record.lnz.size(); ++r)
  {
    std::fprintf(out, "  {\"L\": %lld, \"lnz\": ", width_of(record.log2_width[r]));
    json_number(out, record.lnz[r]);
    std::fprintf(out, ", \"ring\": {");
    bool first = true;
    for (auto const& [q, values] : rings[r].eigenvalues)
    {
      std::fprintf(out, "%s\"%d\": [", first ? "" : ", ", q);
      for (idx i = 0; i < values.size(); ++i)
      {
        std::fprintf(out, "%s", i == 0 ? "" : ", ");
        json_number(out, values[i]);
      }
      std::fprintf(out, "]");
      first = false;
    }
    std::fprintf(out, "}");
    if (!block_rings.empty())
    {
      std::fprintf(out, ", \"rings\": {");
      first = true;
      for (auto const& [m, levels] : block_rings)
      {
        auto list = [&](char const* name, std::vector<double> const& values, bool last) {
          std::fprintf(out, "\"%s\": [", name);
          for (idx i = 0; i < values.size(); ++i)
          {
            std::fprintf(out, "%s", i == 0 ? "" : ", ");
            json_number(out, values[i]);
          }
          std::fprintf(out, "]%s", last ? "" : ", ");
        };
        std::fprintf(out, "%s\"%d\": {", first ? "" : ", ", m);
        list("p0", levels[r].p0, false);
        list("p1", levels[r].p1, false);
        list("p2", levels[r].p2, false);
        list("t0", levels[r].t0, false);
        list("t1", levels[r].t1, false);
        std::fprintf(out, "\"residual\": ");
        json_number(out, levels[r].residual);
        std::fprintf(out, "}");
        first = false;
      }
      std::fprintf(out, "}");
    }
    std::fprintf(out, "}%s\n", r + 1 == record.lnz.size() ? "" : ",");
  }
  std::fprintf(out, " ]}\n");
  std::fclose(out);
}

int run(options const& o)
{
  hotrg::cut_schedule schedule;
  schedule.rule.kind = o.kind;
  schedule.rule.total = o.bond;
  schedule.rule.max_charge = o.max_charge;
  if (!o.counts.empty()) schedule.moves = read_counts(o.counts);

  auto t = hotrg::xy_vertex(1.0 / o.temperature, o.window);
  std::printf("XY model, T = %.6f, window M = %d, bond D = %zu, rule %s%s\n", o.temperature, o.window, o.bond,
              o.kind == hotrg::cut_kind::global ? "global" : "pairs",
              schedule.moves.empty() ? "" : " after the explicit counts");
  std::printf("%6s %4s %4s %11s %11s %19s %9s %9s %8s\n", "L", "Dy", "Dx", "disc y", "disc x", "ln Z / N", "X(q=0)",
              "X(q=1)", "seconds");
  std::vector<hotrg::ring_result<double>> rings;
  std::map<int, std::vector<sector_levels>> block_rings;
  double const two_pi = 2.0 * std::numbers::pi;
  auto const record = hotrg::flow(t, schedule, o.rounds, [&](auto const& rec, auto const& tensor) {
    rings.push_back(hotrg::ring_levels(tensor));
    for (int m : o.block_rings)
      block_rings[m].push_back(read_sectors(tensor, m, o.krylov_dimension));
    auto const& ring = rings.back().eigenvalues;
    double const top = ring.at(0).front();
    auto x_of = [&](int q, idx level) {
      auto const found = ring.find(q);
      if (found == ring.end() || found->second.size() <= level || !(found->second[level] > 0.0)) return std::nan("");
      return std::log(top / found->second[level]) / two_pi;
    };
    std::printf("%6lld %4zu %4zu %11.3e %11.3e %19.15f %9.5f %9.5f %8.2f\n", width_of(rec.log2_width.back()),
                rec.cut_y.back().bond(), rec.cut_x.back().bond(), rec.cut_y.back().discarded,
                rec.cut_x.back().discarded, rec.lnz.back(), x_of(0, 1), x_of(1, 0), rec.seconds.back());
    std::fflush(stdout);
  });
  if (o.rounds > 0)
  {
    std::printf("kept in the last round:  y  %s\n                         x  %s\n",
                counts_text(record.cut_y.back().kept).c_str(), counts_text(record.cut_x.back().kept).c_str());
    idx const r = rings.size() - 1;
    for (auto const& [q, values] : rings[r].eigenvalues)
    {
      if (q < 0 || q > 2) continue;
      std::printf("ring levels q = %d :", q);
      // The eigenvalues are in descending order; only the positive ones define a level.
      for (idx i = 0; i < std::min(o.levels, values.size()) && values[i] > 0.0; ++i)
        std::printf(" %.6f", std::log(rings[r].eigenvalues.at(0).front() / values[i]) / two_pi);
      std::printf("\n");
    }
  }
  if (!o.record.empty()) write_record(o.record, o, record, rings, block_rings);
  if (!o.write_counts.empty())
  {
    std::ofstream out(o.write_counts);
    if (!out) throw std::invalid_argument("cannot write the counts file " + o.write_counts);
    for (idx r = 0; r < record.lnz.size(); ++r)
      out << counts_text(record.cut_y[r].kept) << '\n' << counts_text(record.cut_x[r].kept) << '\n';
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// level spectroscopy
// ---------------------------------------------------------------------------------------------

// The zero of a function sampled on an ascending grid: by linear interpolation between the two
// bracketing points, and on the parabola through those two and the nearest third point.
struct zero
{
    int changes = 0; // sign changes on the grid; the first one is located
    idx below = 0;   // grid point just below the located zero
    double linear = std::nan(""), quadratic = std::nan("");
};

zero zero_of(std::vector<double> const& x, std::vector<double> const& f)
{
  zero out;
  for (idx i = 0; i + 1 < x.size(); ++i)
  {
    if (std::isnan(f[i]) || std::isnan(f[i + 1]) || (f[i] < 0.0) == (f[i + 1] < 0.0)) continue;
    if (out.changes++ == 0) out.below = i;
  }
  if (out.changes == 0) return out;
  idx const i = out.below;
  out.linear = x[i] + (x[i + 1] - x[i]) * f[i] / (f[i] - f[i + 1]);
  out.quadratic = out.linear;
  bool const lower_is_closer = std::abs(f[i]) < std::abs(f[i + 1]);
  std::optional<idx> third;
  if (lower_is_closer && i > 0)
    third = i - 1;
  else if (i + 2 < x.size())
    third = i + 2;
  else if (i > 0)
    third = i - 1;
  if (!third || std::isnan(f[*third])) return out;
  std::array<idx, 3> const k{i, i + 1, *third};
  auto parabola = [&](double at) {
    double sum = 0.0;
    for (idx a = 0; a < 3; ++a)
    {
      double term = f[k[a]];
      for (idx b = 0; b < 3; ++b)
        if (b != a) term *= (at - x[k[b]]) / (x[k[a]] - x[k[b]]);
      sum += term;
    }
    return sum;
  };
  double low = x[i], high = x[i + 1];
  for (int step = 0; step < 100; ++step)
  {
    double const middle = 0.5 * (low + high);
    ((parabola(middle) < 0.0) == (f[i] < 0.0) ? low : high) = middle;
  }
  out.quadratic = 0.5 * (low + high);
  return out;
}

// A sampled function at a point between two neighbouring grid points, by linear interpolation.
double between(std::vector<double> const& x, std::vector<double> const& f, idx below, double at)
{
  return f[below] + (f[below + 1] - f[below]) * (at - x[below]) / (x[below + 1] - x[below]);
}

template <uni20::Real R>
  requires uni20::LapackScalar<R>
int run_locate(options const& o, uni20::Precision p)
{
  // The counts, chosen once at the reference temperature, or read from --counts.
  hotrg::cut_schedule dynamic;
  dynamic.rule.kind = o.kind;
  dynamic.rule.total = o.bond;
  dynamic.rule.max_charge = o.max_charge;
  // The temperature is the double the grid holds, taken exactly into the element type.
  auto beta_of = [&](double temperature) {
    return uni20::scalar_at_precision<R>(1, p) / uni20::scalar_at_precision<R>(temperature, p);
  };
  if (!o.counts.empty()) dynamic.moves = read_counts(o.counts);
  if (!o.counts.empty() && dynamic.moves.size() < 2 * static_cast<idx>(o.rounds))
    throw std::invalid_argument("--counts holds fewer moves than --rounds needs");
  auto reference = hotrg::xy_vertex(beta_of(o.t_ref), o.window);
  auto const chosen = hotrg::flow(reference, dynamic, o.rounds);
  hotrg::cut_schedule frozen;
  frozen.rule = dynamic.rule;
  std::printf("2D XY model, level spectroscopy in %s (%lld bits):\n  window M = %d, bond D = %zu, D_q %s T = %.6f "
              "(rule %s)\n",
              o.precision.c_str(), static_cast<long long>(p.bit_count()), o.window, o.bond,
              o.counts.empty() ? "chosen at" : "read from --counts, checked at", o.t_ref,
              o.kind == hotrg::cut_kind::global ? "global" : "pairs");
  std::printf("%5s %5s %5s %12s  %s\n", "move", "L", "bond", "discarded", "D_q");
  for (idx r = 0; r < chosen.lnz.size(); ++r)
    for (int axis = 0; axis < 2; ++axis)
    {
      auto const& cut = axis == 0 ? chosen.cut_y[r] : chosen.cut_x[r];
      idx const move = 2 * r + static_cast<idx>(axis);
      if (!o.counts.empty() && cut.kept != dynamic.moves[move])
        throw std::runtime_error("move " + std::to_string(move) + " cannot realise the D_q of --counts");
      frozen.moves.push_back(cut.kept);
      std::printf("%4zu%c %5lld %5zu %12.4e  %s\n", move, axis == 0 ? 'y' : 'x', width_of(chosen.log2_width[r]),
                  cut.bond(), static_cast<double>(cut.discarded), counts_text(cut.kept).c_str());
    }
  if (!o.write_counts.empty())
  {
    std::ofstream out(o.write_counts);
    if (!out) throw std::invalid_argument("cannot write the counts file " + o.write_counts);
    for (auto const& counts : frozen.moves)
      out << counts_text(counts) << '\n';
  }

  std::vector<double> grid;
  for (int i = 0; o.t_min + i * o.t_step <= o.t_max + 1e-9 * o.t_step; ++i)
    grid.push_back(o.t_min + i * o.t_step);
  idx const rounds = static_cast<idx>(o.rounds), points = grid.size();
  // One array per ring size and round, along the grid.
  struct series
  {
      std::vector<double> w, v, v2, x1, residual;
  };
  std::map<int, std::vector<series>> readings;
  for (int m : o.rings)
    readings[m].assign(rounds, series{});
  std::vector<std::vector<double>> discarded(points);

  std::printf("\n%10s %9s %12s  %s\n", "T", "seconds", "max discard", "W - V on the largest ring, per L");
  for (idx point = 0; point < points; ++point)
  {
    auto const start = std::chrono::steady_clock::now();
    auto t = hotrg::xy_vertex(beta_of(grid[point]), o.window);
    auto const record = hotrg::flow(t, frozen, o.rounds, [&](auto const& rec, auto const& tensor) {
      idx const r = rec.lnz.size() - 1;
      if (rec.cut_y.back().kept != frozen.moves[2 * r] || rec.cut_x.back().kept != frozen.moves[2 * r + 1])
        throw std::runtime_error("a move cannot realise the frozen D_q at T = " + std::to_string(grid[point]));
      for (int m : o.rings)
      {
        auto const levels = read_sectors(tensor, m, o.krylov_dimension);
        auto x = [](std::vector<double> const& sector, idx k) { return sector.size() > k ? sector[k] : std::nan(""); };
        auto& line = readings[m][r];
        line.w.push_back(x(levels.p2, 0));
        line.v.push_back(x(levels.t0, 0));
        line.v2.push_back(x(levels.t0, 1));
        line.x1.push_back(x(levels.p1, 0));
        line.residual.push_back(levels.residual);
      }
    });
    double worst = 0.0;
    for (idx r = 0; r < rounds; ++r)
    {
      double const along_y = static_cast<double>(record.cut_y[r].discarded);
      double const along_x = static_cast<double>(record.cut_x[r].discarded);
      discarded[point].push_back(along_y);
      discarded[point].push_back(along_x);
      worst = std::max({worst, along_y, along_x});
    }
    std::printf("%10.6f %9.2f %12.4e ", grid[point],
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), worst);
    for (idx r = 0; r < rounds; ++r)
    {
      auto const& line = readings[o.rings.back()][r];
      std::printf(" %+.3e", line.w[point] - line.v[point]);
    }
    std::printf("\n");
    std::fflush(stdout);
  }

  // The crossings.  The low-level invariant is Ueda and Oshikawa's Eq. 14 at second order:
  // y0 = 2 - 4 W + (V' - V)^2, y1 = (V' - V) / (1 - y0 / 2), and y0^2 - y1^2 vanishes on the
  // separatrix; V' is the upper level of the twisted pair.
  struct located
  {
      int m;
      long long length;
      zero crossing, invariant;
      double w, v, x1, split;
  };
  std::vector<located> table;
  std::printf("\n%2s %5s %5s %3s %11s %11s %9s %9s %9s %9s %11s %11s\n", "m", "L", "C", "n", "T* linear", "T* quadr.",
              "X_W", "X_V", "X_1", "V' - V", "inv linear", "inv quadr.");
  for (int m : o.rings)
    for (idx r = 0; r < rounds; ++r)
    {
      auto const& line = readings[m][r];
      std::vector<double> difference(points), invariant(points);
      for (idx i = 0; i < points; ++i)
      {
        difference[i] = line.w[i] - line.v[i];
        double const gap = line.v2[i] - line.v[i];
        double const y0 = 2.0 - 4.0 * line.w[i] + gap * gap;
        double const y1 = gap / (1.0 - 0.5 * y0);
        invariant[i] = y0 * y0 - y1 * y1;
      }
      located row{.m = m,
                  .length = width_of(static_cast<int>(r) + 1),
                  .crossing = zero_of(grid, difference),
                  .invariant = zero_of(grid, invariant),
                  .w = std::nan(""),
                  .v = std::nan(""),
                  .x1 = std::nan(""),
                  .split = std::nan("")};
      if (row.crossing.changes > 0)
      {
        idx const i = row.crossing.below;
        row.w = between(grid, line.w, i, row.crossing.linear);
        row.v = between(grid, line.v, i, row.crossing.linear);
        row.x1 = between(grid, line.x1, i, row.crossing.linear);
        row.split = between(grid, line.v2, i, row.crossing.linear) - row.v;
      }
      std::printf("%2d %5lld %5lld %3d %11.7f %11.7f %9.5f %9.5f %9.5f %9.5f %11.7f %11.7f\n", m, row.length,
                  m * row.length, row.crossing.changes, row.crossing.linear, row.crossing.quadratic, row.w, row.v,
                  row.x1, row.split, row.invariant.linear, row.invariant.quadratic);
      table.push_back(row);
    }
  std::printf("n is the number of sign changes of W - V on the grid; the first one is located.\n");

  if (!o.record.empty())
  {
    std::FILE* out = std::fopen(o.record.c_str(), "w");
    if (out == nullptr) throw std::invalid_argument("cannot write the record " + o.record);
    auto list = [&](std::vector<double> const& values) {
      std::fprintf(out, "[");
      for (idx i = 0; i < values.size(); ++i)
      {
        std::fprintf(out, "%s", i == 0 ? "" : ", ");
        json_number(out, values[i]);
      }
      std::fprintf(out, "]");
    };
    auto number_or_null = [&](double value) { json_number(out, value); };
    std::fprintf(out,
                 "{\"model\": \"2D XY\", \"precision\": \"%s\", \"window\": %d, \"bond\": %zu, \"rule\": \"%s\", "
                 "\"t_ref\": %.17g,\n",
                 o.precision.c_str(), o.window, o.bond, o.kind == hotrg::cut_kind::global ? "global" : "pairs",
                 o.t_ref);
    std::fprintf(out, " \"grid\": ");
    list(grid);
    std::fprintf(out, ",\n \"frozen\": [\n");
    for (idx move = 0; move < frozen.moves.size(); ++move)
    {
      auto const& cut = move % 2 == 0 ? chosen.cut_y[move / 2] : chosen.cut_x[move / 2];
      std::fprintf(out, "  {\"axis\": \"%c\", \"bond\": %zu, \"discarded_at_t_ref\": %.17g, \"kept\": {",
                   move % 2 == 0 ? 'y' : 'x', cut.bond(), static_cast<double>(cut.discarded));
      bool first = true;
      for (auto const& [q, count] : cut.kept)
      {
        std::fprintf(out, "%s\"%d\": %zu", first ? "" : ", ", q, count);
        first = false;
      }
      std::fprintf(out, "}}%s\n", move + 1 == frozen.moves.size() ? "" : ",");
    }
    std::fprintf(out, " ],\n \"discarded\": [\n");
    for (idx point = 0; point < points; ++point)
    {
      std::fprintf(out, "  ");
      list(discarded[point]);
      std::fprintf(out, "%s\n", point + 1 == points ? "" : ",");
    }
    std::fprintf(out, " ],\n \"readings\": [\n");
    bool first_reading = true;
    for (auto const& [m, lines] : readings)
      for (idx r = 0; r < rounds; ++r)
      {
        std::fprintf(out, "%s  {\"m\": %d, \"L\": %lld, \"C\": %lld,\n   \"W\": ", first_reading ? "" : ",\n", m,
                     width_of(static_cast<int>(r) + 1), m * width_of(static_cast<int>(r) + 1));
        list(lines[r].w);
        std::fprintf(out, ",\n   \"V\": ");
        list(lines[r].v);
        std::fprintf(out, ",\n   \"V2\": ");
        list(lines[r].v2);
        std::fprintf(out, ",\n   \"X1\": ");
        list(lines[r].x1);
        std::fprintf(out, ",\n   \"residual\": ");
        list(lines[r].residual);
        std::fprintf(out, "}");
        first_reading = false;
      }
    std::fprintf(out, "\n ],\n \"crossings\": [\n");
    for (idx i = 0; i < table.size(); ++i)
    {
      auto const& row = table[i];
      std::fprintf(out, "  {\"m\": %d, \"L\": %lld, \"C\": %lld, \"sign_changes\": %d, \"T_linear\": ", row.m,
                   row.length, row.m * row.length, row.crossing.changes);
      number_or_null(row.crossing.linear);
      std::fprintf(out, ", \"T_quadratic\": ");
      number_or_null(row.crossing.quadratic);
      std::fprintf(out, ", \"X_W\": ");
      number_or_null(row.w);
      std::fprintf(out, ", \"X_V\": ");
      number_or_null(row.v);
      std::fprintf(out, ", \"X_1\": ");
      number_or_null(row.x1);
      std::fprintf(out, ", \"V2_minus_V\": ");
      number_or_null(row.split);
      std::fprintf(out, ", \"invariant_sign_changes\": %d, \"invariant_T_linear\": ", row.invariant.changes);
      number_or_null(row.invariant.linear);
      std::fprintf(out, ", \"invariant_T_quadratic\": ");
      number_or_null(row.invariant.quadratic);
      std::fprintf(out, "}%s\n", i + 1 == table.size() ? "" : ",");
    }
    std::fprintf(out, " ]}\n");
    std::fclose(out);
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// the checks
// ---------------------------------------------------------------------------------------------

int failures = 0, passed = 0;

void check(bool ok, std::string const& what, double value)
{
  std::printf("  %s  %-64s %.3e\n", ok ? "ok  " : "FAIL", what.c_str(), value);
  ok ? ++passed : ++failures;
}

int run_checks()
{
  int const M = 2;
  double const beta = 1.0 / 0.893;
  auto const t = hotrg::xy_vertex(beta, M);
  auto const d = reference::to_dense_reference(t);
  idx const nh = d.n[1];
  std::printf("A. the vertex, the Gram and the update against dense reference loops (M = %d, %zu blocks)\n", M,
              t.stored_block_count());

  {
    double sum = 0.0;
    for (int n = -M; n <= M; ++n)
      sum += hotrg::bessel_i(n, beta);
    check(std::abs(hotrg::torus_trace(t) - sum * sum) < 1e-13 * sum * sum, "torus trace = (sum I_n)^2",
          std::abs(hotrg::torus_trace(t) - sum * sum));
    check(std::abs(hotrg::bessel_i(0, 1.0) - 1.2660658777520084) < 1e-15 &&
              std::abs(hotrg::bessel_i(3, 2.5) - 0.47437040877803555) < 1e-15,
          "Bessel series: I_0(1), I_3(2.5)", std::abs(hotrg::bessel_i(3, 2.5) - 0.47437040877803555));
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
    auto unit = hotrg::xy_vertex(beta, M);
    hotrg::cut_schedule exact;
    exact.rule = everything;
    auto const record = hotrg::flow(unit, exact, 1);
    check(std::abs(record.lnz[0] - std::log(z) / 4.0) < 1e-13, "untruncated round: ln Z / N of the 2 x 2 torus",
          std::abs(record.lnz[0] - std::log(z) / 4.0));
  }

  std::printf("B. the cut rules\n");
  {
    hotrg::cut_rule rule;
    rule.sector_counts = {{0, 3}, {1, 2}, {-1, 2}, {2, 1}, {-2, 1}};
    auto const cut = hotrg::step_y(t, rule);
    double expected = 0.0;
    for (auto const& [q, count] : rule.sector_counts)
      for (idx k = 0; k < count; ++k)
        expected += full.cut.spectrum.at(q)[k];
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
    bool symmetric = true;
    for (auto const& [q, count] : second_pairs.cut.kept)
      symmetric = symmetric && second_pairs.cut.kept.count(-q) == 1 && second_pairs.cut.kept.at(-q) == count;
    check(symmetric && second_pairs.cut.bond() <= 9, "pairs rule keeps D_q = D_-q and at most D states",
          static_cast<double>(second_pairs.cut.bond()));
    check(second_global.cut.bond() == 9, "global rule keeps exactly D states",
          static_cast<double>(second_global.cut.bond()));
    hotrg::cut_rule bounded = pairs;
    bounded.max_charge = 1;
    auto const narrow = hotrg::step_y(t, bounded);
    bool inside = true;
    for (auto const& [q, count] : narrow.cut.kept)
      inside = inside && q >= -1 && q <= 1 && count > 0;
    check(inside, "max_charge = 1 keeps only q = -1, 0, 1", static_cast<double>(narrow.cut.bond()));
  }
  {
    // A flow under the pairs rule is reproduced by feeding back its own D_q as explicit counts.
    hotrg::cut_schedule pairs;
    pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
    auto a = hotrg::xy_vertex(beta, M);
    auto const first = hotrg::flow(a, pairs, 3);
    hotrg::cut_schedule replay;
    replay.rule = {.kind = hotrg::cut_kind::global, .total = 1};
    for (idx r = 0; r < first.lnz.size(); ++r)
    {
      replay.moves.push_back(first.cut_y[r].kept);
      replay.moves.push_back(first.cut_x[r].kept);
    }
    auto b = hotrg::xy_vertex(beta, M);
    auto const second = hotrg::flow(b, replay, 3);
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
    for (auto const& [q, values] : ring.eigenvalues)
      for (double value : values)
        sum += value;
    check(std::abs(sum - hotrg::torus_trace(a)) < 1e-12 * std::abs(sum) && ring.imaginary < 1e-10,
          "ring levels sum to the torus trace and are real", std::abs(sum - hotrg::torus_trace(a)));
  }

  std::printf("C. rings: the twist, two and three tensors by Arnoldi against dense reference sectors\n");
  {
    hotrg::cut_schedule pairs;
    pairs.rule = {.kind = hotrg::cut_kind::conjugate_pairs, .total = 9};
    auto coarse = hotrg::xy_vertex(beta, M);
    (void)hotrg::flow(coarse, pairs, 2);
    double const signed_trace = reference::twisted_trace_reference(coarse);
    auto const twisted = hotrg::ring_levels(coarse, true);
    double sum = 0.0;
    for (auto const& [q, values] : twisted.eigenvalues)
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
        auto const krylov = hotrg::block_ring_levels(coarse, blocks, q, twist, hotrg::ring_options{.count = 2});
        residual = std::max(residual, krylov.residual);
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
        auto const krylov = hotrg::block_ring_levels(
            coarse, blocks, q, twist, hotrg::ring_options{.count = 3, .momentum = hotrg::ring_momentum::zero});
        residual = std::max(residual, krylov.residual);
        for (idx level = 0; level < 3; ++level)
          worst_zero = std::max(worst_zero, std::abs(krylov.eigenvalues[level] - dense[level]) / std::abs(dense[0]));
      }
    check(worst_zero < 1e-9, "the same at zero ring momentum: 4 sectors, 3 levels, each once", worst_zero);
    check(residual < 1e-10, "Arnoldi residuals", residual);

    // A level whose eigenvalue is not positive has no scaling dimension.  Far above the
    // transition the rings have such levels, and the record must hold null there, not nan.
    {
      options hot;
      hot.window = 3;
      hot.bond = 12;
      hot.temperature = 1.5;
      hot.rounds = 3;
      hot.block_rings = {2, 3};
      hotrg::cut_schedule schedule;
      schedule.rule.kind = hot.kind;
      schedule.rule.total = hot.bond;
      auto t = hotrg::xy_vertex(1.0 / hot.temperature, hot.window);
      std::vector<hotrg::ring_result<double>> rings;
      std::map<int, std::vector<sector_levels>> block_rings;
      double missing = 0.0;
      auto const record = hotrg::flow(t, schedule, hot.rounds, [&](auto const&, auto const& tensor) {
        rings.push_back(hotrg::ring_levels(tensor));
        for (int m : hot.block_rings)
        {
          auto const levels = read_sectors(tensor, m);
          for (auto const* sector : {&levels.p0, &levels.p1, &levels.p2, &levels.t0, &levels.t1})
            for (double x : *sector)
              if (std::isnan(x)) missing += 1.0;
          block_rings[m].push_back(levels);
        }
      });
      auto const path = std::filesystem::temp_directory_path() / "xy_hotrg_example_check_record.json";
      write_record(path.string(), hot, record, rings, block_rings);
      std::ifstream in(path);
      std::string const text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      in.close();
      std::filesystem::remove(path);
      bool const clean = text.find("nan") == std::string::npos && text.find("inf") == std::string::npos;
      check(missing > 0.0 && clean && text.find("null") != std::string::npos,
            "the record holds null where a level has no scaling dimension", missing);
    }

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

  std::printf("%d checks passed, %d failed\n", passed, failures);
  return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv)
{
  try
  {
    auto const o = parse(argc, argv);
    if (o.help)
    {
      usage();
      return 0;
    }
    if (o.check) return run_checks();
    if (!o.locate)
    {
      if (o.precision != "fp64")
        throw std::invalid_argument("--precision applies to --locate; other modes run in fp64");
      return run(o);
    }
    if (o.precision == "fp32") return run_locate<float>(o, uni20::native_precision<float>());
    if (o.precision == "fp64") return run_locate<double>(o, uni20::native_precision<double>());
#if UNI20_HAS_MPLAPACK_FLOAT128
    if (o.precision == "fp128") return run_locate<uni20::float128>(o, uni20::native_precision<uni20::float128>());
#endif
    throw std::invalid_argument("--precision is fp32, fp64 or, in a build with MPLAPACK, fp128; got " + o.precision);
  }
  catch (std::exception const& error)
  {
    std::fprintf(stderr, "xy_hotrg_example: %s\n", error.what());
    return 2;
  }
}
