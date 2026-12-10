#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"

#include <uni20/core/math_constants.hpp>
#include <uni20/core/scalar_io.hpp>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <sstream>

namespace uni20::examples::clock_potts_hotrg
{
namespace
{
namespace p = presentation;
namespace hotrg = abelian_hotrg;
using hotrg::idx;
using p::data_column;
using p::make_data_table;

template <class R> R missing() { return uni20::numeric_limits<R>::quiet_NaN(); }

template <class R> std::optional<R> present(R value)
{
  return isfinite(value) ? std::optional<R>(value) : std::nullopt;
}

template <class T> T number(std::string_view text, std::string_view what)
{
  T value{};
  auto const* end = text.data() + text.size();
  auto const result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("bad value for " + std::string(what) + ": " + std::string(text));
  return value;
}

// One line per move: "k:count k:count ...", with the residues k = 0 .. q-1. The engine reduces
// any integer modulo q, so a label outside that range would be silently reinterpreted; refuse it.
std::vector<std::map<int, idx>> read_counts(std::string const& path, int q)
{
  std::ifstream in(path);
  if (!in) throw std::invalid_argument("cannot read the counts file " + path);
  std::vector<std::map<int, idx>> moves;
  std::size_t line_number = 0;
  for (std::string line; std::getline(in, line);)
  {
    ++line_number;
    std::istringstream words(line);
    std::map<int, idx> counts;
    for (std::string word; words >> word;)
    {
      auto const colon = word.find(':');
      if (colon == std::string::npos)
        throw std::invalid_argument("counts file line " + std::to_string(line_number) + ": expected k:count, got " +
                                    word);
      std::string_view const view = word;
      std::string_view charge = view.substr(0, colon);
      if (!charge.empty() && charge.front() == '+') charge.remove_prefix(1);
      int const label = number<int>(charge, "a charge");
      if (label < 0 || label >= q)
        throw std::invalid_argument("counts file line " + std::to_string(line_number) + ": charge " +
                                    std::to_string(label) + " is outside 0 .. " + std::to_string(q - 1));
      if (!counts.emplace(label, number<idx>(view.substr(colon + 1), "a count")).second)
        throw std::invalid_argument("counts file line " + std::to_string(line_number) + ": charge " +
                                    std::to_string(label) + " appears twice");
    }
    if (!counts.empty()) moves.push_back(std::move(counts));
  }
  return moves;
}

// The counts are keyed by residue, so the text reads in residue order.
std::string counts_text(std::map<int, idx> const& counts)
{
  std::string out;
  for (auto const& [label, count] : counts)
    out += (out.empty() ? "" : " ") + std::to_string(label) + ":" + std::to_string(count);
  return out;
}

void write_counts(std::ofstream& file, std::vector<std::map<int, idx>> const& moves)
{
  if (!file.is_open()) return;
  for (auto const& move : moves)
    file << counts_text(move) << '\n';
  file.close();
}

hotrg::cut_schedule make_schedule(options const& o)
{
  hotrg::cut_schedule schedule;
  schedule.rule.kind = o.rule == "pairs" ? hotrg::cut_kind::conjugate_pairs : hotrg::cut_kind::global;
  schedule.rule.total = o.bond;
  schedule.rule.max_distance = o.max_distance;
  if (!o.counts.empty()) schedule.moves = read_counts(o.counts, o.q);
  return schedule;
}

// X = (m / 2 pi) ln |lambda_0 / lambda|. Near degeneracy the relative gap retains digits lost by
// subtracting two logs.
template <class R> std::optional<R> scaling_dimension(R vacuum, R level, int blocks)
{
  using uni20::math::abs;
  R const top = abs(vacuum), value = abs(level);
  if (!(top > R(0) && value > R(0))) return std::nullopt;
  R const gap = top - value;
  R const log_ratio =
      abs(gap) <= value / R(2) ? uni20::math::log1p(gap / value) : uni20::math::log(top) - uni20::math::log(value);
  return present(R(blocks) * log_ratio / (R(2) * uni20::pi<R>));
}

// The leading levels of one ring size in every charge sector, by residue. Rings of two and
// three tensors are read at zero ring momentum, without a twist.
template <class R>
std::vector<std::vector<R>> read_ring(hotrg::site_tensor<R> const& tensor, int m, int q, options const& o)
{
  std::vector<std::vector<R>> levels(static_cast<std::size_t>(q));
  if (m == 1)
  {
    auto const ring = hotrg::ring_levels(tensor);
    for (int charge = 0; charge < q; ++charge)
    {
      auto const found = ring.eigenvalues.find(charge);
      if (found == ring.eigenvalues.end()) continue;
      auto values = found->second;
      std::ranges::sort(values, [](R const& x, R const& y) { return uni20::math::abs(x) > uni20::math::abs(y); });
      if (values.size() > o.levels) values.resize(o.levels);
      levels[static_cast<std::size_t>(charge)] = std::move(values);
    }
    return levels;
  }
  hotrg::ring_options options;
  options.count = o.levels;
  options.krylov_dimension = o.krylov_dimension;
  options.momentum = hotrg::ring_momentum::zero;
  for (int charge = 0; charge < q; ++charge)
    levels[static_cast<std::size_t>(charge)] = hotrg::block_ring_levels(tensor, m, charge, false, options).eigenvalues;
  return levels;
}

// The Onsager ln Z per site of sum exp(K sum s s'), 2 bonds per site, for the q = 2 models.
// The 2-state clock weight exp(K cos(pi (a - b))) = exp(K s s') is that Ising model at coupling K.
// The 2-state Potts weight exp(K delta) = exp(K / 2) exp((K / 2) s s'), so ln Z / N = K + onsager(K / 2).
template <class R> std::optional<R> exact_lnz(options const& o, R const& K)
{
  if (o.q != 2) return std::nullopt;
  namespace dense = uni20::examples::dense_hotrg;
  if (o.model == "potts") return K + dense::onsager_lnz<R>(K / R(2));
  return dense::onsager_lnz<R>(K);
}

template <class R> int run_flow(options const& o, outputs& out)
{
  auto const schedule = make_schedule(o);
  auto const which = o.model == "potts" ? model::potts : model::clock;
  R const K = coupling<R>(o.temperature, uni20::native_precision<R>());
  auto [t, log_prefactor] = zn_vertex<R>(which, o.q, K);
  auto const exact = exact_lnz<R>(o, K);
  auto flow = make_data_table("Clock and Potts HOTRG flow", p::data_table_options{.retain = p::retention::none},
                              data_column<int>("log2_width"), data_column<idx>("bond"),
                              data_column<R>("discarded_y").scientific(3), data_column<R>("discarded_x").scientific(3),
                              data_column<R>("lnz_per_site"), data_column<std::optional<R>>("exact"));
  out.session.attach(flow, "flow");
  auto spectrum = make_data_table("Gram spectrum", data_column<int>("log2_width"), data_column<std::string>("axis"),
                                  data_column<int>("charge"), data_column<idx>("level"), data_column<R>("weight"),
                                  data_column<bool>("kept"));
  auto cuts = make_data_table("Directional cuts", data_column<int>("log2_width"), data_column<std::string>("axis"),
                              data_column<std::string>("counts"));
  auto levels =
      make_data_table("Ring levels", data_column<int>("log2_width"), data_column<int>("m"), data_column<int>("charge"),
                      data_column<idx>("level"), data_column<R>("eigenvalue"), data_column<std::optional<R>>("X"));
  std::vector<std::map<int, idx>> moves;
  auto record = hotrg::flow(t, log_prefactor, schedule, o.rounds, [&](auto const& rec, auto const& tensor) {
    int const width = rec.log2_width.back();
    auto const& y = rec.cut_y.back();
    auto const& x = rec.cut_x.back();
    flow.append(width, std::max(y.bond(), x.bond()), y.discarded, x.discarded, rec.lnz.back(), exact);
    for (auto const& [axis, cut] : {std::pair{"y", &y}, std::pair{"x", &x}})
    {
      if (out.counts.is_open()) moves.push_back(cut->kept);
      cuts.append(width, axis, counts_text(cut->kept));
      if (out.records.empty()) continue;
      for (auto const& [label, values] : cut->spectrum)
      {
        auto const kept = cut->kept.find(label);
        for (idx k = 0; k < values.size(); ++k)
          spectrum.append(width, axis, label, k, values[k] / cut->trace, kept != cut->kept.end() && k < kept->second);
      }
    }
    if (o.levels == 0) return;
    for (int m : o.rings)
    {
      auto const ring = read_ring(tensor, m, o.q, o);
      R const vacuum = ring[0].empty() ? missing<R>() : ring[0].front();
      for (int charge = 0; charge < o.q; ++charge)
      {
        auto const& values = ring[static_cast<std::size_t>(charge)];
        for (idx k = 0; k < values.size(); ++k)
          levels.append(width, m, charge, k, values[k], scaling_dimension(vacuum, values[k], m));
      }
    }
  });
  p::table_metadata summary{{"unit_lnz", format_scalar(record.unit_lnz)},
                            {"K", format_scalar(K)},
                            {"log_prefactor", format_scalar(log_prefactor)}};
  flow.finish(std::move(summary));
  auto emit = [&](auto& table, std::string name, auto const& destinations) {
    out.additional(table, std::move(name), destinations);
    table.finish();
  };
  emit(cuts, "cuts", out.multi);
  emit(spectrum, "gram_spectrum", out.records);
  if (o.levels) emit(levels, "levels", out.multi);
  write_counts(out.counts, moves);
  return 0;
}
} // namespace

int calculate(options const& o, outputs& out)
{
#if UNI20_HAS_MPLAPACK_FLOAT128
  if (o.precision == "fp128") return run_flow<float128>(o, out);
#endif
  if (o.precision == "fp32") return run_flow<float>(o, out);
  if (o.precision == "fp64") return run_flow<double>(o, out);
  throw std::invalid_argument("unsupported precision " + o.precision + " in this build");
}
} // namespace uni20::examples::clock_potts_hotrg
