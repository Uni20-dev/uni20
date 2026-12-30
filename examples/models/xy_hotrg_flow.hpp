// The blocking flow of the XY HOTRG program and the helpers it shares with the temperature scan. It is a
// header so that the source files of the program can instantiate it for different scalar types.
#pragma once

#include "charge_labels.hpp"
#include "xy_hotrg_dense.hpp"
#include "xy_hotrg_output.hpp"
#include "xy_hotrg_spectroscopy.hpp"
#include "xy_model.hpp"
#include <uni20/core/scalar_io.hpp>

#include <algorithm>
#include <charconv>
#include <fstream>
#include <numeric>
#include <sstream>

namespace uni20::examples::xy_hotrg
{
namespace p = presentation;
using p::data_column;
using p::make_data_table;

template <class R> std::optional<R> present(R value)
{
  return isfinite(value) ? std::optional<R>(value) : std::nullopt;
}
template <class R> R positive(std::string const& token, std::string_view option, uni20::Precision precision)
{
  // Only mpreal parses at a working precision.
  R const value = [&] {
    if constexpr (requires { parse_real<R>(token, precision); })
      return parse_real<R>(token, precision);
    else
      return parse_real<R>(token);
  }();
  if (!(value > R(0)) || !isfinite(value))
    throw std::invalid_argument(std::string(option) + " must be finite and positive");
  return value;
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

// One line per move: "q:count q:count ...".
inline std::vector<std::map<int, idx>> read_counts(std::string const& path)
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

inline std::string counts_text(std::map<int, idx> const& counts)
{
  std::string out;
  for (auto const& [q, count] : counts)
    out += (out.empty() ? "" : " ") + std::string(q > 0 ? "+" : "") + std::to_string(q) + ":" + std::to_string(count);
  return out;
}

inline void write_counts(std::ofstream& file, std::vector<std::map<int, idx>> const& moves)
{
  if (!file.is_open()) return;
  for (auto const& move : moves)
    file << counts_text(move) << '\n';
  file.close();
}

inline uni20::linalg::ClusterMode cluster_mode(options const& o)
{
  using Mode = uni20::linalg::ClusterMode;
  if (o.clusters == "split") return Mode::Split;
  if (o.clusters == "drop") return Mode::Drop;
  return Mode::Keep;
}

// The moves of --counts, keyed by integer charge as the file writes them.
inline std::vector<std::map<int, idx>> requested_counts(options const& o)
{
  return o.counts.empty() ? std::vector<std::map<int, idx>>{} : read_counts(o.counts);
}

// The engine's schedule: here the integer charges of the options and of the counts file become its charges.
inline hotrg::cut_schedule make_schedule(options const& o, charge_labels::charge_group const& group,
                                         std::vector<std::map<int, idx>> const& requested)
{
  hotrg::cut_schedule schedule;
  schedule.rule.kind = o.rule == "pairs" ? hotrg::cut_kind::conjugate_pairs : hotrg::cut_kind::global;
  if (o.gram_cut == "eigh") schedule.rule.method = hotrg::gram_cut::eigh;
  if (o.gram_cut == "selected-eigh") schedule.rule.method = hotrg::gram_cut::selected_eigh;
  schedule.rule.total = o.bond;
  schedule.rule.clusters = cluster_mode(o);
  schedule.rule.gap_window = o.gap_window;
  if (o.max_charge) schedule.rule.allowed = group.within_distance(*o.max_charge);
  for (auto const& move : requested)
    schedule.moves.push_back(group.by_charge(move));
  return schedule;
}

template <class R> int run_dense(options const& o, outputs& out, uni20::Precision precision)
{
  auto unit =
      dense_vertex(xy_model::block_vertex(R(1) / positive<R>(o.temperature, "--temperature", precision), o.window));
  auto flow = make_data_table("Dense XY HOTRG flow", p::data_table_options{.retain = p::retention::none},
                              data_column<int>("log2_width"), data_column<idx>("bond_y"), data_column<idx>("bond_x"),
                              data_column<R>("discard_y").scientific(3), data_column<R>("discard_x").scientific(3),
                              data_column<R>("lnz_per_site").working_precision(precision),
                              data_column<double>("seconds").fixed(3));
  out.session.attach(flow, "flow");
  auto const record =
      dense_hotrg::flow(std::move(unit), o.bond, o.rounds,
                        [&](auto const& rec, auto const& t) {
                          flow.append(rec.log2_width.back(), t.extent(1), t.extent(0), rec.discarded_y.back(),
                                      rec.discarded_x.back(), rec.lnz.back(), rec.seconds.back());
                        },
                        dense_hotrg::cut_method::svd, {}, {.mode = cluster_mode(o), .gap_window = o.gap_window});
  auto total = [](auto const& times) { return std::accumulate(times.begin(), times.end(), 0.0); };
  flow.finish({{"unit_lnz", format_scalar(record.unit_lnz)}, {"coarse_seconds", format_scalar(total(record.seconds))}});
  if (o.profile)
  {
    auto profile = make_data_table("Dense engine profile", data_column<std::string>("phase"),
                                   data_column<double>("seconds").fixed(4));
    out.additional(profile, "profile", out.multi);
    profile.append("contract", total(record.seconds_contract));
    profile.append("regroup", total(record.seconds_regroup));
    profile.append("cut", total(record.seconds_cut));
    profile.finish();
  }
  return 0;
}

template <class R, class Vertex> int run_flow(options const& o, outputs& out, uni20::Precision precision, Vertex vertex)
{
  auto const requested = requested_counts(o);
  auto [t, log_prefactor] = vertex(R(1) / positive<R>(o.temperature, "--temperature", precision), o.window);
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const schedule = make_schedule(o, group, requested);
  auto flow = make_data_table("XY HOTRG flow", p::data_table_options{.retain = p::retention::none},
                              data_column<int>("log2_width"), data_column<idx>("bond_y"), data_column<idx>("bond_x"),
                              data_column<R>("discard_y").scientific(3), data_column<R>("discard_x").scientific(3),
                              data_column<R>("lnz_per_site").working_precision(precision),
                              data_column<std::optional<R>>("x_q0").fixed(6),
                              data_column<std::optional<R>>("x_q1").fixed(6), data_column<double>("seconds").fixed(3));
  out.session.attach(flow, "flow");
  auto spectrum = make_data_table("Gram spectrum", data_column<int>("log2_width"), data_column<std::string>("axis"),
                                  data_column<int>("charge"), data_column<idx>("level"),
                                  data_column<R>("weight").working_precision(precision), data_column<bool>("kept"));
  auto cuts =
      make_data_table("Directional cuts", data_column<int>("log2_width"), data_column<std::string>("axis"),
                      data_column<R>("trace").working_precision(precision),
                      data_column<R>("discarded").working_precision(precision), data_column<std::string>("counts"));
  auto ring_levels =
      make_data_table("One-tensor transfer spectrum", data_column<int>("log2_width"), data_column<int>("charge"),
                      data_column<idx>("level"), data_column<R>("eigenvalue").working_precision(precision),
                      data_column<std::optional<R>>("dimension").working_precision(precision));
  auto final_levels = make_data_table("Final one-tensor ring", data_column<int>("charge"), data_column<idx>("level"),
                                      data_column<std::optional<R>>("dimension").working_precision(precision));
  auto multi_ring = make_data_table("Multi-tensor rings", data_column<int>("log2_width"), data_column<int>("m"),
                                    data_column<int>("charge"), data_column<bool>("twisted"), data_column<idx>("level"),
                                    data_column<std::optional<R>>("dimension"), data_column<R>("max_residual"));
  std::vector<std::map<int, idx>> moves;
  auto record = hotrg::flow(t, log_prefactor, schedule, o.rounds, [&](auto const& rec, auto const& tensor) {
    int const width = rec.log2_width.back();
    auto const& y = rec.cut_y.back();
    auto const& x = rec.cut_x.back();
    auto const ring = group.by_label(hotrg::ring_levels(tensor).eigenvalues);
    auto at = [&](int q, idx k) {
      auto const it = ring.find(q);
      return it == ring.end() || k >= it->second.size() ? missing<R>(precision) : it->second[k];
    };
    R const vacuum = at(0, 0);
    auto dim = [&](R value) { return present(scaling_dimension(vacuum, value, 1)); };
    flow.append(width, y.bond(), x.bond(), y.discarded, x.discarded, rec.lnz.back(), dim(at(0, 1)), dim(at(1, 0)),
                rec.seconds.back());
    for (auto const& [axis, cut] : {std::pair{"y", &y}, std::pair{"x", &x}})
    {
      auto const counts = group.by_label(cut->kept);
      if (out.counts.is_open()) moves.push_back(counts);
      if (out.records.empty()) continue;
      cuts.append(width, axis, cut->trace, cut->discarded, counts_text(counts));
      for (auto const& [q, values] : group.by_label(cut->spectrum))
      {
        auto kept = counts.find(q);
        for (idx k = 0; k < values.size(); ++k)
          spectrum.append(width, axis, q, k, values[k] / cut->trace, kept != counts.end() && k < kept->second);
      }
    }
    for (auto const& [q, values] : ring)
      for (idx k = 0; k < values.size(); ++k)
      {
        if (!out.records.empty()) ring_levels.append(width, q, k, values[k], dim(values[k]));
        if (width == o.rounds && q >= 0 && q <= 2 && k < o.levels) final_levels.append(q, k, dim(values[k]));
      }
    // The rings of two and three tensors are read by Arnoldi, which needs a LAPACK type.
    if constexpr (uni20::LapackReal<R>)
    {
      for (int m : o.block_rings)
      {
        auto const levels = read_sectors(tensor, m, o.krylov_dimension);
        auto append = [&](int q, bool twist, auto const& values) {
          for (idx k = 0; k < values.size(); ++k)
            multi_ring.append(width, m, q, twist, k, present(values[k]), levels.residual);
        };
        append(0, false, levels.p0);
        append(1, false, levels.p1);
        append(2, false, levels.p2);
        append(0, true, levels.t0);
        append(1, true, levels.t1);
      }
    }
  });
  p::table_metadata summary{{"unit_lnz", format_scalar(record.unit_lnz)}};
  if (o.rounds > 0)
  {
    summary.emplace("last_counts_y", counts_text(group.by_label(record.cut_y.back().kept)));
    summary.emplace("last_counts_x", counts_text(group.by_label(record.cut_x.back().kept)));
  }
  flow.finish(std::move(summary));
  auto emit = [&](auto& table, std::string name, auto const& destinations) {
    out.additional(table, std::move(name), destinations);
    table.finish();
  };
  emit(cuts, "cuts", out.records);
  emit(spectrum, "gram_spectrum", out.records);
  emit(ring_levels, "ring_eigenvalues", out.records);
  if (o.rounds && o.levels) emit(final_levels, "final_levels", out.multi);
  if (!o.block_rings.empty()) emit(multi_ring, "block_rings", out.multi);
  write_counts(out.counts, moves);
  return 0;
}
} // namespace uni20::examples::xy_hotrg
