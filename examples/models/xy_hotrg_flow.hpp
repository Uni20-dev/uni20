// The blocking flow of the XY HOTRG program and the helpers it shares with the temperature scan. It is a
// header so that the source files of the program can instantiate it for different scalar types.
#pragma once

#include "charge_labels.hpp"
#include "cut_options.hpp"
#include "xy_hotrg_dense.hpp"
#include "xy_hotrg_output.hpp"
#include "xy_hotrg_spectroscopy.hpp"
#include "xy_model.hpp"
#include "xy_tables.hpp"
#include <uni20/core/scalar_io.hpp>

#include <numeric>

namespace uni20::examples::xy_hotrg
{
namespace p = presentation;
using p::data_column;
using p::make_data_table;

// The labels of a counts file and of the cut tables: the integer charges.
inline constexpr auto integer_labels = cut_options::count_labels::integers();

// The engine's schedule of the options, with the factorization of --gram-cut.
inline hotrg::cut_schedule make_schedule(options const& o, charge_labels::charge_group const& group,
                                         std::vector<cut_options::sector_counts> const& requested)
{
  auto schedule = cut_options::make_schedule({.rule = o.rule,
                                              .clusters = o.clusters,
                                              .bond = o.bond,
                                              .gap_window = o.gap_window,
                                              .max_distance = o.max_charge},
                                             group, requested);
  schedule.rule.update_piece_size = o.update_piece_size;
  if (o.gram_cut == "eigh") schedule.rule.method = hotrg::gram_cut::eigh;
  if (o.gram_cut == "selected-eigh") schedule.rule.method = hotrg::gram_cut::selected_eigh;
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
  auto const record = dense_hotrg::flow(
      std::move(unit), o.bond, o.rounds,
      [&](auto const& rec, auto const& t) {
        flow.append(rec.log2_width.back(), t.extent(1), t.extent(0), rec.discarded_y.back(), rec.discarded_x.back(),
                    rec.lnz.back(), rec.seconds.back());
      },
      dense_hotrg::cut_method::svd, {}, {.mode = cut_options::cluster_mode(o.clusters), .gap_window = o.gap_window});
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
  auto const requested = cut_options::read_counts(o.counts, integer_labels);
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
  ring_tables<R> rings(precision, {.rounds = o.rounds,
                                   .levels = o.levels,
                                   .block_rings = o.block_rings,
                                   .krylov_dimension = o.krylov_dimension,
                                   .record = !out.records.empty()});
  std::vector<cut_options::sector_counts> moves;
  auto record = hotrg::flow(t, log_prefactor, schedule, o.rounds, [&](auto const& rec, auto const& tensor) {
    int const width = rec.log2_width.back();
    auto const& y = rec.cut_y.back();
    auto const& x = rec.cut_x.back();
    auto const leading = rings.add_one_tensor(width, tensor, group);
    flow.append(width, y.bond(), x.bond(), y.discarded, x.discarded, rec.lnz.back(), leading.x_q0, leading.x_q1,
                rec.seconds.back());
    for (auto const& [axis, cut] : {std::pair{"y", &y}, std::pair{"x", &x}})
    {
      auto const counts = group.by_label(cut->kept);
      if (out.counts.is_open()) moves.push_back(counts);
      if (out.records.empty()) continue;
      cuts.append(width, axis, cut->trace, cut->discarded, cut_options::counts_text(counts, integer_labels));
      for (auto const& [q, values] : group.by_label(cut->spectrum))
      {
        auto kept = counts.find(q);
        for (idx k = 0; k < values.size(); ++k)
          spectrum.append(width, axis, q, k, values[k] / cut->trace, kept != counts.end() && k < kept->second);
      }
    }
    rings.add_multi_tensor(width, tensor);
  });
  p::table_metadata summary{{"unit_lnz", format_scalar(record.unit_lnz)}};
  if (o.rounds > 0)
  {
    summary.emplace("last_counts_y",
                    cut_options::counts_text(group.by_label(record.cut_y.back().kept), integer_labels));
    summary.emplace("last_counts_x",
                    cut_options::counts_text(group.by_label(record.cut_x.back().kept), integer_labels));
  }
  flow.finish(std::move(summary));
  out.emit(cuts, "cuts", out.records);
  out.emit(spectrum, "gram_spectrum", out.records);
  rings.emit(out);
  cut_options::write_counts(out.counts, moves, integer_labels);
  return 0;
}
} // namespace uni20::examples::xy_hotrg
