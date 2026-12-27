#include "charge_labels.hpp"
#include "xy_hotrg_dense.hpp"
#include "xy_hotrg_output.hpp"
#include "xy_hotrg_spectroscopy.hpp"
#include "xy_model.hpp"
#include <uni20/core/scalar_io.hpp>

#if UNI20_EXAMPLE_XY_CUDA
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <format>
#include <fstream>
#include <numeric>
#include <sstream>

namespace uni20::examples::xy_hotrg
{
namespace
{
namespace p = presentation;
using p::data_column;
using p::make_data_table;

template <class R> std::optional<R> present(R value)
{
  return isfinite(value) ? std::optional<R>(value) : std::nullopt;
}
template <class R> R positive(std::string const& token, std::string_view option)
{
  R value = parse_real<R>(token);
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

void write_counts(std::ofstream& file, std::vector<std::map<int, idx>> const& moves)
{
  if (!file.is_open()) return;
  for (auto const& move : moves)
    file << counts_text(move) << '\n';
  file.close();
}

uni20::linalg::ClusterMode cluster_mode(options const& o)
{
  using Mode = uni20::linalg::ClusterMode;
  if (o.clusters == "split") return Mode::Split;
  if (o.clusters == "drop") return Mode::Drop;
  return Mode::Keep;
}

// The moves of --counts, keyed by integer charge as the file writes them.
std::vector<std::map<int, idx>> requested_counts(options const& o)
{
  return o.counts.empty() ? std::vector<std::map<int, idx>>{} : read_counts(o.counts);
}

// The engine's schedule: here the integer charges of the options and of the counts file become its charges.
hotrg::cut_schedule make_schedule(options const& o, charge_labels::charge_group const& group,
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

template <class R> int run_dense(options const& o, outputs& out)
{
  auto unit = dense_vertex(xy_model::block_vertex(R(1) / positive<R>(o.temperature, "--temperature"), o.window));
  auto flow = make_data_table("Dense XY HOTRG flow", p::data_table_options{.retain = p::retention::none},
                              data_column<int>("log2_width"), data_column<idx>("bond_y"), data_column<idx>("bond_x"),
                              data_column<R>("discard_y").scientific(3), data_column<R>("discard_x").scientific(3),
                              data_column<R>("lnz_per_site"), data_column<double>("seconds").fixed(3));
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

template <class R, class Vertex> int run_flow(options const& o, outputs& out, Vertex vertex)
{
  auto const requested = requested_counts(o);
  auto [t, log_prefactor] = vertex(R(1) / positive<R>(o.temperature, "--temperature"), o.window);
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const schedule = make_schedule(o, group, requested);
  auto flow = make_data_table("XY HOTRG flow", p::data_table_options{.retain = p::retention::none},
                              data_column<int>("log2_width"), data_column<idx>("bond_y"), data_column<idx>("bond_x"),
                              data_column<R>("discard_y").scientific(3), data_column<R>("discard_x").scientific(3),
                              data_column<R>("lnz_per_site"), data_column<std::optional<R>>("x_q0").fixed(6),
                              data_column<std::optional<R>>("x_q1").fixed(6), data_column<double>("seconds").fixed(3));
  out.session.attach(flow, "flow");
  auto spectrum = make_data_table("Gram spectrum", data_column<int>("log2_width"), data_column<std::string>("axis"),
                                  data_column<int>("charge"), data_column<idx>("level"), data_column<R>("weight"),
                                  data_column<bool>("kept"));
  auto cuts = make_data_table("Directional cuts", data_column<int>("log2_width"), data_column<std::string>("axis"),
                              data_column<R>("trace"), data_column<R>("discarded"), data_column<std::string>("counts"));
  auto ring_levels = make_data_table("One-tensor transfer spectrum", data_column<int>("log2_width"),
                                     data_column<int>("charge"), data_column<idx>("level"),
                                     data_column<R>("eigenvalue"), data_column<std::optional<R>>("dimension"));
  auto final_levels = make_data_table("Final one-tensor ring", data_column<int>("charge"), data_column<idx>("level"),
                                      data_column<std::optional<R>>("dimension"));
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
      return it == ring.end() || k >= it->second.size() ? missing<R>() : it->second[k];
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

template <class R> std::vector<R> temperature_grid(options const& o)
{
  R const low = positive<R>(o.t_min, "--t-min"), high = positive<R>(o.t_max, "--t-max"),
          step = positive<R>(o.t_step, "--t-step");
  if (!(high > low)) throw std::invalid_argument("--t-max must exceed --t-min at the selected precision");
  std::vector<R> grid{low};
  // Include an endpoint rounded a few ulps beyond high, without adding another grid point.
  R const tolerance = std::min(step / R(4), uni20::numeric_limits<R>::epsilon() * high * R(4));
  while (grid.back() < high)
  {
    R const next = low + R(grid.size()) * step;
    if (next > high && next - high > tolerance) break;
    if (!(next > grid.back()))
      throw std::invalid_argument("--t-step does not advance the grid at the selected precision");
    grid.push_back(std::min(next, high));
  }
  return grid;
}

template <class R, class Vertex> int locate(options const& o, outputs& out, Vertex vertex)
{
  auto const grid = temperature_grid<R>(o);
  auto const requested = requested_counts(o);
  if (!o.counts.empty() && requested.size() < 2 * static_cast<idx>(o.rounds))
    throw std::invalid_argument("--counts holds fewer moves than --rounds needs");
  auto [reference, ref_scale] = vertex(R(1) / positive<R>(o.t_ref, "--t-ref"), o.window);
  auto const group = charge_labels::charge_group::of(reference.symmetry());
  auto const dynamic = make_schedule(o, group, requested);
  hotrg::cut_schedule frozen;
  frozen.rule = dynamic.rule;
  std::vector<std::map<int, idx>> frozen_counts;
  auto chosen =
      make_data_table("Cuts at the reference temperature", p::data_table_options{.retain = p::retention::none},
                      data_column<int>("log2_width"), data_column<std::string>("axis"), data_column<idx>("bond"),
                      data_column<R>("discarded"), data_column<std::string>("counts"));
  out.additional(chosen, "frozen_cuts", out.multi);
  (void)hotrg::flow(reference, ref_scale, dynamic, o.rounds, [&](auto const& rec, auto const&) {
    for (auto const& [axis, cut] : {std::pair{"y", &rec.cut_y.back()}, std::pair{"x", &rec.cut_x.back()}})
    {
      idx const move = frozen.moves.size();
      if (!o.counts.empty() && cut->kept != dynamic.moves[move])
        throw std::runtime_error("move " + std::to_string(move) + " cannot realise the requested sector counts");
      frozen.moves.push_back(cut->kept);
      frozen_counts.push_back(group.by_label(cut->kept));
      chosen.append(rec.log2_width.back(), axis, cut->bond(), cut->discarded, counts_text(frozen_counts.back()));
    }
  });
  chosen.finish();
  write_counts(out.counts, frozen_counts);

  struct series
  {
      std::vector<R> w, v, v2, x1;
  };
  std::map<int, std::vector<series>> readings;
  for (int m : o.rings)
    readings[m].resize(static_cast<idx>(o.rounds));
  auto scans =
      make_data_table("Spectroscopy by temperature and ring", p::data_table_options{.retain = p::retention::none},
                      data_column<R>("temperature"), data_column<int>("log2_width"), data_column<int>("m"),
                      data_column<std::optional<R>>("W"), data_column<std::optional<R>>("V"),
                      data_column<std::optional<R>>("V2"), data_column<std::optional<R>>("X1"),
                      data_column<R>("residual"), data_column<R>("discard_y"), data_column<R>("discard_x"));
  auto times =
      make_data_table("Temperature scan timings", data_column<R>("temperature"), data_column<double>("seconds"));
  out.additional(scans, "readings", out.multi);
  for (R temperature : grid)
  {
    auto const start = std::chrono::steady_clock::now();
    auto [t, scale] = vertex(R(1) / temperature, o.window);
    (void)hotrg::flow(t, scale, frozen, o.rounds, [&](auto const& rec, auto const& tensor) {
      idx const r = rec.lnz.size() - 1;
      if (rec.cut_y.back().kept != frozen.moves[2 * r] || rec.cut_x.back().kept != frozen.moves[2 * r + 1])
        throw std::runtime_error("cannot realise frozen sector counts at T = " + format_scalar(temperature));
      for (int m : o.rings)
      {
        auto const levels = read_sectors(tensor, m, o.krylov_dimension);
        auto get = [](auto const& values, idx k) { return k < values.size() ? values[k] : missing<R>(); };
        auto& line = readings[m][r];
        R w = get(levels.p2, 0), v = get(levels.t0, 0), v2 = get(levels.t0, 1), x1 = get(levels.p1, 0);
        line.w.push_back(w);
        line.v.push_back(v);
        line.v2.push_back(v2);
        line.x1.push_back(x1);
        scans.append(temperature, rec.log2_width.back(), m, present(w), present(v), present(v2), present(x1),
                     levels.residual, rec.cut_y.back().discarded, rec.cut_x.back().discarded);
      }
    });
    times.append(temperature, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  scans.finish();
  out.additional(times, "scan_times", out.multi);
  times.finish();

  auto crossings = make_data_table(
      "Level crossings", p::data_table_options{.retain = p::retention::none}, data_column<int>("m"),
      data_column<int>("log2_width"), data_column<int>("crossings"), data_column<std::optional<R>>("T_linear"),
      data_column<std::optional<R>>("T_quadratic"), data_column<std::optional<R>>("X_W"),
      data_column<std::optional<R>>("X_V"), data_column<std::optional<R>>("X1"),
      data_column<std::optional<R>>("V2_minus_V"), data_column<int>("invariant_crossings"),
      data_column<std::optional<R>>("invariant_T_linear"), data_column<std::optional<R>>("invariant_T_quadratic"));
  out.session.attach(crossings, "crossings");
  for (int m : o.rings)
    for (idx r = 0; r < readings[m].size(); ++r)
    {
      auto const& line = readings[m][r];
      std::vector<R> difference, invariant;
      for (idx i = 0; i < grid.size(); ++i)
      {
        difference.push_back(line.w[i] - line.v[i]);
        // Ueda and Oshikawa, Eq. 14, through second order.
        R const gap = line.v2[i] - line.v[i], y0 = R(2) - R(4) * line.w[i] + gap * gap;
        R const denominator = R(1) - y0 / R(2);
        R const y1 = denominator == R(0) ? missing<R>() : gap / denominator;
        invariant.push_back(y0 * y0 - y1 * y1);
      }
      auto const root = zero_of(grid, difference), inv = zero_of(grid, invariant);
      auto interpolate = [&](auto const& values) {
        return root.changes ? between(grid, values, root.below, root.linear) : missing<R>();
      };
      R const v = interpolate(line.v);
      crossings.append(m, static_cast<int>(r + 1), root.changes, present(root.linear), present(root.quadratic),
                       present(interpolate(line.w)), present(v), present(interpolate(line.x1)),
                       present(interpolate(line.v2) - v), inv.changes, present(inv.linear), present(inv.quadratic));
    }
  crossings.finish();
  return 0;
}

// The engine phases, with the copies the engine makes and the time spent outside every phase.
void report_profile(hotrg_profile::totals const& totals, double wall_seconds, outputs& out, options const& o)
{
  auto names = hotrg_profile::phase_names;
  auto const factor = static_cast<std::size_t>(hotrg_profile::phase::cut_factorization);
  if (o.gram_cut != "svd") names[factor] = o.gram_cut == "eigh" ? "cut_eigh" : "cut_selected_eigh";
  std::size_t name_width = 0;
  for (auto const name : names)
    name_width = std::max(name_width, name.size());
  auto count_width = [](auto const& values) {
    auto const digits = std::formatted_size("{}", std::ranges::max(values));
    return display::width::fit(10, digits);
  };
  auto table = make_data_table(
      "Engine profile", data_column<std::string>("phase").width(uni20::display::width::fit(1, name_width)),
      data_column<double>("exclusive_seconds").fixed(4), data_column<double>("inclusive_seconds").fixed(4),
      data_column<idx>("calls").width(count_width(totals.calls)),
      data_column<idx>("bytes").width(count_width(totals.bytes)));
  double attributed = 0.0;
  for (std::size_t i = 0; i < hotrg_profile::phase_count; ++i)
  {
    table.append(std::string(names[i]), totals.exclusive_seconds[i], totals.inclusive_seconds[i],
                 static_cast<idx>(totals.calls[i]), static_cast<idx>(totals.bytes[i]));
    attributed += totals.exclusive_seconds[i];
  }
  p::table_metadata summary{{"wall_seconds", std::format("{:.6f}", wall_seconds)},
                            {"unattributed_seconds", std::format("{:.6f}", wall_seconds - attributed)}};
  out.additional(table, "profile", out.multi);
  table.finish(std::move(summary));
}
} // namespace

int calculate(options const& o, outputs& out)
{
  auto run = [&]<class R>(auto vertex) { return o.locate ? locate<R>(o, out, vertex) : run_flow<R>(o, out, vertex); };
  auto cpu = [&]<class R> {
    if (o.dense) return run_dense<R>(o, out);
    if (o.block_threads)
      return run.template operator()<R>(xy_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>);
    return run.template operator()<R>(xy_model::block_vertex<R>);
  };
  auto dispatch = [&] {
#if UNI20_EXAMPLE_XY_CUDA
    if (o.execution == "cuda")
    {
      int const device = o.cuda_device.value_or(0);
      auto runtime = uni20::cuda::initialize({.device_ordinals = {device}, .default_device = device,
                                               .streams_per_device = 4});
      uni20::cuda::ScopedDevice const selected(device);
      auto vertex = [&](auto beta, int window) {
        auto host = xy_model::block_vertex(beta, window);
        return std::pair{uni20::to_device(host.tensor, runtime.device_resources(device)), host.log_prefactor};
      };
      if (o.precision == "fp32") return run.template operator()<float>(vertex);
      return run.template operator()<double>(vertex);
    }
#endif
    if (o.precision == "fp32") return cpu.template operator()<float>();
#if UNI20_HAS_MPLAPACK_FLOAT128
    if (o.precision == "fp128") return cpu.template operator()<float128>();
#endif
    return cpu.template operator()<double>();
  };
  if (!o.profile || o.dense) return dispatch();
  hotrg_profile::totals totals;
#if UNI20_EXAMPLE_XY_CUDA
  // Wait at both boundaries so earlier work cannot leak into a measured phase.
  // Report the first failure outside the timer destructor.
  cudaError_t status = cudaSuccess;
  if (o.execution == "cuda")
    totals.synchronize = [&]() noexcept {
      if (status == cudaSuccess) status = cudaDeviceSynchronize();
    };
#endif
  auto const start = std::chrono::steady_clock::now();
  int result = 0;
  {
    hotrg_profile::collection const collecting(totals);
    result = dispatch();
  }
#if UNI20_EXAMPLE_XY_CUDA
  if (o.execution == "cuda") uni20::cuda::check(status, "synchronize XY profile", o.cuda_device.value_or(0));
#endif
  report_profile(totals, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), out, o);
  return result;
}
} // namespace uni20::examples::xy_hotrg
