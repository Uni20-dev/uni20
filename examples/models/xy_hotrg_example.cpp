#include "hotrg_cuda.hpp"
#include "xy_hotrg_flow.hpp"
#include "xy_tables.hpp"

#include <algorithm>
#include <chrono>
#include <format>

namespace uni20::examples::xy_hotrg
{
namespace
{
template <class R, class Vertex> int locate(options const& o, outputs& out, Vertex vertex)
{
  auto const grid = temperature_grid<R>(o.t_min, o.t_max, o.t_step);
  auto const requested = cut_options::read_counts(o.counts, integer_labels);
  if (!o.counts.empty() && requested.size() < 2 * static_cast<idx>(o.rounds))
    throw std::invalid_argument("--counts holds fewer moves than --rounds needs");
  auto [reference, ref_scale] = vertex(R(1) / positive<R>(o.t_ref, "--t-ref", uni20::native_precision<R>()), o.window);
  auto const group = charge_labels::charge_group::of(reference.symmetry());
  auto const dynamic = make_schedule(o, group, requested);
  hotrg::cut_schedule frozen;
  frozen.rule = dynamic.rule;
  std::vector<cut_options::sector_counts> frozen_counts;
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
      chosen.append(rec.log2_width.back(), axis, cut->bond(), cut->discarded,
                    cut_options::counts_text(frozen_counts.back(), integer_labels));
    }
  });
  chosen.finish();
  cut_options::write_counts(out.counts, frozen_counts, integer_labels);

  crossing_readings<R> readings(o.rings, o.rounds);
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
        auto const read = readings.add(r, m, tensor, o.krylov_dimension);
        scans.append(temperature, rec.log2_width.back(), m, present(read.w), present(read.v), present(read.v2),
                     present(read.x1), read.residual, rec.cut_y.back().discarded, rec.cut_x.back().discarded);
      }
    });
    times.append(temperature, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  scans.finish();
  out.additional(times, "scan_times", out.multi);
  times.finish();

  readings.emit(grid, out);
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
  auto run = [&]<class R>(auto vertex) {
    return o.locate ? locate<R>(o, out, vertex) : run_flow<R>(o, out, uni20::native_precision<R>(), vertex);
  };
  auto cpu = [&]<class R> {
    if (o.dense) return run_dense<R>(o, out, uni20::native_precision<R>());
    if (o.block_threads)
      return run.template operator()<R>(xy_model::block_vertex<R, ParallelPackedSparseBlockStorage<>>);
    return run.template operator()<R>(xy_model::block_vertex<R>);
  };
  auto dispatch = [&] {
#if UNI20_EXAMPLE_HOTRG_CUDA
    if (o.execution == "cuda")
    {
      hotrg_cuda::session const session(o.cuda_device.value_or(0));
      auto vertex = [&](auto beta, int window) { return session.upload(xy_model::block_vertex(beta, window)); };
      if (o.precision == "fp32") return run.template operator()<float>(vertex);
      return run.template operator()<double>(vertex);
    }
#endif
    // fp80 and mpreal are instantiated in xy_hotrg_wide.cpp.
    if (o.precision == "fp80" || o.precision == "mpreal") return calculate_wide(o, out);
    if (o.precision == "fp32") return cpu.template operator()<float>();
#if UNI20_HAS_MPLAPACK_FLOAT128
    if (o.precision == "fp128") return cpu.template operator()<float128>();
#endif
    return cpu.template operator()<double>();
  };
  if (!o.profile || o.dense) return dispatch();
  hotrg_profile::totals totals;
#if UNI20_EXAMPLE_HOTRG_CUDA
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
#if UNI20_EXAMPLE_HOTRG_CUDA
  if (o.execution == "cuda") uni20::cuda::check(status, "synchronize XY profile", o.cuda_device.value_or(0));
#endif
  report_profile(totals, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), out, o);
  return result;
}
} // namespace uni20::examples::xy_hotrg
