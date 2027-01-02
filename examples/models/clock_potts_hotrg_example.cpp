#include "charge_labels.hpp"
#include "clock_model.hpp"
#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"
#include "clock_potts_tables.hpp"
#include "cut_options.hpp"
#include "empty_symmetry.hpp"
#include "hotrg_cuda.hpp"
#include "potts_model.hpp"

#include <uni20/core/scalar_io.hpp>

#include <algorithm>

namespace uni20::examples::clock_potts_hotrg
{
namespace
{
namespace p = presentation;
namespace hotrg = abelian_hotrg;
using hotrg::idx;
using p::data_column;
using p::make_data_table;

// `place` takes the model's vertex in `Storage` on the host and gives the tensor to run on, with the log prefactor.
template <class R, class Storage, class Place>
int run_flow(options const& o, outputs& out, uni20::Precision precision, Place place)
{
  auto const labels = cut_options::count_labels::residues(o.q); // counts files and tables name residues
  auto const requested = cut_options::read_counts(o.counts, labels);
  R const K = coupling<R>(o.temperature, precision);
  auto [t, log_prefactor] = place(o.model == "potts" ? potts_model::block_vertex<R, Storage>(o.q, K)
                                                     : clock_model::block_vertex<R, Storage>(o.q, K));
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto schedule = cut_options::make_schedule({.rule = o.rule,
                                              .clusters = o.clusters,
                                              .bond = o.bond,
                                              .gap_window = o.gap_window,
                                              .max_distance = o.max_distance,
                                              .gram_cut = o.gram_cut},
                                             group, requested);
  schedule.rule.update_piece_size = o.update_piece_size;
  auto const exact = exact_lnz<R>(o.model, o.q, K);
  auto flow = make_data_table(
      "Clock and Potts HOTRG flow", p::data_table_options{.retain = p::retention::none}, data_column<int>("log2_width"),
      data_column<idx>("bond"), data_column<R>("discarded_y").scientific(3),
      data_column<R>("discarded_x").scientific(3), data_column<R>("lnz_per_site").working_precision(precision),
      data_column<std::optional<R>>("exact").working_precision(precision), data_column<double>("seconds").fixed(3));
  out.session.attach(flow, "flow");
  auto spectrum = make_data_table("Gram spectrum", data_column<int>("log2_width"), data_column<std::string>("axis"),
                                  data_column<int>("charge"), data_column<idx>("level"),
                                  data_column<R>("weight").working_precision(precision), data_column<bool>("kept"));
  auto cuts = make_data_table("Directional cuts", data_column<int>("log2_width"), data_column<std::string>("axis"),
                              data_column<std::string>("counts"));
  level_table<R> levels(precision,
                        {.q = o.q, .levels = o.levels, .rings = o.rings, .krylov_dimension = o.krylov_dimension});
  std::vector<cut_options::sector_counts> moves;
  auto record = hotrg::flow(t, log_prefactor, schedule, o.rounds, [&](auto const& rec, auto const& tensor) {
    int const width = rec.log2_width.back();
    auto const& y = rec.cut_y.back();
    auto const& x = rec.cut_x.back();
    flow.append(width, std::max(y.bond(), x.bond()), y.discarded, x.discarded, rec.lnz.back(), exact,
                rec.seconds.back());
    for (auto const& [axis, cut] : {std::pair{"y", &y}, std::pair{"x", &x}})
    {
      auto const counts = group.by_label(cut->kept);
      if (out.counts.is_open()) moves.push_back(counts);
      cuts.append(width, axis, cut_options::counts_text(counts, labels));
      if (out.records.empty()) continue;
      for (auto const& [label, values] : group.by_label(cut->spectrum))
      {
        auto const kept = counts.find(label);
        for (idx k = 0; k < values.size(); ++k)
          spectrum.append(width, axis, label, k, values[k] / cut->trace, kept != counts.end() && k < kept->second);
      }
    }
    levels.add(width, tensor);
  });
  p::table_metadata summary{{"unit_lnz", format_scalar(record.unit_lnz)},
                            {"K", format_scalar(K)},
                            {"log_prefactor", format_scalar(log_prefactor)}};
  flow.finish(std::move(summary));
  out.emit(cuts, "cuts", out.multi);
  out.emit(spectrum, "gram_spectrum", out.records);
  levels.emit(out);
  cut_options::write_counts(out.counts, moves, labels);
  return 0;
}

template <class R> int run_without_symmetry(options const& o, outputs& out, uni20::Precision precision)
{
  R const K = coupling<R>(o.temperature, precision);
  R const h = field<R>(o.field, precision);
  auto const exact = h == 0 ? exact_lnz<R>(o.model, o.q, K) : std::nullopt;
  auto flow = make_data_table(
      "Clock and Potts HOTRG flow without symmetry", p::data_table_options{.retain = p::retention::none},
      data_column<int>("log2_width"), data_column<idx>("bond"), data_column<R>("discarded_y").scientific(3),
      data_column<R>("discarded_x").scientific(3), data_column<R>("lnz_per_site").working_precision(precision),
      data_column<std::optional<R>>("exact").working_precision(precision),
      data_column<R>("magnetization").working_precision(precision),
      data_column<R>("energy").working_precision(precision));
  out.session.attach(flow, "flow");
  bool const potts = o.model == "potts";
  auto const vertex =
      with_empty_symmetry(potts ? potts_model::spin_vertex<R>(o.q, K, h) : clock_model::spin_vertex<R>(o.q, K, h));
  auto magnetization = with_empty_symmetry(
      potts ? potts_model::spin_magnetization<R>(o.q, K, h) : clock_model::spin_magnetization<R>(o.q, K, h), precision);
  auto energy = with_empty_symmetry(
      potts ? potts_model::spin_energy<R>(o.q, K, h) : clock_model::spin_energy<R>(o.q, K, h), precision);
  hotrg::cut_rule const rule{.total = static_cast<idx>(o.bond),
                             .method = cut_options::factorization(o.gram_cut),
                             .clusters = cut_options::cluster_mode(o.clusters),
                             .gap_window = o.gap_window,
                             .update_piece_size = o.update_piece_size};
  auto const record = measured_run(vertex, std::move(magnetization), std::move(energy), rule, o.rounds,
                                   [&](measured_round<R> const& round) {
                                     flow.append(round.log2_width, round.bond, round.discarded_y, round.discarded_x,
                                                 round.lnz, exact, round.magnetization, round.energy);
                                   });
  flow.finish(p::table_metadata{{"unit_lnz", format_scalar(record.unit_lnz)},
                                {"K", format_scalar(K)},
                                {"h", format_scalar(h)},
                                {"log_prefactor", format_scalar(vertex.log_prefactor)}});
  return 0;
}

// Call run.operator()<R>(p) with the scalar R of --precision and its working precision p, which only
// mpreal takes from --bits.
template <class Run> auto at_precision(options const& o, Run&& run)
{
#if UNI20_HAS_MPLAPACK_FLOAT80
  if (o.precision == "fp80") return run.template operator()<float80>(uni20::native_precision<float80>());
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
  if (o.precision == "fp128") return run.template operator()<float128>(uni20::native_precision<float128>());
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
  if (o.precision == "mpreal") return run.template operator()<mpreal>(uni20::Precision::bits(o.bits.value_or(128)));
#endif
  if (o.precision == "fp32") return run.template operator()<float>(uni20::native_precision<float>());
  if (o.precision == "fp64") return run.template operator()<double>(uni20::native_precision<double>());
  throw std::invalid_argument("unsupported precision " + o.precision + " in this build");
}
} // namespace

void require_field(options const& o)
{
  bool const zero = at_precision(o, [&]<class R>(uni20::Precision p) { return field<R>(o.field, p) == 0; });
  if (!zero && o.symmetry != "none")
    throw std::invalid_argument("a nonzero --field breaks Z(q) and needs --symmetry=none");
}

int calculate(options const& o, outputs& out)
{
#if UNI20_EXAMPLE_HOTRG_CUDA
  if (o.execution == "cuda")
  {
    hotrg_cuda::session const session(o.cuda_device.value_or(0));
    auto on_device = [&](auto const& vertex) { return session.upload(vertex); };
    using Storage = uni20::PackedSparseBlockStorage<>;
    return o.precision == "fp32" ? run_flow<float, Storage>(o, out, uni20::native_precision<float>(), on_device)
                                 : run_flow<double, Storage>(o, out, uni20::native_precision<double>(), on_device);
  }
#endif
  if (o.execution != "cpu") throw std::logic_error("calculate: no code for --execution=" + o.execution);
  return at_precision(o, [&]<class R>(uni20::Precision p) {
    if (o.symmetry == "none") return run_without_symmetry<R>(o, out, p);
    // Independent blocks run on the program's scheduler.
    return run_flow<R, uni20::ParallelPackedSparseBlockStorage<>>(o, out, p, [](auto vertex) { return vertex; });
  });
}
} // namespace uni20::examples::clock_potts_hotrg
