#include "charge_labels.hpp"
#include "clock_model.hpp"
#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"
#include "cut_options.hpp"
#include "dense_tensors.hpp"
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

// The Onsager ln Z per site of sum exp(K sum s s'), 2 bonds per site, for the q = 2 models.
// The 2-state clock weight exp(K cos(pi (a - b))) = exp(K s s') is that Ising model at coupling K.
// The 2-state Potts weight exp(K delta) = exp(K / 2) exp((K / 2) s s'), so ln Z / N = K + onsager(K / 2).
template <class R> std::optional<R> exact_lnz(options const& o, R const& K)
{
  if (o.q != 2) return std::nullopt;
  namespace dense = uni20::examples::dense_tensors;
  if (o.model == "potts") return K + dense::onsager_lnz<R>(K / R(2));
  return dense::onsager_lnz<R>(K);
}

// `place` takes the model's vertex in host storage and gives the tensor to run on, with the log prefactor.
template <class R, class Place> int run_flow(options const& o, outputs& out, uni20::Precision precision, Place place)
{
  auto const labels = cut_options::count_labels::residues(o.q); // counts files and tables name residues
  auto const requested = cut_options::read_counts(o.counts, labels);
  R const K = coupling<R>(o.temperature, precision);
  auto [t, log_prefactor] =
      place(o.model == "potts" ? potts_model::block_vertex<R>(o.q, K) : clock_model::block_vertex<R>(o.q, K));
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const schedule = cut_options::make_schedule({.rule = o.rule,
                                                    .clusters = o.clusters,
                                                    .bond = o.bond,
                                                    .gap_window = o.gap_window,
                                                    .max_distance = o.max_distance},
                                                   group, requested);
  auto const exact = exact_lnz<R>(o, K);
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
  // The Arnoldi residual and convergence flag of the sector repeat on each of its rows; the
  // one-tensor ring is diagonalized whole and has no residual.
  auto levels =
      make_data_table("Ring levels", data_column<int>("log2_width"), data_column<int>("m"), data_column<int>("charge"),
                      data_column<idx>("level"), data_column<R>("eigenvalue").working_precision(precision),
                      data_column<std::optional<R>>("X").working_precision(precision),
                      data_column<std::optional<R>>("residual").scientific(3), data_column<bool>("converged"));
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
    if (o.levels == 0) return;
    for (int m : o.rings)
    {
      auto const ring = read_ring_levels(tensor, m, o.q, o.levels, o.krylov_dimension);
      // A sector without a vacuum gives no X: scaling_dimension is empty for a vacuum of zero.
      R const vacuum = ring[0].eigenvalues.empty() ? R(0) : ring[0].eigenvalues.front();
      for (int charge = 0; charge < o.q; ++charge)
      {
        auto const& sector = ring[static_cast<std::size_t>(charge)];
        auto const& values = sector.eigenvalues;
        for (idx k = 0; k < values.size(); ++k)
          levels.append(width, m, charge, k, values[k], scaling_dimension(vacuum, values[k], m), sector.residual,
                        sector.converged);
      }
    }
  });
  p::table_metadata summary{{"unit_lnz", format_scalar(record.unit_lnz)},
                            {"K", format_scalar(K)},
                            {"log_prefactor", format_scalar(log_prefactor)}};
  flow.finish(std::move(summary));
  out.emit(cuts, "cuts", out.multi);
  out.emit(spectrum, "gram_spectrum", out.records);
  if (o.levels) out.emit(levels, "levels", out.multi);
  cut_options::write_counts(out.counts, moves, labels);
  return 0;
}

template <class R> int run_without_symmetry(options const& o, outputs& out, uni20::Precision precision)
{
  R const K = coupling<R>(o.temperature, precision);
  R const h = field<R>(o.field, precision);
  auto const exact = h == 0 ? exact_lnz<R>(o, K) : std::nullopt;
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
  hotrg::cut_rule const rule{
      .total = static_cast<idx>(o.bond), .clusters = cut_options::cluster_mode(o.clusters), .gap_window = o.gap_window};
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
    return o.precision == "fp32" ? run_flow<float>(o, out, uni20::native_precision<float>(), on_device)
                                 : run_flow<double>(o, out, uni20::native_precision<double>(), on_device);
  }
#endif
  if (o.execution != "cpu") throw std::logic_error("calculate: no code for --execution=" + o.execution);
  return at_precision(o, [&]<class R>(uni20::Precision p) {
    if (o.symmetry == "none") return run_without_symmetry<R>(o, out, p);
    return run_flow<R>(o, out, p, [](auto vertex) { return vertex; });
  });
}
} // namespace uni20::examples::clock_potts_hotrg
