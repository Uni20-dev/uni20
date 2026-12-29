#include "charge_labels.hpp"
#include "clock_model.hpp"
#include "clock_potts_hotrg.hpp"
#include "clock_potts_hotrg_output.hpp"
#include "dense_tensors.hpp"
#include "empty_symmetry.hpp"
#include "hotrg_cuda.hpp"
#include "potts_model.hpp"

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

template <class T> T number(std::string_view text, std::string_view what)
{
  T value{};
  auto const* end = text.data() + text.size();
  auto const result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("bad value for " + std::string(what) + ": " + std::string(text));
  return value;
}

// One line per move: "k:count k:count ...", with the residues k = 0 .. q-1. A label outside that
// range names no sector, and the conversion to the engine's charges would reduce it modulo q and
// keep the first of two labels that land on one charge; refuse it here, and a label that repeats.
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

uni20::linalg::ClusterMode cluster_mode(options const& o)
{
  using Mode = uni20::linalg::ClusterMode;
  if (o.clusters == "split") return Mode::Split;
  if (o.clusters == "drop") return Mode::Drop;
  return Mode::Keep;
}

// The moves of --counts, keyed by residue as the file writes them.
std::vector<std::map<int, idx>> requested_counts(options const& o)
{
  return o.counts.empty() ? std::vector<std::map<int, idx>>{} : read_counts(o.counts, o.q);
}

// The engine's schedule: here the residues of the options and of the counts file become its charges.
hotrg::cut_schedule make_schedule(options const& o, charge_labels::charge_group const& group,
                                  std::vector<std::map<int, idx>> const& requested)
{
  hotrg::cut_schedule schedule;
  schedule.rule.kind = o.rule == "pairs" ? hotrg::cut_kind::conjugate_pairs : hotrg::cut_kind::global;
  schedule.rule.total = o.bond;
  schedule.rule.clusters = cluster_mode(o);
  schedule.rule.gap_window = o.gap_window;
  if (o.max_distance) schedule.rule.allowed = group.within_distance(*o.max_distance);
  for (auto const& move : requested)
    schedule.moves.push_back(group.by_charge(move));
  return schedule;
}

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
  auto const requested = requested_counts(o);
  R const K = coupling<R>(o.temperature, precision);
  auto [t, log_prefactor] =
      place(o.model == "potts" ? potts_model::block_vertex<R>(o.q, K) : clock_model::block_vertex<R>(o.q, K));
  auto const group = charge_labels::charge_group::of(t.symmetry());
  auto const schedule = make_schedule(o, group, requested);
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
  std::vector<std::map<int, idx>> moves;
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
      cuts.append(width, axis, counts_text(counts));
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
      .total = static_cast<idx>(o.bond), .clusters = cluster_mode(o), .gap_window = o.gap_window};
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
