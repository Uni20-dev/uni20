#include "clock_potts_hotrg_output.hpp"
#include "hotrg_cuda.hpp"

#include <clock_potts_hotrg_revision.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/backend/loaded_libraries.hpp>
#include <uni20/cli/output.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace cp = uni20::examples::clock_potts_hotrg;
namespace cli = uni20::cli;

int main(int argc, char** argv)
{
  uni20::presentation::program_info const program{
      .name = "clock_potts_hotrg_example",
      .description = "HOTRG for the square-lattice q-state clock and Potts models on Z(q) block tensors, or without "
                     "symmetry in a field",
      .revision = std::string(clock_potts_hotrg_build::source_revision),
      .examples =
          {{"clock_potts_hotrg_example --model potts --q 3 --bond 32", "One flow of the three-state Potts model"},
           {"clock_potts_hotrg_example --model clock --q 5 --temperature 1.0 --record flow.json",
            "A five-state clock flow with the full record"},
           {"clock_potts_hotrg_example --symmetry none --model clock --q 3 --temperature 1.25 --field 0.2 --bond 8",
            "A flow without symmetry in a field, with the magnetization and the energy"}},
      .notes = {"Widths are reported as log2(L). A ring of m coarse tensors has circumference m times L.",
                "Charges are the residues 0 .. q-1. Single-table formats export the flow, the cuts, the levels, or "
                "the checks. Use named-json for all tables.",
                "Without symmetry the flow is in the spin basis and takes an external field. It prints the flow only, "
                "with the magnetization and the energy per site; --clusters resolves a tie at its cut."},
      .loaded_libraries = uni20::backend::loaded_libraries};
  cp::options o;
  cli::output_options output;
  std::string record, counts_path;
  CLI::App app;
  cli::configure(app, program);
  auto* flow = app.add_option_group("Flow");
  flow->add_option("--symmetry", o.symmetry, "Z(q) block tensors, or no symmetry, in the spin basis")
      ->check(CLI::IsMember({"zq", "none"}))
      ->capture_default_str();
  flow->add_option("--model", o.model, "The model: clock or Potts")
      ->check(CLI::IsMember({"clock", "potts"}))
      ->capture_default_str();
  // The long name q matches the short name of --quiet only when both are configurable.
  flow->add_option("--q", o.q, "Number of states, at least 2")
      ->check(CLI::Range(2, 1 << 30))
      ->configurable(false)
      ->capture_default_str();
  flow->add_option("--temperature", o.temperature, "Positive temperature in coupling units (J = 1)")
      ->capture_default_str();
  flow->add_option("--field", o.field, "External field in units of J, of either sign (with --symmetry=none)")
      ->capture_default_str();
  cli::add_count_option(
      *flow, "--bond", o.bond,
      "Target bond dimension (the global rule and a run without symmetry keep a tied cluster by default)")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  flow->add_option("--rounds", o.rounds, "Number of y/x blocking rounds")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  flow->add_option("--rule", o.rule, "Select states in conjugate pairs or globally")
      ->check(CLI::IsMember({"pairs", "global"}))
      ->capture_default_str();
  auto* clusters =
      flow->add_option("--clusters", o.clusters, "Resolve a tied cluster at the cut (global rule, or no symmetry)")
          ->check(CLI::IsMember({"keep", "drop", "split"}))
          ->capture_default_str();
  auto* gap_window =
      flow->add_option("--gap-window", o.gap_window,
                       "Move the cut to a wide gap within this fraction of the bond (global rule, or no symmetry)")
          ->check(CLI::Range(0.0, 1.0))
          ->capture_default_str();
  flow->add_option("--max-distance", o.max_distance, "Largest retained charge distance min(k, q - k)")
      ->check(CLI::NonNegativeNumber);
  flow->add_option("--counts", o.counts, "Read sector counts, one line per directional move");
  flow->add_option("--write-counts", counts_path, "Write replayable sector counts to a new file");
  cli::add_count_option(*flow, "--levels", o.levels, "Final levels per ring size and charge")->capture_default_str();
  flow->add_option("--rings", o.rings,
                   "Ring sizes in coarse tensors (fp80 and mpreal read the ring of one tensor only)")
      ->delimiter(',')
      ->check(CLI::Range(1, 3))
      ->capture_default_str();
  cli::add_count_option(app, "--krylov-dimension", o.krylov_dimension,
                        "Arnoldi basis size of rings 2 and 3 (0: the solver default max(20, 6 levels + 8); "
                        "otherwise at least levels + 2)")
      ->capture_default_str();
  app.add_option("--execution", o.execution, "Storage and execution of the flow and the rings (cuda: Z(q) only)")
      ->check(CLI::IsMember({"cpu", "cuda"}))
      ->capture_default_str();
  app.add_option("--cuda-device", o.cuda_device, "Visible device ordinal for CUDA execution (default 0)")
      ->check(CLI::NonNegativeNumber);
  std::vector<std::string> precisions{"fp32", "fp64"};
#if UNI20_HAS_MPLAPACK_FLOAT80
  precisions.push_back("fp80");
#endif
#if UNI20_HAS_MPLAPACK_FLOAT128
  precisions.push_back("fp128");
#endif
#if UNI20_HAS_MPLAPACK_MPREAL
  precisions.push_back("mpreal");
#endif
  app.add_option("--precision", o.precision, "Scalar precision of the flow")
      ->check(CLI::IsMember(precisions))
      ->capture_default_str();
  app.add_option("--bits", o.bits, "Binary working precision of mpreal (default 128)")->check(CLI::Range(2, 1 << 20));
  app.add_flag("--check", o.check, "Run the independent reference checks in fp64");
  cli::add_output_options(app, output);
  app.add_option("--record", record, "Additional named-JSON file with the complete scientific record")->group("Output");

  auto const parsed = cli::parse(app, argc, argv, {.empty = cli::no_arguments::run});
  if (parsed.requested != cli::action::run)
  {
    uni20::display::emit(cli::result_report(app, program, parsed), parsed.destination);
    return parsed.exit_code;
  }
  try
  {
    if (o.symmetry == "none")
    {
      for (char const* option :
           {"--rule", "--max-distance", "--counts", "--write-counts", "--levels", "--rings", "--krylov-dimension"})
        if (app.count(option)) throw std::invalid_argument(std::string(option) + " applies with --symmetry=zq only");
    }
    else if (clusters->count() && o.rule != "global")
      throw std::invalid_argument("--clusters requires --rule=global");
    else if (gap_window->count() && o.rule != "global")
      throw std::invalid_argument("--gap-window requires --rule=global");
    if (o.gap_window > 0 && o.clusters == "split")
      throw std::invalid_argument("--gap-window requires --clusters=keep or drop");
    if (o.bits && o.precision != "mpreal") throw std::invalid_argument("--bits requires --precision=mpreal");
    // The rings of two and three tensors are read by Arnoldi, which these two types do not have.
    if (!o.check && (o.precision == "fp80" || o.precision == "mpreal"))
    {
      if (!app.count("--rings"))
        o.rings = {1};
      else if (std::ranges::any_of(o.rings, [](int m) { return m != 1; }))
        throw std::invalid_argument("--rings: fp80 and mpreal read the ring of one tensor only");
    }
    cp::require_field(o);
    if (o.execution == "cuda")
    {
      if (o.symmetry == "none") throw std::invalid_argument("--execution=cuda applies with --symmetry=zq only");
      if (o.check) throw std::invalid_argument("--check runs the independent CPU reference checks");
      if (!uni20::examples::hotrg_cuda::device_present(o.precision, o.cuda_device.value_or(0)))
      {
        uni20::display::emit(
            cli::result_report(app, program, {.requested = cli::action::error, .message = "No CUDA device available"}),
            uni20::display::stream::err);
        return 77;
      }
    }
    else if (o.cuda_device)
      throw std::invalid_argument("--cuda-device requires --execution=cuda");
    {
      auto sizes = o.rings;
      std::ranges::sort(sizes);
      if (std::adjacent_find(sizes.begin(), sizes.end()) != sizes.end())
        throw std::invalid_argument("each ring size may be requested only once");
    }
    if (!record.empty()) output.exports.push_back("named-json:" + record);
    std::ofstream counts;
    if (!counts_path.empty())
    {
      if (!o.check)
      {
        counts.open(counts_path, std::ios::out | std::ios::noreplace);
        if (!counts) throw std::runtime_error("cannot create counts file: " + counts_path);
        counts.exceptions(std::ios::failbit | std::ios::badbit);
      }
      auto check_destination = [&](std::filesystem::path const& path) {
        if (uni20::output_paths_alias(counts_path, path))
        {
          // Undo the exclusive creation if another option resolves to the new counts file.
          if (counts.is_open())
          {
            counts.close();
            std::filesystem::remove(counts_path);
          }
          throw std::invalid_argument("--write-counts must use a separate file from " + path.string());
        }
      };
      if (!o.check && !o.counts.empty()) check_destination(o.counts);
      if (!output.path.empty()) check_destination(output.path);
      for (auto const& spec : output.exports)
        check_destination(spec.substr(spec.find(':') + 1));
    }
    uni20::async::TbbScheduler scheduler;
    uni20::async::ScopedScheduler use_scheduler(&scheduler);
    uni20::run_context run(program, {.invocation = {argv, argv + argc}});
    auto& metadata = run.metadata();
    metadata.group("model", "Clock and Potts model");
    metadata.add("model", "mode", o.check ? "check" : "flow");
    if (!o.check && o.symmetry == "none")
    {
      metadata.add("model", "symmetry", o.symmetry);
      metadata.add("model", "model", o.model);
      metadata.add("model", "q", o.q);
      metadata.add("model", "temperature", o.temperature);
      metadata.add("model", "field", o.field);
      metadata.add("model", "bond", o.bond);
      metadata.add("model", "clusters", o.clusters);
      metadata.add("model", "gap_window", o.gap_window);
      metadata.add("model", "precision", o.precision);
      if (o.precision == "mpreal") metadata.add("model", "bits", o.bits.value_or(128));
      metadata.add("model", "rounds", o.rounds);
    }
    else if (!o.check)
    {
      metadata.add("model", "model", o.model);
      metadata.add("model", "q", o.q);
      metadata.add("model", "temperature", o.temperature);
      metadata.add("model", "bond", o.bond);
      metadata.add("model", "rule", o.rule);
      if (o.rule == "global")
      {
        metadata.add("model", "clusters", o.clusters);
        metadata.add("model", "gap_window", o.gap_window);
      }
      metadata.add("model", "precision", o.precision);
      if (o.precision == "mpreal") metadata.add("model", "bits", o.bits.value_or(128));
      metadata.add("model", "rounds", o.rounds);
      if (o.max_distance) metadata.add("model", "max_distance", *o.max_distance);
    }
    if (!o.check) metadata.add("model", "execution", o.execution);
    if (o.execution == "cuda") metadata.add("model", "cuda_device", o.cuda_device.value_or(0));
    auto session = output.session(run.snapshot());
    cp::outputs out{session, counts};
    // output_options registers the primary destination followed by the requested exports.
    auto route = [&](std::size_t id, std::string_view format) {
      if (format == "terminal" || format == "named-json") out.multi.push_back(id);
      if (format == "named-json") out.records.push_back(id);
    };
    if (!output.quiet || !output.path.empty()) route(0, output.format);
    for (std::size_t i = 0; i < output.exports.size(); ++i)
      route(i + 1, std::string_view(output.exports[i]).substr(0, output.exports[i].find(':')));
    int const result = run.measure([&] { return o.check ? cp::run_checks(out) : cp::calculate(o, out); });
    session.finish(run.finish(result == 0 ? uni20::run_outcome::success : uni20::run_outcome::failed));
    return result;
  }
  catch (std::exception const& error)
  {
    uni20::display::emit(cli::result_report(app, program, {.requested = cli::action::error, .message = error.what()}),
                         uni20::display::stream::err);
    return 2;
  }
}
