#include "hotrg_cuda.hpp"
#include "program_run.hpp"
#include "xy_hotrg_output.hpp"

#include <uni20/backend/loaded_libraries.hpp>
#include <uni20/cli/output.hpp>
#include <xy_hotrg_revision.hpp>

#include <algorithm>

namespace xy = uni20::examples::xy_hotrg;
namespace cli = uni20::cli;
namespace program_run = uni20::examples::program_run;

int main(int argc, char** argv)
{
  uni20::presentation::program_info const program{
      .name = "xy_hotrg_example",
      .description = "HOTRG for the square-lattice XY model on U(1) block tensors",
      .revision = std::string(xy_hotrg_build::source_revision),
      .examples = {{"xy_hotrg_example --window 4 --bond 32", "One flow near the BKT transition"},
                   {"xy_hotrg_example --locate --rings 1,2 --record scan.json", "Level spectroscopy with frozen cuts"}},
      .notes = {"Widths are reported as log2(L). A ring of m coarse tensors has circumference m times L.",
                "Single-table formats export the flow, the crossings, or the checks. Use named-json for all tables."},
      .loaded_libraries = uni20::backend::loaded_libraries};
  xy::options o;
  cli::output_options output;
  std::string record, counts_path;
  CLI::App app;
  cli::configure(app, program);
  auto* flow = app.add_option_group("Flow");
  flow->add_option("--window", o.window, "Fourier window M on each vertex leg")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  cli::add_count_option(*flow, "--bond", o.bond, "Target bond dimension (a global cut keeps a tied cluster by default)")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  flow->add_option("--temperature", o.temperature, "Positive temperature in coupling units")->capture_default_str();
  flow->add_option("--update-piece-size", o.update_piece_size, "Maximum new bond states per block update")
      ->check(CLI::PositiveNumber);
  flow->add_option("--rounds", o.rounds, "Number of y/x blocking rounds")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  auto* gram_cut = flow->add_option("--gram-cut", o.gram_cut, "Gram factorization (--dense uses svd)")
                       ->check(CLI::IsMember({"svd", "eigh", "selected-eigh"}))
                       ->capture_default_str();
  auto* rule = flow->add_option("--rule", o.rule, "Select states in conjugate pairs or globally")
                   ->check(CLI::IsMember({"pairs", "global"}))
                   ->capture_default_str();
  flow->add_option("--max-charge", o.max_charge, "Largest retained absolute charge")->check(CLI::NonNegativeNumber);
  auto* clusters = flow->add_option("--clusters", o.clusters, "Resolve a tied cluster at the global cut")
                       ->check(CLI::IsMember({"keep", "drop", "split"}))
                       ->capture_default_str();
  auto* gap_window = flow->add_option("--gap-window", o.gap_window,
                                      "Move the global cut to a wide gap within this fraction of the bond")
                         ->check(CLI::Range(0.0, 1.0))
                         ->capture_default_str();
  flow->add_option("--counts", o.counts, "Read sector counts, one line per directional move");
  flow->add_option("--write-counts", counts_path, "Write replayable sector counts to a new file");
  cli::add_count_option(*flow, "--levels", o.levels, "Final one-tensor levels per displayed charge")
      ->capture_default_str();
  flow->add_option("--block-rings", o.block_rings, "Also read these multi-tensor rings (not in fp80 or mpreal)")
      ->delimiter(',')
      ->check(CLI::Range(2, 3));

  auto* scan = app.add_option_group("Level spectroscopy");
  scan->add_flag("--locate", o.locate, "Locate crossings of the periodic and twisted levels (not in fp80 or mpreal)");
  scan->add_option("--t-ref", o.t_ref, "Temperature at which sector counts are frozen")->capture_default_str();
  scan->add_option("--t-min", o.t_min, "First grid temperature")->capture_default_str();
  scan->add_option("--t-max", o.t_max, "Upper temperature bound")->capture_default_str();
  scan->add_option("--t-step", o.t_step, "Positive grid spacing")->capture_default_str();
  scan->add_option("--rings", o.rings, "Ring sizes in coarse tensors")
      ->delimiter(',')
      ->check(CLI::Range(1, 3))
      ->capture_default_str();
  cli::add_count_option(app, "--krylov-dimension", o.krylov_dimension, "Arnoldi basis size (0 uses the solver default)")
      ->capture_default_str();
  auto* threads =
      app.add_option("--block-threads", o.block_threads,
                     "Use parallel packed CPU blocks with N scheduler participants (default serial storage)")
          ->check(CLI::PositiveNumber);
  app.add_option("--execution", o.execution, "Storage and execution for the flow or scan")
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
  app.add_option("--precision", o.precision, "Scalar precision of the flow or scan")
      ->check(CLI::IsMember(precisions))
      ->capture_default_str();
  app.add_option("--bits", o.bits, "Binary working precision of mpreal (default 128)")->check(CLI::Range(2, 1 << 20));
  app.add_flag("--check", o.check, "Run the independent reference checks in fp64")->excludes("--locate");
  app.add_flag("--profile", o.profile, "Report phase times and, for block tensors, calls and copied bytes")
      ->excludes("--check");
  auto* dense =
      app.add_flag("--dense", o.dense, "Expand the scaled vertex and time dense CPU rounds with a global SVD cut");
  dense->excludes("--max-charge", "--counts", "--write-counts", "--levels", "--block-rings", "--locate", "--rings",
                  "--t-ref", "--t-min", "--t-max", "--t-step", "--krylov-dimension", "--block-threads", "--check");
  threads->excludes("--check");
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
    if (o.dense)
    {
      if (o.update_piece_size) throw std::invalid_argument("--update-piece-size requires the block engine");
      if (!rule->count()) o.rule = "global";
      if (!gram_cut->count()) o.gram_cut = "svd";
      if (o.rule != "global" || o.gram_cut != "svd" || o.execution != "cpu")
        throw std::invalid_argument("--dense requires --execution=cpu, --rule=global and --gram-cut=svd");
    }
    if (clusters->count() && o.rule != "global") throw std::invalid_argument("--clusters requires --rule=global");
    if (gap_window->count() && o.rule != "global") throw std::invalid_argument("--gap-window requires --rule=global");
    if (o.gap_window > 0 && o.clusters == "split")
      throw std::invalid_argument("--gap-window requires --clusters=keep or drop");
    if (o.bits && o.precision != "mpreal") throw std::invalid_argument("--bits requires --precision=mpreal");
    // The temperature scan and the rings of two and three tensors are built for the LAPACK types only.
    if (!o.check && (o.precision == "fp80" || o.precision == "mpreal"))
    {
      if (o.locate) throw std::invalid_argument("--locate needs --precision=fp32, fp64 or fp128");
      if (!o.block_rings.empty()) throw std::invalid_argument("--block-rings needs --precision=fp32, fp64 or fp128");
    }
    if (o.execution == "cuda")
    {
      if (o.block_threads) throw std::invalid_argument("--block-threads requires --execution=cpu");
      if (o.check) throw std::invalid_argument("--check runs the independent CPU reference checks");
      if (!uni20::examples::hotrg_cuda::device_present(o.precision, o.cuda_device.value_or(0)))
      {
        return program_run::refuse(app, program, "No CUDA device available", 77);
      }
    }
    else if (o.cuda_device)
      throw std::invalid_argument("--cuda-device requires --execution=cuda");
    for (auto sizes : {o.rings, o.block_rings})
    {
      std::ranges::sort(sizes);
      if (std::adjacent_find(sizes.begin(), sizes.end()) != sizes.end())
        throw std::invalid_argument("each ring size may be requested only once");
    }
    auto describe = [&](uni20::metadata_document& metadata) {
      metadata.group("model", "XY model");
      if (o.update_piece_size && !o.check) metadata.add("model", "update_piece_size", *o.update_piece_size);
      metadata.add("model", "mode", o.check ? "check" : o.locate ? "locate" : "flow");
      if (!o.check)
      {
        metadata.add("model", "window", o.window);
        metadata.add("model", "bond", o.bond);
        metadata.add("model", "rule", o.rule);
        if (o.rule == "global")
        {
          metadata.add("model", "clusters", o.clusters);
          metadata.add("model", "gap_window", o.gap_window);
        }
        metadata.add("model", "gram_cut", o.gram_cut);
        metadata.add("model", "precision", o.precision);
        if (o.precision == "mpreal") metadata.add("model", "bits", o.bits.value_or(128));
        metadata.add("model", "execution", o.execution);
        if (o.block_threads) metadata.add("model", "block_threads", *o.block_threads);
        if (o.dense) metadata.add("model", "dense", true);
        if (o.execution == "cuda") metadata.add("model", "cuda_device", o.cuda_device.value_or(0));
        metadata.add("model", "rounds", o.rounds);
        if (o.max_charge) metadata.add("model", "max_charge", *o.max_charge);
        if (o.locate)
        {
          metadata.add("model", "t_ref", o.t_ref);
          metadata.add("model", "t_min", o.t_min);
          metadata.add("model", "t_max", o.t_max);
          metadata.add("model", "t_step", o.t_step);
        }
        else
          metadata.add("model", "temperature", o.temperature);
      }
    };
    return program_run::run(
        program, {argv, argv + argc}, output,
        {.record = record,
         .counts = o.counts,
         .write_counts = counts_path,
         .check = o.check,
         .threads = o.block_threads},
        describe, [&](program_run::outputs& out) { return o.check ? xy::run_checks(out) : xy::calculate(o, out); });
  }
  catch (std::exception const& error)
  {
    return program_run::refuse(app, program, error.what());
  }
}
