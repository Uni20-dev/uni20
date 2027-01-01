#include "ising_trg_output.hpp"

#include <ising_trg_revision.hpp>
#include <uni20/backend/loaded_libraries.hpp>
#include <uni20/cli/output.hpp>

namespace trg = uni20::examples::ising_trg;
namespace cli = uni20::cli;

int main(int argc, char** argv)
{
  uni20::presentation::program_info const program{
      .name = "ising_trg_example",
      .description = "TRG for the square-lattice Ising model on dense tensors",
      .revision = std::string(ising_trg_build::source_revision),
      .examples = {{"ising_trg_example --bond 16 --steps 24", "One flow at the critical temperature"},
                   {"ising_trg_example --temperature 1.2 --format csv", "The flow above T_c as a CSV table"},
                   {"ising_trg_example --check", "Compare the step with its definition and with exact results"}},
      .notes = {"One step halves the number of sites and turns the lattice by 45 degrees. Sizes are reported as "
                "log2(sites); at an even step a coarse tensor is an upright square of width 2^(log2(sites)/2).",
                "Single-table formats export the flow or the checks. Use named-json for all tables."},
      .loaded_libraries = uni20::backend::loaded_libraries};
  trg::options o;
  cli::output_options output;
  CLI::App app;
  cli::configure(app, program);
  auto* flow = app.add_option_group("Flow");
  cli::add_count_option(*flow, "--bond", o.bond, "Target bond dimension (includes the entire boundary cluster)")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();
  flow->add_option("--steps", o.steps, "Number of TRG steps; a coarse tensor stands for 2^steps sites")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  flow->add_option("--temperature", o.temperature, "Positive T/Tc, parsed at the selected precision")
      ->capture_default_str();
  flow->add_option("--svd", o.svd, "Cut method (default dc-svd for host fp32, fp64 and fp128, svd otherwise)")
      ->check(CLI::IsMember({"svd", "dc-svd", "rsvd"}));
  cli::add_count_option(*flow, "--seed", o.seed, "Seed for the randomized SVD cuts")->capture_default_str();
  flow->add_option("--oversampling", o.oversampling, "Extra Gaussian columns beyond the bond and one gap value")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  flow->add_option("--power-iterations", o.power_iterations, "Stabilized power steps for rsvd")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  flow->add_option("--onsager-points", o.onsager_points, "Midpoint samples of Onsager's free energy")
      ->check(CLI::PositiveNumber)
      ->capture_default_str();

  auto* arithmetic = app.add_option_group("Arithmetic and execution");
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
  arithmetic->add_option("--precision", o.precision, "Scalar type of the flow")
      ->check(CLI::IsMember(precisions))
      ->capture_default_str();
  arithmetic->add_option("--bits", o.bits, "Binary working precision of mpreal (default 128)")
      ->check(CLI::Range(2, 1 << 20));
  arithmetic->add_option("--execution", o.execution, "Where the tensors live; cuda takes fp32 or fp64")
      ->check(CLI::IsMember({"cpu", "cuda"}))
      ->capture_default_str();
  arithmetic->add_option("--cuda-device", o.cuda_device, "Device ordinal for --execution=cuda")
      ->check(CLI::NonNegativeNumber)
      ->capture_default_str();
  app.add_flag("--check", o.check, "Run the reference checks in fp64; with --execution=cuda also the CUDA step");
  cli::add_output_options(app, output);

  auto const parsed = cli::parse(app, argc, argv, {.empty = cli::no_arguments::run});
  if (parsed.requested != cli::action::run)
  {
    uni20::display::emit(cli::result_report(app, program, parsed), parsed.destination);
    return parsed.exit_code;
  }
  try
  {
    if (o.svd.empty())
      o.svd = o.execution == "cpu" && (o.precision == "fp32" || o.precision == "fp64" || o.precision == "fp128")
                  ? "dc-svd"
                  : "svd";
    trg::validate(o);
    return trg::with_execution(o, [&] {
      uni20::run_context run(program, {.invocation = {argv, argv + argc}});
      auto& metadata = run.metadata();
      metadata.group("model", "Ising model");
      metadata.add("model", "mode", o.check ? "check" : "flow");
      metadata.add("model", "execution", o.execution);
      if (!o.check)
      {
        metadata.add("model", "temperature_over_tc", o.temperature);
        metadata.add("model", "bond", o.bond);
        metadata.add("model", "steps", o.steps);
        metadata.add("model", "svd", o.svd);
        if (o.svd == "rsvd")
        {
          metadata.add("model", "seed", o.seed);
          metadata.add("model", "oversampling", o.oversampling);
          metadata.add("model", "power_iterations", o.power_iterations);
        }
        metadata.add("model", "precision", o.precision);
        if (o.precision == "mpreal") metadata.add("model", "bits", o.bits.value_or(128));
        metadata.add("model", "onsager_points", o.onsager_points);
      }
      auto session = output.session(run.snapshot());
      trg::outputs out{session};
      // output_options registers the primary destination followed by the requested exports.
      auto route = [&](std::size_t id, std::string_view format) {
        if (format == "terminal" || format == "named-json") out.multi.push_back(id);
      };
      if (!output.quiet || !output.path.empty()) route(0, output.format);
      for (std::size_t i = 0; i < output.exports.size(); ++i)
        route(i + 1, std::string_view(output.exports[i]).substr(0, output.exports[i].find(':')));
      int const result = run.measure([&] { return o.check ? trg::run_checks(o, out) : trg::calculate(o, out); });
      session.finish(run.finish(result == 0 ? uni20::run_outcome::success : uni20::run_outcome::failed));
      return result;
    });
  }
  catch (std::exception const& error)
  {
    uni20::display::emit(cli::result_report(app, program, {.requested = cli::action::error, .message = error.what()}),
                         uni20::display::stream::err);
    return 2;
  }
}
