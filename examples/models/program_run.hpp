/**
 * \file program_run.hpp
 * \brief What the main function of a block HOTRG program does after it has checked its options.
 * \details Included by the *_cli.cpp files of the two programs only.
 */
#pragma once

#include "program_outputs.hpp"

#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_scheduler.hpp>
#include <uni20/cli/output.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::program_run
{

/// \brief The options of a program that run() acts on.
struct request
{
    std::string record = {};         ///< --record: a further named-JSON file; empty for none.
    std::string counts = {};         ///< --counts; only compared with the path of --write-counts.
    std::string write_counts = {};   ///< --write-counts: a counts file that must not exist yet; empty for none.
    bool check = false;              ///< --check: no counts file is created.
    std::optional<int> threads = {}; ///< Scheduler concurrency; oneTBB's default if empty.
};

/// \brief Open the outputs that `asked` and `output` name, run `calculate` and report the outcome.
/// \details `invocation` is the command line, kept in the run metadata.  `describe` adds the
///          program's metadata, which every output receives.  The time of `calculate`, and only of
///          it, is measured.  The counts file is created before `calculate` runs and is left as it is
///          if `calculate` fails; it is removed again if another output resolves to it.
/// \return What `calculate` returns; a value other than 0 marks the run as failed.
/// \throws std::runtime_error If the counts file cannot be created.
/// \throws std::invalid_argument If the path of --write-counts is also the path of another file.
/// \throws Whatever the outputs, `describe` or `calculate` throw.
inline int run(presentation::program_info const& program, std::vector<std::string> invocation,
               cli::output_options output, request const& asked,
               std::function<void(metadata_document&)> const& describe, std::function<int(outputs&)> const& calculate)
{
  if (!asked.record.empty()) output.exports.push_back("named-json:" + asked.record);
  std::ofstream counts;
  if (!asked.write_counts.empty())
  {
    if (!asked.check)
    {
      counts.open(asked.write_counts, std::ios::out | std::ios::noreplace);
      if (!counts) throw std::runtime_error("cannot create counts file: " + asked.write_counts);
      counts.exceptions(std::ios::failbit | std::ios::badbit);
    }
    auto check_destination = [&](std::filesystem::path const& path) {
      if (uni20::output_paths_alias(asked.write_counts, path))
      {
        // Undo the exclusive creation if another option resolves to the new counts file.
        if (counts.is_open())
        {
          counts.close();
          std::filesystem::remove(asked.write_counts);
        }
        throw std::invalid_argument("--write-counts must use a separate file from " + path.string());
      }
    };
    if (!asked.check && !asked.counts.empty()) check_destination(asked.counts);
    if (!output.path.empty()) check_destination(output.path);
    for (auto const& spec : output.exports)
      check_destination(spec.substr(spec.find(':') + 1));
  }
  uni20::async::TbbScheduler scheduler{asked.threads.value_or(int{oneapi::tbb::task_arena::automatic})};
  uni20::async::ScopedScheduler use_scheduler(&scheduler);
  uni20::run_context run(program, {.invocation = std::move(invocation)});
  describe(run.metadata());
  auto session = output.session(run.snapshot());
  outputs out{session, counts};
  // output_options registers the primary destination followed by the requested exports.
  auto route = [&](std::size_t id, std::string_view format) {
    if (format == "terminal" || format == "named-json") out.multi.push_back(id);
    if (format == "named-json") out.records.push_back(id);
  };
  if (!output.quiet || !output.path.empty()) route(0, output.format);
  for (std::size_t i = 0; i < output.exports.size(); ++i)
    route(i + 1, std::string_view(output.exports[i]).substr(0, output.exports[i].find(':')));
  int const result = run.measure([&] { return calculate(out); });
  session.finish(run.finish(result == 0 ? uni20::run_outcome::success : uni20::run_outcome::failed));
  return result;
}

/// \brief Report on standard error that the program does not run, or failed.
/// \details `app` and `program` give the report its context; `message` is the reason.
/// \return `status`, the exit status for main to return.
inline int refuse(CLI::App const& app, presentation::program_info const& program, std::string message, int status = 2)
{
  uni20::display::emit(
      cli::result_report(app, program, {.requested = cli::action::error, .message = std::move(message)}),
      uni20::display::stream::err);
  return status;
}

} // namespace uni20::examples::program_run
