// Shared options and output destinations for the Ising TRG executable.
#pragma once

#include <uni20/common/output_session.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace uni20::examples::ising_trg
{
struct options
{
    std::size_t bond = 16;
    int steps = 16;
    std::string temperature = "1";
    std::string svd;
    std::uint64_t seed = 1;
    std::ptrdiff_t oversampling = 8;
    std::ptrdiff_t power_iterations = 3;
    std::string precision = "fp64";
    std::optional<int> bits = {};
    int onsager_points = 400000;
    std::string execution = "cpu";
    int cuda_device = 0;
    bool check = false;
};

// Every destination receives the main result: the flow, or the table of checks. Terminal and
// named JSON can also carry the tables that follow it.
struct outputs
{
    output_session& session;
    std::vector<std::size_t> multi = {};

    template <class Table> void additional(Table& table, std::string name)
    {
      if (!multi.empty()) session.attach(table, std::move(name), presentation::sink_replay::all, multi);
    }
};

// The exit status when the requested CUDA device does not exist; CTest reads it as a skip.
inline constexpr int no_cuda_device = 77;

// Reject a combination of options no build or no scalar type can run, before anything is written.
void validate(options const& o);

// Run on the host, or with the CUDA runtime initialized on the requested device for as long as
// `run` lasts, in both cases with a TbbScheduler of the default concurrency. Returns
// `no_cuda_device` without calling `run` when that device cannot be used.
int with_execution(options const& o, std::function<int()> const& run);

int calculate(options const& o, outputs& out);
int run_checks(options const& o, outputs& out);
} // namespace uni20::examples::ising_trg
