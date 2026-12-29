// Shared options and output destinations for the XY HOTRG executable.
#pragma once

#include <uni20/common/output_session.hpp>

#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace uni20::examples::xy_hotrg
{
struct options
{
    int window = 2;
    std::size_t bond = 9;
    std::string temperature = "0.893";
    int rounds = 4;
    std::string rule = "pairs";
    std::string clusters = "keep";
    double gap_window = 0;
    std::string gram_cut = "svd";
    std::optional<int> max_charge = {};
    std::string counts = {};
    std::size_t levels = 4;
    std::vector<int> block_rings = {};
    bool locate = false;
    std::string t_ref = "0.893", t_min = "0.880", t_max = "0.906", t_step = "0.002";
    std::vector<int> rings = {1, 2, 3};
    std::size_t krylov_dimension = 8;
    bool dense = false;
    std::optional<int> block_threads = {};
    std::string execution = "cpu";
    std::optional<int> cuda_device = {};
    /// \brief fp32, fp64, or fp80, fp128 and mpreal when configured; fp32 or fp64 with "cuda".
    std::string precision = "fp64";
    std::optional<int> bits = {}; ///< Working precision of "mpreal" in bits; 128 if empty.
    bool check = false;
    bool profile = false;
};

// Every destination receives the main result. Terminal and named JSON can also carry
// successive tables. Large per-sector inventories go only to the full named record.
struct outputs
{
    output_session& session;
    std::ofstream& counts;
    std::vector<std::size_t> multi = {};
    std::vector<std::size_t> records = {};

    template <class Table> void additional(Table& table, std::string name, std::vector<std::size_t> const& destinations)
    {
      if (!destinations.empty()) session.attach(table, std::move(name), presentation::sink_replay::all, destinations);
    }
};

int calculate(options const& o, outputs& out);
/// \brief A flow or the dense comparison in fp80 or mpreal.
/// \throws std::invalid_argument If this build does not have the type of --precision.
int calculate_wide(options const& o, outputs& out);
int run_checks(outputs& out);
} // namespace uni20::examples::xy_hotrg
