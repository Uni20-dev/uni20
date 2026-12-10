// Shared options and output destinations for the clock and Potts HOTRG executable.
//
// The counts reader and writer, the cut schedule and the flow and level tables in
// clock_potts_hotrg_example.cpp are copies of their XY counterparts: xy_hotrg_example.cpp keeps
// them in an anonymous namespace, and upstream files stay unchanged here.  Merge point at PR
// time: one shared helper in place of the two copies.
#pragma once

#include <uni20/common/output_session.hpp>

#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{
struct options
{
    std::string model = "potts";
    int q = 3;
    std::string temperature = "1"; // T > 0 in coupling units (J = 1), K = 1/T, any model and q
    std::size_t bond = 16;
    int rounds = 4;
    std::string rule = "pairs";
    std::optional<int> max_distance = {};
    std::string counts = {}; // read D_q, one line per directional move
    std::size_t levels = 4;
    std::vector<int> rings = {1, 2, 3};
    std::size_t krylov_dimension = 8;
    std::string precision = "fp64"; // fp32, fp64, fp128 when configured
    bool check = false;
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
int run_checks(outputs& out);
} // namespace uni20::examples::clock_potts_hotrg
