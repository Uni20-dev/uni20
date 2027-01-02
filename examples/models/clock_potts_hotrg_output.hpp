// Options and entry points of the clock and Potts HOTRG executable.
#pragma once

#include "program_outputs.hpp"

#include <optional>
#include <string>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{
/// \brief The command-line options of clock_potts_hotrg_example, with its defaults.
/// \details One flow of the clock or Potts model, or the reference checks when `check` is set.
struct options
{
    std::string symmetry = "zq";          ///< "zq" (Z(q) block tensors) or "none" (spin basis, takes a field).
    std::string model = "potts";          ///< "clock" or "potts".
    int q = 3;                            ///< Number of states, at least 2.
    std::string temperature = "1";        ///< T > 0 in coupling units (J = 1), K = 1/T, any model and q.
    std::string field = "0";              ///< External field h in units of J; nonzero without symmetry only.
    std::size_t bond = 16;                ///< Target bond D; a tie is kept by default (global rule or no symmetry).
    std::optional<int> update_piece_size = {};
    int rounds = 4;                       ///< Number of y/x blocking rounds.
    std::string rule = "pairs";           ///< "pairs" or "global".
    std::string clusters = "keep";        ///< Tied cluster: "keep", "drop" or "split" (global rule or no symmetry).
    double gap_window = 0;                ///< Reach to a wide gap as a fraction of bond (global rule or no symmetry).
    std::optional<int> max_distance = {}; ///< Largest retained charge distance min(k, q - k), if any.
    std::string counts = {};              ///< File of D_q to read, one line per directional move; empty for none.
    std::size_t levels = 4;               ///< Levels per ring size and charge; 0 reads no ring.
    std::vector<int> rings = {1, 2, 3};   ///< Ring sizes in coarse tensors; fp80 and mpreal take 1 only.
    /// \brief Gram factorization: "svd", "eigh" or "selected-eigh", which lists only the leading states.
    std::string gram_cut = "selected-eigh";
    /// \brief Arnoldi basis size of the rings of two and three tensors; 0 takes the solver's default.
    /// \details The default, max(20, 6 levels + 8) within the sector, reads `levels` closely spaced
    ///          levels to the solver's tolerance.  A nonzero value is used as given, raised to
    ///          levels + 2 if smaller.
    std::size_t krylov_dimension = 0;
    std::string execution = "cpu";       ///< "cpu", or "cuda" for a run with Z(q) symmetry on one device.
    std::optional<int> cuda_device = {}; ///< Visible device ordinal for "cuda"; the first one if empty.
    /// \brief fp32, fp64, or fp80, fp128 and mpreal when configured; fp32 or fp64 with "cuda".
    std::string precision = "fp64";
    std::optional<int> bits = {}; ///< Working precision of "mpreal" in bits; 128 if empty.
    bool check = false;           ///< Run the reference checks instead of a flow.
};

/// \brief The output destinations, shared by the block HOTRG programs.
using program_run::outputs;

/// \brief Refuse a field that the options `o` cannot run, before any output is opened.
/// \throws std::invalid_argument If the field is not a finite decimal number, if it is not zero with
///         Z(q) symmetry, or if the precision is not configured in this build.
void require_field(options const& o);

/// \brief Run one flow with the options `o` and write its tables to `out`.
/// \details With Z(q) symmetry it writes the flow, cuts and levels tables, the Gram spectra in the full
///          record, and the counts file when it is open.  Without symmetry it writes the flow table only.
/// \throws std::invalid_argument If the precision is not configured in this build, for a bad
///         temperature or counts file, or if a cut keeps no state.
/// \return 0.
int calculate(options const& o, outputs& out);

/// \brief Run the reference checks in fp64, one row per item in the `checks` table of `out`.
/// \return 0 if every row passed, 1 otherwise.
int run_checks(outputs& out);
} // namespace uni20::examples::clock_potts_hotrg
