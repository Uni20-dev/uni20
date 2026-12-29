/**
 * \file program_outputs.hpp
 * \brief The output destinations of the block HOTRG programs.
 */
#pragma once

#include <uni20/common/output_session.hpp>

#include <cstddef>
#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

namespace uni20::examples::program_run
{

/// \brief The destinations of a program's tables and of the counts it writes.
/// \details Every destination receives the main result.  Terminal and named JSON can also carry
///          successive tables (`multi`).  Large per-sector inventories go only to the full named
///          record (`records`).
struct outputs
{
    output_session& session;               ///< The session every table attaches to.
    std::ofstream& counts;                 ///< The file of --write-counts; open only when requested.
    std::vector<std::size_t> multi = {};   ///< Destinations that take successive tables.
    std::vector<std::size_t> records = {}; ///< Destinations that take the full named record.

    /// \brief Attach a further table to `destinations`, replaying all its rows there.
    /// \details Nothing is attached if `destinations` is empty.  The table stays open.
    /// \throws Whatever output_session::attach throws.
    template <class Table> void additional(Table& table, std::string name, std::vector<std::size_t> const& destinations)
    {
      if (!destinations.empty()) session.attach(table, std::move(name), presentation::sink_replay::all, destinations);
    }

    /// \brief Attach a complete table as additional() does, then finish it.
    /// \details The table is finished even if `destinations` is empty.
    /// \throws Whatever additional() or the table's finish() throws.
    template <class Table> void emit(Table& table, std::string name, std::vector<std::size_t> const& destinations)
    {
      this->additional(table, std::move(name), destinations);
      table.finish();
    }
};

} // namespace uni20::examples::program_run
