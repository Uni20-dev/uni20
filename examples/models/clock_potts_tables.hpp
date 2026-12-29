/**
 * \file clock_potts_tables.hpp
 * \brief The level table and the exact free energy of the clock and Potts programs.
 * \details Nothing here depends on how a program coarse-grains its tensor: every ring is read from a
 *          site tensor that the program gives.  The levels are those of read_ring_levels in
 *          clock_potts_hotrg.hpp.
 */
#pragma once

#include "clock_potts_hotrg.hpp"
#include "dense_tensors.hpp"
#include "program_outputs.hpp"

#include <uni20/common/data_table.hpp>
#include <uni20/core/runtime_precision.hpp>

#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::examples::clock_potts_hotrg
{

/// \brief The exact ln Z per site of the infinite lattice at zero field, where it is known here: for q = 2.
/// \details `model` is "potts" or "clock"; any other text is taken as "clock".  The value has the precision
///          of `K`.  Empty if `q` is not 2.
/// \throws std::invalid_argument For q = 2, as dense_tensors::onsager_lnz, if the coupling is not positive
///         and finite.
// The Onsager ln Z per site of sum exp(K sum s s'), 2 bonds per site, for the q = 2 models.
// The 2-state clock weight exp(K cos(pi (a - b))) = exp(K s s') is that Ising model at coupling K.
// The 2-state Potts weight exp(K delta) = exp(K / 2) exp((K / 2) s s'), so ln Z / N = K + onsager(K / 2).
template <uni20::Real R> std::optional<R> exact_lnz(std::string_view model, int q, R const& K)
{
  if (q != 2) return std::nullopt;
  namespace dense = uni20::examples::dense_tensors;
  if (model == "potts") return K + dense::onsager_lnz<R>(K / R(2));
  return dense::onsager_lnz<R>(K);
}

/// \brief What a program wants from the rings of its coarse tensors.
struct level_request
{
    int q;                        ///< Number of states of the model; the charges are the residues 0, ..., q-1.
    std::size_t levels;           ///< Levels per ring size and charge; 0 reads no ring and writes no table.
    std::vector<int> rings;       ///< Ring sizes in coarse tensors, in the order of the option.
    std::size_t krylov_dimension; ///< As for read_ring_levels.
};

/// \brief The table levels ("Ring levels") of a flow.
/// \details A program calls add() for the coarse tensor of each round, then emit() once.  The table is
///          filled unattached and goes to its destinations in emit().
/// \throws Whatever making the table throws.
template <uni20::Real R> class level_table {
    static auto make_levels(uni20::Precision precision)
    {
      // The Arnoldi residual and convergence flag of the sector repeat on each of its rows; the
      // one-tensor ring is diagonalized whole and has no residual.
      return presentation::make_data_table(
          "Ring levels", presentation::data_column<int>("log2_width"), presentation::data_column<int>("m"),
          presentation::data_column<int>("charge"), presentation::data_column<abelian_hotrg::idx>("level"),
          presentation::data_column<R>("eigenvalue").working_precision(precision),
          presentation::data_column<std::optional<R>>("X").working_precision(precision),
          presentation::data_column<std::optional<R>>("residual").scientific(3),
          presentation::data_column<bool>("converged"));
    }

  public:
    /// \brief Make the table, empty.
    /// \details `precision` is the working precision of the values.
    /// \throws Whatever making the table throws.
    level_table(uni20::Precision precision, level_request asked)
        : asked_(std::move(asked)), levels_(make_levels(precision))
    {}

    level_table(level_table const&) = delete;
    level_table& operator=(level_table const&) = delete;

    /// \brief Read the rings of the coarse tensor `t` and append their rows.
    /// \details The rows follow the ring sizes in the order of the request, then the charges 0, ..., q-1,
    ///          then the levels as read_ring_levels gives them.  `log2_width` goes to the column of that
    ///          name.  X is the scaling dimension relative to the leading charge-0 level of the same ring.
    ///          Its cell is empty if scaling_dimension gives nothing: in particular on every row of a ring
    ///          whose charge-0 sector has no level.  The residual cell is empty on the one-tensor ring.  If
    ///          the request's `levels` is 0, no ring is read and nothing is appended.
    /// \throws As read_ring_levels, and whatever appending a row throws.
    template <class Storage> void add(int log2_width, abelian_hotrg::site_tensor<R, Storage> const& t)
    {
      if (asked_.levels == 0) return;
      for (int m : asked_.rings)
      {
        auto const ring = read_ring_levels(t, m, asked_.q, asked_.levels, asked_.krylov_dimension);
        // A sector without a vacuum gives no X: scaling_dimension is empty for a vacuum of zero.
        R const vacuum = ring[0].eigenvalues.empty() ? R(0) : ring[0].eigenvalues.front();
        for (int charge = 0; charge < asked_.q; ++charge)
        {
          auto const& sector = ring[static_cast<std::size_t>(charge)];
          auto const& values = sector.eigenvalues;
          for (abelian_hotrg::idx k = 0; k < values.size(); ++k)
            levels_.append(log2_width, m, charge, k, values[k], scaling_dimension(vacuum, values[k], m),
                           sector.residual, sector.converged);
        }
      }
    }

    /// \brief Attach the table to `out.multi` under the name levels and finish it.
    /// \details The table is finished even if `out.multi` is empty.  If the request's `levels` is 0, nothing
    ///          is attached or written.  Call once.
    /// \throws Whatever program_run::outputs::emit throws.
    void emit(program_run::outputs& out)
    {
      if (asked_.levels) out.emit(levels_, "levels", out.multi);
    }

  private:
    level_request asked_;
    decltype(make_levels(std::declval<uni20::Precision>())) levels_;
};

} // namespace uni20::examples::clock_potts_hotrg
