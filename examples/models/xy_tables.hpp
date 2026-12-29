/**
 * \file xy_tables.hpp
 * \brief The temperature grid and the level tables of the XY programs.
 * \details Nothing here depends on how a program coarse-grains its tensor: every ring is read from a
 *          site tensor that the program gives.  The levels are those of xy_hotrg_spectroscopy.hpp.
 */
#pragma once

#include "charge_labels.hpp"
#include "program_outputs.hpp"
#include "xy_hotrg_spectroscopy.hpp"

#include <uni20/common/data_table.hpp>
#include <uni20/core/scalar_io.hpp>

#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace uni20::examples::xy_hotrg
{

/// \brief A value as a table cell, empty if the value is not finite.
/// \details The cell of a level that is not there, and of a result that was not found, is empty.
/// \throws Whatever copying the value throws.
template <class R> std::optional<R> present(R value)
{
  return isfinite(value) ? std::optional<R>(value) : std::nullopt;
}

/// \brief The finite, positive number of an option's text.
/// \details Only mpreal reads the text at `precision`; the other types ignore it.
/// \throws std::invalid_argument If the number is not finite and positive; the message names `option`.
///         Also whatever parse_real throws for text that is not a number.
template <class R> R positive(std::string const& token, std::string_view option, uni20::Precision precision)
{
  // Only mpreal parses at a working precision.
  R const value = [&] {
    if constexpr (requires { parse_real<R>(token, precision); })
      return parse_real<R>(token, precision);
    else
      return parse_real<R>(token);
  }();
  if (!(value > R(0)) || !isfinite(value))
    throw std::invalid_argument(std::string(option) + " must be finite and positive");
  return value;
}

/// \brief The temperatures of a scan, from the texts of --t-min, --t-max and --t-step.
/// \details The grid starts at t_min and ascends in steps of t_step up to t_max, at the native precision
///          of R.  An endpoint rounded a few ulps beyond t_max is included as t_max.
/// \throws std::invalid_argument As positive(), for each of the three texts in this order; if t_max does not
///         exceed t_min; or if t_step does not advance the grid.  The messages name the options.
template <class R>
std::vector<R> temperature_grid(std::string const& t_min, std::string const& t_max, std::string const& t_step)
{
  auto const p = uni20::native_precision<R>();
  R const low = positive<R>(t_min, "--t-min", p), high = positive<R>(t_max, "--t-max", p),
          step = positive<R>(t_step, "--t-step", p);
  if (!(high > low)) throw std::invalid_argument("--t-max must exceed --t-min at the selected precision");
  std::vector<R> grid{low};
  // Include an endpoint rounded a few ulps beyond high, without adding another grid point.
  R const tolerance = std::min(step / R(4), uni20::numeric_limits<R>::epsilon() * high * R(4));
  while (grid.back() < high)
  {
    R const next = low + R(grid.size()) * step;
    if (next > high && next - high > tolerance) break;
    if (!(next > grid.back()))
      throw std::invalid_argument("--t-step does not advance the grid at the selected precision");
    grid.push_back(std::min(next, high));
  }
  return grid;
}

/// \brief What a program wants from the rings of its coarse tensors.
struct ring_request
{
    int rounds;                   ///< The one-tensor ring of this round goes to final_levels.
    std::size_t levels;           ///< Rows for each charge in final_levels.
    std::vector<int> block_rings; ///< Sizes of the multi-tensor rings, in the order of the option.
    std::size_t krylov_dimension; ///< Krylov dimension of the multi-tensor rings.
    bool record;                  ///< Whether to fill ring_eigenvalues.
};

/// \brief The tables ring_eigenvalues, final_levels and block_rings of a flow.
/// \details A program calls add_one_tensor() once for the coarse tensor of each round, before it appends
///          the flow row of that round, which takes the two leading dimensions from the result.  It calls
///          add_multi_tensor() for the same tensor after the other rows of the round, so that a failing
///          Arnoldi run still leaves the flow row on the screen.  A dimension that belongs to a level
///          which is not there is an empty cell.  The tables are filled unattached and go to their
///          destinations in emit().  A session refers to an attached table, so the object must live as
///          long as the function that calls emit().
/// \throws Whatever making a table throws.
template <uni20::Real R> class ring_tables {
    static auto make_ring_eigenvalues(uni20::Precision precision)
    {
      return presentation::make_data_table(
          "One-tensor transfer spectrum", presentation::data_column<int>("log2_width"),
          presentation::data_column<int>("charge"), presentation::data_column<idx>("level"),
          presentation::data_column<R>("eigenvalue").working_precision(precision),
          presentation::data_column<std::optional<R>>("dimension").working_precision(precision));
    }

    static auto make_final_levels(uni20::Precision precision)
    {
      return presentation::make_data_table(
          "Final one-tensor ring", presentation::data_column<int>("charge"), presentation::data_column<idx>("level"),
          presentation::data_column<std::optional<R>>("dimension").working_precision(precision));
    }

    static auto make_block_rings()
    {
      return presentation::make_data_table(
          "Multi-tensor rings", presentation::data_column<int>("log2_width"), presentation::data_column<int>("m"),
          presentation::data_column<int>("charge"), presentation::data_column<bool>("twisted"),
          presentation::data_column<idx>("level"), presentation::data_column<std::optional<R>>("dimension"),
          presentation::data_column<R>("max_residual"));
    }

  public:
    /// \brief Make the three tables, empty.
    /// \details `precision` is the working precision of the values.
    /// \throws Whatever making a table throws.
    ring_tables(uni20::Precision precision, ring_request asked)
        : precision_(precision), asked_(std::move(asked)), ring_eigenvalues_(make_ring_eigenvalues(precision)),
          final_levels_(make_final_levels(precision)), block_rings_(make_block_rings())
    {}

    ring_tables(ring_tables const&) = delete;
    ring_tables& operator=(ring_tables const&) = delete;

    /// \brief The leading scaling dimensions of charge 0 and charge 1, for the flow row.
    struct leading
    {
        std::optional<R> x_q0; ///< Second level of charge 0; empty if it is not there.
        std::optional<R> x_q1; ///< First level of charge 1; empty if it is not there.
    };

    /// \brief Read the ring of one tensor.
    /// \details All its levels go to ring_eigenvalues if the request says `record`.  If `log2_width` is the
    ///          request's `rounds`, the first `levels` levels of the charges 0, 1 and 2 go to final_levels.
    ///          `group` is the charge group of the symmetry of `t`.
    /// \throws Whatever abelian_hotrg::ring_levels, the labelling of its charges and the appending of rows
    ///         throw.
    template <class Storage>
    leading add_one_tensor(int log2_width, hotrg::site_tensor<R, Storage> const& t,
                           charge_labels::charge_group const& group)
    {
      auto const ring = group.by_label(hotrg::ring_levels(t).eigenvalues);
      auto at = [&](int q, idx k) {
        auto const it = ring.find(q);
        return it == ring.end() || k >= it->second.size() ? missing<R>(precision_) : it->second[k];
      };
      R const vacuum = at(0, 0);
      auto dim = [&](R value) { return present(scaling_dimension(vacuum, value, 1)); };
      for (auto const& [q, values] : ring)
        for (idx k = 0; k < values.size(); ++k)
        {
          if (asked_.record) ring_eigenvalues_.append(log2_width, q, k, values[k], dim(values[k]));
          if (log2_width == asked_.rounds && q >= 0 && q <= 2 && k < asked_.levels)
            final_levels_.append(q, k, dim(values[k]));
        }
      return {dim(at(0, 1)), dim(at(1, 0))};
    }

    /// \brief Read the rings of the request's `block_rings` sizes and add their rows to block_rings.
    /// \details The rings are read by Arnoldi, which needs a LAPACK type: for any other type, as for an
    ///          empty list of sizes, nothing is added.
    /// \throws Whatever read_sectors and the appending of rows throw.
    template <class Storage>
    void add_multi_tensor([[maybe_unused]] int log2_width, [[maybe_unused]] hotrg::site_tensor<R, Storage> const& t)
    {
      // The rings of two and three tensors are read by Arnoldi, which needs a LAPACK type.
      if constexpr (uni20::LapackReal<R>)
      {
        for (int m : asked_.block_rings)
        {
          auto const levels = read_sectors(t, m, asked_.krylov_dimension);
          auto append = [&](int q, bool twist, auto const& values) {
            for (idx k = 0; k < values.size(); ++k)
              block_rings_.append(log2_width, m, q, twist, k, present(values[k]), levels.residual);
          };
          append(0, false, levels.p0);
          append(1, false, levels.p1);
          append(2, false, levels.p2);
          append(0, true, levels.t0);
          append(1, true, levels.t1);
        }
      }
    }

    /// \brief Attach the tables to their destinations and finish them.
    /// \details ring_eigenvalues goes to `out.records`; then final_levels to `out.multi`, if the request's
    ///          `rounds` and `levels` are not 0; then block_rings to `out.multi`, if a size was asked for.
    ///          Call once.
    /// \throws Whatever program_run::outputs::emit throws.
    void emit(program_run::outputs& out)
    {
      out.emit(ring_eigenvalues_, "ring_eigenvalues", out.records);
      if (asked_.rounds && asked_.levels) out.emit(final_levels_, "final_levels", out.multi);
      if (!asked_.block_rings.empty()) out.emit(block_rings_, "block_rings", out.multi);
    }

  private:
    uni20::Precision precision_;
    ring_request asked_;
    decltype(make_ring_eigenvalues(std::declval<uni20::Precision>())) ring_eigenvalues_;
    decltype(make_final_levels(std::declval<uni20::Precision>())) final_levels_;
    decltype(make_block_rings()) block_rings_;
};

/// \brief The readings W, V, V2 and X1 of a temperature scan, and the table of their crossings.
/// \details A program calls add() for each temperature of an ascending grid, each of its rounds and each
///          ring size, then emit() with that grid.
/// \throws Whatever allocating the readings throws.
template <uni20::Real R> class crossing_readings {
  public:
    /// \brief Make room for the ring sizes `rings`, in the order of the option, and `rounds` rounds.
    /// \throws Whatever allocating the readings throws.
    crossing_readings(std::vector<int> rings, int rounds) : rings_(std::move(rings))
    {
      for (int m : rings_)
        readings_[m].resize(static_cast<idx>(rounds));
    }

    /// \brief The levels of one coarse tensor on one ring.  A level which is not there is a NaN.
    struct reading
    {
        R w;        ///< Periodic charge 2.
        R v;        ///< Twisted charge 0, first level.
        R v2;       ///< Twisted charge 0, second level.
        R x1;       ///< Periodic charge 1.
        R residual; ///< Largest Arnoldi residual; 0 on the one-tensor ring.
    };

    /// \brief Read the ring of `m` copies of `t` and keep the four levels for the crossings.
    /// \details `round` counts from 0.
    /// \pre `m` is one of the ring sizes, `round` is below the number of rounds, and the temperatures of one
    ///      round and size are added in the order of the grid.
    /// \throws Whatever read_sectors throws.
    template <class Storage>
    reading add(std::size_t round, int m, hotrg::site_tensor<R, Storage> const& t, std::size_t krylov_dimension)
    {
      auto const levels = read_sectors(t, m, krylov_dimension);
      auto get = [&](auto const& values, idx k) { return k < values.size() ? values[k] : none_; };
      reading const read{get(levels.p2, 0), get(levels.t0, 0), get(levels.t0, 1), get(levels.p1, 0), levels.residual};
      auto& line = readings_[m][round];
      line.w.push_back(read.w);
      line.v.push_back(read.v);
      line.v2.push_back(read.v2);
      line.x1.push_back(read.x1);
      return read;
    }

    /// \brief Find the crossings on `grid` and write the table crossings.
    /// \details There is one row for each ring size and round: the crossing of W and V, and the zero of the
    ///          invariant of Ueda and Oshikawa.  What was not found is an empty cell.  The table is the main
    ///          result of a scan: it is attached to `out.session` itself, so it reaches every destination and
    ///          single-table formats export it.  Call once.
    /// \pre Every ring size and round has one reading for each point of `grid`.
    /// \throws Whatever making, attaching and filling the table throw.
    void emit(std::vector<R> const& grid, program_run::outputs& out) const
    {
      auto crossings = presentation::make_data_table(
          "Level crossings", presentation::data_table_options{.retain = presentation::retention::none},
          presentation::data_column<int>("m"), presentation::data_column<int>("log2_width"),
          presentation::data_column<int>("crossings"), presentation::data_column<std::optional<R>>("T_linear"),
          presentation::data_column<std::optional<R>>("T_quadratic"),
          presentation::data_column<std::optional<R>>("X_W"), presentation::data_column<std::optional<R>>("X_V"),
          presentation::data_column<std::optional<R>>("X1"), presentation::data_column<std::optional<R>>("V2_minus_V"),
          presentation::data_column<int>("invariant_crossings"),
          presentation::data_column<std::optional<R>>("invariant_T_linear"),
          presentation::data_column<std::optional<R>>("invariant_T_quadratic"));
      out.session.attach(crossings, "crossings");
      for (int m : rings_)
        for (idx r = 0; r < readings_.at(m).size(); ++r)
        {
          auto const& line = readings_.at(m)[r];
          std::vector<R> difference, invariant;
          for (idx i = 0; i < grid.size(); ++i)
          {
            difference.push_back(line.w[i] - line.v[i]);
            // Ueda and Oshikawa, Eq. 14, through second order.
            R const gap = line.v2[i] - line.v[i], y0 = R(2) - R(4) * line.w[i] + gap * gap;
            R const denominator = R(1) - y0 / R(2);
            R const y1 = denominator == R(0) ? none_ : gap / denominator;
            invariant.push_back(y0 * y0 - y1 * y1);
          }
          auto const root = zero_of(grid, difference), inv = zero_of(grid, invariant);
          auto interpolate = [&](auto const& values) {
            return root.changes ? between(grid, values, root.below, root.linear) : none_;
          };
          R const v = interpolate(line.v);
          crossings.append(m, static_cast<int>(r + 1), root.changes, present(root.linear), present(root.quadratic),
                           present(interpolate(line.w)), present(v), present(interpolate(line.x1)),
                           present(interpolate(line.v2) - v), inv.changes, present(inv.linear), present(inv.quadratic));
        }
      crossings.finish();
    }

  private:
    struct series
    {
        std::vector<R> w, v, v2, x1;
    };
    std::vector<int> rings_;
    std::map<int, std::vector<series>> readings_;
    R none_ = missing<R>(uni20::native_precision<R>()); // a reading or a level that is not there
};

} // namespace uni20::examples::xy_hotrg
