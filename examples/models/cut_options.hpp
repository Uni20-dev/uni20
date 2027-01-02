/**
 * \file cut_options.hpp
 * \brief The options of the programs that say how to cut a bond: counts files, cluster mode and cut schedule.
 * \details A counts file holds the sector counts of one move on each line, as words "label:count".
 *          Blank lines give no move.  The labels are those of charge_labels::charge_group.
 */
#pragma once

#include "abelian_hotrg.hpp"
#include "charge_labels.hpp"

#include <charconv>
#include <cstddef>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace uni20::examples::cut_options
{

/// \brief The counts of one move: how many states to keep for each charge label.
using sector_counts = std::map<int, abelian_hotrg::idx>;

/// \brief How a counts file names sectors.
struct count_labels
{
    std::optional<int> order = {}; ///< q for the residues 0 .. q-1; empty for integer charges.

    /// \brief Labels that are the integer charges of a U(1).
    static constexpr count_labels integers() { return {}; }

    /// \brief Labels that are the residues 0 .. q-1 of a Z(q).
    static constexpr count_labels residues(int q) { return {.order = q}; }
};

namespace detail
{

template <class T> T number(std::string_view text, std::string_view what)
{
  T value{};
  auto const* end = text.data() + text.size();
  auto const result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("bad value for " + std::string(what) + ": " + std::string(text));
  return value;
}

} // namespace detail

/// \brief Read the moves of a counts file.
/// \details An empty path gives no moves, and so does a blank line.  The two kinds of label differ:
///          - Residues: a label outside 0 .. q-1 and a label repeated on a line are refused, because the
///            conversion to charges would reduce the one modulo q and keep only the first of two labels
///            that name one charge.  Errors name the line of the file, except for a text that is not a number.
///          - Integer charges: a label repeated on a line keeps the last count, and errors name no line.
/// \throws std::invalid_argument If the file cannot be read, a word is not "label:count" with numbers
///         for both, or a residue is out of range or repeated.
inline std::vector<sector_counts> read_counts(std::string const& path, count_labels labels)
{
  std::vector<sector_counts> moves;
  if (path.empty()) return moves;
  std::ifstream in(path);
  if (!in) throw std::invalid_argument("cannot read the counts file " + path);
  std::size_t line_number = 0;
  for (std::string line; std::getline(in, line);)
  {
    ++line_number;
    auto where = [&] { return "counts file line " + std::to_string(line_number) + ": "; };
    std::istringstream words(line);
    sector_counts counts;
    for (std::string word; words >> word;)
    {
      auto const colon = word.find(':');
      if (colon == std::string::npos)
        throw std::invalid_argument((labels.order ? where() + "expected k:count" : "counts file: expected q:count") +
                                    ", got " + word);
      std::string_view const view = word;
      std::string_view charge = view.substr(0, colon);
      if (!charge.empty() && charge.front() == '+') charge.remove_prefix(1);
      std::string_view const count = view.substr(colon + 1);
      if (!labels.order)
      {
        // The right side is evaluated first, so a bad count is reported before a bad charge.
        counts[detail::number<int>(charge, "a charge")] = detail::number<abelian_hotrg::idx>(count, "a count");
        continue;
      }
      int const label = detail::number<int>(charge, "a charge");
      if (label < 0 || label >= *labels.order)
        throw std::invalid_argument(where() + "charge " + std::to_string(label) + " is outside 0 .. " +
                                    std::to_string(*labels.order - 1));
      if (!counts.emplace(label, detail::number<abelian_hotrg::idx>(count, "a count")).second)
        throw std::invalid_argument(where() + "charge " + std::to_string(label) + " appears twice");
    }
    if (!counts.empty()) moves.push_back(std::move(counts));
  }
  return moves;
}

/// \brief The counts of one move as a counts file writes them, in the order of the labels.
/// \details A sign is written for positive integer charges only.
inline std::string counts_text(sector_counts const& counts, count_labels labels)
{
  std::string out;
  for (auto const& [label, count] : counts)
    out += (out.empty() ? "" : " ") + std::string(!labels.order && label > 0 ? "+" : "") + std::to_string(label) + ":" +
           std::to_string(count);
  return out;
}

/// \brief Write one line per move and close the file; do nothing if the file is not open.
inline void write_counts(std::ofstream& file, std::vector<sector_counts> const& moves, count_labels labels)
{
  if (!file.is_open()) return;
  for (auto const& move : moves)
    file << counts_text(move, labels) << '\n';
  file.close();
}

/// \brief The cluster mode of --clusters: "split", "drop", and Keep for anything else.
inline linalg::ClusterMode cluster_mode(std::string_view clusters)
{
  using Mode = linalg::ClusterMode;
  if (clusters == "split") return Mode::Split;
  if (clusters == "drop") return Mode::Drop;
  return Mode::Keep;
}

/// \brief The Gram factorization of --gram-cut: "eigh", "selected-eigh", and the SVD for anything else.
inline abelian_hotrg::gram_cut factorization(std::string_view method)
{
  using abelian_hotrg::gram_cut;
  if (method == "eigh") return gram_cut::eigh;
  if (method == "selected-eigh") return gram_cut::selected_eigh;
  return gram_cut::svd;
}

/// \brief The options that make a cut schedule.
struct cut_request
{
    std::string rule = "pairs";           ///< "pairs" for conjugate pairs, anything else for the global rule.
    std::string clusters = "keep";        ///< As cluster_mode reads it.
    std::size_t bond;                     ///< Target bond dimension.
    double gap_window = 0;                ///< Reach to a wide gap as a fraction of the bond.
    std::optional<int> max_distance = {}; ///< Largest retained charge distance (--max-charge or --max-distance).
    std::string gram_cut = "svd";         ///< As factorization reads it.
};

/// \brief The engine's schedule: here the labels of the options and of the counts file become its charges.
/// \details The keys of `requested` are labels of `group`; residues must be in range, as read_counts
///          makes sure.
inline abelian_hotrg::cut_schedule make_schedule(cut_request const& cut, charge_labels::charge_group const& group,
                                                 std::vector<sector_counts> const& requested)
{
  abelian_hotrg::cut_schedule schedule;
  schedule.rule.kind = cut.rule == "pairs" ? abelian_hotrg::cut_kind::conjugate_pairs : abelian_hotrg::cut_kind::global;
  schedule.rule.total = cut.bond;
  schedule.rule.clusters = cluster_mode(cut.clusters);
  schedule.rule.gap_window = cut.gap_window;
  schedule.rule.method = factorization(cut.gram_cut);
  if (cut.max_distance) schedule.rule.allowed = group.within_distance(*cut.max_distance);
  for (auto const& move : requested)
    schedule.moves.push_back(group.by_charge(move));
  return schedule;
}

} // namespace uni20::examples::cut_options
