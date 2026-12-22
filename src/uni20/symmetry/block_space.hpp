/**
 * \file block_space.hpp
 * \ingroup symmetry
 * \brief Defines immutable block-structured tensor spaces and regularization helpers.
 *
 * \details See `docs/symmetry/qnum.md` for the current `BlockSpace` and `QNumList` tensor-space API and
 *          how they fit into the planned DMRG integration work.
 */

#pragma once

#include <uni20/common/trace.hpp>
#include <uni20/symmetry/block_sector.hpp>
#include <uni20/symmetry/indexed_value_iterator.hpp>
#include <uni20/symmetry/irregular_space.hpp>
#include <uni20/symmetry/local_space.hpp>
#include <uni20/symmetry/qnum.hpp>
#include <uni20/symmetry/space.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace uni20
{

/// \brief Immutable coalesced tensor space represented as unique symmetry blocks.
/// \details Sector structure is canonicalized at construction. The semantic
///          leg label remains mutable and participates in exact equality.
class BlockSpace {
  public:
    /// \brief Construct an empty block space tied to one symmetry.
    /// \pre sym is valid.
    /// \param sym Symmetry carried by every block.
    /// \param label Semantic leg label.
    explicit BlockSpace(symmetry::Symmetry sym, std::string label = {}) : qnums_(sym), label_(std::move(label))
    {
      this->verify_symmetry();
    }

    /// \brief Construct a block space from initial blocks.
    /// \pre sym is valid and every sector charge is valid and belongs to sym.
    /// \param sym Symmetry carried by every block.
    /// \param sectors Initial block list.
    /// \param label Semantic leg label.
    BlockSpace(symmetry::Symmetry sym, std::initializer_list<BlockSector> sectors, std::string label = {})
        : BlockSpace(sym, std::move(label))
    {
      this->assign_sectors(sectors);
    }

    /// \brief Construct a block space from an input range.
    /// \pre sym is valid and every sector charge is valid and belongs to sym.
    /// \tparam Sectors Input range whose elements construct `BlockSector`.
    /// \param sym Symmetry carried by every block.
    /// \param sectors Initial block range.
    /// \param label Semantic leg label.
    template <std::ranges::input_range Sectors>
      requires std::constructible_from<BlockSector, std::ranges::range_reference_t<Sectors>>
    BlockSpace(symmetry::Symmetry sym, Sectors&& sectors, std::string label = {}) : BlockSpace(sym, std::move(label))
    {
      this->assign_sectors(std::forward<Sectors>(sectors));
    }

    /// \brief Return the symmetry shared by all blocks.
    /// \return Block-space symmetry.
    auto symmetry() const -> symmetry::Symmetry { return qnums_.symmetry(); }

    /// \brief Return the number of stored blocks.
    /// \return Block count.
    auto size() const -> std::size_t { return dims_.size(); }

    /// \brief Return whether the block space contains no blocks.
    /// \return `true` if there are no blocks.
    auto empty() const -> bool { return dims_.empty(); }

    /// \brief Return the total dimension across all blocks.
    /// \return Sum of all block dimensions.
    auto total_dim() const -> std::size_t { return std::accumulate(dims_.begin(), dims_.end(), std::size_t{0}); }

    /// \brief Return whether a block with the given quantum number exists.
    /// \pre q is valid and belongs to the space symmetry.
    /// \param q Quantum number to search for.
    /// \return `true` if a matching block exists.
    auto contains(symmetry::QNum q) const -> bool
    {
      this->verify_symmetry(q, "BlockSpace::contains");
      return std::ranges::binary_search(qnums_.codes(), q.raw_code());
    }

    /// \brief Return the charge and dimension of the indexed block by value.
    auto operator[](std::size_t index) const -> BlockSector { return {qnums_[index], dims_[index]}; }

    /// \brief Borrow the quantum numbers in block order.
    auto qnums() const -> symmetry::QNumList const& { return qnums_; }

    /// \brief Borrow the dimension paired with each entry of qnums().
    auto dims() const -> std::span<std::size_t const> { return dims_; }

    using const_iterator = detail::IndexedValueIterator<BlockSpace, BlockSector>;

    /// \brief Return an iterator to the first block.
    auto begin() const -> const_iterator { return {this, 0}; }

    /// \brief Return an iterator past the last block.
    auto end() const -> const_iterator { return {this, std::ssize(dims_)}; }

    /// \brief Borrow a random-access view that yields each block sector by value.
    auto sectors() const { return std::ranges::subrange(this->begin(), this->end()); }

    /// \brief Return the semantic leg label.
    /// \return Label, which may be empty.
    auto label() const -> std::string const& { return label_; }

    /// \brief Replace the semantic leg label without changing sector structure.
    /// \param label New label.
    void set_label(std::string label) { label_ = std::move(label); }

    /// \brief Compare two block spaces for exact equality.
    /// \param other Other block space.
    /// \return `true` if symmetry, canonical sectors, and label match.
    auto operator==(BlockSpace const& other) const -> bool = default;

  private:
    void verify_symmetry() const
    {
      DEBUG_PRECONDITION(this->symmetry().valid(), "BlockSpace::BlockSpace requires a valid symmetry");
    }

    void verify_symmetry(symmetry::QNum const& q, char const* operation) const
    {
      DEBUG_PRECONDITION(q.valid() && q.symmetry() == this->symmetry(), "charge must match the space symmetry",
                         operation);
    }

    /// \brief Check the charge precondition and reject zero-dimensional sectors.
    /// \param sector Block to validate.
    void verify_sector(BlockSector const& sector) const
    {
      this->verify_symmetry(sector.q, "BlockSpace::BlockSpace");
      if (sector.dim == 0)
      {
        throw std::invalid_argument("BlockSpace sectors must have positive dimension");
      }
    }

    /// \brief Sort whole sectors before separating the charges and dimensions.
    template <std::ranges::input_range Sectors> void assign_sectors(Sectors&& sectors)
    {
      std::vector<BlockSector> ordered;
      if constexpr (std::ranges::sized_range<Sectors>) ordered.reserve(std::ranges::size(sectors));
      for (auto&& input : sectors)
      {
        auto const& sector = ordered.emplace_back(std::forward<decltype(input)>(input));
        this->verify_sector(sector);
      }
      std::ranges::sort(ordered, {}, [](BlockSector const& sector) { return sector.q.raw_code(); });

      qnums_.reserve(ordered.size());
      dims_.reserve(ordered.size());
      for (auto const& sector : ordered)
      {
        if (!qnums_.empty() && qnums_.codes().back() == sector.q.raw_code())
        {
          throw std::invalid_argument("BlockSpace sectors must have unique quantum numbers");
        }
        qnums_.push_back(sector.q);
        dims_.push_back(sector.dim);
      }
    }

    symmetry::QNumList qnums_;
    std::vector<std::size_t> dims_;
    std::string label_;
};

static_assert(SymmetrySpace<BlockSpace>);
static_assert(std::ranges::random_access_range<BlockSpace const>);

/// \brief Result of regularizing a sparse `QNumList` into a coalesced `BlockSpace`.
struct QNumListRegularization
{
    /// \brief Original sparse space.
    symmetry::QNumList original;

    /// \brief Coalesced block space with one block per quantum number.
    BlockSpace regular;

    /// \brief For each sparse-space entry, index of the containing block in `regular`.
    std::vector<std::size_t> block_index;

    /// \brief For each sparse-space entry, offset inside the containing block.
    std::vector<std::size_t> block_offset;
};

/// \brief Result of regularizing an immutable `LocalSpace`.
struct LocalSpaceRegularization
{
    /// \brief Original ordered local space.
    LocalSpace original;

    /// \brief Coalesced block space with one block per quantum number.
    BlockSpace regular;

    /// \brief For each local state, index of the containing block in `regular`.
    std::vector<std::size_t> block_index;

    /// \brief For each local state, offset inside the containing block.
    std::vector<std::size_t> block_offset;
};

/// \brief Destination range of one irregular block after regularization.
struct BlockRangeMapping
{
    /// \brief Index of the containing block in the regular `BlockSpace`.
    std::size_t block_index;

    /// \brief First offset occupied by the original block.
    std::size_t first;

    /// \brief One-past-the-end offset occupied by the original block.
    std::size_t last;

    /// \brief Return the number of mapped degeneracy states.
    /// \return Size of the half-open destination range.
    auto size() const -> std::size_t { return last - first; }

    /// \brief Compare destination block and range.
    /// \param other Other mapping.
    /// \return `true` when every field is equal.
    auto operator==(BlockRangeMapping const& other) const -> bool = default;
};

/// \brief Result of regularizing an ordered segmented `IrregularSpace`.
struct IrregularSpaceRegularization
{
    /// \brief Original irregular space.
    IrregularSpace original;

    /// \brief Canonical space with one block per quantum number.
    BlockSpace regular;

    /// \brief Destination block and range for every original block.
    std::vector<BlockRangeMapping> block_mapping;
};

namespace detail
{

/// \brief Compare two quantum numbers by canonical packed order.
/// \param lhs Left quantum number.
/// \param rhs Right quantum number.
/// \return `true` if `lhs` sorts before `rhs`.
inline auto qnum_code_less(symmetry::QNum const& lhs, symmetry::QNum const& rhs) -> bool
{
  return lhs.raw_code() < rhs.raw_code();
}

/// \brief Return the canonical unique quantum numbers appearing in a container.
/// \tparam Range Range whose value type is `QNum`.
/// \param range Range of quantum numbers.
/// \return Sorted unique quantum numbers in canonical packed order.
template <typename Range> inline auto unique_qnums(Range const& range) -> std::vector<symmetry::QNum>
{
  std::unordered_set<symmetry::QNum> seen;
  std::vector<symmetry::QNum> qnums;
  for (symmetry::QNum const& q : range)
  {
    if (seen.insert(q).second)
    {
      qnums.push_back(q);
    }
  }
  std::sort(qnums.begin(), qnums.end(), qnum_code_less);
  return qnums;
}

} // namespace detail

/// \brief Regularize a sparse `QNumList` into one block per quantum number.
/// \param list Sparse-space quantum-number list.
/// \return Regularization result with per-entry block indices and offsets.
inline auto regularize(symmetry::QNumList const& list) -> QNumListRegularization
{
  auto const qnums = detail::unique_qnums(list);

  std::unordered_map<symmetry::QNum, std::size_t> count_by_q;
  for (auto q : list)
  {
    count_by_q[q] += 1;
  }

  std::vector<BlockSector> sectors;
  sectors.reserve(qnums.size());
  for (symmetry::QNum const& q : qnums)
  {
    sectors.push_back({q, count_by_q[q]});
  }
  BlockSpace regular(list.symmetry(), sectors);

  std::unordered_map<symmetry::QNum, std::size_t> index_by_q;
  for (std::size_t index = 0; index < regular.size(); ++index)
  {
    index_by_q.emplace(regular[index].q, index);
  }

  std::unordered_map<symmetry::QNum, std::size_t> offset_by_q;
  std::vector<std::size_t> block_index;
  std::vector<std::size_t> block_offset;
  block_index.reserve(list.size());
  block_offset.reserve(list.size());

  for (auto q : list)
  {
    block_index.push_back(index_by_q.at(q));
    block_offset.push_back(offset_by_q[q]);
    offset_by_q[q] += 1;
  }

  return {list, std::move(regular), std::move(block_index), std::move(block_offset)};
}

/// \brief Regularize a `LocalSpace` into one block per quantum number.
/// \param space Ordered local space.
/// \return Regularization result with per-state block indices and offsets.
inline auto regularize(LocalSpace const& space) -> LocalSpaceRegularization
{
  auto const qnums = detail::unique_qnums(space);

  std::unordered_map<symmetry::QNum, std::size_t> count_by_q;
  for (symmetry::QNum const& q : space)
  {
    count_by_q[q] += 1;
  }

  std::vector<BlockSector> sectors;
  sectors.reserve(qnums.size());
  for (symmetry::QNum const& q : qnums)
  {
    sectors.push_back({q, count_by_q[q]});
  }
  BlockSpace regular(space.symmetry(), sectors, space.label());

  std::unordered_map<symmetry::QNum, std::size_t> index_by_q;
  for (std::size_t index = 0; index < regular.size(); ++index)
  {
    index_by_q.emplace(regular[index].q, index);
  }

  std::unordered_map<symmetry::QNum, std::size_t> offset_by_q;
  std::vector<std::size_t> block_index;
  std::vector<std::size_t> block_offset;
  block_index.reserve(space.size());
  block_offset.reserve(space.size());

  for (symmetry::QNum const& q : space)
  {
    block_index.push_back(index_by_q.at(q));
    block_offset.push_back(offset_by_q[q]);
    offset_by_q[q] += 1;
  }

  return {space, std::move(regular), std::move(block_index), std::move(block_offset)};
}

/// \brief Regularize an ordered segmented space into one block per quantum number.
/// \param space Irregular space whose block order and segmentation must be mapped.
/// \return Canonical space and one destination range for every original block.
inline auto regularize(IrregularSpace const& space) -> IrregularSpaceRegularization
{
  auto const qnums = detail::unique_qnums(space.qnums());

  std::unordered_map<symmetry::QNum, std::size_t> dim_by_q;
  for (BlockSector const& sector : space)
  {
    dim_by_q[sector.q] += sector.dim;
  }

  std::vector<BlockSector> sectors;
  sectors.reserve(qnums.size());
  for (symmetry::QNum const& q : qnums)
  {
    sectors.push_back({q, dim_by_q[q]});
  }
  BlockSpace regular(space.symmetry(), sectors, space.label());

  std::unordered_map<symmetry::QNum, std::size_t> index_by_q;
  for (std::size_t index = 0; index < regular.size(); ++index)
  {
    index_by_q.emplace(regular[index].q, index);
  }

  std::unordered_map<symmetry::QNum, std::size_t> offset_by_q;
  std::vector<BlockRangeMapping> block_mapping;
  block_mapping.reserve(space.size());
  for (BlockSector const& sector : space)
  {
    auto& offset = offset_by_q[sector.q];
    block_mapping.push_back({index_by_q.at(sector.q), offset, offset + sector.dim});
    offset += sector.dim;
  }

  return {space, std::move(regular), std::move(block_mapping)};
}

/// \brief Return the coalesced block-space representation of a sparse `QNumList`.
/// \param list Sparse-space quantum-number list.
/// \return Regularized block space.
inline auto to_block_space(symmetry::QNumList const& list) -> BlockSpace { return regularize(list).regular; }

/// \brief Return the coalesced block-space representation of a `LocalSpace`.
/// \param space Ordered local space.
/// \return Regularized block space with the same leg label.
inline auto to_block_space(LocalSpace const& space) -> BlockSpace { return regularize(space).regular; }

/// \brief Return the canonical block-space representation of an `IrregularSpace`.
/// \param space Ordered segmented space.
/// \return Regularized block space with the same leg label.
inline auto to_block_space(IrregularSpace const& space) -> BlockSpace { return regularize(space).regular; }

} // namespace uni20
