/**
 * \file irregular_space.hpp
 * \ingroup symmetry
 * \brief Defines immutable ordered block spaces with repeated sectors.
 */

#pragma once

#include <uni20/common/trace.hpp>
#include <uni20/symmetry/block_sector.hpp>
#include <uni20/symmetry/indexed_value_iterator.hpp>
#include <uni20/symmetry/space.hpp>

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <iterator>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace uni20
{

/// \brief Ordered block space whose quantum-number sectors may repeat.
/// \details `IrregularSpace` preserves construction order and segmentation.
///          Its structure is immutable, while its semantic leg label is mutable.
class IrregularSpace {
  public:
    /// \brief Construct an empty irregular space tied to one symmetry.
    /// \pre sym is valid.
    /// \param sym Symmetry carried by every block.
    /// \param label Semantic leg label.
    explicit IrregularSpace(symmetry::Symmetry sym, std::string label = {}) : qnums_(sym), label_(std::move(label))
    {
      this->verify_symmetry();
    }

    /// \brief Construct an irregular space from an ordered block list.
    /// \pre sym is valid and every sector charge is valid and belongs to sym.
    /// \param sym Symmetry carried by every block.
    /// \param sectors Ordered blocks; repeated quantum numbers are preserved.
    /// \param label Semantic leg label.
    IrregularSpace(symmetry::Symmetry sym, std::initializer_list<BlockSector> sectors, std::string label = {})
        : IrregularSpace(sym, std::move(label))
    {
      this->append_sectors(sectors);
    }

    /// \brief Construct an irregular space from an input range.
    /// \pre sym is valid and every sector charge is valid and belongs to sym.
    /// \tparam Sectors Input range whose elements construct `BlockSector`.
    /// \param sym Symmetry carried by every block.
    /// \param sectors Ordered blocks; repeated quantum numbers are preserved.
    /// \param label Semantic leg label.
    template <std::ranges::input_range Sectors>
      requires std::constructible_from<BlockSector, std::ranges::range_reference_t<Sectors>>
    IrregularSpace(symmetry::Symmetry sym, Sectors&& sectors, std::string label = {})
        : IrregularSpace(sym, std::move(label))
    {
      this->append_sectors(std::forward<Sectors>(sectors));
    }

    /// \brief Return the symmetry shared by all blocks.
    /// \return Irregular-space symmetry.
    auto symmetry() const -> symmetry::Symmetry { return qnums_.symmetry(); }

    /// \brief Return the number of stored blocks.
    /// \return Block count.
    auto size() const -> std::size_t { return dims_.size(); }

    /// \brief Return whether the space contains no blocks.
    /// \return `true` when the ordered block list is empty.
    auto empty() const -> bool { return dims_.empty(); }

    /// \brief Return the total dimension across all blocks.
    /// \return Sum of all block dimensions.
    auto total_dim() const -> std::size_t { return std::accumulate(dims_.begin(), dims_.end(), std::size_t{0}); }

    /// \brief Return whether any block carries the requested quantum number.
    /// \pre q is valid and belongs to the space symmetry.
    /// \param q Quantum number to search for.
    /// \return `true` when at least one matching block exists.
    auto contains(symmetry::QNum q) const -> bool
    {
      this->verify_symmetry(q, "IrregularSpace::contains");
      return qnums_.contains(q);
    }

    /// \brief Return the charge and dimension of the indexed block by value.
    auto operator[](std::size_t index) const -> BlockSector { return {qnums_[index], dims_[index]}; }

    /// \brief Borrow the quantum numbers in block order.
    auto qnums() const -> symmetry::QNumList const& { return qnums_; }

    /// \brief Borrow the dimension paired with each entry of qnums().
    auto dims() const -> std::span<std::size_t const> { return dims_; }

    using const_iterator = detail::IndexedValueIterator<IrregularSpace, BlockSector>;

    /// \brief Return an iterator to the first block.
    auto begin() const -> const_iterator { return {this, 0}; }

    /// \brief Return an iterator past the last block.
    auto end() const -> const_iterator { return {this, std::ssize(dims_)}; }

    /// \brief Borrow a random-access view that yields each block sector by value.
    auto sectors() const { return std::ranges::subrange(this->begin(), this->end()); }

    /// \brief Return the semantic leg label.
    /// \return Label, which may be empty.
    auto label() const -> std::string const& { return label_; }

    /// \brief Replace the semantic leg label without changing block structure.
    /// \param label New label.
    void set_label(std::string label) { label_ = std::move(label); }

    /// \brief Compare symmetry, ordered segmented blocks, and label.
    /// \param other Other irregular space.
    /// \return `true` when structure and label are equal.
    auto operator==(IrregularSpace const& other) const -> bool = default;

  private:
    void verify_symmetry() const
    {
      DEBUG_PRECONDITION(this->symmetry().valid(), "IrregularSpace::IrregularSpace requires a valid symmetry");
    }

    void verify_symmetry(symmetry::QNum const& q, char const* operation) const
    {
      DEBUG_PRECONDITION(q.valid() && q.symmetry() == this->symmetry(), "charge must match the space symmetry",
                         operation);
    }

    /// \brief Append blocks in input order and reject zero-dimensional blocks.
    /// \tparam Sectors Input range whose elements construct `BlockSector`.
    /// \param sectors Ordered block range.
    template <std::ranges::input_range Sectors> void append_sectors(Sectors&& sectors)
    {
      if constexpr (std::ranges::sized_range<Sectors>)
      {
        qnums_.reserve(std::ranges::size(sectors));
        dims_.reserve(std::ranges::size(sectors));
      }
      for (auto&& input : sectors)
      {
        BlockSector sector(std::forward<decltype(input)>(input));
        this->verify_symmetry(sector.q, "IrregularSpace::IrregularSpace");
        if (sector.dim == 0)
        {
          throw std::invalid_argument("IrregularSpace blocks must have positive dimension");
        }
        qnums_.push_back(sector.q);
        dims_.push_back(sector.dim);
      }
    }

    symmetry::QNumList qnums_;
    std::vector<std::size_t> dims_;
    std::string label_;
};

static_assert(SymmetrySpace<IrregularSpace>);
static_assert(std::ranges::random_access_range<IrregularSpace const>);

} // namespace uni20
