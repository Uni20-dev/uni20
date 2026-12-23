/**
 * \file indexed_value_iterator.hpp
 * \ingroup symmetry
 * \brief Random access to quantum numbers, fusion channels and block sectors returned by value.
 */

#pragma once

#include <compare>
#include <cstddef>
#include <iterator>

namespace uni20::detail
{

/// \brief Iterate over a range that reconstructs a value on each indexed access.
template <class Range, class Value> class IndexedValueIterator {
  public:
    using value_type = Value;
    using difference_type = std::ptrdiff_t;
    using reference = Value;
    using pointer = void;
    using iterator_concept = std::random_access_iterator_tag;
    // Legacy forward iterators require a reference. Dereferencing here yields a value.
    using iterator_category = std::input_iterator_tag;

    IndexedValueIterator() = default;
    auto operator*() const -> Value { return (*range_)[index_]; }
    auto operator[](difference_type n) const -> Value { return (*range_)[index_ + n]; }
    auto operator+=(difference_type n) -> IndexedValueIterator&
    {
      index_ += n;
      return *this;
    }
    auto operator-=(difference_type n) -> IndexedValueIterator& { return *this += -n; }
    auto operator++() -> IndexedValueIterator& { return *this += 1; }
    auto operator--() -> IndexedValueIterator& { return *this -= 1; }
    auto operator++(int) -> IndexedValueIterator
    {
      auto copy = *this;
      ++*this;
      return copy;
    }
    auto operator--(int) -> IndexedValueIterator
    {
      auto copy = *this;
      --*this;
      return copy;
    }
    friend auto operator+(IndexedValueIterator it, difference_type n) -> IndexedValueIterator { return it += n; }
    friend auto operator+(difference_type n, IndexedValueIterator it) -> IndexedValueIterator { return it += n; }
    friend auto operator-(IndexedValueIterator it, difference_type n) -> IndexedValueIterator { return it -= n; }
    friend auto operator-(IndexedValueIterator a, IndexedValueIterator b) -> difference_type
    {
      return a.index_ - b.index_;
    }
    auto operator<=>(IndexedValueIterator const&) const = default;

  private:
    friend Range;
    IndexedValueIterator(Range const* range, difference_type index) : range_(range), index_(index) {}
    Range const* range_ = nullptr;
    difference_type index_ = 0;
};

} // namespace uni20::detail
