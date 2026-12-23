/**
 * \file insert_only_table.hpp
 * \brief Concurrent lookup of immutable key-value pairs.
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forward_list>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace uni20
{

/// \brief An insert-only table with lock-free reads and immutable values.
/// \details References remain valid until destruction. Growth may give a later
///          lookup of the same key a different address. Finish all accesses
///          before destroying the table. Key equality and hashing must support
///          concurrent reads and remain consistent for stored keys.
/// \tparam Key Copy-constructible key with equality comparison.
/// \tparam Hash Explicit hash function with well-mixed low bits for power-of-two indexing.
template <class Key, class Value, class Hash> class InsertOnlyTable {
    // Keep common scalar values up to and including complex<float128> in the slot.
    static constexpr std::size_t max_inline_value_bytes = 32;
    static constexpr bool inline_value = sizeof(Value) <= max_inline_value_bytes &&
                                         std::is_trivially_copyable_v<Value> && std::is_copy_constructible_v<Value>;
    using Stored = std::conditional_t<inline_value, Value, Value const*>;

    struct Entry
    {
        Key key;
        Stored value;

        Entry(Key const& k, Value&& candidate, InsertOnlyTable& owner)
            : key(k), value(owner.store(std::move(candidate)))
        {}

        auto get() const -> Value const&
        {
          if constexpr (inline_value)
            return value;
          else
            return *value;
        }
    };

    // The tag doubles as the lifetime flag. Empty slots construct neither a
    // key nor a value. Once published, an entry is never written again.
    struct Slot
    {
        std::atomic<std::uint64_t> tag{0};
        union
        {
            Entry entry;
        };

        Slot() {}
        ~Slot()
        {
          if (tag.load(std::memory_order_relaxed)) std::destroy_at(&entry);
        }
    };

    struct Table
    {
        // Align the start of the array without rounding each slot up to a cache line.
        static constexpr std::size_t slots_per_group = 8;
        struct alignas(Slot) alignas(64) Group
        {
            Slot slots[slots_per_group];
        };

        explicit Table(std::size_t capacity)
            : mask(capacity - 1), groups(std::make_unique<Group[]>(capacity / slots_per_group))
        {}

        std::size_t const mask;
        std::unique_ptr<Group[]> groups;
        std::unique_ptr<Table> previous;

        auto slot(std::size_t i) const -> Slot& { return groups[i / slots_per_group].slots[i % slots_per_group]; }

        auto find(Key const& key, std::uint64_t tag) const -> Value const*
        {
          for (std::size_t i = tag & mask;; i = (i + 1) & mask)
          {
            auto const& s = this->slot(i);
            auto const observed = s.tag.load(std::memory_order_acquire);
            if (!observed) return nullptr;
            if (observed == tag && s.entry.key == key) return std::addressof(s.entry.get());
          }
        }

        // Called only by a writer that has established the key is absent.
        auto empty_slot(std::uint64_t tag) -> Slot&
        {
          std::size_t i = tag & mask;
          while (this->slot(i).tag.load(std::memory_order_relaxed))
            i = (i + 1) & mask;
          return this->slot(i);
        }
    };

    static_assert(std::atomic<Table*>::is_always_lock_free && std::atomic<std::uint64_t>::is_always_lock_free);

  public:
    explicit InsertOnlyTable(Hash hash = {}) : hash_(std::move(hash)) {}

    /// \brief Return a borrowed value, or nullptr if this lookup misses.
    /// \details A lookup overlapping an insert may miss it, including during growth.
    [[nodiscard]] auto find(Key const& key) const -> Value const*
    {
      auto const* table = current_.load(std::memory_order_acquire);
      return table ? table->find(key, this->tag(key)) : nullptr;
    }

    /// \brief Return the stored value, computing a candidate outside the lock on a miss.
    /// \details Concurrent calls may each invoke their nullary factory. The first
    ///          insertion wins and all successful callers borrow that value.
    ///          A factory exception propagates without publishing its candidate.
    template <class Make> auto get_or_compute(Key const& key, Make&& make) -> Value const&
    {
      if (auto const* hit = this->find(key)) return *hit;
      Value candidate(std::invoke(std::forward<Make>(make)));
      return this->insert(key, std::move(candidate));
    }

  private:
    auto tag(Key const& key) const -> std::uint64_t
    {
      // Reserve zero without sacrificing a key or changing any index bits.
      return static_cast<std::uint64_t>(hash_(key)) | (std::uint64_t{1} << 63);
    }

    auto store(Value&& candidate) -> Stored
    {
      if constexpr (inline_value)
        return candidate;
      else
        return std::addressof(values_.emplace_front(std::move(candidate)));
    }

    auto insert(Key const& key, Value&& candidate) -> Value const&
    {
      std::lock_guard lock(mutex_);
      auto const tag = this->tag(key);
      if (owner_)
      {
        if (auto const* hit = owner_->find(key, tag)) return *hit;
      }
      if (!owner_ || size_ == (owner_->mask + 1) / 2) this->grow();
      auto& slot = owner_->empty_slot(tag);
      std::construct_at(&slot.entry, key, std::move(candidate), *this);
      slot.tag.store(tag, std::memory_order_release);
      ++size_;
      return slot.entry.get();
    }

    // Only the writer touches the ownership chain. Reuse cached tags while
    // readers access the old table, then publish all relaxed stores together.
    void grow()
    {
      std::size_t const capacity = owner_ ? owner_->mask + 1 : 0;
      if (capacity > std::numeric_limits<std::size_t>::max() / 2)
        throw std::length_error("InsertOnlyTable capacity overflow");
      auto next = std::make_unique<Table>(capacity ? 2 * capacity : 16);
      for (std::size_t i = 0; i < capacity; ++i)
      {
        auto const& old = owner_->slot(i);
        auto const tag = old.tag.load(std::memory_order_relaxed);
        if (!tag) continue;
        auto& slot = next->empty_slot(tag);
        std::construct_at(&slot.entry, old.entry);
        slot.tag.store(tag, std::memory_order_relaxed);
      }
      next->previous = std::move(owner_);
      owner_ = std::move(next);
      current_.store(owner_.get(), std::memory_order_release);
    }

    [[no_unique_address]] Hash const hash_;
    std::atomic<Table*> current_{nullptr};
    // Keep the writer lock and bookkeeping off the cache line that readers load on every hit.
    alignas(64) std::mutex mutex_;
    std::forward_list<Value> values_;
    std::unique_ptr<Table> owner_;
    std::size_t size_ = 0;
};

} // namespace uni20
