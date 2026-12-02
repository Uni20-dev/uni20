#pragma once

/**
 * \file resource_pool.hpp
 * \ingroup backend_cuda
 * \brief Pools and move-only leases for CUDA provider resources.
 */

#include <uni20/common/trace.hpp>

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace uni20::cuda
{

template <class Resource> class ResourcePool;
template <class Resource> class ResourceLease;

namespace detail
{

template <class Resource> struct ResourceSlot
{
    explicit ResourceSlot(Resource& existing) : resource(existing), idle(true) {}
    explicit ResourceSlot(std::unique_ptr<Resource> created) noexcept
        : owned(std::move(created)), resource(*owned), idle(false)
    {}

    std::unique_ptr<Resource> owned{}; // Only lazily created resources need individual ownership.
    Resource& resource;
    bool idle;
};

// A reservation owns either an existing slot or the right to create one. Both
// return to the pool on abandonment, including when construction throws.
template <class Resource> class ResourceReservation {
  public:
    ResourceReservation() noexcept = default;
    ResourceReservation(ResourceReservation const&) = delete;
    ResourceReservation& operator=(ResourceReservation const&) = delete;
    ResourceReservation(ResourceReservation&& other) noexcept
        : pool_(std::exchange(other.pool_, nullptr)), slot_(other.slot_)
    {}

    ResourceReservation& operator=(ResourceReservation&& other) noexcept
    {
      if (this != &other)
      {
        this->release();
        pool_ = std::exchange(other.pool_, nullptr);
        slot_ = other.slot_;
      }
      return *this;
    }

    ~ResourceReservation() { this->release(); }

    [[nodiscard]] ResourceLease<Resource> acquire() &&
    {
      auto reservation = std::move(*this);
      if (!reservation.slot_) reservation.slot_ = reservation.pool_->create_reserved_slot();
      return ResourceLease<Resource>(std::move(reservation));
    }

  private:
    ResourceReservation(ResourcePool<Resource>& pool, ResourceSlot<Resource>* slot) noexcept : pool_(&pool), slot_(slot)
    {}

    void release() noexcept
    {
      if (auto* pool = std::exchange(pool_, nullptr)) pool->release(slot_);
    }

    ResourcePool<Resource>* pool_ = nullptr;
    ResourceSlot<Resource>* slot_ = nullptr;

    friend ResourcePool<Resource>;
    friend ResourceLease<Resource>;
};

/// \brief Intrusive callback node used by non-blocking provider-resource acquisition.
template <class Resource> class ResourceWaiter {
  public:
    using notify_type = void (*)(ResourceWaiter&, ResourceReservation<Resource>) noexcept;

    explicit ResourceWaiter(notify_type notify) noexcept : notify_(notify) { CHECK(notify_ != nullptr); }
    ResourceWaiter(ResourceWaiter const&) = delete;
    ResourceWaiter& operator=(ResourceWaiter const&) = delete;

  private:
    void notify(ResourceReservation<Resource> reservation) noexcept { notify_(*this, std::move(reservation)); }

    notify_type notify_;
    ResourceWaiter* next_ = nullptr;
    bool queued_ = false;

    friend class ResourcePool<Resource>;
};

} // namespace detail

/// \brief Move-only exclusive lease of one provider-resource pool slot.
/// \details Destroying or explicitly releasing the lease returns the resource
///          to the oldest queued waiter, or to the pool's idle set.
template <class Resource> class ResourceLease {
  public:
    ResourceLease() noexcept = default;

    /// \brief Return whether this object currently owns a pool slot.
    [[nodiscard]] explicit operator bool() const noexcept { return reservation_.pool_ != nullptr; }

    /// \brief Access the exclusively leased provider resource.
    [[nodiscard]] Resource& get() const
    {
      CHECK(reservation_.pool_ != nullptr, "cannot access an empty resource lease");
      return reservation_.slot_->resource;
    }

    /// \brief Return the resource to its pool before this object's destruction.
    void release() noexcept { reservation_.release(); }

  private:
    explicit ResourceLease(detail::ResourceReservation<Resource>&& reservation) noexcept
        : reservation_(std::move(reservation))
    {}

    detail::ResourceReservation<Resource> reservation_;
    friend detail::ResourceReservation<Resource>;
};

/// \brief Pool of preconstructed or lazily created provider resources.
/// \details Non-blocking waiters receive released resources in FIFO order. The
///          pool is independent of scheduler and CUDA stream policy and must
///          outlive all acquisitions, leases and queued awaiters.
template <class Resource> class ResourcePool {
  public:
    using resource_type = Resource;
    using lease_type = ResourceLease<Resource>;
    using waiter_type = detail::ResourceWaiter<Resource>;
    using reservation_type = detail::ResourceReservation<Resource>;

    /// \brief Take ownership of the resources that form this pool's slots.
    explicit ResourcePool(std::vector<Resource> resources)
        : preconstructed_(std::move(resources)), idle_count_(preconstructed_.size())
    {
      CHECK(!preconstructed_.empty(), "resource pool requires at least one slot");
      for (auto& resource : preconstructed_)
        slots_.emplace_back(resource);
    }

    /// \brief Create resources on demand, retaining idle slots for reuse.
    /// \param maximum Positive capacity limit, or no limit when disengaged.
    /// \param create Factory called outside the pool mutex. Calls may run concurrently.
    ResourcePool(std::optional<std::size_t> maximum, std::function<Resource()> create)
        : maximum_(maximum), create_(std::move(create))
    {
      if (maximum == 0 || !create_) throw std::invalid_argument("invalid resource pool configuration");
    }

    ResourcePool(ResourcePool const&) = delete;
    ResourcePool& operator=(ResourcePool const&) = delete;
    ResourcePool(ResourcePool&&) = delete;
    ResourcePool& operator=(ResourcePool&&) = delete;

    ~ResourcePool()
    {
      std::lock_guard lock(mutex_);
      CHECK(creating_ == 0, "destroying resource pool during resource creation");
      CHECK(waiter_head_ == nullptr, "destroying resource pool with queued waiters");
      CHECK(idle_count_ == slots_.size(), "destroying resource pool with active leases", idle_count_, slots_.size());
    }

    /// \brief Try to acquire an idle or newly created resource without waiting for a lease.
    [[nodiscard]] std::optional<lease_type> try_acquire()
    {
      auto reservation = this->try_reserve();
      if (!reservation) return std::nullopt;
      return std::move(*reservation).acquire();
    }

    /// \brief Block until one resource can be leased.
    [[nodiscard]] lease_type acquire()
    {
      std::unique_lock lock(mutex_);
      auto reservation = this->reserve_locked();
      while (!reservation)
      {
        available_.wait(lock);
        reservation = this->reserve_locked();
      }
      lock.unlock();
      return std::move(*reservation).acquire();
    }

    /// \brief Return the current number of resource slots.
    [[nodiscard]] std::size_t size() const noexcept
    {
      std::lock_guard lock(mutex_);
      return slots_.size();
    }

    /// \brief Return the number of resources currently available for acquisition.
    [[nodiscard]] std::size_t idle_count() const noexcept
    {
      std::lock_guard lock(mutex_);
      return idle_count_;
    }

    /// \brief Reserve an idle slot or capacity for creation without calling the factory.
    [[nodiscard]] std::optional<reservation_type> try_reserve() noexcept
    {
      std::lock_guard lock(mutex_);
      return this->reserve_locked();
    }

    /// \brief Recheck capacity and queue the awaiter atomically if the pool is saturated.
    [[nodiscard]] std::optional<reservation_type> reserve_or_enqueue(waiter_type& waiter) noexcept
    {
      std::lock_guard lock(mutex_);
      CHECK(!waiter.queued_);
      if (auto reservation = this->reserve_locked()) return reservation;

      waiter.queued_ = true;
      waiter.next_ = nullptr;
      if (waiter_tail_ == nullptr)
      {
        waiter_head_ = &waiter;
      }
      else
      {
        waiter_tail_->next_ = &waiter;
      }
      waiter_tail_ = &waiter;
      return std::nullopt;
    }

  private:
    [[nodiscard]] std::optional<reservation_type> reserve_locked() noexcept
    {
      if (auto* slot = this->take_idle_slot_locked()) return reservation_type(*this, slot);
      if (!create_ || (maximum_ && slots_.size() + creating_ >= *maximum_)) return std::nullopt;
      ++creating_;
      return reservation_type(*this, nullptr);
    }

    [[nodiscard]] detail::ResourceSlot<Resource>* create_reserved_slot()
    {
      // Direct initialization also supports immovable provider resources.
      std::unique_ptr<Resource> resource(new Resource(create_()));
      std::lock_guard lock(mutex_);
      auto& slot = slots_.emplace_back(std::move(resource));
      --creating_;
      return &slot;
    }

    [[nodiscard]] detail::ResourceSlot<Resource>* take_idle_slot_locked() noexcept
    {
      if (idle_count_ == 0) return nullptr;
      for (auto& slot : slots_)
      {
        if (slot.idle)
        {
          slot.idle = false;
          --idle_count_;
          return &slot;
        }
      }
      PANIC("resource pool idle count is inconsistent", idle_count_, slots_.size());
    }

    void release(detail::ResourceSlot<Resource>* slot) noexcept
    {
      waiter_type* waiter = nullptr;
      {
        std::lock_guard lock(mutex_);
        CHECK(!slot || !slot->idle, "resource pool slot was released twice");

        if (waiter_head_ == nullptr)
        {
          if (slot)
          {
            slot->idle = true;
            ++idle_count_;
          }
          else
          {
            --creating_;
          }
          available_.notify_one();
          return;
        }

        waiter = waiter_head_;
        waiter_head_ = waiter->next_;
        if (waiter_head_ == nullptr) waiter_tail_ = nullptr;
        waiter->next_ = nullptr;
        waiter->queued_ = false;
      }

      // A null slot transfers the existing creation reservation to the waiter.
      waiter->notify(reservation_type(*this, slot));
    }

    mutable std::mutex mutex_;
    std::condition_variable available_;
    std::vector<Resource> preconstructed_;
    std::optional<std::size_t> maximum_;
    std::function<Resource()> create_;                 // Resource destructors may borrow state owned by the factory.
    std::deque<detail::ResourceSlot<Resource>> slots_; // A lease retains its resource address across pool growth.
    std::size_t idle_count_ = 0;
    std::size_t creating_ = 0;
    waiter_type* waiter_head_ = nullptr;
    waiter_type* waiter_tail_ = nullptr;

    friend reservation_type;
};

} // namespace uni20::cuda
