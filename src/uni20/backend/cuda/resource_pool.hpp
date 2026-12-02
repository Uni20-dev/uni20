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
    explicit ResourceSlot(std::function<Resource()>& create)
        : owned(new Resource(create())), resource(*owned), idle(false)
    {}

    std::unique_ptr<Resource> owned{}; // Only lazily created resources need individual ownership.
    Resource& resource;
    bool idle;
};

/// \brief Intrusive callback node used by non-blocking provider-resource acquisition.
template <class Resource> class ResourceWaiter {
  public:
    using notify_type = void (*)(ResourceWaiter&, ResourceLease<Resource>) noexcept;

    explicit ResourceWaiter(notify_type notify) noexcept : notify_(notify) { CHECK(notify_ != nullptr); }
    ResourceWaiter(ResourceWaiter const&) = delete;
    ResourceWaiter& operator=(ResourceWaiter const&) = delete;

  private:
    void notify(ResourceLease<Resource> lease) noexcept { notify_(*this, std::move(lease)); }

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
    ResourceLease(ResourceLease const&) = delete;
    ResourceLease& operator=(ResourceLease const&) = delete;

    ResourceLease(ResourceLease&& other) noexcept : pool_(std::exchange(other.pool_, nullptr)), slot_(other.slot_) {}

    ResourceLease& operator=(ResourceLease&& other) noexcept
    {
      if (this != &other)
      {
        this->release();
        pool_ = std::exchange(other.pool_, nullptr);
        slot_ = other.slot_;
      }
      return *this;
    }

    ~ResourceLease() { this->release(); }

    /// \brief Return whether this object currently owns a pool slot.
    [[nodiscard]] explicit operator bool() const noexcept { return pool_ != nullptr; }

    /// \brief Access the exclusively leased provider resource.
    [[nodiscard]] Resource& get() const;

    /// \brief Return the resource to its pool before this object's destruction.
    void release() noexcept;

  private:
    ResourceLease(ResourcePool<Resource>& pool, detail::ResourceSlot<Resource>& slot) noexcept
        : pool_(&pool), slot_(&slot)
    {}

    ResourcePool<Resource>* pool_ = nullptr;
    detail::ResourceSlot<Resource>* slot_ = nullptr;

    friend class ResourcePool<Resource>;
};

/// \brief Pool of preconstructed or lazily created provider resources.
/// \details Non-blocking waiters receive released resources in FIFO order. The
///          pool is independent of scheduler and CUDA stream policy and must
///          outlive all leases and queued acquisition awaiters.
template <class Resource> class ResourcePool {
  public:
    using resource_type = Resource;
    using lease_type = ResourceLease<Resource>;
    using waiter_type = detail::ResourceWaiter<Resource>;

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
    /// \param create Factory called under the pool mutex. It must not re-enter this pool.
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
      CHECK(waiter_head_ == nullptr, "destroying resource pool with queued waiters");
      CHECK(idle_count_ == slots_.size(), "destroying resource pool with active leases", idle_count_, slots_.size());
    }

    /// \brief Try to acquire an idle or newly created resource without waiting for a lease.
    [[nodiscard]] std::optional<lease_type> try_acquire()
    {
      std::lock_guard lock(mutex_);
      auto const slot = this->take_or_create_locked();
      if (!slot) return std::nullopt;
      return lease_type(*this, *slot);
    }

    /// \brief Block until one resource can be leased.
    [[nodiscard]] lease_type acquire()
    {
      std::unique_lock lock(mutex_);
      auto slot = this->take_or_create_locked();
      while (!slot)
      {
        available_.wait(lock);
        slot = this->take_or_create_locked();
      }
      return lease_type(*this, *slot);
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

    /// \brief Register an internal awaiter after try_acquire() reported saturation.
    /// \details Capacity never shrinks. Only a release can make a slot available at this point.
    [[nodiscard]] std::optional<lease_type> acquire_or_enqueue(waiter_type& waiter) noexcept
    {
      std::lock_guard lock(mutex_);
      CHECK(!waiter.queued_);
      if (auto const slot = this->take_idle_slot_locked())
      {
        return lease_type(*this, *slot);
      }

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
    [[nodiscard]] detail::ResourceSlot<Resource>* take_or_create_locked()
    {
      if (auto slot = this->take_idle_slot_locked()) return slot;
      if (!create_ || (maximum_ && slots_.size() >= *maximum_)) return nullptr;
      return &slots_.emplace_back(create_);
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

    void release(detail::ResourceSlot<Resource>& slot) noexcept
    {
      waiter_type* waiter = nullptr;
      {
        std::lock_guard lock(mutex_);
        CHECK(!slot.idle, "resource pool slot was released twice");

        if (waiter_head_ == nullptr)
        {
          slot.idle = true;
          ++idle_count_;
          available_.notify_one();
          return;
        }

        waiter = waiter_head_;
        waiter_head_ = waiter->next_;
        if (waiter_head_ == nullptr) waiter_tail_ = nullptr;
        waiter->next_ = nullptr;
        waiter->queued_ = false;
      }

      waiter->notify(lease_type(*this, slot));
    }

    mutable std::mutex mutex_;
    std::condition_variable available_;
    std::vector<Resource> preconstructed_;
    std::optional<std::size_t> maximum_;
    std::function<Resource()> create_; // Resource destructors may borrow state owned by the factory.
    std::deque<detail::ResourceSlot<Resource>> slots_; // A lease retains its resource address across pool growth.
    std::size_t idle_count_ = 0;
    waiter_type* waiter_head_ = nullptr;
    waiter_type* waiter_tail_ = nullptr;

    friend class ResourceLease<Resource>;
};

template <class Resource> Resource& ResourceLease<Resource>::get() const
{
  CHECK(pool_ != nullptr, "cannot access an empty resource lease");
  return slot_->resource;
}

template <class Resource> void ResourceLease<Resource>::release() noexcept
{
  if (pool_ == nullptr) return;
  auto* pool = std::exchange(pool_, nullptr);
  pool->release(*slot_);
}

} // namespace uni20::cuda
