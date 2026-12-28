#pragma once
/// \file tbb_numa_scheduler.hpp
/// \brief Scheduler that dispatches work across NUMA-aware TbbScheduler arenas.

#include "scheduler.hpp"
#include "tbb_scheduler.hpp"

#include <uni20/common/trace.hpp>

#include <atomic>
#include <fmt/core.h>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <oneapi/tbb/cache_aligned_allocator.h>
#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/info.h>

namespace uni20::async
{

/// \brief Placement of unpinned tasks submitted to a NUMA scheduler.
enum class NumaTaskPlacement
{
  /// Use the submitting task or batch item's node, or round-robin outside managed work.
  inherit,
  /// Rotate through the managed nodes even for nested submissions.
  /// Cross-node waits can stall if no worker can enter the producer's arena.
  round_robin,
};

/// \brief Task routing options for TbbNumaScheduler.
struct TbbNumaSchedulerOptions
{
    /// How to place a task when no node was requested.
    NumaTaskPlacement placement = NumaTaskPlacement::inherit;
};

/// \brief NUMA-aware scheduler that balances work across per-node TBB arenas.
class TbbNumaScheduler final : public IAsyncScheduler {
  public:
    /// \brief Construct a scheduler that reflects the system's visible NUMA nodes.
    /// \param options Placement of tasks without a requested node.
    explicit TbbNumaScheduler(TbbNumaSchedulerOptions options = {})
        : TbbNumaScheduler(oneapi::tbb::info::numa_nodes(), options)
    {}

    /// \brief Construct a scheduler with an explicit set of NUMA nodes.
    /// \param nodes NUMA node identifiers to manage.
    /// \param options Placement of tasks without a requested node.
    explicit TbbNumaScheduler(std::vector<int> nodes, TbbNumaSchedulerOptions options = {})
        : numa_nodes_(std::move(nodes)), placement_(options.placement)
    {
      if (numa_nodes_.empty())
      {
        numa_nodes_.push_back(-1);
      }

      arenas_.reserve(numa_nodes_.size());
      scheduled_counts_.assign(numa_nodes_.size(), 0);

      for (int node : numa_nodes_)
      {
        oneapi::tbb::task_arena::constraints constraints;
        constraints.set_numa_id(node);
        node_to_index_.emplace(node, arenas_.size());
        arenas_.push_back(std::make_unique<NodeScheduler>(constraints, active_));
      }

      fmt::print("[uni20] TbbNumaScheduler: initialized {} NUMA nodes\n", arenas_.size());
    }

    ~TbbNumaScheduler() noexcept override
    {
      // Drain submitted activations while all children and their routing state are still alive.
      for (auto& arena : arenas_)
        arena->wait_for_submitted_tasks();
    }

    using IAsyncScheduler::schedule;
    using IAsyncScheduler::wait_for;

    /// \brief Report the current child's batch limit, or preview the next round-robin child.
    /// \details The query does not reserve a turn. Concurrent submissions may advance the rotation.
    [[nodiscard]] std::size_t batch_concurrency() const override
    {
      if (auto* child = this->current_child()) return child->batch_concurrency();
      auto const index = next_index_.load(std::memory_order_relaxed) % arenas_.size();
      return arenas_[index]->batch_concurrency();
    }

    /// \brief Let the current child run other work during a notified wait.
    /// \details Outside a managed activation or batch, no slot needs to be released.
    ///          Predicate-only waits retain the router's polling behavior.
    void wait_for(WaitRequest const& request) override
    {
      if (auto* child = this->current_child(); child && request.notify_when_ready)
        child->wait_for(request);
      else
        IAsyncScheduler::wait_for(request);
    }

    /// \brief Schedule a coroutine on a specific NUMA node.
    /// \param task Coroutine to dispatch.
    /// \param numa_node Requested NUMA node identifier.
    template <HostTask Task> void schedule(Task&& task, int numa_node)
    {
      TaskRegistry::record_task_scheduled(task.coroutine_handle());
      this->schedule_on_node(std::move(task), numa_node);
    }

    /// \brief Pause all managed arenas.
    void pause() override
    {
      for (auto& arena : arenas_)
      {
        arena->pause();
      }
    }

    /// \brief Resume all managed arenas.
    void resume() override
    {
      for (auto& arena : arenas_)
      {
        arena->resume();
      }
    }

    /// \brief Drain all arenas by waiting for completion of pending work.
    void run_all()
    {
      for (auto& arena : arenas_)
      {
        arena->run_all();
      }
    }

    /// \brief Access the NUMA nodes managed by this scheduler.
    /// \return Constant reference to the node identifier list.
    [[nodiscard]] const std::vector<int>& numa_nodes() const noexcept { return numa_nodes_; }

    /// \brief Query how many tasks have been dispatched to a NUMA node.
    /// \param numa_node NUMA node identifier to query.
    /// \return Count of tasks scheduled for that node.
    [[nodiscard]] std::size_t scheduled_count_for(int numa_node) const noexcept
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto idx = this->index_for_node(numa_node);
      std::lock_guard<std::mutex> lock(counts_mutex_);
      return scheduled_counts_[idx];
    }

  private:
    /// \brief Schedule a coroutine, choosing an arena based on NUMA preference.
    void schedule_host(BasicTask&& task) override
    {
      TaskRegistry::record_task_scheduled(task.coroutine_handle());
      int const target = this->task_node(task);
      this->schedule_on_node(std::move(task), target);
    }

    void execute_batch_impl(LightweightTaskBatch const& batch) override
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      // Switching arenas while holding a slot can exhaust every arena on the
      // way back around. Re-entering the same arena reuses the caller's slot.
      auto* child = this->current_child();
      if (!child) child = arenas_[this->index_for_node(this->select_next_numa_node())].get();
      child->execute_batch(
          batch.size(),
          [&](std::size_t item) {
            ScopedChild const scope(active_, child);
            batch(item);
          },
          batch.isolation());
    }

    bool accepts_route(TaskRoute route) const noexcept override
    {
      return route.domain == TaskDomain::host && !route.cuda_device;
    }

    // TbbNumaScheduler itself is a router; direct execution belongs to one of
    // its child arena schedulers.
    bool can_direct_transfer(TaskHandle, TaskHandle) const noexcept override { return false; }

    /// \brief Reschedule a coroutine, honoring any recorded NUMA preference.
    void reschedule(BasicTask&& task) override
    {
      int const target = this->task_node(task);
      this->reschedule_on_node(std::move(task), target);
    }

    [[nodiscard]] int task_node(BasicTask const& task)
    {
      if (auto preferred = task.preferred_numa_node()) return *preferred;
      // A suspended caller can help run its producer only in the same arena.
      if (placement_ == NumaTaskPlacement::inherit)
      {
        if (auto* child = this->current_child()) return child->numa_node();
      }
      return this->select_next_numa_node();
    }

    class NodeScheduler;

    // A wait can migrate execution, and thread-backed oneTBB can run a
    // replacement task on a thread that never received an arena entry
    // callback. Bind each item and activation to its resumable context.
    using ActiveChild =
        oneapi::tbb::enumerable_thread_specific<NodeScheduler*, oneapi::tbb::cache_aligned_allocator<NodeScheduler*>,
                                                oneapi::tbb::ets_suspend_aware>;

    [[nodiscard]] NodeScheduler* current_child() const
    {
      // Looking up a suspend point would attach an outside caller to oneTBB.
      if (oneapi::tbb::this_task_arena::current_thread_index() == oneapi::tbb::task_arena::not_initialized)
        return nullptr;
      return active_.local();
    }

    class ScopedChild {
      public:
        ScopedChild(ActiveChild& active, NodeScheduler* child)
            : slot_(active.local()), previous_(std::exchange(slot_, child))
        {}
        ~ScopedChild() { slot_ = previous_; }

        ScopedChild(ScopedChild const&) = delete;
        ScopedChild& operator=(ScopedChild const&) = delete;

      private:
        NodeScheduler*& slot_;
        NodeScheduler* previous_;
    };

    class NodeScheduler final : public TbbScheduler {
      public:
        NodeScheduler(oneapi::tbb::task_arena::constraints constraints, ActiveChild& active)
            : TbbScheduler(constraints), active_(active), numa_node_(constraints.numa_id)
        {}

        [[nodiscard]] int numa_node() const noexcept { return numa_node_; }

      private:
        void dispatch_handle(TaskHandle handle) override
        {
          detail::enqueue_tbb_task(arena_, tg_,
                                   [this, handle] {
                                     ScopedChild const scope(active_, this);
                                     TbbScheduler::resume_handle(handle);
                                   },
                                   {.scheduler = "TbbNumaScheduler"});
        }

        ActiveChild& active_;
        int numa_node_;
    };

    [[nodiscard]] std::size_t index_for_node(int numa_node) const noexcept
    {
      if (auto it = node_to_index_.find(numa_node); it != node_to_index_.end())
      {
        return it->second;
      }
      return 0;
    }

    [[nodiscard]] int select_next_numa_node() noexcept
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto index = next_index_.fetch_add(1, std::memory_order_relaxed) % arenas_.size();
      return numa_nodes_[index];
    }

    void schedule_on_node(BasicTask&& task, int numa_node)
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto index = this->index_for_node(numa_node);
      auto& arena = arenas_[index];
      auto actual_node = arena->numa_node();
      task.set_preferred_numa_node(actual_node);
      {
        std::lock_guard<std::mutex> lock(counts_mutex_);
        ++scheduled_counts_[index];
      }
      arena->schedule_host(std::move(task));
    }

    void reschedule_on_node(BasicTask&& task, int numa_node)
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto index = this->index_for_node(numa_node);
      auto& arena = arenas_[index];
      auto actual_node = arena->numa_node();
      task.set_preferred_numa_node(actual_node);
      {
        std::lock_guard<std::mutex> lock(counts_mutex_);
        ++scheduled_counts_[index];
      }
      arena->reschedule(std::move(task));
    }

    std::vector<int> numa_nodes_;
    NumaTaskPlacement placement_;
    mutable ActiveChild active_{nullptr};
    std::vector<std::unique_ptr<NodeScheduler>> arenas_;
    std::unordered_map<int, std::size_t> node_to_index_;
    std::vector<std::size_t> scheduled_counts_;
    mutable std::mutex counts_mutex_;
    std::atomic<std::size_t> next_index_{0};
};

} // namespace uni20::async
