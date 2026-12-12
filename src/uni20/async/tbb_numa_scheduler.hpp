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
#include <optional>
#include <unordered_map>
#include <vector>

#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/info.h>
#include <oneapi/tbb/task_scheduler_observer.h>

namespace uni20::async
{

/// \brief NUMA-aware scheduler that balances work across per-node TBB arenas.
class TbbNumaScheduler final : public IAsyncScheduler {
  public:
    /// \brief Construct a scheduler that reflects the system's visible NUMA nodes.
    TbbNumaScheduler() : TbbNumaScheduler(oneapi::tbb::info::numa_nodes()) {}

    /// \brief Construct a scheduler with an explicit set of NUMA nodes.
    /// \param nodes NUMA node identifiers to manage.
    explicit TbbNumaScheduler(std::vector<int> nodes) : numa_nodes_(std::move(nodes))
    {
      if (numa_nodes_.empty())
      {
        numa_nodes_.push_back(-1);
      }

      arenas_.reserve(numa_nodes_.size());
      scheduled_counts_.assign(numa_nodes_.size(), 0);

      for (std::size_t i = 0; i < numa_nodes_.size(); ++i)
      {
        auto node = numa_nodes_[i];
        oneapi::tbb::task_arena::constraints constraints;
        constraints.set_numa_id(node);
        auto scheduler = std::make_unique<TbbScheduler>(constraints);
        auto observer = std::make_unique<ArenaObserver>(scheduler->arena_, i, participants_);
        node_to_index_.emplace(node, arenas_.size());
        arenas_.push_back(Arena{node, std::move(scheduler), std::move(observer)});
      }

      fmt::print("[uni20] TbbNumaScheduler: initialized {} NUMA nodes\n", arenas_.size());
    }

    ~TbbNumaScheduler() noexcept override
    {
      // Keep all observers active while submitted tasks can still start nested batches.
      for (auto& arena : arenas_)
        arena.scheduler->wait_for_submitted_tasks();
    }

    using IAsyncScheduler::schedule;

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
        arena.scheduler->pause();
      }
    }

    /// \brief Resume all managed arenas.
    void resume() override
    {
      for (auto& arena : arenas_)
      {
        arena.scheduler->resume();
      }
    }

    /// \brief Drain all arenas by waiting for completion of pending work.
    void run_all()
    {
      for (auto& arena : arenas_)
      {
        arena.scheduler->run_all();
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
      int target = task.preferred_numa_node().value_or(this->select_next_numa_node());
      this->schedule_on_node(std::move(task), target);
    }

    void execute_batch_impl(LightweightTaskBatch const& batch) override
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      // Switching arenas while holding a slot can exhaust every arena on the
      // way back around. Re-entering the same arena reuses the caller's slot.
      auto const& stack = participants_.local();
      auto const index = stack.empty() ? this->index_for_node(this->select_next_numa_node()) : stack.back();
      arenas_[index].scheduler->execute_batch(
          batch.size(), [&batch](std::size_t item) { batch(item); }, batch.isolation());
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
      if (auto preferred = task.preferred_numa_node())
      {
        this->reschedule_on_node(std::move(task), *preferred);
      }
      else
      {
        this->reschedule_on_node(std::move(task), this->select_next_numa_node());
      }
    }

    // Observe arena participation, including workers that steal batch items
    // and threads running coroutine activations. A stack per router restores
    // the enclosing arena after entering another child (e.g. in run_all).
    using Participants = oneapi::tbb::enumerable_thread_specific<std::vector<std::size_t>>;

    class ArenaObserver final : public oneapi::tbb::task_scheduler_observer {
      public:
        ArenaObserver(oneapi::tbb::task_arena& arena, std::size_t index, Participants& participants)
            : oneapi::tbb::task_scheduler_observer(arena), index_(index), participants_(participants)
        {
          this->observe(true);
        }

        ~ArenaObserver() override { this->observe(false); }

      private:
        void on_scheduler_entry(bool) noexcept override { participants_.local().push_back(index_); }
        void on_scheduler_exit(bool) noexcept override { participants_.local().pop_back(); }

        std::size_t index_;
        Participants& participants_;
    };

    struct Arena
    {
        int numa_node;
        std::unique_ptr<TbbScheduler> scheduler;
        std::unique_ptr<ArenaObserver> observer;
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
      return arenas_[index].numa_node;
    }

    void schedule_on_node(BasicTask&& task, int numa_node)
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto index = this->index_for_node(numa_node);
      auto& arena = arenas_[index];
      auto actual_node = arena.numa_node;
      task.set_preferred_numa_node(actual_node);
      {
        std::lock_guard<std::mutex> lock(counts_mutex_);
        ++scheduled_counts_[index];
      }
      arena.scheduler->schedule_host(std::move(task));
    }

    void reschedule_on_node(BasicTask&& task, int numa_node)
    {
      CHECK(!arenas_.empty(), "TbbNumaScheduler must retain at least one arena");
      auto index = this->index_for_node(numa_node);
      auto& arena = arenas_[index];
      auto actual_node = arena.numa_node;
      task.set_preferred_numa_node(actual_node);
      {
        std::lock_guard<std::mutex> lock(counts_mutex_);
        ++scheduled_counts_[index];
      }
      arena.scheduler->reschedule(std::move(task));
    }

    std::vector<int> numa_nodes_;
    Participants participants_;
    std::vector<Arena> arenas_;
    std::unordered_map<int, std::size_t> node_to_index_;
    std::vector<std::size_t> scheduled_counts_;
    mutable std::mutex counts_mutex_;
    std::atomic<std::size_t> next_index_{0};
};

} // namespace uni20::async
