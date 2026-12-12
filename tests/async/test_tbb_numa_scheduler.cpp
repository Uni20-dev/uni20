#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_numa_scheduler.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <vector>

#include <oneapi/tbb/info.h>

using namespace uni20::async;

TEST(TbbNumaScheduler, RoundRobinScheduling)
{
  auto system_nodes = oneapi::tbb::info::numa_nodes();
  if (system_nodes.size() <= 1)
  {
    GTEST_SKIP() << "Requires at least two NUMA nodes";
  }

  TbbNumaScheduler scheduler{system_nodes};

  constexpr std::size_t kRounds = 3;
  const std::size_t task_count = scheduler.numa_nodes().size() * kRounds;

  for (std::size_t i = 0; i < task_count; ++i)
  {
    scheduler.schedule([]() static -> AsyncTask { co_return; }());
  }

  scheduler.run_all();

  std::vector<std::size_t> counts;
  counts.reserve(scheduler.numa_nodes().size());
  for (int node : scheduler.numa_nodes())
  {
    counts.push_back(scheduler.scheduled_count_for(node));
  }

  auto [min_it, max_it] = std::minmax_element(counts.begin(), counts.end());
  ASSERT_NE(min_it, counts.end());
  EXPECT_LE(*max_it - *min_it, 1U);
}

TEST(TbbNumaScheduler, HonorsPreferredNumaNode)
{
  auto system_nodes = oneapi::tbb::info::numa_nodes();
  TbbNumaScheduler scheduler{system_nodes};

  ASSERT_FALSE(scheduler.numa_nodes().empty());
  int preferred = scheduler.numa_nodes().front();
  std::size_t before = scheduler.scheduled_count_for(preferred);

  auto task = []() static -> AsyncTask { co_return; }();
  task.set_preferred_numa_node(preferred);
  scheduler.schedule(std::move(task));
  scheduler.run_all();

  EXPECT_EQ(scheduler.scheduled_count_for(preferred), before + 1);

  for (int node : scheduler.numa_nodes())
  {
    if (node == preferred) continue;
    EXPECT_EQ(scheduler.scheduled_count_for(node), 0U);
  }
}

TEST(TbbNumaScheduler, RunAllDrainsArenas)
{
  TbbNumaScheduler scheduler;
  ScopedScheduler guard(&scheduler);

  std::atomic<int> counter{0};
  constexpr int kTasks = 16;

  for (int i = 0; i < kTasks; ++i)
  {
    scheduler.schedule([](std::atomic<int>* counter) static -> AsyncTask {
      counter->fetch_add(1, std::memory_order_relaxed);
      co_return;
    }(&counter));
  }

  scheduler.run_all();

  EXPECT_EQ(counter.load(std::memory_order_relaxed), kTasks);
}

TEST(TbbNumaScheduler, LightweightBatchExecutesEveryIndex)
{
  TbbNumaScheduler scheduler;
  std::vector<std::atomic<int>> counts(32);

  scheduler.execute_batch(counts.size(),
                          [&](std::size_t index) { counts[index].fetch_add(1, std::memory_order_relaxed); });

  for (auto const& count : counts)
    EXPECT_EQ(count.load(std::memory_order_relaxed), 1);
}

TEST(TbbNumaScheduler, NestedBatchesReuseTheCallingArena)
{
  TbbNumaScheduler scheduler;
  ScopedScheduler installed(&scheduler);
  auto const& nodes = scheduler.numa_nodes();

  // First check a single level, where even switching arenas can finish.
  // Only the outer batch should advance the round-robin cursor. Fail here
  // before trying deeper nesting if each call still takes a new slot.
  // Use one more than a whole number of rounds so an erroneous advance
  // is visible even if workers share the outer batch.
  scheduler.execute_batch(16 * nodes.size() + 1, [](std::size_t) { execute_batch(1, [](std::size_t) {}); });
  scheduler.schedule([]() static -> AsyncTask { co_return; }());
  scheduler.run_all();
  ASSERT_EQ(scheduler.scheduled_count_for(nodes[1 % nodes.size()]), 1U);

  // On two nodes with two slots each, four alternating singleton batches
  // occupy every slot before the inner library batch can start.
  std::array<std::atomic<int>, 8> counts{};
  auto nested = [&](auto&& self, int depth) -> void {
    if (depth > 0)
      scheduler.execute_batch(1, [&](std::size_t) { self(self, depth - 1); });
    else
      execute_batch(counts.size(), [&](std::size_t index) { ++counts[index]; }, BatchIsolation::isolated);
  };
  nested(nested, 4);
  for (auto const& count : counts)
    EXPECT_EQ(count.load(), 1);
}

TEST(TbbNumaScheduler, BatchFromPlacedCoroutineKeepsItsNode)
{
  TbbNumaScheduler scheduler;
  ScopedScheduler installed(&scheduler);
  auto const& nodes = scheduler.numa_nodes();
  std::atomic<int> count{0};
  scheduler.schedule(
      [](std::atomic<int>* count) static -> AsyncTask {
        execute_batch(8, [count](std::size_t) { ++*count; }, BatchIsolation::isolated);
        co_return;
      }(&count),
      nodes.back());
  scheduler.run_all();
  EXPECT_EQ(count.load(), 8);

  // Neither the explicitly placed task nor its batch consumes a round-robin turn.
  auto const before = scheduler.scheduled_count_for(nodes.front());
  scheduler.schedule([]() static -> AsyncTask { co_return; }());
  scheduler.run_all();
  EXPECT_EQ(scheduler.scheduled_count_for(nodes.front()), before + 1);
}

TEST(TbbNumaScheduler, EmptyNodeListCreatesFallbackArena)
{
  TbbNumaScheduler scheduler{std::vector<int>{}};
  std::vector<std::atomic<int>> counts(8);

  ASSERT_EQ(scheduler.numa_nodes(), std::vector<int>{-1});
  scheduler.execute_batch(counts.size(),
                          [&](std::size_t index) { counts[index].fetch_add(1, std::memory_order_relaxed); });

  for (auto const& count : counts)
    EXPECT_EQ(count.load(std::memory_order_relaxed), 1);
}
