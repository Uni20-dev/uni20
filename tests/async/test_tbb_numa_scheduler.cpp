#include <uni20/async/async.hpp>
#include <uni20/async/debug_scheduler.hpp>
#include <uni20/async/tbb_numa_scheduler.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <vector>

#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/info.h>
#include <oneapi/tbb/task.h>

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

TEST(TbbNumaScheduler, BatchConcurrencyPreviewsOneArenaWithoutAdvancingPlacement)
{
  TbbNumaScheduler scheduler;
  ScopedScheduler installed(&scheduler);
  auto const& nodes = scheduler.numa_nodes();
  using Control = oneapi::tbb::global_control;
  auto const limit = Control::active_value(Control::max_allowed_parallelism);
  auto const expected = std::min<std::size_t>(oneapi::tbb::info::default_concurrency(nodes.front()), limit);
  EXPECT_EQ(batch_concurrency(), expected);
  execute_batch(1, [&](std::size_t) { EXPECT_EQ(batch_concurrency(), expected); });
  scheduler.schedule([]() static -> AsyncTask { co_return; }());
  scheduler.run_all();
  EXPECT_EQ(scheduler.scheduled_count_for(nodes[1 % nodes.size()]), 1u);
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

namespace
{
// Each child submits its activations through a distinct oneTBB task group.
// Compare the executing context with explicitly placed reference tasks.
using Context = oneapi::tbb::task_group_context*;

AsyncTask record_context(Context* out)
{
  *out = oneapi::tbb::task::current_context();
  co_return;
}

void check_nested_placement(TbbNumaSchedulerOptions options, bool from_coroutine)
{
  auto const nodes = oneapi::tbb::info::numa_nodes();
  ASSERT_GE(nodes.size(), 2U);
  auto const a = nodes[0];
  auto const b = nodes[1];
  TbbNumaScheduler scheduler({a, b}, options);
  Context on_a{}, on_b{}, unpinned{}, pinned{};
  scheduler.schedule(record_context(&on_a), a);
  scheduler.schedule(record_context(&on_b), b);
  scheduler.run_all();
  ASSERT_NE(on_a, nullptr);
  ASSERT_NE(on_b, nullptr);
  ASSERT_NE(on_a, on_b);

  // The outside batch takes A. B is next in the rotation. An explicit
  // preference must win without using up that round-robin turn.
  auto submit = [&] {
    auto task = record_context(&pinned);
    task.set_preferred_numa_node(options.placement == NumaTaskPlacement::inherit ? b : a);
    scheduler.schedule(std::move(task));
    scheduler.schedule(record_context(&unpinned));
  };
  scheduler.execute_batch(1, [&](std::size_t) {
    if (from_coroutine)
      scheduler.schedule(
          [](decltype(submit)* submit) static -> AsyncTask {
            (*submit)();
            co_return;
          }(&submit),
          a);
    else
      submit();
  });
  scheduler.run_all();
  EXPECT_EQ(unpinned, options.placement == NumaTaskPlacement::inherit ? on_a : on_b);
  EXPECT_EQ(pinned, options.placement == NumaTaskPlacement::inherit ? on_b : on_a);
}

void check_batch_waits(std::vector<int> const& nodes, NumaTaskPlacement placement)
{
  struct Shape
  {
      std::size_t outer; // Zero runs a single batch.
      std::size_t inner;
      int rounds;
  };
  // With one CPU per node the two items in the second inner batch can
  // occupy both available threads before either producer has run.
  for (auto const [outer, inner, rounds] :
       {Shape{2, 2, 1}, Shape{2, 4, 1}, Shape{4, 2, 1}, Shape{1, 4, 1}, Shape{4, 4, 1}, Shape{2, 2, 4}, Shape{0, 4, 4}})
  {
    SCOPED_TRACE(testing::Message() << outer << " x " << inner << ", rounds " << rounds);
    TbbNumaScheduler scheduler(nodes, {.placement = placement});
    ScopedScheduler installed(&scheduler);
    auto item = [](std::size_t) {
      Async<int> result;
      schedule([](WriteBuffer<int> output) static -> AsyncTask { co_await output = 1; }(result.write()));
      EXPECT_EQ(result.get_wait(), 1);
    };
    for (int round = 0; round < rounds; ++round)
    {
      if (outer == 0)
        scheduler.execute_batch(inner, item);
      else
        scheduler.execute_batch(outer, [&](std::size_t) { execute_batch(inner, item); });
    }
    scheduler.run_all();
  }
}

} // namespace

TEST(TbbNumaScheduler, NestedTaskPlacement)
{
  if (oneapi::tbb::info::numa_nodes().size() < 2) GTEST_SKIP() << "Requires at least two NUMA nodes";
  for (auto placement : {NumaTaskPlacement::inherit, NumaTaskPlacement::round_robin})
    for (bool from_coroutine : {false, true})
    {
      SCOPED_TRACE(testing::Message() << "inherit=" << (placement == NumaTaskPlacement::inherit)
                                      << ", from_coroutine=" << from_coroutine);
      check_nested_placement({.placement = placement}, from_coroutine);
    }
}

TEST(TbbNumaScheduler, NestedBatchItemsWaitForScheduledChildren)
{
  check_batch_waits(oneapi::tbb::info::numa_nodes(), NumaTaskPlacement::inherit);
}

TEST(TbbNumaScheduler, RoundRobinBatchItemsWaitOnOneManagedNode)
{
  // A worker suspended in one arena cannot run a producer queued in another.
  // NestedTaskPlacement checks rotation across nodes without such a wait.
  auto nodes = oneapi::tbb::info::numa_nodes();
  if (nodes.size() > 1) nodes.resize(1);
  check_batch_waits(nodes, NumaTaskPlacement::round_robin);
}

TEST(TbbNumaScheduler, ChildAndResumedParentKeepTheirArena)
{
  // The only worker must suspend the parent to run the child. With
  // thread-backed resumable tasks a helper thread executes the child.
  oneapi::tbb::global_control limit(oneapi::tbb::global_control::max_allowed_parallelism, 1);
  TbbNumaScheduler scheduler;
  ScopedScheduler installed(&scheduler);
  auto const& nodes = scheduler.numa_nodes();
  Async<int> finished;
  scheduler.schedule(
      [](TbbNumaScheduler* scheduler, WriteBuffer<int> finished) static -> AsyncTask {
        Async<int> result;
        scheduler->schedule([](WriteBuffer<int> output) static -> AsyncTask {
          execute_batch(1, [](std::size_t) {});
          co_await output = 1;
        }(result.write()));
        int const value = result.get_wait();
        execute_batch(1, [](std::size_t) {});
        co_await finished = value;
      }(&scheduler, finished.write()),
      nodes.back());
  EXPECT_EQ(finished.get_wait(), 1);
  scheduler.run_all();

  // The unpinned child inherits the parent's arena by default. Its
  // submission and both batches must leave the first outside turn free.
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
