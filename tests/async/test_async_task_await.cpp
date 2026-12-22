#include <gtest/gtest.h>
#include <uni20/async/async.hpp>
#include <uni20/async/awaiters.hpp>
#include <uni20/async/cuda_task.hpp>
#include <uni20/async/debug_scheduler.hpp>

#include <string>
#include <vector>

using namespace uni20;
using namespace uni20::async;

namespace
{

struct NestedTaskError
{};

class AlternateHostPromise;
class AlternateHostTask final : public BasicTask {
  public:
    using promise_type = AlternateHostPromise;
    AlternateHostTask(AlternateHostTask&&) = default;

  private:
    explicit AlternateHostTask(TaskHandle handle) : BasicTask(handle, construction_key{}) {}
    friend AlternateHostPromise;
};

// Independent of the optional accounting experiment: initial host admission
// must preserve any concrete host promise and its destruction behavior.
class AlternateHostPromise final : public TaskPromiseBase {
  public:
    static constexpr TaskDomain task_domain = TaskDomain::host;
    template <class... Args>
    AlternateHostPromise(int& destructions, Args&... args)
        : TaskPromiseBase(destructions, args...), destructions_(&destructions)
    {}
    AlternateHostTask get_return_object() noexcept
    {
      return AlternateHostTask(this->initialize_task(std::coroutine_handle<AlternateHostPromise>::from_promise(*this)));
    }
    ~AlternateHostPromise() { ++*destructions_; }

  private:
    int* destructions_;
};

AlternateHostTask alternate_host_task(int& destructions, int& calls)
{
  ++calls;
  co_return;
}

class RejectingDirectTransferScheduler final : public IAsyncScheduler {
  public:
    void schedule_host(BasicTask&& task) override
    {
      if (task.set_scheduler(this)) tasks_.push_back(std::move(task));
    }

    void pause() override {}
    void resume() override {}

    void run()
    {
      std::vector<BasicTask> tasks;
      tasks.swap(tasks_);
      for (auto& task : tasks)
        task.resume();
    }

    [[nodiscard]] bool done() const noexcept { return tasks_.empty(); }

  private:
    bool accepts_route(TaskRoute route) const noexcept override
    {
      return route.domain == TaskDomain::host && !route.cuda_device;
    }

    bool can_direct_transfer(TaskHandle, TaskHandle) const noexcept override { return false; }
    void reschedule(BasicTask&& task) override { tasks_.push_back(std::move(task)); }

    std::vector<BasicTask> tasks_;
};

struct TransferToTask
{
    AsyncTask task;

    [[nodiscard]] constexpr bool await_ready() const noexcept { return false; }

    BasicTask await_suspend(BasicTask current) noexcept
    {
      static_cast<void>(current.release_handle());
      return BasicTask(std::move(task));
    }

    constexpr void await_resume() const noexcept {}
};

struct HoldTask
{
    BasicTask* held;

    [[nodiscard]] constexpr bool await_ready() const noexcept { return false; }

    void await_suspend(BasicTask task) const noexcept { *held = std::move(task); }

    constexpr void await_resume() const noexcept {}
};

} // namespace

TEST(AsyncTaskAwaitTest, InitialAdmissionPreservesAlternateHostPromise)
{
  static_assert(HostTask<AlternateHostTask>);
  DebugScheduler scheduler;
  ScopedScheduler scoped(&scheduler);
  IAsyncScheduler& interface = scheduler;
  int calls = 0, destructions = 0;

  scheduler.pause();
  interface.schedule(alternate_host_task(destructions, calls));
  scheduler.run_all();
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(destructions, 0);
  scheduler.resume();
  scheduler.run_all();
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(destructions, 1);

  schedule(alternate_host_task(destructions, calls));
  auto cancelled = alternate_host_task(destructions, calls);
  cancelled.set_cancel_on_resume();
  scheduler.schedule(std::move(cancelled));
  scheduler.run_all();
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(destructions, 3);
}

TEST(AsyncTaskAwaitTest, ErasedTaskHandlesRetainConcretePromiseDomains)
{
  auto host_task = []() static -> AsyncTask { co_return; }();
  auto cuda_task = []() static -> CudaTask { co_return; }();

  EXPECT_EQ(host_task.handle().domain(), TaskDomain::host);
  EXPECT_EQ(cuda_task.handle().domain(), TaskDomain::cuda);
  EXPECT_FALSE(cuda_promise(cuda_task.handle()).device());

  host_task.set_cancel_on_resume();
  cuda_task.set_cancel_on_resume();
}

TEST(AsyncTaskAwaitTest, CudaDeviceBindingIsStoredOnlyInCudaPromise)
{
  auto task = []() static -> CudaTask { co_return; }();
  auto& promise = cuda_promise(task.handle());

  promise.bind_device(3);
  EXPECT_EQ(promise.device(), 3);

  // Repeating the same pre-start binding is harmless.
  promise.bind_device(3);
  EXPECT_EQ(promise.device(), 3);

  task.set_cancel_on_resume();
}

TEST(AsyncTaskRouteDeathTest, EmptyCudaTaskCannotBindADevice)
{
  CudaTask task;
  EXPECT_DEATH(cuda_promise(task.handle()).bind_device(0), "CUDA task must not be empty");
}

TEST(AsyncTaskRouteDeathTest, CudaDeviceBindingRequiresNonnegativeOrdinal)
{
  auto task = []() static -> CudaTask { co_return; }();
  EXPECT_DEATH(cuda_promise(task.handle()).bind_device(-1), "CUDA device ordinal must be non-negative");
  task.set_cancel_on_resume();
}

TEST(AsyncTaskRouteDeathTest, CudaDeviceCannotBeRebound)
{
  auto task = []() static -> CudaTask { co_return; }();
  auto& promise = cuda_promise(task.handle());
  promise.bind_device(3);

  EXPECT_DEATH(promise.bind_device(4), "cannot rebind a CUDA task");

  task.set_cancel_on_resume();
}

TEST(AsyncTaskRouteDeathTest, CudaDeviceCannotBeBoundAfterTaskStarts)
{
  auto task = []() static -> CudaTask { co_return; }();
  auto& promise = cuda_promise(task.handle());
  promise.mark_started();

  EXPECT_DEATH(promise.bind_device(3), "after the task has started");

  task.set_cancel_on_resume();
}

TEST(AsyncTaskRouteDeathTest, CrossDomainChildRequiresCompatibleScheduler)
{
  EXPECT_DEATH(
      {
        DebugScheduler scheduler;
        auto child = []() static -> CudaTask { co_return; }();
        auto parent = [](CudaTask child) static -> AsyncTask { co_await child; }(std::move(child));
        scheduler.schedule(std::move(parent));
        scheduler.run_all();
      },
      "scheduler does not accept task route");
}

TEST(AsyncTaskRouteDeathTest, CudaTaskCannotBindToHostScheduler)
{
  EXPECT_DEATH(
      {
        DebugScheduler scheduler;
        auto task = []() static -> CudaTask { co_return; }();
        static_cast<void>(task.set_scheduler(&scheduler));
      },
      "scheduler does not accept task route");
}

#ifndef NDEBUG
TEST(AsyncTaskRouteDeathTest, SchedulerRouteCannotBeNull)
{
  EXPECT_DEATH(
      {
        auto task = []() static -> AsyncTask { co_return; }();
        static_cast<void>(task.set_scheduler(nullptr));
      },
      "task scheduler route cannot be null");
}
#endif

/// \brief A coroutine that forwards one value from a read buffer to a write buffer.
AsyncTask assign_task(ReadBuffer<int> readBuf, WriteBuffer<int> writeBuf, int& count)
{
  auto& val = co_await readBuf;
  co_await writeBuf = val;
  ++count; // count this coroutine
  co_return;
}

TEST(AsyncTaskAwaitTest, AsyncTaskAwait_NestedAssignment)
{
  Async<int> a = 123;
  Async<int> b;

  int count = 0;
  DebugScheduler sched;

  auto outer = [](ReadBuffer<int> a, WriteBuffer<int> b, int& count) static -> AsyncTask {
    auto task = assign_task(a, std::move(b), count);
    co_await task;
    ++count; // count this coroutine
    co_return;
  }(a.read(), b.write(), count);

  sched.schedule(std::move(outer));
  sched.run_all();

  EXPECT_EQ(count, 2); // both inner and outer should have run

  auto result = b.get_wait(sched);
  EXPECT_EQ(result, 123);
}

TEST(AsyncTaskAwaitTest, AsyncTaskAwait_IntermediateChannel)
{
  DebugScheduler sched;
  int count = 0;

  Async<int> input = 5;
  Async<int> output;

  // Stage 1: compute an intermediate result into a temporary async channel.
  auto kernel = [](ReadBuffer<int> a, WriteBuffer<int> b, int& count) static -> AsyncTask {
    auto& val = co_await a;
    co_await b = val * 2;
    ++count;
    co_return;
  };

  auto outer = [](ReadBuffer<int> in, WriteBuffer<int> final_out, auto kernel_fn, int& count) static -> AsyncTask {
    // This test checks `co_await AsyncTask` sequencing with a local intermediate channel.
    // The outer coroutine awaits an inner coroutine that writes `tmp`, then consumes `tmp`
    // and writes `final_out`.
    Async<int> tmp;

    // Awaiting the nested task must complete stage 1 before stage 2 starts.
    co_await kernel_fn(in, tmp.write(), count);
    EXPECT_EQ(count, 1); // the inner coroutine must have finished once we get here

    // Stage 2: consume the intermediate channel and write the final result.
    auto mid = co_await tmp.read();
    co_await final_out = mid + 1;
    ++count;
    co_return;
  }(input.read(), output.write(), kernel, count);

  sched.schedule(std::move(outer));
  sched.run_all();

  auto result = output.get_wait(sched); // Access directly, test already count
  EXPECT_EQ(result, 11);                // (5 * 2) + 1
  EXPECT_EQ(count, 2);                  // both kernel and outer
}

TEST(AsyncTaskAwaitTest, NestedTaskPreservesExplicitSchedulerAndReturnsToParentScheduler)
{
  DebugScheduler parent_scheduler;
  DebugScheduler child_scheduler;
  std::vector<std::string> events;

  auto child = [](std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("child");
    co_return;
  }(events);
  ASSERT_TRUE(child.set_scheduler(&child_scheduler));

  auto parent = [](AsyncTask child, std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("parent before");
    co_await child;
    events.emplace_back("parent after");
  }(std::move(child), events);

  parent_scheduler.schedule(std::move(parent));
  parent_scheduler.run_all();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before"}));

  child_scheduler.run_all();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child"}));

  parent_scheduler.run_all();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child", "parent after"}));
}

TEST(AsyncTaskAwaitTest, SuspendedOwnedTaskCanMigrateBetweenCompatibleSchedulers)
{
  DebugScheduler first_scheduler;
  DebugScheduler second_scheduler;
  BasicTask held;
  std::vector<int> events;

  auto task = [](HoldTask hold, std::vector<int>& events) static -> AsyncTask {
    events.push_back(1);
    co_await hold;
    events.push_back(2);
  }(HoldTask{&held}, events);

  first_scheduler.schedule(std::move(task));
  first_scheduler.run_all();

  ASSERT_TRUE(held);
  EXPECT_EQ(events, (std::vector<int>{1}));
  EXPECT_TRUE(first_scheduler.done());

  ASSERT_TRUE(held.set_scheduler(&second_scheduler));
  BasicTask::reschedule(std::move(held));
  second_scheduler.run_all();

  EXPECT_EQ(events, (std::vector<int>{1, 2}));
  EXPECT_TRUE(second_scheduler.done());
}

TEST(AsyncTaskAwaitTest, NestedTaskOnSameExplicitSchedulerUsesSymmetricTransfer)
{
  DebugScheduler scheduler;
  std::vector<std::string> events;

  auto child = [](std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("child");
    co_return;
  }(events);
  ASSERT_TRUE(child.set_scheduler(&scheduler));

  auto parent = [](AsyncTask child, std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("parent before");
    co_await child;
    events.emplace_back("parent after");
  }(std::move(child), events);

  scheduler.schedule(std::move(parent));
  scheduler.run();

  EXPECT_TRUE(scheduler.done());
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child", "parent after"}));
}

TEST(AsyncTaskAwaitTest, SchedulerCanRejectSameDomainDirectTransfer)
{
  RejectingDirectTransferScheduler scheduler;
  std::vector<std::string> events;

  auto child = [](std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("child");
    co_return;
  }(events);

  auto parent = [](AsyncTask child, std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("parent before");
    co_await child;
    events.emplace_back("parent after");
  }(std::move(child), events);

  scheduler.schedule(std::move(parent));
  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before"}));

  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child"}));

  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child", "parent after"}));
  EXPECT_TRUE(scheduler.done());
}

TEST(AsyncTaskAwaitTest, ReturnedBasicTaskUsesSchedulerTransferPolicy)
{
  RejectingDirectTransferScheduler scheduler;
  std::vector<std::string> events;

  auto child = [](std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("child");
    co_return;
  }(events);

  auto parent = [](AsyncTask child, std::vector<std::string>& events) static -> AsyncTask {
    events.emplace_back("parent before");
    co_await TransferToTask{std::move(child)};
    events.emplace_back("parent after");
  }(std::move(child), events);

  scheduler.schedule(std::move(parent));
  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before"}));

  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child"}));

  scheduler.run();
  EXPECT_EQ(events, (std::vector<std::string>{"parent before", "child", "parent after"}));
  EXPECT_TRUE(scheduler.done());
}

TEST(AsyncTaskAwaitTest, NestedTaskExceptionIsRethrownAtAwaitResume)
{
  DebugScheduler scheduler;
  bool caught = false;

  auto child = []() static -> AsyncTask {
    throw NestedTaskError{};
    co_return;
  }();

  auto parent = [](AsyncTask child, bool& caught) static -> AsyncTask {
    try
    {
      co_await child;
    }
    catch (NestedTaskError const&)
    {
      caught = true;
    }
  }(std::move(child), caught);

  scheduler.schedule(std::move(parent));
  scheduler.run_all();

  EXPECT_TRUE(caught);
}
