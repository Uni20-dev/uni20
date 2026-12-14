#include <cstddef>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <gtest/gtest.h>
#include <uni20/async/async.hpp>
#include <uni20/async/async_task.hpp>
#include <uni20/async/awaiters.hpp>
#include <uni20/async/debug_scheduler.hpp>

using namespace uni20;
using namespace uni20::async;

namespace
{

struct OrCancelTestError
{};

struct TryAwaitResultError
{};

struct ThrowingReadyAwaiter
{
    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}
    [[noreturn]] int await_resume() const { throw TryAwaitResultError{}; }
};

struct TryAwaitReadinessError
{};

struct ThrowingReadinessAwaiter
{
    [[noreturn]] bool await_ready() const { throw TryAwaitReadinessError{}; }
    void await_suspend(BasicTask) const noexcept {}
    [[nodiscard]] int await_resume() const noexcept { return 0; }
};

struct StringValueAwaiter
{
    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}
    [[nodiscard]] std::string await_resume() const { return "owned result"; }
};

struct ExternalReferenceAwaiter
{
    int* value;

    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}
    [[nodiscard]] int const& await_resume() const noexcept { return *value; }
};

struct RvalueReferenceAwaiter
{
    int value;

    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}
    [[nodiscard]] int&& await_resume() noexcept { return std::move(value); }
};

struct RefQualifiedResultAwaiter
{
    int value;
    bool* resumed_as_rvalue;

    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}

    [[nodiscard]] int const& await_resume() const& noexcept
    {
      *resumed_as_rvalue = false;
      return value;
    }

    [[nodiscard]] int await_resume() && noexcept
    {
      *resumed_as_rvalue = true;
      return value;
    }
};

// Resumes a task as soon as it is rescheduled, so a coroutine can finish inside the
// await_suspend() that released its last claim.
class InlineScheduler final : public IAsyncScheduler {
  public:
    void schedule_host(BasicTask&& task) override
    {
      if (task.set_scheduler(this)) task.resume();
    }

    void pause() override {}
    void resume() override {}

  private:
    bool accepts_route(TaskRoute route) const noexcept override
    {
      return route.domain == TaskDomain::host && !route.cuda_device;
    }

    bool can_direct_transfer(TaskHandle, TaskHandle) const noexcept override { return false; }
    void reschedule(BasicTask&& task) override { task.resume(); }
};

class ZeroedFramePromise;
class ZeroedFrameTask final : public BasicTask {
  public:
    using promise_type = ZeroedFramePromise;
    ZeroedFrameTask(ZeroedFrameTask&&) = default;

  private:
    explicit ZeroedFrameTask(TaskHandle handle) : BasicTask(handle, construction_key{}) {}
    friend ZeroedFramePromise;
};

// Zeroes the frame when it is freed, so a read of a destroyed frame sees cleared flags. The stores
// go through a volatile pointer because a compiler may drop a memset before a deallocation.
class ZeroedFramePromise final : public TaskPromiseBase {
  public:
    static constexpr TaskDomain task_domain = TaskDomain::host;
    template <class... Args> explicit ZeroedFramePromise(Args&... args) : TaskPromiseBase(args...) {}

    ZeroedFrameTask get_return_object() noexcept
    {
      return ZeroedFrameTask(this->initialize_task(std::coroutine_handle<ZeroedFramePromise>::from_promise(*this)));
    }

    static void* operator new(std::size_t size) { return ::operator new(size); }

    static void operator delete(void* frame, std::size_t size) noexcept
    {
      auto* bytes = static_cast<unsigned char volatile*>(frame);
      for (std::size_t i = 0; i < size; ++i)
        bytes[i] = 0;
      ::operator delete(frame, size);
    }
};

// Releases its claim through the scheduler, which resumes the coroutine at once.
struct ResumesAtOnce
{
    [[nodiscard]] bool await_ready() const noexcept { return false; }
    void await_suspend(BasicTask task) noexcept { BasicTask::reschedule(std::move(task)); }
    [[nodiscard]] int await_resume() const noexcept { return 1; }
};

int ready_child_suspends = 0;

// Ready at once, so all(...) must never suspend on it.
struct AlreadyReady
{
    [[nodiscard]] bool await_ready() const noexcept { return true; }

    void await_suspend(BasicTask task) noexcept
    {
      ++ready_child_suspends;
      static_cast<void>(task.release_handle());
    }

    [[nodiscard]] int await_resume() const noexcept { return 2; }
};

int resumptions = 0;

// Ready at once, and counts its resumptions.
struct CountsResumption
{
    [[nodiscard]] bool await_ready() const noexcept { return true; }
    void await_suspend(BasicTask) const noexcept {}

    [[nodiscard]] int await_resume() const noexcept
    {
      ++resumptions;
      return 3;
    }
};

AsyncTask fail_writer(WriteBuffer<int> writer)
{
  static_cast<void>(writer);
  throw std::runtime_error("producer failure");
  co_return;
}

ZeroedFrameTask join_child_that_resumes_at_once(int& sum)
{
  auto [a, b] = co_await all(ResumesAtOnce{}, AlreadyReady{});
  sum = a + b;
}

} // namespace

TEST(AsyncAwaitersTest, TryAwaitReady)
{
  Async<int> a = 123;
  DebugScheduler sched;
  int count = 0;

  auto task = [](int& count, ReadBuffer<int> rbuf) static -> AsyncTask {
    auto opt = co_await try_await(rbuf);
    EXPECT_TRUE(opt.has_value());
    EXPECT_EQ(*opt, 123);
    ++count;
    co_return;
  }(count, a.read());

  sched.schedule(std::move(task));
  sched.run_all();
  EXPECT_EQ(count, 1);
}

TEST(AsyncAwaitersTest, TryAwaitReadBufferBeforeAndAfterInitialization)
{
  Async<int> value;
  DebugScheduler sched;

  auto writer = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 42;
    EXPECT_EQ(co_await writer, 42);
    co_return;
  }(value.write());

  auto reader = [](ReadBuffer<int> reader) static -> AsyncTask {
    auto first = co_await try_await(reader);
    EXPECT_FALSE(first.has_value());

    auto& waited = co_await reader;
    EXPECT_EQ(waited, 42);

    auto second = co_await try_await(reader);
    EXPECT_TRUE(second.has_value());
    EXPECT_EQ(second->get(), 42);
    co_return;
  }(value.read());

  sched.schedule(std::move(reader));
  sched.run_all();
  sched.schedule(std::move(writer));
  sched.run_all();
}

TEST(AsyncAwaitersTest, TryAwaitFailsThenSucceeds)
{
  int count = 0;
  Async<int> a;
  DebugScheduler sched;

  auto writer = [](int& count, WriteBuffer<int> w) static -> AsyncTask {
    co_await w = 99;
    EXPECT_EQ(co_await w, 99);
    ++count;
    co_return;
  }(count, a.write());

  auto task = [](int& count, ReadBuffer<int> rbuf) static -> AsyncTask {
    auto opt = co_await try_await(rbuf);
    EXPECT_FALSE(opt.has_value());
    auto& val = co_await rbuf;
    EXPECT_EQ(val, 99);
    ++count;
    co_return;
  }(count, a.read());

  sched.schedule(std::move(task));
  sched.run_all();
  sched.schedule(std::move(writer));
  sched.run_all();
  EXPECT_EQ(count, 2);
}

TEST(AsyncAwaitersTest, TryAwaitPropagatesReadyResultException)
{
  DebugScheduler scheduler;
  bool caught = false;

  auto task = [](bool& caught) static -> AsyncTask {
    ThrowingReadyAwaiter awaiter;
    try
    {
      static_cast<void>(co_await try_await(awaiter));
    }
    catch (TryAwaitResultError const&)
    {
      caught = true;
    }
  }(caught);

  scheduler.schedule(std::move(task));
  scheduler.run_all();

  EXPECT_TRUE(caught);
}

TEST(AsyncAwaitersTest, TryAwaitPropagatesReadinessException)
{
  DebugScheduler scheduler;
  bool caught = false;

  auto task = [](bool& caught) static -> AsyncTask {
    ThrowingReadinessAwaiter awaiter;
    try
    {
      static_cast<void>(co_await try_await(awaiter));
    }
    catch (TryAwaitReadinessError const&)
    {
      caught = true;
    }
  }(caught);

  scheduler.schedule(std::move(task));
  scheduler.run_all();

  EXPECT_TRUE(caught);
}

TEST(AsyncAwaitersTest, TryAwaitOwnsResultsFromOwnedAwaiters)
{
  DebugScheduler scheduler;
  int result = 0;

  auto task = [](int& result) static -> AsyncTask {
    auto value = co_await try_await(ValueAwaiter<int>{42});
    auto rvalue_reference = co_await try_await(RvalueReferenceAwaiter{43});
    static_assert(std::same_as<decltype(value), std::optional<int>>);
    static_assert(std::same_as<decltype(rvalue_reference), std::optional<int>>);
    EXPECT_TRUE(value);
    EXPECT_TRUE(rvalue_reference);
    if (!value || !rvalue_reference) co_return;
    result = *value + *rvalue_reference;
  }(result);

  scheduler.schedule(std::move(task));
  scheduler.run_all();

  EXPECT_EQ(result, 85);
}

TEST(AsyncAwaitersTest, AllAwaiterTwoBuffers)
{
  int count = 0;
  Async<int> a = 10;
  Async<int> b = 20;
  DebugScheduler sched;

  int sum = 0;
  auto task = [](ReadBuffer<int> a, ReadBuffer<int> b, int& count, int& sum) static -> AsyncTask {
    auto [va, vb] = co_await all(a, b);
    sum = va + vb;
    ++count;
    co_return;
  }(a.read(), b.read(), count, sum);

  sched.schedule(std::move(task));
  sched.run_all();
  EXPECT_EQ(sum, 30);
  EXPECT_EQ(count, 1);
}

TEST(AsyncAwaitersTest, AllAwaiterOwnsValuesAndPreservesLvalueReferences)
{
  int external = 7;
  bool resumed_as_rvalue = false;
  ExternalReferenceAwaiter reference_awaiter{&external};
  RvalueReferenceAwaiter rvalue_reference_awaiter{11};

  auto results = all(StringValueAwaiter{}, reference_awaiter, rvalue_reference_awaiter,
                     RefQualifiedResultAwaiter{13, &resumed_as_rvalue})
                     .await_resume();

  using result_type = decltype(results);
  static_assert(std::same_as<std::tuple_element_t<0, result_type>, std::string>);
  static_assert(std::same_as<std::tuple_element_t<1, result_type>, int const&>);
  static_assert(std::same_as<std::tuple_element_t<2, result_type>, int>);
  static_assert(std::same_as<std::tuple_element_t<3, result_type>, int>);

  EXPECT_EQ(std::get<0>(results), "owned result");
  EXPECT_EQ(std::get<1>(results), 7);
  EXPECT_EQ(std::get<2>(results), 11);
  EXPECT_EQ(std::get<3>(results), 13);
  EXPECT_TRUE(resumed_as_rvalue);

  external = 17;
  EXPECT_EQ(std::get<1>(results), 17);
}

TEST(AsyncAwaitersTest, CoroutineAllConsumesOwnedAwaiters)
{
  DebugScheduler scheduler;
  bool resumed_as_rvalue = false;
  std::string result;

  auto task = [](bool& resumed_as_rvalue, std::string& result) static -> AsyncTask {
    // A named tuple, not a structured binding: GCC 15 without LTO reports the hidden binding object
    // holding a std::string as maybe uninitialized on the coroutine's cleanup path.
    auto results = co_await all(StringValueAwaiter{}, RefQualifiedResultAwaiter{23, &resumed_as_rvalue});
    result = std::get<0>(results) + ": " + std::to_string(std::get<1>(results));
  }(resumed_as_rvalue, result);

  scheduler.schedule(std::move(task));
  scheduler.run_all();

  EXPECT_TRUE(resumed_as_rvalue);
  EXPECT_EQ(result, "owned result: 23");
}

TEST(AsyncAwaitersTest, AllAwaiterBlockedThenUnblocked)
{
  int count = 0;
  Async<int> a;
  Async<int> b;
  DebugScheduler sched;

  auto writer_a = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 42;
    EXPECT_EQ(co_await w, 42);
    ++count;
    co_return;
  }(a.write(), count);

  auto writer_b = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 77;
    EXPECT_EQ(co_await w, 77);
    ++count;
    co_return;
  }(b.write(), count);

  auto task = [](ReadBuffer<int> a, ReadBuffer<int> b, int& count) static -> AsyncTask {
    auto [va, vb] = co_await all(a, b);
    EXPECT_EQ(va, 42);
    EXPECT_EQ(vb, 77);
    ++count;
    co_return;
  }(a.read(), b.read(), count);

  sched.schedule(std::move(task));
  sched.run_all();
  EXPECT_EQ(count, 0);

  sched.schedule(std::move(writer_b));
  sched.run_all();
  EXPECT_EQ(count, 1);

  sched.schedule(std::move(writer_a));
  sched.run_all();
  EXPECT_EQ(count, 3);
}

TEST(AsyncAwaitersTest, AllAwaiterOneUnblocksThenSecond)
{
  int count = 0;
  Async<int> a;
  Async<int> b;
  DebugScheduler sched;

  auto writer_a = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 42;
    EXPECT_EQ(co_await w, 42);
    ++count;
    co_return;
  }(a.write(), count);

  auto writer_b = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 77;
    EXPECT_EQ(co_await w, 77);
    ++count;
    co_return;
  }(b.write(), count);

  auto task = [](ReadBuffer<int> a, ReadBuffer<int> b, int& count) static -> AsyncTask {
    auto [va, vb] = co_await all(a, b);
    EXPECT_EQ(va, 42);
    EXPECT_EQ(vb, 77);
    ++count;
    co_return;
  }(a.read(), b.read(), count);

  sched.schedule(std::move(writer_b));
  sched.run_all();
  EXPECT_EQ(count, 1);

  // schedule the task, but it should still be blocked on writer_a
  sched.schedule(std::move(task));
  sched.run_all();
  EXPECT_EQ(count, 1);

  sched.schedule(std::move(writer_a));
  sched.run_all();
  EXPECT_EQ(count, 3);
}

TEST(AsyncAwaitersTest, AllAwaiterNoneBlocked)
{
  int count = 0;
  Async<int> a;
  Async<int> b;
  DebugScheduler sched;

  auto writer_a = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 42;
    EXPECT_EQ(co_await w, 42);
    ++count;
    co_return;
  }(a.write(), count);

  auto writer_b = [](WriteBuffer<int> w, int& count) static -> AsyncTask {
    co_await w = 77;
    EXPECT_EQ(co_await w, 77);
    ++count;
    co_return;
  }(b.write(), count);

  auto task = [](ReadBuffer<int> a, ReadBuffer<int> b, int& count) static -> AsyncTask {
    auto [va, vb] = co_await all(a, b);
    EXPECT_EQ(va, 42);
    EXPECT_EQ(vb, 77);
    ++count;
    co_return;
  }(a.read(), b.read(), count);

  sched.schedule(std::move(writer_b));
  sched.run_all();
  EXPECT_EQ(count, 1);

  sched.schedule(std::move(writer_a));
  sched.run_all();
  EXPECT_EQ(count, 2);

  // schedule the task, it should be able to run immediately
  sched.schedule(std::move(task));
  sched.run_all();
  EXPECT_EQ(count, 3);
}

// all(...) resumes the children after one that throws, and then rethrows the first failure.
TEST(AsyncAwaitersTest, AllAwaiterResumesEveryChildAfterOneThrows)
{
  DebugScheduler sched;
  ScopedScheduler scoped(&sched);
  Async<int> failed = 0;
  schedule(fail_writer(failed.write()));
  sched.run_all();
  resumptions = 0;
  bool caught = false;
  schedule([](ReadBuffer<int> reader, bool& caught) static -> AsyncTask {
    try
    {
      static_cast<void>(co_await all(reader, CountsResumption{}));
    }
    catch (std::runtime_error const&)
    {
      caught = true;
    }
  }(failed.read(), caught));
  sched.run_all();
  EXPECT_TRUE(caught);
  EXPECT_EQ(resumptions, 1);
}

// A writer that the join waited for is acquired even when an earlier child throws. Released
// unacquired, it would cancel a writer its epoch had already started, which Debug builds reject
// with DEBUG_CHECK(!writer_active_). The epoch must still let a later writer run.
TEST(AsyncAwaitersTest, AllAwaiterAcquiresAWaitingWriterAfterAnEarlierChildThrows)
{
  DebugScheduler sched;
  ScopedScheduler scoped(&sched);
  Async<int> failed = 0;
  Async<int> out = 0;
  schedule(fail_writer(failed.write()));
  sched.run_all();
  auto first_writer = [](WriteBuffer<int> w) static -> AsyncTask { co_await w = 5; }(out.write());
  schedule([](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    auto [value, proxy] = co_await all(reader, writer);
    proxy = value;
  }(failed.read(), out.write()));
  sched.run_all(); // the join waits for the first writer
  schedule(std::move(first_writer));
  sched.run_all();
  EXPECT_THROW((void)out.get_wait(), std::runtime_error);

  bool wrote = false;
  schedule([](WriteBuffer<int> w, bool& wrote) static -> AsyncTask {
    co_await w = 7;
    wrote = true;
  }(out.write(), wrote));
  sched.run_all();
  EXPECT_TRUE(wrote);
}

// The last pending child of all(...) can resume the coroutine before await_suspend() returns, and
// the coroutine can finish and free its frame. A ready child after it must not be suspended on
// because its flag in the freed frame no longer reads as ready.
TEST(AsyncAwaitersTest, AllAwaiterLeavesTheFrameAloneAfterTheLastClaim)
{
  InlineScheduler scheduler;
  IAsyncScheduler& interface = scheduler;
  int sum = 0;
  ready_child_suspends = 0;
  interface.schedule(join_child_that_resumes_at_once(sum));
  EXPECT_EQ(sum, 3);
  EXPECT_EQ(ready_child_suspends, 0);
}

TEST(AsyncAwaitersTest, BufferAwaitersSupportRepeatedCoAwait)
{
  Async<int> value;
  DebugScheduler sched;

  int read_sum = 0;
  int maybe_value = 0;
  int cancel_sum = 0;
  bool reader_finished = false;

  auto writer = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 1;
    EXPECT_EQ(co_await writer, 1);

    co_await writer = 2;
    EXPECT_EQ(co_await writer, 2);

    auto writable_1 = co_await writer;
    EXPECT_EQ(writable_1, 2);
    writable_1 = 3;

    auto writable_2 = co_await writer;
    EXPECT_EQ(writable_2, 3);

    auto& storage_1 = co_await writer.storage();
    auto& storage_2 = co_await writer.storage();
    EXPECT_EQ(&storage_1, &storage_2);
    EXPECT_TRUE(storage_1.constructed());
    auto* ptr = storage_1.get();
    EXPECT_NE(ptr, nullptr);
    if (ptr == nullptr) co_return;
    EXPECT_EQ(*ptr, 3);

    auto taken_1 = co_await writer.take();
    EXPECT_EQ(taken_1, 3);
    EXPECT_FALSE(storage_1.constructed());

    co_await writer = 5;
    EXPECT_EQ(co_await writer, 5);

    auto taken_2 = co_await writer.take();
    EXPECT_EQ(taken_2, 5);

    co_await writer = 7;
    EXPECT_EQ(co_await writer, 7);
    co_return;
  }(value.write());

  auto reader = [](ReadBuffer<int> reader, int& read_sum, int& maybe_value, int& cancel_sum,
                   bool& finished) static -> AsyncTask {
    auto const& first = co_await reader;
    auto const& second = co_await reader;
    read_sum = first + second;

    auto maybe_1 = co_await reader.maybe();
    auto maybe_2 = co_await reader.maybe();
    EXPECT_NE(maybe_1, nullptr);
    EXPECT_NE(maybe_2, nullptr);
    if (maybe_1 == nullptr || maybe_2 == nullptr) co_return;
    maybe_value = *maybe_1 + *maybe_2;

    auto cancel_1 = co_await reader.or_cancel();
    auto cancel_2 = co_await reader.or_cancel();
    cancel_sum = cancel_1 + cancel_2;

    finished = true;
    co_return;
  }(value.read(), read_sum, maybe_value, cancel_sum, reader_finished);

  sched.schedule(std::move(reader));
  sched.run_all();
  EXPECT_FALSE(reader_finished);

  sched.schedule(std::move(writer));
  sched.run_all();

  EXPECT_TRUE(reader_finished);
  EXPECT_EQ(read_sum, 14);
  EXPECT_EQ(maybe_value, 14);
  EXPECT_EQ(cancel_sum, 14);
}

TEST(AsyncAwaitersTest, TransferReadBufferReturnsOwningProxy)
{
  Async<int> value = 19;
  DebugScheduler sched;

  int result = 0;
  bool released = false;

  auto reader = [](ReadBuffer<int> reader, int& result, bool& released) static -> AsyncTask {
    auto owned = co_await reader.transfer();
    result = owned.get();
    owned.release();
    released = true;
    co_return;
  }(value.read(), result, released);

  sched.schedule(std::move(reader));
  sched.run_all();

  EXPECT_TRUE(released);
  EXPECT_EQ(result, 19);
}

TEST(AsyncAwaitersTest, TransferReadBufferGetReleaseAllowsSameCoroutineWriteAcquire)
{
  Async<int> value = 23;
  DebugScheduler sched;

  bool writer_ready_after_release = false;
  int observed = 0;

  auto const task_fn = [](ReadBuffer<int> reader, WriteBuffer<int> writer, bool& writer_ready_after_release,
                          int& observed) static -> AsyncTask {
    observed = (co_await reader.transfer()).get_release();
    writer_ready_after_release = writer.await_ready();
    co_await writer = observed + 1;
    co_return;
  };
  auto reader = value.read();
  auto writer = value.write();
  auto task = task_fn(std::move(reader), std::move(writer), writer_ready_after_release, observed);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_EQ(observed, 23);
  EXPECT_TRUE(writer_ready_after_release);
  EXPECT_EQ(value.get_wait(), 24);
}

TEST(AsyncAwaitersTest, TransferReadBufferMaybeReturnsOwningProxy)
{
  Async<int> value = 27;
  DebugScheduler sched;

  bool has_value = false;
  int read_value = 0;

  auto reader = [](ReadBuffer<int> reader, bool& has_value, int& read_value) static -> AsyncTask {
    auto maybe = co_await reader.transfer().maybe();
    has_value = static_cast<bool>(maybe);
    if (maybe)
    {
      read_value = maybe->get();
      maybe->release();
    }
    co_return;
  }(value.read(), has_value, read_value);

  sched.schedule(std::move(reader));
  sched.run_all();

  EXPECT_TRUE(has_value);
  EXPECT_EQ(read_value, 27);
}

TEST(AsyncAwaitersTest, TransferReadBufferMaybeReportsCancelled)
{
  Async<int> value;
  auto writer = value.write();
  writer.release();

  DebugScheduler sched;
  bool has_value = true;

  auto reader = [](ReadBuffer<int> reader, bool& has_value) static -> AsyncTask {
    auto maybe = co_await reader.transfer().maybe();
    has_value = static_cast<bool>(maybe);
    if (maybe) maybe->release();
    co_return;
  }(value.read(), has_value);

  sched.schedule(std::move(reader));
  sched.run_all();

  EXPECT_FALSE(has_value);
}

TEST(AsyncAwaitersTest, TransferReadBufferOrCancelReturnsOwningProxy)
{
  Async<int> value = 31;
  DebugScheduler sched;

  int result = 0;
  bool released = false;

  auto reader = [](ReadBuffer<int> reader, int& result, bool& released) static -> AsyncTask {
    auto owned = co_await reader.transfer().or_cancel();
    result = owned.get();
    owned.release();
    released = true;
    co_return;
  }(value.read(), result, released);

  sched.schedule(std::move(reader));
  sched.run_all();

  EXPECT_TRUE(released);
  EXPECT_EQ(result, 31);
}

TEST(AsyncAwaitersTest, TransferReadBufferOrCancelThrowsOnCancelled)
{
  Async<int> value;
  auto writer = value.write();
  writer.release();

  DebugScheduler sched;
  bool cancelled = false;

  auto reader = [](ReadBuffer<int> reader, bool& cancelled) static -> AsyncTask {
    try
    {
      auto owned = co_await reader.transfer().or_cancel();
      owned.release();
    }
    catch (task_cancelled const&)
    {
      cancelled = true;
    }
    co_return;
  }(value.read(), cancelled);

  sched.schedule(std::move(reader));
  sched.run_all();

  EXPECT_TRUE(cancelled);
}

TEST(AsyncAwaitersTest, OrCancelPropagatesReadyException)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto fail = [](WriteBuffer<int> writer) static -> AsyncTask {
    (void)writer;
    throw OrCancelTestError{};
    co_return;
  }(source.write());
  sched.schedule(std::move(fail));
  sched.run_all();

  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    int const value = co_await reader.or_cancel();
    co_await writer = value;
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  EXPECT_THROW((void)output.get_wait(), OrCancelTestError);
}

TEST(AsyncAwaitersTest, TransferOrCancelPropagatesReadyException)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto fail = [](WriteBuffer<int> writer) static -> AsyncTask {
    (void)writer;
    throw OrCancelTestError{};
    co_return;
  }(source.write());
  sched.schedule(std::move(fail));
  sched.run_all();

  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    auto value = co_await reader.transfer().or_cancel();
    co_await writer = value.get();
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  EXPECT_THROW((void)output.get_wait(), OrCancelTestError);
}

TEST(AsyncAwaitersTest, OrCancelPropagatesExceptionAfterSuspension)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto source_writer = source.write();
  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    int const value = co_await reader.or_cancel();
    co_await writer = value;
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  auto fail = [](WriteBuffer<int> writer) static -> AsyncTask {
    (void)writer;
    throw OrCancelTestError{};
    co_return;
  }(std::move(source_writer));
  sched.schedule(std::move(fail));
  sched.run_all();

  EXPECT_THROW((void)output.get_wait(), OrCancelTestError);
}

TEST(AsyncAwaitersTest, TransferOrCancelPropagatesExceptionAfterSuspension)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto source_writer = source.write();
  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    auto value = co_await reader.transfer().or_cancel();
    co_await writer = value.get();
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  auto fail = [](WriteBuffer<int> writer) static -> AsyncTask {
    (void)writer;
    throw OrCancelTestError{};
    co_return;
  }(std::move(source_writer));
  sched.schedule(std::move(fail));
  sched.run_all();

  EXPECT_THROW((void)output.get_wait(), OrCancelTestError);
}

TEST(AsyncAwaitersTest, TransferOrCancelExceptionCanBeHandledAfterSuspension)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto source_writer = source.write();
  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    bool caught = false;
    try
    {
      (void)co_await reader.transfer().or_cancel();
    }
    catch (OrCancelTestError const&)
    {
      caught = true;
    }
    if (caught) co_await writer = 42;
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  auto fail = [](WriteBuffer<int> writer) static -> AsyncTask {
    (void)writer;
    throw OrCancelTestError{};
    co_return;
  }(std::move(source_writer));
  sched.schedule(std::move(fail));
  sched.run_all();

  EXPECT_EQ(output.get_wait(), 42);
}

TEST(AsyncAwaitersTest, TransferOrCancelCancelsOutputAfterSuspension)
{
  Async<int> source;
  Async<int> output;
  DebugScheduler sched;

  auto source_writer = source.write();
  auto dependent = [](ReadBuffer<int> reader, WriteBuffer<int> writer) static -> AsyncTask {
    auto value = co_await reader.transfer().or_cancel();
    co_await writer = value.get();
  }(source.read(), output.write());
  sched.schedule(std::move(dependent));
  sched.run_all();

  source_writer.release();
  sched.run_all();

  EXPECT_THROW((void)output.get_wait(), buffer_read_uninitialized);
}

TEST(AsyncAwaitersTest, TransferReadBufferKeepsRefcountStableDuringOwnershipTransfer)
{
  Async<int> value = 5;
  DebugScheduler sched;

  std::size_t count_before = 0;
  std::size_t count_during = 0;
  std::size_t count_after = 0;

  auto task = [](ReadBuffer<int> reader, shared_storage<int> const& storage, std::size_t& count_before,
                 std::size_t& count_during, std::size_t& count_after) static -> AsyncTask {
    count_before = storage.use_count();
    {
      auto owned = co_await reader.transfer();
      count_during = storage.use_count();
      (void)owned.get();
    }
    count_after = storage.use_count();
    co_return;
  }(value.read(), value.storage(), count_before, count_during, count_after);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_EQ(count_before, 2u);
  EXPECT_EQ(count_during, count_before);
  EXPECT_EQ(count_after, 1u);
}

TEST(AsyncAwaitersTest, TransferReadMaybeKeepsRefcountStableDuringOwnershipTransfer)
{
  Async<int> value = 6;
  DebugScheduler sched;

  std::size_t count_before = 0;
  std::size_t count_during = 0;
  std::size_t count_after = 0;
  bool saw_value = false;

  auto task = [](ReadBuffer<int> reader, shared_storage<int> const& storage, std::size_t& count_before,
                 std::size_t& count_during, std::size_t& count_after, bool& saw_value) static -> AsyncTask {
    count_before = storage.use_count();
    {
      auto maybe = co_await reader.transfer().maybe();
      if (maybe)
      {
        saw_value = true;
        count_during = storage.use_count();
        maybe->release();
      }
    }
    count_after = storage.use_count();
    co_return;
  }(value.read(), value.storage(), count_before, count_during, count_after, saw_value);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_TRUE(saw_value);
  EXPECT_EQ(count_before, 2u);
  EXPECT_EQ(count_during, count_before);
  EXPECT_EQ(count_after, 1u);
}

TEST(AsyncAwaitersTest, TransferReadOrCancelKeepsRefcountStableDuringOwnershipTransfer)
{
  Async<int> value = 7;
  DebugScheduler sched;

  std::size_t count_before = 0;
  std::size_t count_during = 0;
  std::size_t count_after = 0;

  auto task = [](ReadBuffer<int> reader, shared_storage<int> const& storage, std::size_t& count_before,
                 std::size_t& count_during, std::size_t& count_after) static -> AsyncTask {
    count_before = storage.use_count();
    {
      auto owned = co_await reader.transfer().or_cancel();
      count_during = storage.use_count();
      owned.release();
    }
    count_after = storage.use_count();
    co_return;
  }(value.read(), value.storage(), count_before, count_during, count_after);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_EQ(count_before, 2u);
  EXPECT_EQ(count_during, count_before);
  EXPECT_EQ(count_after, 1u);
}

TEST(AsyncAwaitersTest, TransferWriteBufferKeepsRefcountStableDuringOwnershipTransfer)
{
  Async<int> value;
  DebugScheduler sched;

  std::size_t count_before = 0;
  std::size_t count_during = 0;
  std::size_t count_after = 0;

  auto task = [](WriteBuffer<int> writer, shared_storage<int> const& storage, std::size_t& count_before,
                 std::size_t& count_during, std::size_t& count_after) static -> AsyncTask {
    count_before = storage.use_count();
    {
      auto owned = co_await writer.transfer();
      count_during = storage.use_count();
      owned = 11;
    }
    count_after = storage.use_count();
    co_return;
  }(value.write(), value.storage(), count_before, count_during, count_after);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_EQ(count_before, 2u);
  EXPECT_EQ(count_during, count_before);
  EXPECT_EQ(count_after, 1u);
  EXPECT_EQ(value.get_wait(), 11);
}

TEST(AsyncAwaitersTest, TransferWriteBufferTakeRvalueMovesValueAndReleasesWriter)
{
  Async<int> value = 19;
  DebugScheduler sched;

  int taken = 0;

  auto take_task = [](WriteBuffer<int> writer, int& taken) static -> AsyncTask {
    taken = co_await writer.transfer().take();
    co_return;
  }(value.write(), taken);

  auto rewrite_task = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 23;
    co_return;
  }(value.write());

  sched.schedule(std::move(take_task));
  sched.schedule(std::move(rewrite_task));
  sched.run_all();

  EXPECT_EQ(taken, 19);
  EXPECT_EQ(value.get_wait(), 23);
}

TEST(AsyncAwaitersTest, WriteBufferTakeReleaseLvalueMovesValueAndReleasesWriter)
{
  Async<int> value = 37;
  DebugScheduler sched;

  int taken = 0;

  auto take_task = [](WriteBuffer<int> writer, int& taken) static -> AsyncTask {
    taken = co_await writer.take_release();
    co_return;
  }(value.write(), taken);

  auto rewrite_task = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 41;
    co_return;
  }(value.write());

  sched.schedule(std::move(take_task));
  sched.schedule(std::move(rewrite_task));
  sched.run_all();

  EXPECT_EQ(taken, 37);
  EXPECT_EQ(value.get_wait(), 41);
}

TEST(AsyncAwaitersTest, WriteProxyTakeReleaseMovesValueAndReleasesWriter)
{
  Async<int> value = 43;
  DebugScheduler sched;

  int taken = 0;

  auto take_task = [](WriteBuffer<int> writer, int& taken) static -> AsyncTask {
    auto proxy = co_await writer;
    taken = proxy.take_release();
    co_return;
  }(value.write(), taken);

  auto rewrite_task = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 47;
    co_return;
  }(value.write());

  sched.schedule(std::move(take_task));
  sched.schedule(std::move(rewrite_task));
  sched.run_all();

  EXPECT_EQ(taken, 43);
  EXPECT_EQ(value.get_wait(), 47);
}

TEST(AsyncAwaitersTest, TransferWriteProxyTakeReleaseMovesValueAndReleasesWriter)
{
  Async<int> value = 29;
  DebugScheduler sched;

  int taken = 0;

  auto take_task = [](WriteBuffer<int> writer, int& taken) static -> AsyncTask {
    auto owned = co_await writer.transfer();
    taken = owned.take_release();
    co_return;
  }(value.write(), taken);

  auto rewrite_task = [](WriteBuffer<int> writer) static -> AsyncTask {
    co_await writer = 31;
    co_return;
  }(value.write());

  sched.schedule(std::move(take_task));
  sched.schedule(std::move(rewrite_task));
  sched.run_all();

  EXPECT_EQ(taken, 29);
  EXPECT_EQ(value.get_wait(), 31);
}

TEST(AsyncAwaitersTest, TransferWriteStorageKeepsRefcountStableDuringOwnershipTransfer)
{
  Async<int> value;
  DebugScheduler sched;

  std::size_t count_before = 0;
  std::size_t count_during = 0;
  std::size_t count_after = 0;

  auto task = [](WriteBuffer<int> writer, shared_storage<int> const& storage, std::size_t& count_before,
                 std::size_t& count_during, std::size_t& count_after) static -> AsyncTask {
    count_before = storage.use_count();
    auto owned_storage = co_await writer.transfer().storage();
    count_during = storage.use_count();
    owned_storage->emplace(13);
    owned_storage.release();
    count_after = storage.use_count();
    co_return;
  }(value.write(), value.storage(), count_before, count_during, count_after);

  sched.schedule(std::move(task));
  sched.run_all();

  EXPECT_EQ(count_before, 2u);
  EXPECT_EQ(count_during, count_before);
  EXPECT_EQ(count_after, 1u);
  EXPECT_EQ(value.get_wait(), 13);
}

TEST(AsyncAwaitersTest, TransferredStorageUnwindPropagatesToItsWriterParameter)
{
  struct Failure
  {};
  DebugScheduler scheduler;
  ScopedScheduler scoped(&scheduler);
  Async<int> value = 4;
  schedule([](WriteBuffer<int> writer) static -> AsyncTask {
    auto storage = co_await writer.transfer().storage();
    (void)storage;
    throw Failure{};
  }(value.write()));
  EXPECT_THROW((void)value.get_wait(), Failure);
}
