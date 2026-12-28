#include <uni20/backend/cuda/resource_pool.hpp>
#include <uni20/backend/cutensornet/owner_thread.hpp>

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <semaphore>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
using namespace std::chrono_literals;

enum class Event
{
  create,
  call,
  nested,
  destroy
};

struct Record
{
    Event event;
    std::thread::id thread;
};

class RecordingProvider {
  public:
    explicit RecordingProvider(std::vector<Record>& log) : log_(log) { this->record(Event::create); }
    ~RecordingProvider() { this->record(Event::destroy); }

    void record(Event event) { log_.push_back({event, std::this_thread::get_id()}); }

  private:
    std::vector<Record>& log_;
};

using Owner = uni20::cutensornet::detail::OwnerThread<RecordingProvider>;

void expect_log(std::vector<Record> const& log, std::vector<Event> const& expected)
{
  ASSERT_EQ(log.size(), expected.size());
  auto const creator = log.front().thread;
  EXPECT_NE(creator, std::this_thread::get_id());
  for (std::size_t i = 0; i < log.size(); ++i)
  {
    EXPECT_EQ(log[i].event, expected[i]);
    EXPECT_EQ(log[i].thread, creator);
  }
}

TEST(CutensornetOwnerTest, IndependentOwnersRethrowAndRemainUsable)
{
  std::vector<Record> first_log, second_log;
  {
    Owner first(first_log), second(second_log);
    EXPECT_THROW(first.invoke([](RecordingProvider& context) {
      context.record(Event::call);
      throw std::domain_error("provider rejected input");
    }),
                 std::domain_error);
    auto result = std::async(std::launch::async, [&] {
                    return first.invoke([&](RecordingProvider& context) {
                      context.record(Event::call);
                      return first.invoke([](RecordingProvider& nested) {
                        nested.record(Event::nested);
                        return std::make_unique<int>(42);
                      });
                    });
                  }).get();
    EXPECT_EQ(*result, 42);
    second.invoke([](auto& provider) { provider.record(Event::call); });
  }
  expect_log(first_log, {Event::create, Event::call, Event::call, Event::nested, Event::destroy});
  expect_log(second_log, {Event::create, Event::call, Event::destroy});
  EXPECT_NE(first_log.front().thread, second_log.front().thread);
}

TEST(CutensornetOwnerTest, CrossOwnerInvokeIsRejectedBeforeCallingTheSecondOwner)
{
  std::vector<Record> first_log, second_log;
  {
    Owner first(first_log), second(second_log);
    EXPECT_THROW(first.invoke([&](auto&) { second.invoke([](auto& context) { context.record(Event::nested); }); }),
                 std::logic_error);
    first.invoke([](auto& context) { context.record(Event::call); });
    second.invoke([](auto& context) { context.record(Event::call); });
  }
  expect_log(first_log, {Event::create, Event::call, Event::destroy});
  expect_log(second_log, {Event::create, Event::call, Event::destroy});
}

TEST(CutensornetOwnerTest, CloseDrainsQueuedCallsBeforeOwnerDestroysContext)
{
  std::vector<Record> log;
  {
    Owner owner(log);
    std::promise<void> running, release;
    auto gate = release.get_future();
    auto first = std::async(std::launch::async, [&] {
      owner.invoke([&](RecordingProvider& context) {
        context.record(Event::call);
        running.set_value();
        gate.wait();
        owner.invoke([](auto& nested) { nested.record(Event::nested); });
      });
    });
    running.get_future().wait();
    auto queued =
        std::async(std::launch::async, [&] { owner.invoke([](auto& context) { context.record(Event::call); }); });
    auto const deadline = std::chrono::steady_clock::now() + 60s;
    while (!owner.queued_calls() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    EXPECT_EQ(owner.queued_calls(), 1U);
    owner.close();
    EXPECT_THROW(owner.invoke([](auto&) {}), std::logic_error);
    release.set_value();
    first.get();
    queued.get();
  }
  expect_log(log, {Event::create, Event::call, Event::nested, Event::call, Event::destroy});
}

TEST(CutensornetOwnerTest, FailedCreationLeavesPoolAvailableForRetry)
{
  struct Provider
  {
      explicit Provider(bool fail)
      {
        if (fail) throw std::domain_error("creation failed");
      }
  };
  using Executor = uni20::cutensornet::detail::OwnerThread<Provider>;
  bool fail = true;
  uni20::cuda::ResourcePool<std::unique_ptr<Executor>> pool(1, [&] { return std::make_unique<Executor>(fail); });
  EXPECT_THROW(static_cast<void>(pool.acquire()), std::domain_error);
  EXPECT_EQ(pool.size(), 0U);
  fail = false;
  auto lease = pool.acquire();
  EXPECT_TRUE(lease.get()->invoke([](Provider&) { return true; }));
}

TEST(CutensornetOwnerTest, FactoryStateOutlivesLazyResourceCleanup)
{
  struct Resource
  {
      std::weak_ptr<int> state;
      bool& state_alive_at_cleanup;
      ~Resource() { state_alive_at_cleanup = !state.expired(); }
  };

  bool state_alive_at_cleanup = false;
  {
    uni20::cuda::ResourcePool<Resource> pool(1, [state = std::make_shared<int>(), &state_alive_at_cleanup] {
      return Resource{state, state_alive_at_cleanup};
    });
    auto lease = pool.acquire();
  }
  EXPECT_TRUE(state_alive_at_cleanup);
}

TEST(CutensornetOwnerTest, PreconstructedPoolPreservesResourceAddresses)
{
  std::vector<std::mutex> resources(2);
  auto* first = &resources.front();
  uni20::cuda::ResourcePool<std::mutex> pool(std::move(resources));
  auto lease = pool.acquire();
  EXPECT_EQ(&lease.get(), first);
}

TEST(ResourcePoolTest, ReleaseAndReuseWhileAnotherSlotIsBeingCreated)
{
  std::binary_semaphore started(0), finish(0);
  std::atomic<int> attempts = 0;
  uni20::cuda::ResourcePool<int> pool(2, [&] {
    int attempt = ++attempts;
    if (attempt == 2)
    {
      started.release();
      finish.acquire();
    }
    return attempt;
  });

  auto first = pool.acquire();
  auto const* original = &first.get();
  auto creating = std::async(std::launch::async, [&] { return pool.acquire(); });
  started.acquire();

  auto probe = std::async(std::launch::async, [&] { return pool.try_acquire().has_value(); });
  EXPECT_EQ(probe.wait_for(60s), std::future_status::ready);

  auto waiting = std::async(std::launch::async, [&] { return pool.acquire(); });
  EXPECT_EQ(waiting.wait_for(20ms), std::future_status::timeout);
  auto releasing = std::async(std::launch::async, [&] { first.release(); });
  EXPECT_EQ(releasing.wait_for(60s), std::future_status::ready);
  EXPECT_EQ(waiting.wait_for(60s), std::future_status::ready);
  finish.release();

  EXPECT_FALSE(probe.get());
  releasing.get();
  auto reused = waiting.get();
  EXPECT_EQ(&reused.get(), original);
  EXPECT_EQ(creating.get().get(), 2);
  EXPECT_EQ(attempts.load(), 2);
}

TEST(ResourcePoolTest, FailedCreationWakesBlockingAcquirer)
{
  std::binary_semaphore started(0), finish(0);
  std::atomic<int> attempts = 0;
  uni20::cuda::ResourcePool<int> pool(2, [&] {
    int attempt = ++attempts;
    if (attempt == 2)
    {
      started.release();
      finish.acquire();
      throw std::domain_error("creation failed");
    }
    return attempt;
  });
  auto occupied = pool.acquire();
  auto failing = std::async(std::launch::async, [&] { return pool.acquire(); });
  started.acquire();
  auto waiting = std::async(std::launch::async, [&] { return pool.acquire(); });
  EXPECT_EQ(waiting.wait_for(20ms), std::future_status::timeout);
  finish.release();
  EXPECT_THROW(failing.get(), std::domain_error);
  EXPECT_EQ(waiting.wait_for(60s), std::future_status::ready);
  occupied.release(); // Also lets the test finish if the failure missed the wakeup.
  EXPECT_EQ(waiting.get().get(), 3);
  EXPECT_EQ(pool.size(), 2U);
}

TEST(CutensornetOwnerTest, SynchronousAcquisitionWaitsForReleasedSlot)
{
  uni20::cuda::ResourcePool<int> pool(1, [] { return 17; });
  auto occupied = pool.acquire();
  EXPECT_FALSE(pool.try_acquire());
  auto* const slot = &occupied.get();
  std::promise<void> started;
  auto contender = std::async(std::launch::async, [&] {
    started.set_value();
    auto lease = pool.acquire();
    return &lease.get();
  });
  started.get_future().wait();
  EXPECT_EQ(contender.wait_for(20ms), std::future_status::timeout);
  occupied.release();
  EXPECT_EQ(contender.get(), slot);
  EXPECT_EQ(pool.size(), 1U);
}
} // namespace
