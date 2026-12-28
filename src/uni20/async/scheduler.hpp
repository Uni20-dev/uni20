/// \file scheduler.hpp
/// \brief Defines the host-oriented scheduler interface and synchronous task batches.

// see https://github.com/dbittman/waitfree-mpsc-queue/blob/master/mpsc.c

#pragma once

#include "async_task.hpp"

#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <thread>
#include <type_traits>
#include <utility>

namespace uni20::async
{

/// \brief Movable typed coroutine task eligible for initial host-scheduler admission.
/// \details The concrete promise declares the execution domain. Erased BasicTask
///          ownership and CUDA task types do not satisfy this concept.
///          Type metadata ignores cv/ref qualifiers, but conversion from T&&
///          must transfer ownership: lvalues and const/volatile tasks are rejected.
template <class T>
concept HostTask =
    std::derived_from<std::remove_cvref_t<T>, BasicTask> && std::convertible_to<T&&, BasicTask&&> && requires {
      typename std::remove_cvref_t<T>::promise_type;
      requires TaskPromise<typename std::remove_cvref_t<T>::promise_type>;
      requires std::remove_cvref_t<T>::promise_type::task_domain == TaskDomain::host;
    };

/// \brief Whether a batch may wait for other scheduler work or contains only ready numerical work.
enum class BatchIsolation { none, isolated };

/// \brief Borrowed type-erased description of a synchronous lightweight task batch.
/// \details The callable and its arguments remain owned by the caller. Scheduler
///          implementations may invoke distinct indices concurrently, but this
///          object is valid only until `IAsyncScheduler::execute_batch` returns.
class LightweightTaskBatch {
  public:
    /// \brief Bind a callable for the duration of one synchronous batch call.
    /// \tparam Function Callable accepting one `std::size_t` index.
    /// \param size Number of work items.
    /// \param function Callable borrowed by the returned descriptor.
    /// \param isolation Use isolated only when all inputs are ready and every item can finish independently.
    template <class Function>
      requires std::invocable<Function&, std::size_t>
    static auto bind(std::size_t size, Function& function, BatchIsolation isolation = BatchIsolation::none) -> LightweightTaskBatch
    {
      using function_type = std::remove_reference_t<Function>;
      return LightweightTaskBatch{
          size, isolation, const_cast<void*>(static_cast<void const*>(std::addressof(function))),
          [](void* context, std::size_t index) { std::invoke(*static_cast<function_type*>(context), index); }};
    }

    /// \brief Return the number of independent work items.
    [[nodiscard]] auto size() const noexcept -> std::size_t { return size_; }

    [[nodiscard]] BatchIsolation isolation() const noexcept { return isolation_; }

    /// \brief Execute one work item.
    /// \param index Work-item index in `[0, size())`.
    void operator()(std::size_t index) const { invoke_(context_, index); }

  private:
    using invoke_type = void (*)(void*, std::size_t);

    LightweightTaskBatch(std::size_t size, BatchIsolation isolation, void* context, invoke_type invoke) noexcept
        : size_(size), isolation_(isolation), context_(context), invoke_(invoke)
    {}

    std::size_t size_;
    BatchIsolation isolation_;
    void* context_;
    invoke_type invoke_;
};

/// \brief Scheduler interface for initial typed host-task submission and host-side progress.
class IAsyncScheduler : public virtual IScheduler {
  public:
    /// \brief Virtual destructor.
    ~IAsyncScheduler() override = default;

    /// \brief Schedule a host coroutine for its initial execution.
    /// \details Accepts AsyncTask and other task types with host-domain promises.
    ///          Ownership is erased only after checking the concrete task type;
    ///          the original coroutine frame and promise remain unchanged.
    /// \param task Task to bind to this scheduler and submit.
    template <HostTask Task> void schedule(Task&& task) { this->schedule_host(std::move(task)); }

    /// \brief Report the concurrency available to a synchronous batch, including the caller.
    /// \details The default batch loop is serial. Parallel schedulers report their current
    ///          limit, which can exceed the number of participants that actually run items.
    [[nodiscard]] virtual std::size_t batch_concurrency() const { return 1; }

    /// \brief Execute a synchronous batch of independent lightweight work items.
    /// \details On successful return, the callable has been invoked exactly once
    ///          for every index in `[0, size)`. Implementations may invoke items
    ///          concurrently. If an item throws, unfinished items may be
    ///          cancelled; the exception is rethrown after participating work
    ///          has joined. The callable is borrowed only for this call.
    ///
    ///          Batch items are ordinary functions, not coroutine tasks. They
    ///          may use scheduler APIs, including nested `get_wait()`, but the
    ///          batch itself creates no epoch or dependency relationship.
    /// \tparam Function Callable accepting one `std::size_t` index.
    /// \param size Number of work items.
    /// \param function Work-item callable.
    /// \param isolation Isolated batches must not wait for external scheduler work.
    template <class Function>
      requires std::invocable<Function&, std::size_t>
    void execute_batch(std::size_t size, Function&& function, BatchIsolation isolation = BatchIsolation::none)
    {
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      if (UNI20_DEBUG_DAG || detail::task_dispatch_path.load(std::memory_order_relaxed))
      {
        // All items have joined before execute_batch returns, so the caller and
        // its dispatch path remain live on every runner.
        auto const owner = detail::current_activation();
        auto run = [&](std::size_t index) {
          detail::ScopedTaskActivation const activation(owner);
          std::invoke(function, index);
        };
        this->execute_batch_impl(LightweightTaskBatch::bind(size, run, isolation));
        return;
      }
#endif
      auto batch = LightweightTaskBatch::bind(size, function, isolation);
      this->execute_batch_impl(batch);
    }

    /// \brief Pause the scheduler.
    /// Tasks can still be scheduled, but they will not start running until resume() is called
    virtual void pause() = 0;

    /// \brief Resume the scheduler.  Tasks scheduled while paused can start running, as can
    /// newly scheduled tasks.
    virtual void resume() = 0;

    using WaitPredicate = std::function<bool()>;
    using WaitWakeup = std::function<void()>;
    using WaitWakeupRegistration = std::function<void(WaitWakeup)>;

    /// \brief Readiness predicate and optional targeted wakeup registration for a blocking wait.
    struct WaitRequest
    {
        /// Predicate that reports whether the requested value is available.
        WaitPredicate is_ready;
        /// Register a non-throwing wakeup, including when readiness races with registration.
        /// Registration must not block waiting for readiness. Each registration must eventually
        /// notify when readiness becomes possible; inline notification is permitted. A wakeup
        /// does not reserve a resource, so a scheduler may recheck and register again. Retained
        /// callbacks may outlive the wait and must be safe to invoke afterwards. Required for
        /// pending TBB waits; polling schedulers may ignore it.
        WaitWakeupRegistration notify_when_ready{};
    };

    /// \brief Allow a scheduler to advance queued work while a thread is blocking.
    ///
    /// Blocking waits (e.g., `Async<T>::get_wait()`) call this hook to
    /// cooperatively drive progress on the owning scheduler until
    /// `is_ready()` reports completion. The default implementation simply
    /// yields the calling thread until the predicate succeeds, which is
    /// suitable for schedulers that rely on dedicated worker threads.
    virtual void help_while_waiting(const WaitPredicate& is_ready)
    {
      while (!is_ready())
      {
        std::this_thread::yield();
      }
    }

    /// \brief Block the calling thread until \p is_ready returns true.
    ///
    /// Implementations may override this to provide scheduler-specific
    /// waiting semantics (e.g., parking on a condition variable). The
    /// default implementation repeatedly invokes help_while_waiting until
    /// the predicate succeeds.
    virtual void wait_for(const WaitPredicate& is_ready)
    {
      while (!is_ready())
      {
        this->help_while_waiting(is_ready);
      }
    }

    /// \brief Block until a structured wait request becomes ready.
    /// \param request Readiness predicate and optional targeted notification registration.
    ///
    /// The default implementation preserves compatibility with schedulers that
    /// advance work by polling the readiness predicate. Schedulers with a
    /// suspend/resume mechanism can override this overload and register the
    /// supplied wakeup callback.
    virtual void wait_for(WaitRequest const& request) { this->wait_for(request.is_ready); }

  private:
    /// \brief Bind and initially enqueue a task admitted through the typed host interface.
    virtual void schedule_host(BasicTask&& task) = 0;

    /// \brief Scheduler-specific execution of a synchronous lightweight batch.
    /// \details The default is serial and preserves increasing index order.
    virtual void execute_batch_impl(LightweightTaskBatch const& batch)
    {
      for (std::size_t index = 0; index < batch.size(); ++index)
        batch(index);
    }
};

} // namespace uni20::async
