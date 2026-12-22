/**
 * \file async_task_promise.hpp
 * \brief Defines shared and concrete task coroutine promises.
 */

#pragma once

#include <uni20/config.hpp>

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
#include "task_activation.hpp"
#endif
#include "async_errors.hpp"
#include "async_node.hpp"
#include "async_task.hpp"
#include <atomic>
#include <coroutine>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace uni20::async
{

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
namespace detail
{
struct ObserveTaskHandle
{};
} // namespace detail
#endif

class TaskFactory;
class EpochContext;

/// \brief Marker base for awaiters that require a `CudaTaskPromise` handle.
struct CudaTaskAwaiterTag
{};

/// \brief Identifies an explicitly opted-in CUDA task awaiter.
template <typename T>
concept CudaTaskAwaitable = std::derived_from<std::remove_cvref_t<T>, CudaTaskAwaiterTag>;

/// \brief Deliver an unhandled coroutine exception to a registered buffer.
/// \param epoch Epoch selected by the registered buffer.
/// \param eptr Exception captured by the coroutine promise.
/// \param requires_writer Whether explicit publication by the writer ends delivery to this sink.
void propagate_unhandled_buffer_exception(EpochContext* epoch, std::exception_ptr eptr, bool requires_writer) noexcept;

/// \brief Concept for the valid return types of await_suspend.
/// \details
/// An awaiter may return void, or it can return a BasicTask, which means that
/// execution of the current coroutine should be transferred to the new task,
/// resuming the coroutine only after the new task is complete.
/// If a BasicTask is returned, it must have exclusive ownership, otherwise the
/// task cannot be scheduled
template <typename Ret>
concept AwaitSuspendResult = std::same_as<Ret, void> || std::same_as<Ret, BasicTask>;

/// \brief Concept for awaitables that accept promise-neutral task ownership.
///
/// This concept is satisfied if the awaitable provides:
/// - non-throwing `await_suspend(BasicTask)`
/// - The return type of `await_suspend` is `void` or `BasicTask`
///
/// \note This concept disallows await_suspend() from returning a coroutine_handle,
///       to ensure that ownership and resumption are managed solely by the scheduler.
/// \note Suspension must not throw after accepting coroutine ownership because
///       ownership transfer cannot be rolled back in general.
template <typename T>
concept TaskAwaitable = requires(T a, BasicTask task) {
  { a.await_suspend(std::move(task)) } noexcept -> AwaitSuspendResult;
};

/// \brief Awaitable that can hold one ownership claim in a multi-input join.
/// \details A join child must retain or release the supplied parent task. It
///          cannot request nested task transfer because the parent has other
///          outstanding ownership claims in the same join. Registration must
///          not throw after accepting its ownership claim.
template <typename T>
concept TaskFactoryChildAwaitable = requires(T a, BasicTask task) {
  { a.await_suspend(std::move(task)) } noexcept -> std::same_as<void>;
};

/// \brief Concept for awaitables that support shared promise-neutral ownership.
///
/// This concept is satisfied if:
/// - The awaitable provides a `num_awaiters()` method returning an integer count
/// - It provides non-throwing `await_suspend(TaskFactory)`
/// - The return type of `await_suspend` is `void`
///
/// \note This is used by composite awaiters like `all(...)` that must split
///       ownership across multiple sub-awaitables.
/// \note `num_awaiters()` runs before ownership transfer and need not be
///       `noexcept`; `await_suspend(TaskFactory)` runs afterward and must be.
/// \note Handing out the last claim from the factory can resume the coroutine at
///       once, possibly on another thread. The awaitable lives in the coroutine
///       frame, so `await_suspend` must not touch it after that point.
template <typename T>
concept TaskFactoryAwaitable = requires(T a, TaskFactory factory) {
  { a.await_suspend(std::move(factory)) } noexcept -> std::same_as<void>;
  { a.num_awaiters() } -> std::convertible_to<int>;
};

/// \brief Forwarding awaiter that transfers one task ownership claim to an awaitable.
template <TaskAwaitable A> struct TaskAwaiter;

/// \brief Concept for buffers that can register explicit exception sinks.
template <typename B>
concept exception_sink_buffer =
    requires(B& buffer, TaskPromiseBase& promise) { buffer.register_exception_sink(promise, true); };

/// \brief Forwarding awaiter that transfers shared task ownership through a TaskFactory.
template <TaskFactoryAwaitable A> struct TaskFactoryAwaiter;

/// \brief Shared non-polymorphic implementation for Uni20 task promises.
class TaskPromiseBase {
  public:
    /// \brief Intrusive node describing one exception propagation sink.
    struct ExceptionSinkNode
    {
        TaskPromiseBase* owner{nullptr};
        ExceptionSinkNode* prev{nullptr};
        ExceptionSinkNode* next{nullptr};
        std::shared_ptr<EpochContext> epoch{};
        bool explicit_sink{false};
        bool requires_writer{false};
    };

    /// \brief Tracks whether the coroutine has been scheduled or otherwise started.
    std::atomic<bool> started_{false};

    /// \brief Uni20 task coroutines are nestable.
    /// \details continuation_ tracks the parent coroutine so final suspension
    ///          can return through the parent's scheduler route.
    TaskHandle continuation_{};

    /// \brief Destination for an exception returned by a directly awaited task.
    /// \details This points into the awaiting BasicTask stored in the suspended
    ///          parent frame and is cleared before the child frame is destroyed.
    std::exception_ptr* continuation_exception_ = nullptr;

    /// \brief Number of active ownership claims on this coroutine.
    /// \note When the count reaches zero, the coroutine is considered unowned.
    ///       Ownership must be transferred explicitly using take_ownership().
    std::atomic<int> awaiter_count_ = 0;

    /// \brief The failure this coroutine passes to its continuation at final suspension.
    /// \details `unhandled_exception()` sets it, and so does a nested task that failed with no
    ///          awaiter-owned destination for its failure (see `resolve_await_suspend_result`). Only
    ///          the first attempt to set `exception_` stores `eptr_`; later failures are dropped. A
    ///          failure that an epoch reports on resumption is not stored here. The body sees that
    ///          failure only through a value it reads or takes, and may catch it (#166).
    std::atomic<bool> exception_{false};
    std::exception_ptr eptr_ = nullptr;

#if UNI20_DEBUG_ASYNC_TASKS
    /// \brief One failure an epoch reported when it resumed this coroutine.
    struct UpstreamFailure
    {
        std::exception_ptr failure;
        UpstreamFailure* next;
    };

    /// \brief The distinct failures epochs reported when they resumed this coroutine, newest first.
    /// \details Diagnostics only: they tell the task registry that an escaping exception was passed
    ///          on rather than raised here. Epochs can report concurrently when the coroutine awaits
    ///          several buffers at once, so a report pushes a node with a compare-exchange. Nodes
    ///          stay until the promise is destroyed. A report happens before the resumption that
    ///          follows it, so `unhandled_exception()` sees every earlier report.
    std::atomic<UpstreamFailure*> upstream_failures_{nullptr};
#endif

    /// \brief Set when an exception other than `task_cancelled` escaped the coroutine body.
    /// \details `exception_` can also hold a failure that a nested task passed back without the
    ///          body seeing it. `unhandled_exception()` and final suspension run in the same
    ///          resumption, so this flag needs no atomic.
    bool body_failed_{false};

    /// \brief If true, then when the coroutine is next resumed (i.e. transferred to the scheduler)
    /// it is destroyed (stack unwound and coroutine frame freed).
    std::atomic<bool> cancel_on_resume_{false};

    static constexpr int kNoPreferredNumaNode = std::numeric_limits<int>::min();

    /// \brief Preferred NUMA node recorded for the coroutine.
    std::atomic<int> preferred_numa_node_{kNoPreferredNumaNode};

    // debugging / DAG info
    std::string Name;  // function name of the coroutine
    uint64_t Instance; // instance number, global
    ExceptionSinkNode* exception_sinks_head_{nullptr};

#if UNI20_DEBUG_DAG
    // For debug tracking the DAG, we store the nodes of the incoming (ReadBuffer) and outgoing (WriteBuffer) objects.
    std::vector<NodeInfo const*> ReadDependencies;
    std::vector<NodeInfo const*> WriteDependencies;
#endif

    // /// \brief To propogate exceptions and cancellations to the appropriate awaiter, whenever we suspend
    // /// we stash the awaiter here, so we can pass on set_cancel() and set_exception()
    // AsyncAwaiter* current_awaiter_ = nullptr;
    //
    // void set_current_awaiter(AsyncAwaiter* a) { current_awaiter_ = a; }
    //
    // void set_cancel() noexcept { cancel_.store(true, std::memory_order_release); }
    //
    // void set_exception(std::exception_ptr e) noexcept
    // {
    //   eptr_ = e;
    //   // write to the atomic, mostly for the memory barrier
    //   awaiter_has_error_.store(false, std::memory_order_release);
    // }
    //
    // bool is_cancel_on_resume() const noexcept { return awaiter_has_error_.load(std::memory_order_acquire); }
    //
    // std::exception_ptr is_exception_on_resume() const noexcept
    // {
    //   return awaiter_has_error_.load(std::memory_order_acquire) ? nullptr : eptr_;
    // }

    /// \brief Construct the promise and process coroutine arguments for debug metadata.
    /// \tparam Args Coroutine argument types.
    /// \param args Coroutine arguments forwarded for `ProcessCoroutineArgument`.
    template <typename... Args> TaskPromiseBase(Args&&... args)
    {
      // For each parameter, detect ReadBuffer / WriteBuffer
      (ProcessCoroutineArgument(this, args), ...);
    }

    /// \brief safely destroy this coroutine, returning the continuation_ (which also must now be destroyed)
    TaskHandle destroy_with_continuation() noexcept
    {
      auto c = continuation_;
      continuation_ = {};
      continuation_exception_ = nullptr;
      auto handle = this->self();
      TaskPromiseBase::destroy_and_track(handle);
      return c;
    }

    /// \brief Unlink the remaining sinks: parameter copies, which own them, outlive the promise.
    ~TaskPromiseBase() noexcept
    {
      DEBUG_CHECK(!continuation_);
      DEBUG_CHECK(continuation_exception_ == nullptr);
      while (exception_sinks_head_)
        this->unregister_exception_sink(*exception_sinks_head_, false);
#if UNI20_DEBUG_ASYNC_TASKS
      for (auto* node = upstream_failures_.load(std::memory_order_acquire); node;)
        delete std::exchange(node, node->next);
#endif
    }

    /// \brief Decrease the number of active awaiters by one.
    /// \return true if this was the last awaiter and the coroutine is now unowned.
    bool release_awaiter() noexcept { return awaiter_count_.fetch_sub(1, std::memory_order_acq_rel) == 1; }

    /// \brief Decrease the number of active awaiters by a specified count.
    /// \param count The number of awaiters to release.
    /// \return true if the count reached zero exactly as a result of this call.
    bool release_awaiter(int count) noexcept
    {
      return awaiter_count_.fetch_sub(count, std::memory_order_acq_rel) == count;
    }

    /// \brief Increase the number of active awaiters by one.
    /// \return The value of the counter prior to the increment.
    int add_awaiter() noexcept { return awaiter_count_.fetch_add(1, std::memory_order_relaxed); }

    /// \brief Increase the number of active awaiters by a specified count.
    /// \param count The number of awaiters to add.
    /// \return The value of the counter prior to the increment.
    int add_awaiter(int count) noexcept { return awaiter_count_.fetch_add(count, std::memory_order_relaxed); }

    /// \brief Record the failure to pass to the continuation at final suspension.
    /// \param e Exception pointer to record.
    void set_exception(std::exception_ptr e) noexcept
    {
      if (!exception_.exchange(true, std::memory_order_acq_rel))
      {
        eptr_ = e;
      }
    }

    /// \brief Note a failure that an epoch reports when it resumes this coroutine.
    /// \details The failure does not fail the coroutine. Builds with task diagnostics keep each
    ///          distinct one, so that `unhandled_exception()` can tell the exception was passed on
    ///          (#166). A failed allocation drops the note, which only affects diagnostics.
    /// \param e The epoch's stored failure.
    void note_upstream_failure([[maybe_unused]] std::exception_ptr e) noexcept
    {
#if UNI20_DEBUG_ASYNC_TASKS
      if (!e || this->is_upstream_failure(e)) return;
      auto* node = new (std::nothrow) UpstreamFailure{std::move(e), upstream_failures_.load(std::memory_order_relaxed)};
      if (!node) return;
      while (!upstream_failures_.compare_exchange_weak(node->next, node, std::memory_order_release,
                                                       std::memory_order_relaxed))
      {}
#endif
    }

#if UNI20_DEBUG_ASYNC_TASKS
    /// \brief Whether an epoch reported `e` when it resumed this coroutine.
    bool is_upstream_failure(std::exception_ptr const& e) const noexcept
    {
      for (auto const* node = upstream_failures_.load(std::memory_order_acquire); node; node = node->next)
        if (node->failure == e) return true;
      return false;
    }
#endif

    /// \brief Register one exception propagation sink with this promise.
    /// \param node Intrusive node owned by a buffer object.
    /// \param epoch Epoch that should receive unhandled coroutine exceptions.
    /// \param explicit_sink true when registered via propagate_exceptions_to(...).
    void register_exception_sink(ExceptionSinkNode& node, std::shared_ptr<EpochContext> epoch, bool explicit_sink)
    {
      if (node.owner) node.owner->unregister_exception_sink(node, false);
      if (!epoch) return;

      node.owner = this;
      node.epoch = std::move(epoch);
      node.explicit_sink = explicit_sink;
      node.prev = nullptr;
      node.next = exception_sinks_head_;
      if (exception_sinks_head_) exception_sinks_head_->prev = &node;
      exception_sinks_head_ = &node;
    }

    /// \brief Report whether another linked sink delivers to the same epoch as `node`.
    /// \param node Linked sink node.
    /// \return true if removing `node` leaves delivery to its epoch unchanged.
    bool has_other_sink_like(ExceptionSinkNode const& node) const noexcept
    {
      for (auto const* other = exception_sinks_head_; other; other = other->next)
      {
        if (other != &node && other->epoch == node.epoch && other->requires_writer == node.requires_writer) return true;
      }
      return false;
    }

    /// \brief Unregister one exception propagation sink from this promise.
    /// \param node Intrusive node currently linked into this promise.
    /// \param from_destructor true when called from buffer destruction.
    void unregister_exception_sink(ExceptionSinkNode& node, bool from_destructor) noexcept
    {
      if (node.owner != this) return;
      // A copy of a registered buffer, such as one passed to a failed child coroutine whose frame
      // is destroyed during a rethrow, loses nothing while an equivalent sink remains.
      if (from_destructor && node.explicit_sink && std::uncaught_exceptions() > 0 && !this->has_other_sink_like(node))
      {
        CHECK(
            false,
            "propagate_exceptions_to sink destroyed during exception unwinding before coroutine unhandled_exception()");
      }

      if (node.prev)
        node.prev->next = node.next;
      else
        exception_sinks_head_ = node.next;

      if (node.next) node.next->prev = node.prev;

      node.owner = nullptr;
      node.prev = nullptr;
      node.next = nullptr;
      node.epoch.reset();
      node.explicit_sink = false;
    }

    /// \brief Get the current exception pointer, or nullptr if there is no current exception.
    /// \pre caller must be the sole owner of the coroutine, in order to avoid race conditions with set_exception()
    std::exception_ptr get_exception() noexcept
    {
      if (exception_.load(std::memory_order_acquire))
        return eptr_;
      else
        return nullptr;
    }

    /// \brief Throw the current exception, if there is one.
    /// \pre caller must be the sole owner of the coroutine, in order to avoid race conditions with set_exception()
    void rethrow_exception()
    {
      if (exception_.load(std::memory_order_acquire)) std::rethrow_exception(eptr_);
    }

    /// \brief Mark the coroutine for cancellation at next resume.
    void set_cancel_on_resume() noexcept { cancel_on_resume_.store(true, std::memory_order_release); }

    /// \brief Reports whether cancellation-on-resume is currently set.
    /// \return `true` when cancellation is requested.
    [[nodiscard]] bool is_cancel_on_resume() const noexcept
    {
      return cancel_on_resume_.load(std::memory_order_acquire);
    }

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    /// \brief Read the executing frame identity without suspending or transferring ownership.
    auto await_transform(detail::ObserveTaskHandle) noexcept
    {
      struct HandleAwaiter : std::suspend_never
      {
          TaskHandle handle;
          TaskHandle await_resume() const noexcept { return handle; }
      };
      return HandleAwaiter{{}, this->self()};
    }
#endif

    /// \brief Transform an awaiter to transfer one task ownership claim.
    template <TaskAwaitable A> auto await_transform(A& a);
    template <TaskAwaitable A> auto await_transform(A&& a);

    /// \brief Transform the awaiter to provide transfer of shared ownership of the TaskFactory
    template <TaskFactoryAwaitable A> auto await_transform(A& a);
    template <TaskFactoryAwaitable A> auto await_transform(A&& a);

    /// \brief Pass through a concrete task that uses the shared basic task representation.
    /// \tparam Task Concrete task or basic task reference type.
    /// \param task Task being awaited.
    /// \return Forwarded task reference.
    template <typename Task>
      requires std::derived_from<std::remove_cvref_t<Task>, BasicTask>
    Task&& await_transform(Task&& task) noexcept
    {
      return std::forward<Task>(task);
    }

    /// \brief Fallback await_transform overload that rejects unsupported awaitables.
    /// \tparam T Unsupported awaitable type.
    template <typename T> auto await_transform(T&&)
    {
      static_assert(sizeof(T) == 0,
                    "co_await expression does not match any known TaskAwaitable or TaskFactoryAwaitable type.");
    }

    /// \brief Set the preferred NUMA node recorded for this coroutine.
    /// \param node Preferred node value, or empty to clear the preference.
    void set_preferred_numa_node(std::optional<int> node) noexcept
    {
      preferred_numa_node_.store(node ? *node : kNoPreferredNumaNode, std::memory_order_release);
    }

    /// \brief Retrieve the preferred NUMA node for this coroutine.
    /// \return Optional containing the preferred node, if one was recorded.
    [[nodiscard]] std::optional<int> preferred_numa_node() const noexcept
    {
      int node = preferred_numa_node_.load(std::memory_order_acquire);
      if (node == kNoPreferredNumaNode) return std::nullopt;
      return node;
    }

    /// \brief Mark the coroutine as having been scheduled to start executing.
    void mark_started() noexcept { started_.store(true, std::memory_order_release); }

    /// \brief Query whether the coroutine has begun executing.
    [[nodiscard]] bool has_started() const noexcept { return started_.load(std::memory_order_acquire); }

    /// \brief Return the scheduler currently recorded for this task.
    [[nodiscard]] IScheduler* scheduler() const noexcept { return sched_; }

    /// \brief Return this promise's erased coroutine identity.
    [[nodiscard]] TaskHandle self() noexcept
    {
      DEBUG_PRECONDITION(self_);
      return self_;
    }

    /// \brief Record that a coroutine has transitioned into a runnable/running state.
    static void note_running(TaskHandle handle) noexcept
    {
      TaskRegistry::mark_running(handle.coroutine());
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      if (auto path = detail::task_dispatch_path.load(std::memory_order_acquire))
        detail::current_activation().dispatch_path = path(handle);
#endif
    }

    /// \brief Record that a coroutine has suspended and is waiting for resumption.
    static void note_suspended(TaskHandle handle) noexcept { TaskRegistry::mark_suspended(handle.coroutine()); }

#if UNI20_DEBUG_DAG
    /// \brief Records a DAG edge for awaitables that expose debug node metadata.
    /// \tparam A Awaitable type being observed.
    /// \param h Coroutine handle that is awaiting.
    /// \param awaitable Awaitable being awaited.
    template <typename A> static void note_await_dependency(TaskHandle handle, A const& awaitable)
    {
      auto record = [coroutine = handle.coroutine()](NodeInfo const* node, TaskRegistry::EpochTaskRole role) {
        TaskRegistry::record_await_dependency(coroutine, node, role);
      };
      if constexpr (requires { awaitable.debug_each_dependency(record); })
      {
        awaitable.debug_each_dependency(record);
      }
      else if constexpr (requires {
                           awaitable.node();
                           awaitable.debug_task_role();
                         })
      {
        TaskRegistry::record_await_dependency(handle.coroutine(), awaitable.node(), awaitable.debug_task_role());
      }
    }
#endif

    /// \brief Record that a coroutine has been intentionally leaked.
    static void note_leaked(TaskHandle handle) noexcept { TaskRegistry::leak_task(handle.coroutine()); }

    /// \brief Resume a coroutine handle while recording the running transition.
    static void resume_and_track(TaskHandle handle)
    {
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      if (UNI20_DEBUG_DAG || detail::task_dispatch_path.load(std::memory_order_relaxed))
      {
        // A synchronous scheduler call may run an independent coroutine on the same stack.
        detail::ScopedTaskActivation const activation({});
        note_running(handle);
        handle.coroutine().resume();
        return;
      }
#endif
      TaskRegistry::mark_running(handle.coroutine());
      handle.coroutine().resume();
    }

    /// \brief Destroy a coroutine handle while recording destruction in the registry.
    static void destroy_and_track(TaskHandle handle) noexcept
    {
      TaskRegistry::destroy_task(handle.coroutine());
      handle.coroutine().destroy();
    }

    /// \brief Destroy a finished coroutine frame, during unwinding if the coroutine failed.
    /// \details Parameter copies are destroyed with the frame, after `unhandled_exception()` has
    ///          returned. Destroying the frame while its exception is rethrown lets their destructors
    ///          see the failure through `std::uncaught_exceptions()`, as the coroutine's locals did.
    ///          An owning writer held by a parameter then keeps exception delivery open (#163).
    /// \param handle Finished task.
    /// \param eptr The promise's exception if one escaped the coroutine body, or null.
    static void destroy_finished(TaskHandle handle, std::exception_ptr const& eptr) noexcept
    {
      if (!eptr)
      {
        destroy_and_track(handle);
        return;
      }
      struct DestroyOnUnwind
      {
          TaskHandle handle;
          ~DestroyOnUnwind() { destroy_and_track(handle); }
      };
      try
      {
        DestroyOnUnwind destroy{handle};
        std::rethrow_exception(eptr);
      }
      catch (...)
      {}
    }

    /// \brief Complete an unbound child's route before nested execution.
    /// \details Scheduler inheritance is allowed across task domains only when
    ///          the parent scheduler accepts the child's complete route.
    /// \param parent Currently executing parent task.
    /// \param child Child selected for execution.
    static void prepare_nested_route(TaskHandle parent, TaskHandle child);

    /// \brief Report whether symmetric transfer is valid for two prepared task routes.
    /// \param from Currently executing task.
    /// \param to Task that would execute next on the current thread.
    [[nodiscard]] static bool can_transfer_directly(TaskHandle from, TaskHandle to) noexcept;

    /// \brief Resolve an await_suspend task return value into a coroutine transfer handle.
    /// \param current Current coroutine identity.
    /// \param task Returned ownership token from awaitable.await_suspend(...).
    /// \return Handle selected for immediate transfer by coroutine semantics.
    static std::coroutine_handle<> resolve_await_suspend_result(TaskHandle current, BasicTask&& task)
    {
      if (!task)
      {
        note_suspended(current);
        return std::noop_coroutine();
      }

      auto nested = task.release_ownership();
      CHECK(nested, "coroutine handle was not exclusively owned!");

      if (nested == current)
      {
        note_running(current);
        return current.coroutine();
      }

      prepare_nested_route(current, nested);
      nested.promise().continuation_ = current;
      note_suspended(current);

      if (!can_transfer_directly(current, nested))
      {
        auto nested_task = nested.promise().take_ownership();
        BasicTask::reschedule(std::move(nested_task));
        return std::noop_coroutine();
      }

      nested.promise().mark_started();
      note_running(nested);
      return nested.coroutine();
    }

    /// \brief Execute await_suspend for TaskAwaitable and apply TaskRegistry tracking.
    template <TaskAwaitable A> static auto suspend_task_awaitable(TaskHandle current, A& awaitable);

    /// \brief Execute await_suspend for TaskFactoryAwaitable and apply TaskRegistry tracking.
    template <TaskFactoryAwaitable A> static void suspend_factory_awaitable(TaskHandle current, A& awaitable);

    /// \brief Acquire exclusive ownership of the coroutine.
    ///       This increments the awaiter count and asserts that the coroutine was previously unowned.
    /// \pre The coroutine must be unowned (awaiter_count_ == 0).
    /// \return A newly constructed BasicTask that takes ownership of the coroutine.
    BasicTask take_ownership() noexcept
    {
      [[maybe_unused]] int prior_count = this->add_awaiter();
      DEBUG_CHECK_EQUAL(prior_count, 0, "expected handle to be previously unowned!");
      return BasicTask(this->self(), BasicTask::construction_key{});
    }

    /// \brief Acquire shared ownership of the coroutine for use with multi-await constructs.
    /// \param count The number of distinct BasicTask ownership claims to create.
    /// \pre The coroutine must be unowned (awaiter_count_ == 0).
    /// \return A factory that will dispense up to \p count owning BasicTask values.
    TaskFactory take_shared_ownership(int count);

    /// \brief Release ownership of the coroutine and return it, if it was exclusively owned
    /// \return the coroutine handle, if we had exclusive ownership; otherwise returns null
    /// \post The promise no longer owns the released claim.
    TaskHandle release_ownership() { return this->release_awaiter() ? this->self() : TaskHandle{}; }

    /// \brief Default-construct the promise.
    constexpr TaskPromiseBase() noexcept = default;

    /// \brief Cache erased self-identity and register the initial ownership claim.
    template <TaskPromise Promise>
    [[nodiscard]] TaskHandle initialize_task(std::coroutine_handle<Promise> handle) noexcept
    {
      DEBUG_PRECONDITION(!self_);
      self_ = TaskHandle::from(handle);
      this->add_awaiter();
      TaskRegistry::register_task(self_.coroutine());
#if UNI20_DEBUG_DAG
      TaskRegistry::record_task_dependencies(self_.coroutine(), ReadDependencies, WriteDependencies);
#endif
      return self_;
    }

    /// \brief Suspend immediately on coroutine entry.
    auto initial_suspend() noexcept
    {
      struct InitialAwaiter
      {
          TaskPromiseBase* promise;

          [[nodiscard]] constexpr bool await_ready() noexcept { return false; }
          void await_suspend(std::coroutine_handle<>) noexcept { TaskPromiseBase::note_suspended(promise->self()); }
          constexpr void await_resume() noexcept {}
      };
      return InitialAwaiter{this};
    }

    /// \note At final_suspend the coroutine frame is owned exclusively by the coroutine.
    ///       The scheduler must not retain or access the coroutine_handle after resume().
    ///       This function eagerly destroys the coroutine and resumes its continuation.

    auto final_suspend() noexcept
    {
      struct FinalAwaiter
      {
          TaskPromiseBase* promise;

          [[nodiscard]] constexpr bool await_ready() noexcept { return false; }

          std::coroutine_handle<> await_suspend(std::coroutine_handle<>) noexcept
          {
            auto completed = promise->self();
            auto continuation = std::exchange(promise->continuation_, {});
            auto* continuation_exception = std::exchange(promise->continuation_exception_, nullptr);
            bool cancelled = promise->is_cancel_on_resume();
            auto eptr = promise->get_exception();
            bool const direct_transfer =
                continuation && TaskPromiseBase::can_transfer_directly(completed, continuation);
            TRACE_MODULE(ASYNC, "Final suspend of coroutine", completed.coroutine(), continuation.coroutine(),
                         cancelled);

            bool const body_failed = promise->body_failed_;
            TaskPromiseBase::destroy_finished(completed, body_failed ? eptr : nullptr);

            TRACE_MODULE(ASYNC, "Destroy is done");

            if (cancelled)
            {
              while (continuation)
                continuation = continuation.promise().destroy_with_continuation();
            }

            if (continuation)
            {
              if (eptr)
              {
                if (continuation_exception)
                  *continuation_exception = eptr;
                else
                  continuation.promise().set_exception(eptr);
              }

              if (!direct_transfer)
              {
                auto continuation_task = continuation.promise().take_ownership();
                BasicTask::reschedule(std::move(continuation_task));
                return std::noop_coroutine();
              }

              TaskPromiseBase::note_running(continuation);
              return continuation.coroutine();
            }
            else
              return std::noop_coroutine();
          }

          void await_resume() noexcept {}
      };
      return FinalAwaiter{this};
    }

    /// \brief Called when the coroutine returns normally.
    constexpr void return_void() noexcept {}

    /// \brief Called on unhandled exception escaping the coroutine.
    void unhandled_exception()
    {
      try
      {
        throw;
      }
      catch (task_cancelled const&)
      {
        this->set_cancel_on_resume();
      }
      catch (...)
      {
        auto eptr = std::current_exception();
#if UNI20_DEBUG_ASYNC_TASKS
        // On the Itanium C++ ABI a rethrown exception keeps its object, so a failure passed on from
        // an epoch compares equal to the one it reported.
        bool const originating_failure = !this->is_upstream_failure(eptr);
#else
        bool const originating_failure = true;
#endif
        body_failed_ = true;
        TaskRegistry::record_unhandled_exception(this->self().coroutine(), eptr, originating_failure);
        this->set_exception(eptr);
        for (auto* node = exception_sinks_head_; node; node = node->next)
          propagate_unhandled_buffer_exception(node->epoch.get(), eptr, node->requires_writer);
      }
    }

    // /// \brief Called when the task is ready to run again.
    // /// \param h The coroutine handle to schedule.
    // void notify_ready(TaskHandle handle) { sched_->schedule(handle); }

  protected:
    /// \brief Validate a prospective task route without changing promise state.
    static void validate_scheduler_route(IScheduler* scheduler, TaskRoute route)
    {
      DEBUG_PRECONDITION(scheduler, "task scheduler route cannot be null");
      CHECK(scheduler->accepts_route(route), "scheduler does not accept task route", static_cast<int>(route.domain),
            route.cuda_device.value_or(-1));
    }

  private:
    /// \brief Non-owning scheduler route used when the coroutine is ready to resume.
    /// \note The scheduler must outlive this coroutine and every possible later resumption.
    IScheduler* sched_ = nullptr;
    TaskHandle self_{};

    friend class BasicTask;
};

/// \brief Promise type for ordinary AsyncTask coroutines.
class AsyncTaskPromise final : public TaskPromiseBase {
  public:
    static constexpr TaskDomain task_domain = TaskDomain::host;

    using TaskPromiseBase::TaskPromiseBase;

    [[nodiscard]] AsyncTask get_return_object() noexcept
    {
      auto handle = std::coroutine_handle<AsyncTaskPromise>::from_promise(*this);
      return AsyncTask(this->initialize_task(handle));
    }
};

/// \brief Promise type for CUDA-constrained CudaTask coroutines.
class CudaTaskPromise final : public TaskPromiseBase {
  public:
    static constexpr TaskDomain task_domain = TaskDomain::cuda;

    using TaskPromiseBase::await_transform;
    using TaskPromiseBase::TaskPromiseBase;

    [[nodiscard]] CudaTask get_return_object() noexcept;

    /// \brief Return the task's established CUDA device affinity, if any.
    /// \details An empty result is valid while the task performs device-neutral
    ///          work. CUDA schedulers route such activations through their
    ///          configured default device without changing the promise.
    [[nodiscard]] std::optional<int> device() const noexcept { return device_; }

    /// \brief Pass through an explicitly opted-in CUDA task awaiter.
    /// \tparam Awaiter CUDA backend awaiter type.
    /// \param awaiter Awaiter that requires the concrete CUDA promise handle.
    /// \return The forwarded awaiter.
    template <CudaTaskAwaitable Awaiter> Awaiter&& await_transform(Awaiter&& awaiter) noexcept
    {
      return std::forward<Awaiter>(awaiter);
    }

    /// \brief Bind the CUDA device before the coroutine starts.
    /// \param device Non-negative CUDA runtime device ordinal.
    /// \pre The task has not started and is either unbound or already bound to the same device.
    void bind_device(int device)
    {
      DEBUG_PRECONDITION(device >= 0, "CUDA device ordinal must be non-negative", device);
      DEBUG_PRECONDITION(!this->has_started(), "cannot bind a CUDA task device after the task has started");
      if (device_)
      {
        DEBUG_PRECONDITION_EQUAL(*device_, device, "cannot rebind a CUDA task to another device");
        return;
      }
      if (auto* scheduler = this->scheduler())
      {
        this->validate_scheduler_route(scheduler, TaskRoute{.domain = TaskDomain::cuda, .cuda_device = device});
      }
      device_ = device;
    }

    /// \brief Select the device used for subsequent CUDA task activations.
    /// \details The caller must exclusively own the suspended coroutine. Unlike
    ///          initial binding, this operation may change affinity after the
    ///          task has started.
    void select_device(int device)
    {
      CHECK(device >= 0, "CUDA device ordinal must be non-negative", device);
      this->validate_scheduler_route(this->scheduler(), TaskRoute{.domain = TaskDomain::cuda, .cuda_device = device});
      device_ = device;
    }

  private:
    std::optional<int> device_{};
};

/// \brief Narrow the promise of a non-null CUDA task handle.
/// \param handle Erased task identity produced from its original typed coroutine handle.
/// \return The concrete CUDA promise.
inline CudaTaskPromise& cuda_promise(TaskHandle handle) noexcept
{
  DEBUG_PRECONDITION(handle);
  DEBUG_PRECONDITION(handle.domain() == TaskDomain::cuda);
  return static_cast<CudaTaskPromise&>(handle.promise());
}

/// \brief Return the current scheduling requirements recorded by a task.
inline TaskRoute task_route(TaskHandle handle) noexcept
{
  DEBUG_PRECONDITION(handle);
  TaskRoute route{.domain = handle.domain()};
  if (handle.domain() == TaskDomain::cuda) route.cuda_device = cuda_promise(handle).device();
  return route;
}

inline void TaskPromiseBase::prepare_nested_route(TaskHandle parent, TaskHandle child)
{
  DEBUG_PRECONDITION(parent);
  DEBUG_PRECONDITION(child);
  DEBUG_PRECONDITION(parent.promise().scheduler(), "nested task parent has no scheduler route");
#if UNI20_DEBUG_DAG && UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  TaskRegistry::record_parent(child.coroutine(), parent.coroutine());
#endif

  if (!child.promise().scheduler())
  {
    auto* scheduler = parent.promise().scheduler();
    TaskPromiseBase::validate_scheduler_route(scheduler, task_route(child));
    child.promise().sched_ = scheduler;
  }

  if (child.domain() == TaskDomain::cuda)
  {
    auto& child_promise = cuda_promise(child);
    if (!child_promise.device() && parent.domain() == TaskDomain::cuda)
    {
      if (auto const parent_device = cuda_promise(parent).device()) child_promise.bind_device(*parent_device);
    }
  }
}

inline bool TaskPromiseBase::can_transfer_directly(TaskHandle from, TaskHandle to) noexcept
{
  DEBUG_PRECONDITION(from);
  DEBUG_PRECONDITION(to);
  auto* scheduler = from.promise().scheduler();
  DEBUG_PRECONDITION(scheduler, "running task has no scheduler route");

  if (scheduler != to.promise().scheduler()) return false;
  if (from.domain() != to.domain()) return false;
  return scheduler->can_direct_transfer(from, to);
}

/// \brief Factory for producing multiple BasicTask ownership claims for one coroutine.
///
/// This is used when multiple awaiters (e.g., in an all(A, B, C) construct) need to take independent ownership
/// of the same coroutine. The factory pre-allocates all references atomically and ensures that they are
/// handed out exactly once.
///
/// \note This class must only be created while the coroutine is unowned. Attempting to add awaiters after
///       the coroutine is active leads to race conditions and is undefined behavior.
class TaskFactory {
  public:
    /// \brief Dispense the next BasicTask from the pool of shared ownership handles.
    /// \pre `count_ > 0` — there must be remaining tasks to dispense.
    /// \post One fewer task will be available from this factory.
    /// \return A BasicTask that shares ownership of the coroutine.
    BasicTask take_next()
    {
      DEBUG_PRECONDITION(count_ > 0);
      --count_;
      return BasicTask(handle_, BasicTask::construction_key{});
    }

    TaskFactory(TaskFactory&& other) noexcept
        : handle_(std::exchange(other.handle_, {})), count_(std::exchange(other.count_, 0))
    {}

    /// \brief Move assignment.
    /// \param other Source factory.
    /// \return Reference to `*this`.
    TaskFactory& operator=(TaskFactory&& other) noexcept
    {
      if (this != &other)
      {
        this->release_outstanding();
        handle_ = std::exchange(other.handle_, {});
        count_ = std::exchange(other.count_, 0);
      }
      return *this;
    }

    TaskFactory(TaskFactory const&) = delete;
    TaskFactory& operator=(TaskFactory const&) = delete;

    /// \brief Destructor returns any unused ownership claims and may destroy the coroutine.
    ///
    /// If any BasicTask values were not handed out via `take_next()`, they are released here.
    /// If the coroutine is unowned after release, it will be destroyed.
    ~TaskFactory() noexcept
    {
      DEBUG_TRACE_MODULE(ASYNC, this, handle_.coroutine(), count_);
      this->release_outstanding();
    }

  private:
    friend class TaskPromiseBase;

    /// \brief Construct a factory with N shared references to the coroutine.
    /// \pre The coroutine must be unowned (`awaiter_count_ == 0`) at the time of construction.
    /// \param h The coroutine handle.
    /// \param count The number of BasicTask values to dispense.
    TaskFactory(TaskHandle handle, int count) : handle_(handle), count_(count)
    {
      [[maybe_unused]] int prior_count = handle_.promise().add_awaiter(count);
      DEBUG_CHECK_EQUAL(prior_count, 0, "expected handle to be previously unowned!");
      // if we requested zero references, then we can destroy the handle immediately
      if (count_ == 0)
      {
        TaskPromiseBase::destroy_and_track(handle_);
        handle_ = {};
      }
    }

    /// \brief Release any undispatched ownership claims currently held by this factory.
    void release_outstanding() noexcept
    {
      // Return the outstanding references. If this reaches zero, destroy the coroutine.
      if (count_ > 0 && handle_.promise().release_awaiter(count_))
      {
        TaskPromiseBase::destroy_and_track(handle_);
      }
      count_ = 0;
      handle_ = {};
    }

    TaskHandle handle_;
    size_t count_;
};

inline TaskFactory TaskPromiseBase::take_shared_ownership(int count) { return TaskFactory(this->self(), count); }

template <TaskAwaitable A> auto TaskPromiseBase::suspend_task_awaitable(TaskHandle current, A& awaitable)
{
#if UNI20_DEBUG_DAG
  TaskPromiseBase::note_await_dependency(current, awaitable);
#endif
  using await_return_type = decltype(awaitable.await_suspend(std::declval<BasicTask>()));
  if constexpr (std::is_void_v<await_return_type>)
  {
    auto task = current.promise().take_ownership();
    awaitable.await_suspend(std::move(task));
    TaskPromiseBase::note_suspended(current);
    return;
  }
  else if constexpr (std::is_same_v<await_return_type, BasicTask>)
  {
    auto owning_task = current.promise().take_ownership();
    auto task = awaitable.await_suspend(std::move(owning_task));
    return TaskPromiseBase::resolve_await_suspend_result(current, std::move(task));
  }
  else
  {
    static_assert(std::is_same_v<await_return_type, void>,
                  "Unsupported await_suspend() return type: must be void or BasicTask");
  }
}

template <TaskFactoryAwaitable A> void TaskPromiseBase::suspend_factory_awaitable(TaskHandle current, A& awaitable)
{
#if UNI20_DEBUG_DAG
  TaskPromiseBase::note_await_dependency(current, awaitable);
#endif
  auto factory = current.promise().take_shared_ownership(awaitable.num_awaiters());
  awaitable.await_suspend(std::move(factory));
  TaskPromiseBase::note_suspended(current);
}

/// \brief Forward an awaitable using promise-neutral task ownership.
template <TaskAwaitable A> struct TaskAwaiter //: public AsyncAwaiter
{
    A awaitable;
    TaskPromiseBase& promise;

    /// \brief Checks whether the wrapped awaitable is ready.
    /// \return `true` when no suspension is needed.
    [[nodiscard]] bool await_ready() { return awaitable.await_ready(); }

    /// \brief Suspend using promise-neutral ownership-transfer semantics.
    /// \tparam Promise Concrete enclosing promise type.
    /// \param handle Current coroutine handle.
    /// \return Transfer handle selected by suspend logic.
    template <TaskPromise Promise> auto await_suspend([[maybe_unused]] std::coroutine_handle<Promise> handle)
    {
      // await_transform binds this wrapper to the current promise. Reuse its
      // initialized identity instead of repeating the nullable handle conversion.
      return TaskPromiseBase::suspend_task_awaitable(promise.self(), awaitable);
    }

    /// \brief Resume wrapped awaitable and register explicit exception sinks if provided.
    /// \return Result produced by the wrapped awaitable.
    [[nodiscard]] decltype(auto) await_resume()
    {
#if UNI20_DEBUG_DAG
      TaskPromiseBase::note_await_dependency(promise.self(), awaitable);
#endif
      if constexpr (requires { awaitable.register_exception_sinks(promise); })
      {
        awaitable.register_exception_sinks(promise);
      }
      if constexpr (std::is_lvalue_reference_v<A>)
      {
        return awaitable.await_resume();
      }
      else
      {
        return std::move(awaitable).await_resume();
      }
    }

    // decltype(auto) await_resume() &
    // {
    //   // we can call await_resume on a moved awaitable here, because this is the last time
    //   // that we refer to awaitable
    //   return awaitable.await_resume();
    // }
    //
    // decltype(auto) await_resume() &&
    // {
    //   // we can call await_resume on a moved awaitable here, because this is the last time
    //   // that we refer to awaitable
    //   return std::move(awaitable).await_resume();
    // }

    // void set_cancel() override final { awaitable.set_cancel(); }
    //
    // void set_exception(std::exception_ptr e) override final { awaitable.set_exception(e); }
};

/// \brief Process a coroutine argument for debug metadata (default no-op).
/// \tparam T Argument type.
/// \param promise Promise receiving metadata.
/// \param value Argument ignored by default.
template <typename T> void ProcessCoroutineArgument(TaskPromiseBase* promise, T const& value)
{
  static_cast<void>(promise);
  static_cast<void>(value);
}

template <TaskFactoryAwaitable A> struct TaskFactoryAwaiter //: public AsyncAwaiter
{
    A awaitable;
    TaskPromiseBase& promise;

    /// \brief Checks whether the wrapped awaitable is ready.
    /// \return `true` when no suspension is needed.
    [[nodiscard]] bool await_ready() { return awaitable.await_ready(); }

    /// \brief Suspend using shared-ownership await-suspend semantics.
    /// \tparam Promise Concrete enclosing promise type.
    /// \param handle Current coroutine handle.
    template <TaskPromise Promise> void await_suspend([[maybe_unused]] std::coroutine_handle<Promise> handle)
    {
      TaskPromiseBase::suspend_factory_awaitable(promise.self(), awaitable);
    }

    /// \brief Resume wrapped awaitable and return its await result.
    /// \return Result produced by the wrapped awaitable.
    [[nodiscard]] decltype(auto) await_resume()
    {
#if UNI20_DEBUG_DAG
      TaskPromiseBase::note_await_dependency(promise.self(), awaitable);
#endif
      if constexpr (std::is_lvalue_reference_v<A>)
      {
        return awaitable.await_resume();
      }
      else
      {
        return std::move(awaitable).await_resume();
      }
    }

    // void set_cancel() override final { awaitable.set_cancel(); }
    //
    // void set_exception(std::exception_ptr e) override final { awaitable.set_exception(e); }
};

template <TaskPromise Promise> TaskHandle TaskHandle::from(std::coroutine_handle<Promise> handle) noexcept
{
  if (!handle) return {};
  return TaskHandle(std::coroutine_handle<>::from_address(handle.address()), std::addressof(handle.promise()),
                    Promise::task_domain);
}

inline TaskPromiseBase& TaskHandle::promise() const noexcept
{
  DEBUG_PRECONDITION(promise_ != nullptr);
  return *promise_;
}

/// \brief Transforms lvalue awaitables into task-aware awaiters.
/// \tparam A Awaitable type.
/// \param a Awaitable object.
/// \return Task-aware awaiter bound to this promise.
template <TaskAwaitable A> inline auto TaskPromiseBase::await_transform(A& a) { return TaskAwaiter<A&>(a, *this); }

/// \brief Transforms rvalue awaitables into task-aware awaiters.
/// \details For a buffer, such as `buffer.transfer()`, the awaiter refers to the operand, and the
///          owning `await_resume() &&` moves the reader or writer out. The buffer keeps its
///          exception sink. Moving the whole buffer into the awaiter would end that sink with the
///          `co_await` expression (#169). Any other awaitable is moved into the awaiter, so a
///          named owning awaiter such as `co_await std::move(take)` releases its reader or writer
///          when the expression ends, also when it throws.
/// \tparam A Awaitable type.
/// \param a Awaitable object.
/// \return Task-aware awaiter bound to this promise.
template <TaskAwaitable A> inline auto TaskPromiseBase::await_transform(A&& a)
{
  if constexpr (exception_sink_buffer<std::remove_cvref_t<A>>)
    return TaskAwaiter<A&&>(std::forward<A>(a), *this);
  else
    return TaskAwaiter<A>(std::forward<A>(a), *this);
}

/// \brief Transforms lvalue awaitable factories into task-aware awaiters.
/// \tparam A Awaitable-factory type.
/// \param a Awaitable factory object.
/// \return Task-aware awaiter bound to this promise.
template <TaskFactoryAwaitable A> inline auto TaskPromiseBase::await_transform(A& a)
{
  return TaskFactoryAwaiter<A&>(a, *this);
}

/// \brief Transforms rvalue awaitable factories into task-aware awaiters.
/// \tparam A Awaitable-factory type.
/// \param a Awaitable factory object.
/// \return Task-aware awaiter bound to this promise.
template <TaskFactoryAwaitable A> inline auto TaskPromiseBase::await_transform(A&& a)
{
  return TaskFactoryAwaiter<std::remove_reference_t<A>>(std::move(a), *this);
}

} // namespace uni20::async

#include "async_task_impl.hpp"
