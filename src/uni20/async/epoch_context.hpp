/// \file epoch_context.hpp
/// \brief Manages one “generation” of write/read ordering in an Async<T>
/// \note these are the declarations that do not depend on epoch_queue.hpp,
///       so we can avoid circular dependencies.

#pragma once

#include "async_errors.hpp"
#include "async_node.hpp"
#include "async_task_promise.hpp"
#include "scheduler.hpp"
#include "shared_storage.hpp"
#include "task_registry.hpp"
#include <atomic>
#include <coroutine>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fmt/format.h>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace uni20::async
{

template <typename T> class Async;
template <typename T> class EpochContextReader;
template <typename T> class EpochContextWriter;

/// \brief Tracks read/write scheduling for a single async epoch in Async<T>.
///
/// An `EpochContext` coordinates synchronization for one logical "generation" of an `Async<T>` value.
/// It governs when a writer may produce the value and when readers may consume it.
/// The new design allows multiple writers. If there is more than one writer then they must be performing
/// a cumulative sum operation (such as adding gradients in backpropogation). In the current implemention
/// writers run sequentially in any order, but this could be replaced with a parallel reduction.
///
/// ### Key Design Goals
/// - Self-contained: manages its own state transitions.
/// - Linear chaining: each epoch links to at most one `next_epoch_`.
/// - No external state required (i.e., no manual EpochQueue manipulation).
/// - Error and cancellation propagation through epochs.
///
/// ### Lifecycle & State Machine
///
/// Each epoch moves through the following phases:
///
/// - **Pending**: Epoch is inactive, no readers/writers started.
/// - **Started**: Epoch has been started (usually by prior epoch), waiting for writers.
/// - **Writing**: Writer(s) active; awaiting completion.
/// - **Reading**: Value is ready; readers may consume it.
/// - **Finished**: All readers done; next epoch (if present) is started.
///
/// Transitions are internally synchronized and follow precise rules
/// (see `Phase transition rules` in code for exhaustive list).
///
/// ### Ownership and Lifetime
/// - EpochContexts are created by `make()`, `make_successor()` or `make_previous()`, which share them
///   via `std::shared_ptr` and register each one with the task registry once its identity is set.
///   The registry holds only a weak reference.
/// - Each epoch owns a reference to its successor (`next_epoch_`) if one is created.
/// - The lifetime of an epoch is extended by:
///   - Outstanding readers or writers (RAII handles)
///   - Backward reference from the next epoch
///
/// ### Interaction
/// External code should not call `EpochContext` methods directly. Instead, use:
/// - `EpochQueue::create_write_context()` → yields a writer for the current epoch
/// - `EpochQueue::create_read_context()`  → yields a reader for the current epoch
///
/// These return RAII handles (`EpochContextReader<T>`, `EpochContextWriter<T>`)
/// that encapsulate access and ensure phase transitions occur safely.
///
/// ### Exception and Cancellation Propagation
/// - Writers can set `std::exception_ptr` or mark the epoch cancelled.
/// - These propagate to `next_epoch_`, and readers will resume with the same error state.
///
/// \invariant See inline invariants and assertions in the code for phase and state guarantees.
///
/// \thread_safety Thread-safe for all operations via internal locking.
///

// =============================================================================================
// EpochContext Invariants
// =============================================================================================
//
// Exactly one of the following must hold at all times:
//
//   * phase_ == Pending
//
//   * phase_ == Started
//      && total_writers_ == 0
//
//   * phase_ == Writing
//       && num_writers_ > 0
//
//   * phase_ == Reading
//       && num_writers_ == 0
//       && (num_readers_ > 0 || next_epoch_ == nullptr)
//
//   * phase_ == Finished
//
// Normally, num_writers_ <= 1. (Not sure if there is a use for > 1, as a transient?)
//
// ---------------------------------------------------------------------------------------------
//
// Destruction invariants:
//
//   * Destruction while (num_writers_ > 0 || num_readers_ > 0)
//       is erroneous (assertion failure).
//
// ---------------------------------------------------------------------------------------------
//
// Phase transition rules:
//
//   * Pending → Started
//       Triggered by start_epoch()
//
//   * Started → Writing
//       Triggered by total_writers_ > 0.
//
//   * Writing → Reading
//       Triggered when num_writers_ drops to to 0.
//       (i.e. writer has finished).
//       \pre num_writers_ = 0
//
//   * Reading → Finished
//       Triggered when num_readers_ drops to 0 && next_epoch_ != nullptr
//       or next_epoch_ is set and num_readers == 0
//       Invokes next_epoch_->start() and passes on cancelled_ and eptr_
//       \pre num_readers_ == 0 && next_epoch_ != nullptr
//
//   * Writing → Finished
//       Triggered when num_writers_ drops to to 0 && num_readers_ == 0 && next_eopch_ != nullptr
//       (i.e. writer has finished, and there are no readers).
//       \pre num_writers_ = 0 && num_readers_ == 0 && next_epoch_ != nullptr
//
// Note that immediate transitions are possible.
//
// ---------------------------------------------------------------------------------------------
//
// Registration rules:
//
//   * Writers can only be added when phase_ == Pending || phase_ == Started.
//   * Readers can only be added when phase_ != Finished.
//
// =============================================================================================
//
// Cancellation:
// An Epoch chain can be cancelled at any time. This indicates that the final result of this
// calculation is not going to be used and Reader tasks will either need to handle the cancel()
// or they will get an exception.
//
// Initialization status is handled separately.  The EpochContext simply handles writers and readers.

// WriteBuffer participates in epoch scheduling only; value construction state is tracked by shared_storage<T>.
// If a writer is released without emplacing/writing a value, the storage can remain unconstructed for this epoch.
//
// If a ReadBuffer's epoch has no value, ordinary reads throw buffer_read_uninitialized while
// .or_cancel() throws task_cancelled. Exceptions stored by failed writers always propagate unchanged.
//
// If there is a next_epoch_, then the cancellation and exception status is propogated forwards.
//
// A failure reaches a coroutine only through a value it reads or takes, whether or not the coroutine
// suspended first. A writer on an epoch that inherited a failure still runs. take() and in-place
// access through a write proxy rethrow the failure, an overwrite does not see it, and the epoch
// keeps it for its readers. A coroutine that catches the failure finishes
// normally (#166). Resuming a coroutine with a failure only notes it for task diagnostics.
//

class EpochQueue;
class ReverseEpochQueue;

class EpochContext {
  public:
    enum class Phase
    {
      Pending, ///< The epoch is not yet active (i.e. it is in the future)
      Started, ///< The epoch has started but is waiting for a writer task
      Writing, ///< The epoch is active and waiting for the writers to finish, with no writer currently running
      Reading, ///< The epoch is active and waiting for readers to finish
      Finished ///< The epoch is not active, and readers have finished
    };

    struct TaskState
    {
        BasicTask task;
    };

    struct DebugSnapshot
    {
        int generation{0};
        Phase phase{Phase::Pending};
        EpochContext const* next_epoch{nullptr};
        int total_writers{0};
        int num_writers{0};
        int num_readers{0};
        bool writer_active{false};
        std::vector<std::coroutine_handle<>> reader_tasks{};
        std::vector<std::coroutine_handle<>> writer_tasks{};
#if UNI20_DEBUG_DAG
        NodeInfo const* node{nullptr};
#endif
    };

  private:
    /// \brief Restricts construction to the factories below.
    /// \details Each factory registers the epoch with the task registry only after its generation and
    ///          debug node are set, so a snapshot never sees an epoch whose identity is still being written.
    struct ConstructionKey
    {
        explicit ConstructionKey() = default;
    };

  public:
    /// \brief Construct an epoch; use \ref make, \ref make_successor or \ref make_previous instead.
    EpochContext(ConstructionKey, int counter, std::shared_ptr<EpochContext> next, NodeInfo const* node)
        : counter_(counter), next_epoch_(std::move(next))
    {
#if UNI20_DEBUG_DAG
      node_ = node;
#else
      static_cast<void>(node);
#endif
    }

    /// \brief Create the first epoch of a queue.
    /// \return The new epoch, already registered for diagnostics.
    static std::shared_ptr<EpochContext> make() { return registered(ConstructionKey{}, 0, nullptr, nullptr); }

    /// \brief Create the epoch that will follow \p pred, to be passed to `pred.set_next_epoch()`.
    /// \details The successor takes the next generation and the debug node of \p pred. Neither field of
    ///          \p pred can change by now: the generation is set at construction, and the node by the
    ///          `Async` constructor before its queue can append an epoch. Successors are created only by
    ///          the externally serialized queue head, so this reads them without locking \p pred.
    /// \param pred Current last epoch of the queue.
    /// \return The new epoch, already registered for diagnostics.
    static std::shared_ptr<EpochContext> make_successor(EpochContext const& pred)
    {
#if UNI20_DEBUG_DAG
      NodeInfo const* const node = pred.node_;
#else
      NodeInfo const* const node = nullptr;
#endif
      return registered(ConstructionKey{}, pred.counter_ + 1, nullptr, node);
    }

    /// \brief Create the epoch that precedes \p next in a reverse-mode chain.
    /// \param next Current first epoch of the reverse chain.
    /// \return The new epoch, already registered for diagnostics, with \p next as its successor.
    static std::shared_ptr<EpochContext> make_previous(std::shared_ptr<EpochContext> next)
    {
      int const counter = next->counter_ - 1;
#if UNI20_DEBUG_DAG
      NodeInfo const* const node = next->node();
#else
      NodeInfo const* const node = nullptr;
#endif
      return registered(ConstructionKey{}, counter, std::move(next), node);
    }

    ~EpochContext()
    {
#ifndef NDEBUG
      {
        std::lock_guard lock(mtx_);
        DEBUG_CHECK_EQUAL(num_writers_, 0);
        DEBUG_CHECK_EQUAL(num_readers_, 0);
      }
#endif
      TaskRegistry::destroy_epoch_context(this);
    }

    /// \brief Set the next EpochContext in the chain.
    /// \param next Epoch created by \ref make_successor for this epoch.
    void set_next_epoch(std::shared_ptr<EpochContext> next)
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::set_next_epoch", this, next.get(), counter_);
      DEBUG_CHECK(!next_epoch_); // make sure that we haven't already set the next epoch pointer
      DEBUG_CHECK(phase_ <= Phase::Reading);
      // The successor's identity was set before it was registered (make_successor), never here.
      DEBUG_CHECK_EQUAL(next->counter_, counter_ + 1);

      next_epoch_ = std::move(next);
      if (phase_ == Phase::Reading && num_readers_ == 0) this->advance_finished_locked(std::move(lock));
    }

    // start executing the epoch, if it has not already started
    void start()
    {
      std::unique_lock lock(mtx_);
      //      DEBUG_CHECK(phase_ == Phase::Pending);
      if (phase_ == Phase::Pending) this->advance_start_locked(std::move(lock));
    }

    // start executing the epoch, assuming that we've already written
    // precondition: no existing writers
    void start_reading()
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::start_reading", this, counter_);
      DEBUG_CHECK(phase_ == Phase::Pending);
      DEBUG_CHECK(total_writers_ == 0);
      ++total_writers_;
      this->advance_start_locked(std::move(lock));
    }

    /// \brief Start the epoch and count it as written, with or without a writer.
    /// \details A reverse queue starts its first epoch this way. It is one locked step that takes no
    ///          writer reservation, so a writer released concurrently always makes the final release
    ///          and its decision whether to end exception delivery stands.
    void start_as_written()
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::start_as_written", this, counter_, phase_);
      DEBUG_CHECK(phase_ <= Phase::Started);
      ++total_writers_;
      if (phase_ == Phase::Pending)
        this->advance_start_locked(std::move(lock));
      else if (phase_ == Phase::Started)
        this->advance_writing_locked(std::move(lock));
    }

    // start executing the epoch, propogating the exception and cancellation state from a previous epoch
    void start(std::exception_ptr eptr)
    {
      // Declared before the lock, so that a failure replaced below is destroyed only after this
      // epoch's mutex is released: its destructor may release a buffer of this epoch.
      std::exception_ptr replaced;
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::start", this, counter_);
      DEBUG_CHECK(phase_ == Phase::Pending, this);
      // A task may already have failed while waiting for this epoch to start; the inherited
      // failure takes its place.
      if (eptr)
      {
        replaced = std::exchange(eptr_, std::move(eptr));
        has_exception_.store(true, std::memory_order_release);
      }
      this->advance_start_locked(std::move(lock));
    }

    /// \brief Return a point-in-time snapshot of epoch state and queued tasks.
    DebugSnapshot debug_snapshot() const
    {
      std::lock_guard lock(mtx_);
      DebugSnapshot snapshot;
      snapshot.generation = counter_;
      snapshot.phase = phase_;
      snapshot.next_epoch = next_epoch_.get();
      snapshot.total_writers = total_writers_;
      snapshot.num_writers = num_writers_;
      snapshot.num_readers = num_readers_;
      snapshot.writer_active = writer_active_;
#if UNI20_DEBUG_DAG
      snapshot.node = node_;
#endif

      snapshot.reader_tasks.reserve(reader_tasks_.size());
      for (auto const& task_state : reader_tasks_)
      {
        if (auto h = task_state.task.coroutine_handle()) snapshot.reader_tasks.push_back(h);
      }

      snapshot.writer_tasks.reserve(writer_tasks_.size());
      for (auto const& task_state : writer_tasks_)
      {
        if (auto h = task_state.task.coroutine_handle()) snapshot.writer_tasks.push_back(h);
      }

      return snapshot;
    }

    /// \brief Try to return a point-in-time snapshot without blocking.
    /// \param snapshot Destination for the snapshot when the lock is acquired.
    /// \return true if the snapshot was acquired; false if the epoch lock was busy.
    bool try_debug_snapshot(DebugSnapshot& snapshot) const
    {
      if (!mtx_.try_lock()) return false;
      std::lock_guard lock(mtx_, std::adopt_lock);
      snapshot = DebugSnapshot{};
      snapshot.generation = counter_;
      snapshot.phase = phase_;
      snapshot.next_epoch = next_epoch_.get();
      snapshot.total_writers = total_writers_;
      snapshot.num_writers = num_writers_;
      snapshot.num_readers = num_readers_;
      snapshot.writer_active = writer_active_;
#if UNI20_DEBUG_DAG
      snapshot.node = node_;
#endif

      snapshot.reader_tasks.reserve(reader_tasks_.size());
      for (auto const& task_state : reader_tasks_)
      {
        if (auto h = task_state.task.coroutine_handle()) snapshot.reader_tasks.push_back(h);
      }

      snapshot.writer_tasks.reserve(writer_tasks_.size());
      for (auto const& task_state : writer_tasks_)
      {
        if (auto h = task_state.task.coroutine_handle()) snapshot.writer_tasks.push_back(h);
      }

      return true;
    }

    /// \brief Return coroutine handles currently queued as readers in this epoch context.
    std::vector<std::coroutine_handle<>> reader_task_handles() const
    {
      auto snapshot = this->debug_snapshot();
      return std::move(snapshot.reader_tasks);
    }

    /// \brief Return coroutine handles currently queued as writers in this epoch context.
    std::vector<std::coroutine_handle<>> writer_task_handles() const
    {
      auto snapshot = this->debug_snapshot();
      return std::move(snapshot.writer_tasks);
    }

#if UNI20_DEBUG_DAG
    /// \brief Returns the async value node associated with this epoch.
    /// \return Debug DAG node for the owning async value, or nullptr if not initialized.
    NodeInfo const* node() const
    {
      std::lock_guard lock(mtx_);
      return node_;
    }

    /// \brief Assigns the async value node associated with this epoch.
    /// \param node Debug DAG node for the owning async value.
    void set_node(NodeInfo const* node)
    {
      std::lock_guard lock(mtx_);
      node_ = node;
    }

    /// \brief Outcome of \ref diagnostic_reader_admit.
    enum class DiagnosticReadAdmission
    {
      Admitted,     ///< A reader is held; release it with \ref diagnostic_reader_release.
      Busy,         ///< The epoch's mutex was busy and the caller did not wait for it.
      WriterActive, ///< A writer of this epoch holds the value.
      NotReadable,  ///< The epoch is not in its reading phase.
      OtherNode,    ///< The epoch belongs to another value.
    };

    /// \brief Admit a diagnostic reader of \p node's value, if this epoch is reading it.
    /// \details Admits only in the Reading phase. This epoch's writers have finished, every earlier
    ///          epoch has finished, and the next epoch cannot start until the reader is released, so
    ///          no writer can change or destroy the value meanwhile. Like any reader, an admitted
    ///          reader delays the next writer until it is released. That includes a writer already
    ///          enrolled in a successor epoch: such values are often what a dump needs to show, so
    ///          a successor does not prevent admission. Admission never waits for a writer, and
    ///          the mutex is not held after it returns.
    /// \param node Node whose value is to be read.
    /// \param wait_for_lock Whether to wait for this epoch's mutex rather than give up if it is busy.
    /// \return `Admitted`, which must be matched by \ref diagnostic_reader_release, or why not.
    DiagnosticReadAdmission diagnostic_reader_admit(NodeInfo const* node, bool wait_for_lock) noexcept
    {
      std::unique_lock lock(mtx_, std::defer_lock);
      if (wait_for_lock)
        lock.lock();
      else if (!lock.try_lock())
        return DiagnosticReadAdmission::Busy;
      if (node_ != node) return DiagnosticReadAdmission::OtherNode;
      if (phase_ == Phase::Writing && writer_active_) return DiagnosticReadAdmission::WriterActive;
      if (phase_ != Phase::Reading) return DiagnosticReadAdmission::NotReadable;
      ++num_readers_;
      return DiagnosticReadAdmission::Admitted;
    }

    /// \brief Release a reader admitted by \ref diagnostic_reader_admit.
    /// \details As with any reader, releasing the last one can finish this epoch and start the next
    ///          one on the calling thread, which can reschedule its writer.
    void diagnostic_reader_release() noexcept { this->reader_release(); }
#endif

  private:
    // Writer interface
    // internal private used only by EpochContextWriter<T>
    template <typename T> friend class EpochContextWriter;
    friend void propagate_unhandled_buffer_exception(EpochContext*, std::exception_ptr, bool) noexcept;

    /// \brief Acquire the writer role for this epoch.
    /// \pre phase_ <= Phase::Started
    void writer_acquire() noexcept
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_acquire", this, counter_, phase_);
      // TODO: if we have reenterant writers, then we might be able to acquire writers in Writing phase
      DEBUG_CHECK(phase_ <= Phase::Started);

      ++num_writers_;
      ++total_writers_;
      if (phase_ == Phase::Started) this->advance_writing_locked(std::move(lock));
    }

    bool has_writer() const noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::has_writer", this, counter_, phase_, total_writers_);
      return total_writers_ > 0 || phase_ >= Phase::Writing;
    }

    /// \brief Clear any inherited errors. Use when a writer is going to overwrite the stored data
    void writer_clear_errors() noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_clear_errors", this, counter_);
      DEBUG_CHECK(phase_ <= Phase::Writing);
      eptr_ = nullptr;
      has_exception_.store(false, std::memory_order_release);
      // cancelled_ = false;
      // inherit_error_state_ = false;
    }

    /// \brief Bind a coroutine to act as the writer.
    /// \param task The coroutine task to register.
    /// \pre Must follow writer_acquire()
    void writer_bind(BasicTask&& task) noexcept
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_bind", this, counter_, task.coroutine_handle(), phase_,
                         num_writers_, writer_active_);
      DEBUG_CHECK(phase_ <= Phase::Writing);
      DEBUG_CHECK(phase_ != Phase::Started); // if this Epoch was started, it should have transitioned to Writing by now

      // If the Epoch is running, then execute the task immediately
      if (phase_ == Phase::Writing && !writer_active_)
      {
        this->execute_writer_locked(std::move(lock), TaskState{std::move(task)});
        return;
      }

      // Otherwise, store the task for later
      writer_tasks_.emplace_back(std::move(task));
    }

    /// \brief See if it is possible to run a writer immediately
    /// \note Returns true if the caller writer is now active
    bool writer_try_make_active() noexcept
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_try_make_active", this, counter_, phase_, writer_active_);
      DEBUG_CHECK(phase_ <= Phase::Writing);
      if (phase_ < Phase::Writing || writer_active_) return false;
      writer_active_ = true;
      return true;
    }

    // Notify about availability, without reserving the gate. The waiting writer
    // still acquires through writer_try_make_active() and may need to wait again.
    void writer_notify_when_ready(std::function<void()> notify)
    {
      std::unique_lock lock(mtx_);
      DEBUG_CHECK(phase_ <= Phase::Writing);
      if (phase_ == Phase::Writing && !writer_active_)
      {
        lock.unlock();
        notify();
        return;
      }
      writer_ready_waiters_.push_back(std::move(notify));
    }

    /// \brief Read the failure of the value currently held by the active writer.
    /// \details `take()` checks this on every call, and in-place access once per writer handle.
    ///          Most writers find no failure, so the exception-presence flag lets them skip the
    ///          mutex. Debug builds still lock it to check the precondition.
    std::exception_ptr writer_exception() const noexcept
    {
#if !defined(NDEBUG)
      {
        std::lock_guard lock(mtx_);
        DEBUG_PRECONDITION(phase_ == Phase::Writing && writer_active_);
      }
#endif
      if (!has_exception_.load(std::memory_order_acquire)) return {};
      std::lock_guard lock(mtx_);
      return eptr_;
    }

    void writer_set_exception(std::exception_ptr e, bool requires_writer = true) noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_set_exception", this, counter_);
      // A proxy can explicitly release a writer while the parameter that registered
      // the sink still exists. Explicit read sinks can receive failures in Reading.
      if (requires_writer && writer_sink_retired_) return;
      // An owning take can rethrow an already published producer failure.
      if (eptr_) return;
      // An owning holder that an exception destroyed published the epoch before the promise
      // reached unhandled_exception(). Readers still holding the epoch receive the failure. Once
      // they have all finished, its consumers have already seen the value and the failure is
      // dropped. Builds with task diagnostics record it in the task registry (#163).
      if (phase_ > Phase::Reading)
      {
        DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_set_exception after the epoch finished", this, counter_);
        return;
      }
      eptr_ = std::move(e);
      has_exception_.store(static_cast<bool>(eptr_), std::memory_order_release);
    }

    // void writer_set_cancel() noexcept
    // {
    //   std::lock_guard lock(mtx_);
    //   DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_set_cancel", this, counter_);
    //   DEBUG_CHECK(phase_ == Phase::Writing);
    //   cancelled_ = true;
    // }

    /// \brief Release a writer without it executing
    /// \pre Must follow writer_acquire()
    /// \param retire_sink Whether releasing the final writer ends exception delivery, as for a
    ///        writer that is dropped normally. `false` leaves an earlier decision in place.
    /// \return true if this call released the final writer.
    bool writer_cancel(bool retire_sink) noexcept
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_release", this, counter_, phase_);
      DEBUG_CHECK(phase_ <= Phase::Writing);
      DEBUG_CHECK(num_writers_ >= 1);

      --num_writers_;
      if (num_writers_ == 0 && retire_sink) writer_sink_retired_ = true;

      if (num_writers_ == 0 && phase_ == Phase::Writing)
      {
        DEBUG_CHECK(!writer_active_);
        this->advance_reading_locked(std::move(lock));
        return true;
      }
      return false;
    }

    /// \brief Release a writer that is currently active.
    /// \note This is called when a currently running coroutine releases a write buffer
    /// \pre We must be in the Writing phase here (otherwise we would not have an active coroutine).
    /// \return true if this call released the final writer.
    bool writer_release_active(bool retire_sink) noexcept
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::writer_release", this, counter_, phase_);
      DEBUG_CHECK(phase_ == Phase::Writing);
      DEBUG_CHECK(num_writers_ >= 1);
      DEBUG_CHECK(writer_active_);

      writer_active_ = false;
      --num_writers_;

      if (num_writers_ == 0 && phase_ == Phase::Writing)
      {
        writer_sink_retired_ = retire_sink;
        this->advance_reading_locked(std::move(lock));
        return true;
      }

      if (!writer_tasks_.empty())
      {
        auto NextTask = std::move(writer_tasks_.back());
        writer_tasks_.pop_back();
        this->execute_writer_locked(std::move(lock), std::move(NextTask));
      }
      else
      {
        this->notify_writers_locked(std::move(lock));
      }

      return false;
    }

  private:
    // reader interface
    // internal private used only by EpochContextReader<T>
    template <typename T> friend class EpochContextReader;

    /// \brief Reserve a reader slot for this epoch.
    ///
    /// \note Each call increases the reference count for readers. Must be
    ///       matched with a corresponding call to reader_release().
    void reader_acquire() noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_acquire", this, counter_);
      DEBUG_CHECK(phase_ <= Phase::Reading);

      ++num_readers_;
    }

    /// \brief Returns true if a reader tasks can be executed immediately
    bool reader_ready() const noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_ready", this, counter_);
      DEBUG_CHECK(phase_ <= Phase::Reading);

      return phase_ == Phase::Reading;
    }

    /// \brief Register a callback for the transition to reader-ready state.
    /// \param notify Non-throwing callback invoked once the epoch reaches Reading.
    void reader_notify_when_ready(std::function<void()> notify)
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_notify_when_ready", this, counter_, phase_);
      DEBUG_CHECK(phase_ <= Phase::Reading);

      if (phase_ == Phase::Reading)
      {
        lock.unlock();
        notify();
        return;
      }
      reader_ready_waiters_.push_back(std::move(notify));
    }

    void reader_bind(BasicTask&& h)
    {
      std::unique_lock lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_bind", this, counter_, phase_);
      DEBUG_CHECK(phase_ <= Phase::Reading);

      if (phase_ == Phase::Reading)
      {
        DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_bind is scheduling the task immediately", this, counter_);
        std::exception_ptr my_eptr = eptr_;
        lock.unlock();
        if (my_eptr) h.note_upstream_failure(my_eptr);
        BasicTask::reschedule(std::move(h));
      }
      else
      {
        DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_bind is adding the reader task", h.coroutine_handle());
        reader_tasks_.emplace_back(std::move(h));
      }
    }

    /// \brief Returns the exception object.
    std::exception_ptr reader_exception() const noexcept
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_exception", this, counter_);
      // A failure may arrive after the writer released the epoch. Use the atomic flag on
      // successful reads and take the mutex before copying an exception pointer.
      if (!has_exception_.load(std::memory_order_acquire)) return {};
      std::lock_guard lock(mtx_);
      DEBUG_PRECONDITION(phase_ == Phase::Reading);

      return eptr_;
    }

    // bool reader_cancelled() const noexcept
    // {
    //   DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_bind", this, counter_);
    //   DEBUG_PRECONDITION(phase_ == Phase::Reading);
    //
    //   return cancelled_;
    // }
    //
    bool reader_release() noexcept
    {
      std::lock_guard lock(mtx_);
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::reader_release", this, counter_);
      DEBUG_CHECK(phase_ <= Phase::Reading);
      DEBUG_CHECK(num_readers_ >= 1);

      --num_readers_;

      if (phase_ == Phase::Reading && num_readers_ == 0 && next_epoch_ != nullptr)
      {
        phase_ = Phase::Finished;
        next_epoch_->start(eptr_);
      }

      return num_readers_ == 0;
    }

    // Helper functions
    void advance_start_locked(std::unique_lock<std::mutex> lock)
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::advance_start_locked", this, counter_);
      DEBUG_PRECONDITION(phase_ == Phase::Pending);
      phase_ = Phase::Started;

      if (total_writers_ > 0) this->advance_writing_locked(std::move(lock));
    }

    void advance_writing_locked(std::unique_lock<std::mutex> lock) noexcept
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::advance_writing_locked", this, counter_);
      DEBUG_PRECONDITION(phase_ == Phase::Started);
      phase_ = Phase::Writing;

      if (!writer_tasks_.empty())
      {
        auto NextTask = std::move(writer_tasks_.back());
        writer_tasks_.pop_back();
        this->execute_writer_locked(std::move(lock), std::move(NextTask));
        return;
      }

      if (num_writers_ == 0)
        this->advance_reading_locked(std::move(lock));
      else
        this->notify_writers_locked(std::move(lock));
    }

    void advance_reading_locked(std::unique_lock<std::mutex> lock) noexcept
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::advance_reading_locked", this, counter_);
      DEBUG_PRECONDITION(phase_ == Phase::Writing);
      phase_ = Phase::Reading;

      if (num_readers_ > 0)
      {
        this->execute_readers_locked(std::move(lock));
        return;
      }

      if (num_readers_ == 0 && next_epoch_ != nullptr) this->advance_finished_locked(std::move(lock));
    }

    void advance_finished_locked(std::unique_lock<std::mutex> lock) noexcept
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::advance_finished_locked", this, counter_);
      DEBUG_PRECONDITION(phase_ == Phase::Reading && next_epoch_);
      phase_ = Phase::Finished;

      if (next_epoch_)
      {
        next_epoch_->start(eptr_);
      }
    }

    void execute_writer_locked(std::unique_lock<std::mutex> lock, TaskState task)
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::execute_writer_locked", this, counter_);
      DEBUG_CHECK(phase_ == Phase::Writing);
      DEBUG_CHECK(!writer_active_);

      if (eptr_) task.task.note_upstream_failure(eptr_);
      writer_active_ = true;
      lock.unlock();
      BasicTask::reschedule(std::move(task.task));
    }

    void notify_writers_locked(std::unique_lock<std::mutex> lock) noexcept
    {
      DEBUG_CHECK(phase_ == Phase::Writing && !writer_active_);
      // As with reader callbacks, notification can release the last epoch owner.
      // Move callbacks out and do not access this after unlocking.
      std::vector<std::function<void()>> waiters;
      waiters.swap(writer_ready_waiters_);
      lock.unlock();
      for (auto& notify : waiters)
        notify();
    }

    void execute_readers_locked(std::unique_lock<std::mutex> lock)
    {
      DEBUG_TRACE_MODULE(ASYNC, "EpochContext::execute_readers_locked", this, counter_);

      // When we reschedule (or cancel) a task, we need to assume that the coroutine frame may get
      // destroyed at any time, which might result in the last reference to this EpochContext itself
      // disappearing.  This means that we cannot reference *this at all once we start rescheduling
      // tasks.  Hence copy all of the data structures we need into local storage and release the lock.
      std::exception_ptr my_eptr = eptr_;
      std::vector<TaskState> my_reader_tasks;
      std::swap(reader_tasks_, my_reader_tasks);
      std::vector<std::function<void()>> my_ready_waiters;
      std::swap(reader_ready_waiters_, my_ready_waiters);
      lock.unlock();

      for (auto& notify : my_ready_waiters)
      {
        notify();
      }

      for (auto&& task : my_reader_tasks)
      {
        if (my_eptr) task.task.note_upstream_failure(my_eptr);
        BasicTask::reschedule(std::move(task.task));
      }
    }

    friend class EpochQueue;
    friend class ReverseEpochQueue;

    /// \brief Construct a complete epoch, then publish it to the task registry.
    static std::shared_ptr<EpochContext> registered(ConstructionKey key, int counter,
                                                    std::shared_ptr<EpochContext> next, NodeInfo const* node)
    {
      auto epoch = std::make_shared<EpochContext>(key, counter, std::move(next), node);
      TaskRegistry::register_epoch_context(epoch);
      return epoch;
    }

    // The mutex protects the epoch's mutable state except for the atomic exception flag.
    mutable std::mutex mtx_;

    // Exception pointer - if this is set, then any attempt to get a buffer throws the exception.
    // This is also propogated to future epochs
    std::exception_ptr eptr_{nullptr};
    std::atomic<bool> has_exception_{false};

    // Epoch counter. This is mainly for debugging
    int counter_{0};

    // Pointer to the following epoch
    std::shared_ptr<EpochContext> next_epoch_;

    Phase phase_{Phase::Pending};

    // Writer interface
    int total_writers_{0};
    int num_writers_{0}; ///< Outstanding writer handles, including waiting writers; prevents Reading until zero.
    std::vector<TaskState> writer_tasks_;
    std::vector<std::function<void()>> writer_ready_waiters_;
    bool writer_active_{false};
    bool writer_sink_retired_{false};

    // Reader interface
    int num_readers_{0};
    std::vector<TaskState> reader_tasks_;
    std::vector<std::function<void()>> reader_ready_waiters_;

#if UNI20_DEBUG_DAG
    NodeInfo const* node_{nullptr};
#endif

    // NOTE: we should be able to use atomic operations for most data.
    // Data that is only written once in some phase, and read only in a later phase,
    // do not need any protection at all because it is sequenced by the phase change.
    // std::atomic<Phase> phase_{Phase::Pending};
    // std::atomic<int> num_writers_{0};
    // std::atomic<int> num_readers_{0};
    // std::shared_ptr<EpochContext> next_epoch_;  // shared_ptr for lifetime management
    // std::atomic<EpochContext*> next_epoch_ptr_; // copy of next_epoch_ in an atomic pointer
    //
    // bool inherit_error_state{true};       // written only before phase_ = Reading
    // bool cancelled_{false};               // written only before phase_ = Reading
    // std::exception_ptr eptr_{nullptr};    // written only before phase_ = Reading
    // BasicTask writer_tasks_;               // written only before phase_ = Writing
    // std::vector<BasicTask> reader_tasks_; // protected by mutex
    // std::mutex reader_tasks_mtx_;         // protects reader_tasks_
    //
    // starting next_epoch_ is gated on phase_ transitioning to Finished.
    // This is a competition between set_next_epoch() and release_writer().
    //
    // void set_next_epoch(std::shared_ptr<EpochContext> next) {
    //     DEBUG_TRACE_MODULE(ASYNC, "EpochContext::set_next_epoch", this, next.get(), counter_);
    //
    //     DEBUG_CHECK(!next_epoch_); // not set before
    //     DEBUG_CHECK(phase_.load(std::memory_order_relaxed) <= Phase::Reading);
    //
    //     // Establish ownership first
    //     next->counter_ = counter_ + 1;
    //     next_epoch_ = std::move(next);
    //
    //     // Publish raw pointer with release semantics
    //     next_epoch_ptr_.store(next_epoch_.get(), std::memory_order_release);
    //
    //     // If readers are already done, start the next epoch now
    //     if (num_readers_ == 0) {
    //         Phase expected = Phase::Reading;
    //         if (phase_.compare_exchange_strong(expected, Phase::Finished, std::memory_order_acq_rel)) {
    //             auto* next_ptr = next_epoch_ptr_.load(std::memory_order_acquire);
    //             if (next_ptr)
    //                 next_ptr->start(eptr_, cancelled_);
    //         }
    //     }
    // }
    //
    // void reader_release() noexcept
    // {
    //   int readers = --num_readers_;
    //
    //   if (readers == 0)
    //   {
    //     auto* next_ptr = next_epoch_ptr_.load(std::memory_order_acquire);
    //     if (next_ptr && phase_.load(std::memory_order_relaxed) == Phase::Reading)
    //     {
    //       Phase expected = Phase::Reading;
    //       if (phase_.compare_exchange_strong(expected, Phase::Finished, std::memory_order_acq_rel))
    //       {
    //         next_ptr->start(eptr_, cancelled_);
    //       }
    //     }
    //   }
    // }
};

inline void propagate_unhandled_buffer_exception(EpochContext* epoch, std::exception_ptr eptr,
                                                 bool requires_writer) noexcept
{
  if (!epoch || !eptr) return;
  epoch->writer_set_exception(std::move(eptr), requires_writer);
}

constexpr std::string_view format_as(uni20::async::EpochContext::Phase p)
{
  using Phase = uni20::async::EpochContext::Phase;
  switch (p)
  {
    case Phase::Pending:
      return "Pending";
    case Phase::Started:
      return "Started";
    case Phase::Writing:
      return "Writing";
    case Phase::Reading:
      return "Reading";
    case Phase::Finished:
      return "Finished";
  }
  return "Unknown";
}

/// \brief RAII handle representing the writer of a value in an EpochContext.
///
/// On construction, this marks the epoch as having a writer. When the buffer
/// is set and the writer releases the value, waiting readers may resume.
///
/// `EpochContextWriter` does not represent a coroutine or suspendable operation.
/// It is a scoped object used to enforce single-writer discipline and ensure
/// writer→readers sequencing.
///
/// \note Writer must eventually call `.release()` to trigger reader advancement.
///
/// \see EpochContext, EpochContextReader

template <typename T> class EpochContextReader {
  public:
    /// \brief Default-constructed inactive reader (no effect).
    EpochContextReader() = delete;

    /// \brief Copy constructor retaining the reader reference count.
    EpochContextReader(EpochContextReader const& other) : storage_(other.storage_), epoch_(other.epoch_)
    {
      epoch_->reader_acquire();
    }

    /// \brief Copy assignment retaining the reader reference count.
    /// \param other Reader being copied from.
    /// \return Reference to *this after copy.
    EpochContextReader& operator=(EpochContextReader const& other)
    {
      if (this != &other)
      {
        if (other.epoch_) other.epoch_->reader_acquire();
        this->release();
        storage_ = other.storage_;
        epoch_ = other.epoch_;
      }
      return *this;
    }

    /// \brief Construct a new reader handle for a given parent and epoch.
    /// \param value Shared pointer to the stored value.
    /// \param epoch Pointer to the epoch being tracked.
    EpochContextReader(shared_storage<T> storage, std::shared_ptr<EpochContext> epoch) noexcept
        : storage_(std::move(storage)), epoch_(std::move(epoch))
    {
      epoch_->reader_acquire();
    }

    /// \brief Move constructor. Transfers ownership and nulls the source.
    /// \param other Reader being moved from.
    EpochContextReader(EpochContextReader&& other) noexcept
        : storage_(std::move(other.storage_)), epoch_(std::move(other.epoch_))
    {}

    /// \brief Move assignment. Releases prior ownership and transfers.
    /// \param other Reader being moved from.
    /// \return Reference to *this after transfer.
    EpochContextReader& operator=(EpochContextReader&& other) noexcept
    {
      if (this != &other)
      {
        this->release();
        storage_ = std::move(other.storage_);
        epoch_ = std::move(other.epoch_);
      }
      return *this;
    }

    /// \brief Destructor. Signals epoch reader completion if still active.
    ~EpochContextReader() { this->release(); }

#if UNI20_DEBUG_DAG
    /// \brief Get the debug node pointer of the object
    NodeInfo const* node() const { return epoch_ ? epoch_->node() : nullptr; }
#endif

    /// \brief Suspend a coroutine task as a reader of this epoch.
    /// \param t The coroutine task to register.
    void suspend(BasicTask&& t)
    {
      TRACE_MODULE(ASYNC, "EpochContextReader::suspend", this, t.coroutine_handle(), epoch_.get(), epoch_->counter_);
      epoch_->reader_bind(std::move(t));
    }

    /// \brief Check whether the reader is ready to resume.
    /// \return True if all prerequisites for this epoch are satisfied.
    [[nodiscard]] bool ready() const noexcept { return epoch_->reader_ready(); }

    /// \brief Register a callback for this reader becoming ready.
    /// \param notify Non-throwing callback invoked when the epoch reaches Reading.
    void notify_when_ready(std::function<void()> notify) const { epoch_->reader_notify_when_ready(std::move(notify)); }

    /// \brief Access the stored value inside the parent Async<T>.
    /// \return Reference to the T value.
    /// \pre The value must be ready. Should only be called after await_ready() returns true.
    /// \throws buffer_read_uninitialized if no value was constructed for this epoch.
    [[nodiscard]] T const& data() const
    {
      DEBUG_PRECONDITION(epoch_->reader_ready());
      DEBUG_TRACE_MODULE(ASYNC, "EpochContextReader::data", epoch_.get(), epoch_->counter_);
      if (auto e = epoch_->reader_exception(); e) std::rethrow_exception(e);
      auto* ptr = storage_.get();
      if (!ptr)
      {
#if UNI20_DEBUG_ASYNC_TASKS
        constexpr char const* reason = "EpochContextReader::data access on uninitialized storage";
        auto const mode = TaskRegistry::dump_mode();
        if (mode != TaskRegistry::DumpMode::None)
        {
          auto const epoch_counter = epoch_ ? epoch_->counter_ : -1;
          TRACE_STACK(reason, this, epoch_.get(), epoch_counter);
          if (mode == TaskRegistry::DumpMode::Full)
            TaskRegistry::dump();
          else
            TaskRegistry::dump_epoch_context(epoch_.get(), reason);
        }
#endif
        throw buffer_read_uninitialized{};
      }
      return *ptr;
    }

    // \brief Optionally retrieves the value stored in this buffer, if available.
    ///
    /// \return A pointer to the value, if it is written, otherwise returns nullptr.
    /// \throws Any exception stored in the writer, if the buffer is in an exception state.
    /// \pre The buffer must be ready for reading (i.e., the write gate is closed).
    [[nodiscard]] T const* data_maybe() const
    {
      DEBUG_PRECONDITION(epoch_->reader_ready());
      if (auto e = epoch_->reader_exception(); e) std::rethrow_exception(e);
      return storage_.get();
    }

    /// \brief Optionally retrieves the value stored in this buffer, if available.
    ///
    /// \return A copy of the value if it was written; `std::nullopt` if the buffer was cancelled.
    /// \throws Any exception stored in the writer, if the write failed exceptionally.
    /// \pre The buffer must be ready for reading (i.e., the write gate is closed).
    /// \post If a value is returned, it is a full copy and independent of the internal buffer.
    [[nodiscard]] std::optional<T> data_option() const
    {
      DEBUG_PRECONDITION(epoch_->reader_ready());
      if (auto e = epoch_->reader_exception(); e) std::rethrow_exception(e);
      auto* ptr = storage_.get();
      if (!ptr) return std::nullopt;
      return *ptr;
    }

    /// \brief Release the reader.
    void release() noexcept
    {
      if (epoch_)
      {
        epoch_->reader_release();
        epoch_.reset();
      }
    }

    /// \brief Wait for the epoch to become available on the global scheduler.
    void wait() const;

    /// \brief Wait for the epoch to become available on the provided scheduler.
    /// \param sched Scheduler used to drive readiness.
    void wait(IAsyncScheduler& sched) const;

    /// \brief Wait for the epoch to become available on the global scheduler and return a reference to the value.
    [[nodiscard]] T const& get_wait() const;

    /// \brief Wait for the epoch to become available on the provided scheduler and return a reference to the value.
    /// \param sched Scheduler used to drive readiness.
    [[nodiscard]] T const& get_wait(IAsyncScheduler& sched) const;

    [[nodiscard]] std::shared_ptr<EpochContext> epoch_context_shared() const noexcept { return epoch_; }

  private:
    shared_storage<T> storage_;
    std::shared_ptr<EpochContext> epoch_{}; ///< Epoch currently tracked.
};

/// \brief RAII-scoped representation of a writer’s participation in an epoch.
///
/// Constructed by EpochQueue and passed into a WriteBuffer<T>, this class manages
/// the binding and release of a writer coroutine to a single EpochContext. It
/// ensures that the write gate is completed exactly once, either manually via
/// release() or automatically on destruction.
///
template <typename T> class EpochContextWriter {
  public:
    EpochContextWriter() = delete;

    /// \brief Construct an active writer.
    /// \param value Shared pointer to the stored value.
    /// \param epoch Epoch tracked by this writer.
    EpochContextWriter(shared_storage<T> storage, std::shared_ptr<EpochContext> epoch) noexcept
        : storage_(std::move(storage)), epoch_(std::move(epoch))
    {
      TRACE_MODULE(ASYNC, "EpochContextWriter Constructor", this, epoch_.get());
      epoch_->writer_acquire();
    }

    /// \brief Copy constructor acquiring a writer reference for diagnostics.
    // EpochContextWriter(EpochContextWriter const& other) : storage_(other.storage_), epoch_(other.epoch_)
    // {
    //   epoch_->writer_acquire_duplicate(static_cast<void const*>(this));
    // }

    explicit operator bool() const noexcept { return epoch_ != nullptr; }

    EpochContextWriter& operator=(EpochContextWriter const&) = delete;

    /// \brief Move constructor transferring the writer handle.
    /// \param other Writer being moved from.
    EpochContextWriter(EpochContextWriter&& other) noexcept
        : storage_(std::move(other.storage_)), epoch_(std::move(other.epoch_)), acquired_(std::move(other.acquired_)),
          inherited_failure_checked_(other.inherited_failure_checked_.load(std::memory_order_relaxed))
    {
      other.epoch_.reset();
    }

    /// \brief Move assignment transferring the writer handle.
    /// \param other Writer being moved from.
    /// \return Reference to *this after transfer.
    EpochContextWriter& operator=(EpochContextWriter&& other) noexcept
    {
      if (this != &other)
      {
        this->release();
        storage_ = std::move(other.storage_);
        epoch_ = std::move(other.epoch_);
        acquired_ = other.acquired_;
        inherited_failure_checked_.store(other.inherited_failure_checked_.load(std::memory_order_relaxed),
                                         std::memory_order_relaxed);
        uncaught_at_take_ = std::uncaught_exceptions();
        other.epoch_.reset();
      }
      return *this;
    }

    /// \brief Release the writer on destruction.
    /// \details A holder destroyed normally has finished writing, so it ends exception delivery to
    ///          the epoch, as `release()` does. A later exception escaping the coroutine then
    ///          leaves the published value alone. A holder destroyed by an exception keeps
    ///          delivery open: it publishes before the promise reaches `unhandled_exception()`,
    ///          and the failure still reaches readers that hold the epoch (#163). A failed
    ///          coroutine destroys its frame while rethrowing its exception, so a holder among its
    ///          parameters also counts as destroyed by the exception. The two cases
    ///          are told apart by `std::uncaught_exceptions()` against its value when this object
    ///          took the writer. A coroutine step resumed during an unrelated exception can
    ///          misclassify, which affects only that best-effort delivery.
    ~EpochContextWriter()
    {
      if (epoch_) this->release(std::uncaught_exceptions() <= uncaught_at_take_);
    }

#if UNI20_DEBUG_DAG
    /// \brief Get the debug node pointer of the object
    NodeInfo const* node() const { return epoch_ ? epoch_->node() : nullptr; }
#endif

    /// \brief Check whether the writer may proceed immediately.
    /// \note If true, then the writer is now active
    bool ready() const noexcept
    {
      if (acquired_) return true;
      acquired_ = epoch_->writer_try_make_active();
      return acquired_;
    }

    /// \brief Suspend the writer task and submit to the epoch context
    /// \param t The coroutine to bind and schedule.
    void suspend(BasicTask&& t)
    {
      DEBUG_CHECK(!acquired_);
      epoch_->writer_bind(std::move(t));
    }

    void resume() const noexcept { acquired_ = true; }

    /// \brief Access the stored data while holding the writer gate.
    /// \return Mutable reference to the stored value.
    /// \throws buffer_write_uninitialized if storage is not yet constructed.
    T& data() const
    {
      auto* ptr = storage_.get();
      if (!ptr) [[unlikely]]
        this->throw_uninitialized_data();
      return *ptr;
    }

    /// \brief Report access to storage that holds no value. Kept out of line so `data()` inlines.
    [[noreturn, gnu::cold, gnu::noinline]] void throw_uninitialized_data() const
    {
#if UNI20_DEBUG_ASYNC_TASKS
      constexpr char const* reason = "EpochContextWriter::data access on uninitialized storage";
      auto const mode = TaskRegistry::dump_mode();
      if (mode != TaskRegistry::DumpMode::None)
      {
        auto const epoch_counter = epoch_ ? epoch_->counter_ : -1;
        TRACE_STACK(reason, this, epoch_.get(), epoch_counter);
        if (mode == TaskRegistry::DumpMode::Full)
          TaskRegistry::dump();
        else
          TaskRegistry::dump_epoch_context(epoch_.get(), reason);
      }
#endif
      throw buffer_write_uninitialized{};
    }

    template <typename... Args>
      requires std::constructible_from<T, Args...>
    T& emplace(Args&&... args)
    {
      try
      {
        return storage_.emplace(std::forward<Args>(args)...);
      }
      catch (...)
      {
#if UNI20_DEBUG_ASYNC_TASKS
        constexpr char const* reason = "EpochContextWriter::emplace failed while constructing storage";
        auto const mode = TaskRegistry::dump_mode();
        if (mode != TaskRegistry::DumpMode::None)
        {
          auto const epoch_counter = epoch_ ? epoch_->counter_ : -1;
          TRACE_STACK(reason, this, epoch_.get(), epoch_counter);
          if (mode == TaskRegistry::DumpMode::Full)
            TaskRegistry::dump();
          else
            TaskRegistry::dump_epoch_context(epoch_.get(), reason);
        }
#endif
        throw;
      }
    }

    /// \brief Rethrow a failure that the epoch inherited from a failed producer.
    void rethrow_producer_failure() const
    {
      if (auto failure = epoch_->writer_exception()) std::rethrow_exception(failure);
    }

    /// \brief Rethrow a failure that the epoch inherited, before an in-place update.
    /// \details The epoch inherits a failure before its writer becomes active, so a check that
    ///          finds none is remembered and later updates skip it. `take()` checks every time.
    void check_inherited_failure() const
    {
      if (inherited_failure_checked_.load(std::memory_order_relaxed)) [[likely]]
        return;
      // A released handle has no epoch; data() then reports the missing value as before.
      if (!epoch_) return;
      this->rethrow_producer_failure();
      inherited_failure_checked_.store(true, std::memory_order_relaxed);
    }

    /// \brief Access the stored value for an in-place update.
    /// \details Rethrows a failure that the epoch inherited from a failed producer, as `take()`
    ///          does, so an update never builds on a failed value (#166). Overwrites use `data()`.
    /// \return Reference to the stored value.
    T& existing_value() const
    {
      this->check_inherited_failure();
      return this->data();
    }

    /// \brief Consume the current value under the writer gate, propagating a failed producer.
    T take()
    {
      this->rethrow_producer_failure();
      if (!storage_.constructed()) throw buffer_write_uninitialized{};
      return storage_.take();
    }

    shared_storage<T>& storage() { return storage_; }

    void set_exception(std::exception_ptr e) const noexcept { epoch_->writer_set_exception(e); }

    std::shared_ptr<EpochContext> epoch_context_shared() const noexcept { return epoch_; }

    /// \brief Report whether the associated value is currently initialized.
    /// \return true if the epoch reports initialized storage.
    bool value_is_initialized() const noexcept { return storage_.constructed(); }

    /// \brief Finalize this write gate, if not already done.
    void release() noexcept { this->release(true); }

    /// \brief Wait for the epoch to become available and move from the current value.
    T&& move_from_wait();

  private:
    void release(bool retire_sink) noexcept
    {
      if (epoch_)
      {
        if (acquired_)
          epoch_->writer_release_active(retire_sink);
        else
          epoch_->writer_cancel(retire_sink); // releasing without ever
        epoch_.reset();
        storage_.reset();
      }
    }

    mutable shared_storage<T> storage_;
    std::shared_ptr<EpochContext> epoch_;
    mutable bool acquired_{false};
    /// \brief Set once an in-place update has found no inherited failure.
    /// \details Batch items may update disjoint parts of one value through one write proxy, so
    ///          their first accesses can check concurrently. Each finds the same answer and may
    ///          store `true`, so relaxed operations are enough.
    mutable std::atomic<bool> inherited_failure_checked_{false};
    /// \brief `std::uncaught_exceptions()` when this object took the writer.
    int uncaught_at_take_{std::uncaught_exceptions()};
};

} // namespace uni20::async
