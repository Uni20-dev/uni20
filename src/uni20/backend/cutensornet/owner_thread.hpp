#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace uni20::cutensornet::detail
{

/// Construct, use and destroy a provider context on one dedicated host thread.
/// Each queue entry borrows a blocking caller's stack until the worker signals completion.
template <class Context> class OwnerThread {
  public:
    template <class... Args> explicit OwnerThread(Args&&... args)
    {
      std::promise<void> started;
      auto ready = started.get_future();
      thread_ = std::jthread([this, startup = std::move(started), &args...]() mutable {
        try
        {
          Context context(std::forward<Args>(args)...);
          active_ = this;
          context_ = &context;
          startup.set_value();
          this->serve(context);
          active_ = nullptr;
        }
        catch (...)
        {
          startup.set_exception(std::current_exception());
        }
      });
      ready.get();
    }

    ~OwnerThread() { this->close(); } // thread_ joins before queue state is destroyed.

    template <class F> auto invoke(F&& function) -> std::invoke_result_t<F, Context&>
    {
      using Result = std::invoke_result_t<F, Context&>;
      static_assert(!std::is_reference_v<Result>, "return an owned result from a provider hand-off");
      if (active_ == this) return std::invoke(std::forward<F>(function), *context_);

      if constexpr (std::is_void_v<Result>)
      {
        this->handoff([&](Context& context) { std::invoke(std::forward<F>(function), context); });
      }
      else
      {
        std::optional<Result> result;
        this->handoff([&](Context& context) { result.emplace(std::invoke(std::forward<F>(function), context)); });
        return std::move(*result);
      }
    }

    /// Stop admitting external calls. Previously admitted calls and their nested calls drain.
    void close()
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
      available_.notify_one();
    }

    [[nodiscard]] std::size_t queued_calls() const
    {
      std::lock_guard lock(mutex_);
      return queue_.size();
    }

  private:
    struct Call
    {
        std::function<void(Context&)> function;
        std::condition_variable completed{};
        std::exception_ptr error{};
        bool done = false;
    };

    void handoff(std::function<void(Context&)> function)
    {
      Call call{std::move(function)};
      std::unique_lock lock(mutex_);
      if (closed_) throw std::logic_error("cuTensorNet owner is closed");
      queue_.push_back(&call);
      available_.notify_one();
      call.completed.wait(lock, [&] { return call.done; });
      if (call.error) std::rethrow_exception(call.error);
    }

    void serve(Context& context) noexcept
    {
      std::unique_lock lock(mutex_);
      for (;;)
      {
        available_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) return;
        auto* call = queue_.front();
        queue_.pop_front();
        lock.unlock();
        try
        {
          call->function(context);
        }
        catch (...)
        {
          call->error = std::current_exception();
        }
        lock.lock();
        call->done = true;
        call->completed.notify_one();
      }
    }

    inline static thread_local OwnerThread* active_ = nullptr;
    Context* context_ = nullptr; // accessed exclusively by the owner thread
    mutable std::mutex mutex_;
    std::condition_variable available_;
    std::deque<Call*> queue_;
    bool closed_ = false;
    std::jthread thread_;
};
} // namespace uni20::cutensornet::detail
