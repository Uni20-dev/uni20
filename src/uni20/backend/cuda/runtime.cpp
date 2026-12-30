#include <uni20/backend/cuda/runtime.hpp>

#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/common/display.hpp>
#include <uni20/common/trace.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace uni20::cuda
{

namespace
{

std::atomic<Runtime*> active_runtime = nullptr;

// The event handle and State address can both be recycled. Assign a one-shot
// identity instead. Zero disables reuse if the identity space is exhausted.
using Ticket = std::uint64_t;
Ticket next_ticket() noexcept
{
  static std::atomic<Ticket> next{1};
  auto id = next.load(std::memory_order_relaxed);
  while (id && !next.compare_exchange_weak(id, id + 1, std::memory_order_relaxed))
  {}
  return id;
}

// Copies of one Stream can submit concurrently. Racing misses may enqueue
// extra waits. Only publish a hit after successful submission to this stream.
class RecentWaits {
  public:
    bool contains(Ticket id) const noexcept
    {
      if (!id) return false;
      for (auto const& entry : entries_)
        if (entry.load(std::memory_order_acquire) == id) return true;
      return false;
    }

    void remember(Ticket id) noexcept
    {
      std::size_t i = 0;
      if constexpr (capacity > 1) i = cursor_.fetch_add(1, std::memory_order_relaxed) % capacity;
      entries_[i].store(id, std::memory_order_release);
    }

  private:
    static constexpr std::size_t capacity = 4;
    std::array<std::atomic<Ticket>, capacity> entries_{};
    std::atomic<std::size_t> cursor_ = 0;
};

using detail::check_cleanup;

std::size_t configured_bytes(std::optional<std::size_t> setting, char const* name, std::size_t fallback)
{
  if (setting) return *setting;
  char const* value = std::getenv(name);
  if (!value) return fallback;

  auto const end = value + std::strlen(value);
  std::size_t bytes{};
  auto const [ptr, ec] = std::from_chars(value, end, bytes);
  if (ec != std::errc{} || ptr != end)
    throw std::invalid_argument(std::string(name) + " must be a nonnegative decimal byte count");
  return bytes;
}

unsigned long long per_thread_stream_id(int device)
{
  ScopedDevice guard(device);
  unsigned long long id{};
  check(cudaStreamGetId(cudaStreamPerThread, &id), "cudaStreamGetId", device);
  return id;
}

class CleanupDeviceGuard {
  public:
    explicit CleanupDeviceGuard(int device) noexcept : device_(device)
    {
      check_cleanup(cudaGetDevice(&previous_device_), "cudaGetDevice", device_);
      if (previous_device_ != device_)
      {
        check_cleanup(cudaSetDevice(device_), "cudaSetDevice", device_);
        restore_ = true;
      }
    }

    CleanupDeviceGuard(CleanupDeviceGuard const&) = delete;
    CleanupDeviceGuard& operator=(CleanupDeviceGuard const&) = delete;

    ~CleanupDeviceGuard()
    {
      if (restore_ && !detail::fatal_error_latched(device_) && !detail::fatal_error_latched(previous_device_))
      {
        check_cleanup(cudaSetDevice(previous_device_), "cudaSetDevice restore", previous_device_);
      }
    }

  private:
    int device_;
    int previous_device_ = -1;
    bool restore_ = false;
};

} // namespace

ScopedDevice::ScopedDevice(int device) : device_(device), previous_device_(-1), restore_(false)
{
  CHECK(device_ >= 0, device_);
  check(cudaGetDevice(&previous_device_), "cudaGetDevice", device_);
  if (previous_device_ != device_)
  {
    check(cudaSetDevice(device_), "cudaSetDevice", device_);
    restore_ = true;
  }
}

ScopedDevice::~ScopedDevice()
{
  if (restore_ && !detail::fatal_error_latched(device_) && !detail::fatal_error_latched(previous_device_))
  {
    check_cleanup(cudaSetDevice(previous_device_), "cudaSetDevice restore", previous_device_);
  }
}

// Only idle handles occupy slots. An outstanding token retains the pool independently
// of the submitting resources. Neither acquiring nor recycling queries GPU readiness.
class detail::CompletionEventPool {
  public:
    CompletionEventPool(int device, std::size_t max_idle) : device_(device), idle_(max_idle) {}

    [[nodiscard]] cudaEvent_t acquire()
    {
      {
        std::unique_lock lock(mutex_, std::try_to_lock);
        if (lock && idle_count_ != 0) return idle_[--idle_count_];
      }
      return create(device_);
    }

    static cudaEvent_t create(int device)
    {
      ScopedDevice guard(device);
      cudaEvent_t event{};
      check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreateWithFlags", device);
      return event;
    }

    void release(cudaEvent_t event) noexcept
    {
      {
        std::lock_guard lock(mutex_);
        if (idle_count_ < idle_.size())
        {
          idle_[idle_count_++] = event;
          return;
        }
      }
      // Destruction is legal on the releasing thread, even when another device is current.
      check_cleanup(cudaEventDestroy(event), "cudaEventDestroy", device_);
    }

    [[nodiscard]] std::size_t idle_count() const noexcept
    {
      std::lock_guard lock(mutex_);
      return idle_count_;
    }

    ~CompletionEventPool()
    {
      if (fatal_error_latched(device_)) return;
      for (std::size_t i = 0; i < idle_count_; ++i)
        check_cleanup(cudaEventDestroy(idle_[i]), "cudaEventDestroy", device_);
    }

  private:
    int device_;
    mutable std::mutex mutex_;
    std::vector<cudaEvent_t> idle_;
    std::size_t idle_count_ = 0;
};

class Completion::State {
  public:
    State(int device, std::shared_ptr<detail::CompletionEventPool> pool)
        : device_(device), pool_(std::move(pool)),
          event_(pool_ ? pool_->acquire() : detail::CompletionEventPool::create(device))
    {}

    State(State const&) = delete;
    State& operator=(State const&) = delete;

    ~State()
    {
      if (detail::fatal_error_latched(device_)) return;
      if (pool_)
        pool_->release(event_);
      else
        check_cleanup(cudaEventDestroy(event_), "cudaEventDestroy", device_);
    }

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] cudaEvent_t native_handle() const noexcept { return event_; }
    Ticket ticket() const noexcept { return ticket_; }
    Ticket producer() const noexcept { return producer_; }
    void set_producer(Ticket id) noexcept { producer_ = id; }

    void record(cudaStream_t stream)
    {
      ScopedDevice guard(device_);
      auto const status = cudaEventRecord(event_, stream);
      if (status != cudaSuccess)
      {
        // The failed recording was never published. Destroy its handle on unwind.
        pool_.reset();
        check(status, "cudaEventRecord", device_);
      }
    }

    [[nodiscard]] bool ready() const
    {
      ScopedDevice guard(device_);
      cudaError_t const status = cudaEventQuery(event_);
      if (status == cudaErrorNotReady)
      {
        return false;
      }
      check(status, "cudaEventQuery", device_);
      return true;
    }

    void synchronize() const
    {
      ScopedDevice guard(device_);
      check(cudaEventSynchronize(event_), "cudaEventSynchronize", device_);
    }

  private:
    int device_;
    std::shared_ptr<detail::CompletionEventPool> pool_;
    cudaEvent_t event_;
    Ticket const ticket_ = next_ticket();
    Ticket producer_ = 0;
};

namespace detail
{

// Device-local stream that orders allocation release after buffer accesses.
class AllocationReclaimer {
  public:
    AllocationReclaimer(int device, unsigned int stream_flags) : device_(device)
    {
      ScopedDevice guard(device_);
      check(cudaStreamCreateWithFlags(&stream_, stream_flags), "cudaStreamCreateWithFlags allocation reclaimer",
            device_);
    }

    AllocationReclaimer(AllocationReclaimer const&) = delete;
    AllocationReclaimer& operator=(AllocationReclaimer const&) = delete;

    ~AllocationReclaimer()
    {
      if (detail::fatal_error_latched(device_)) return;
      CleanupDeviceGuard guard(device_);
      check_cleanup(cudaStreamSynchronize(stream_), "cudaStreamSynchronize allocation reclaimer", device_);
      check_cleanup(cudaStreamDestroy(stream_), "cudaStreamDestroy allocation reclaimer", device_);
    }

    void defer_after(std::span<Completion const> completions) noexcept
    {
      if (detail::fatal_error_latched(device_)) return;
      std::lock_guard lock(mutex_);
      std::optional<CleanupDeviceGuard> guard;
      for (Completion const& completion : completions)
      {
        if (!completion || waits_.contains(completion.state_->ticket())) continue;
        if (!guard) guard.emplace(device_);
        check_cleanup(cudaStreamWaitEvent(stream_, completion.state_->native_handle()),
                      "cudaStreamWaitEvent allocation reclaimer", device_);
        waits_.remember(completion.state_->ticket());
      }
    }

    void release_async(void* allocation) noexcept
    {
      if (detail::fatal_error_latched(device_)) return;
      CHECK(allocation != nullptr);
      std::lock_guard lock(mutex_);
      CleanupDeviceGuard guard(device_);
      check_cleanup(cudaFreeAsync(allocation, stream_), "cudaFreeAsync allocation reclaimer", device_);
    }

    void synchronize() noexcept
    {
      if (detail::fatal_error_latched(device_)) return;
      std::lock_guard lock(mutex_);
      CleanupDeviceGuard guard(device_);
      check_cleanup(cudaStreamSynchronize(stream_), "cudaStreamSynchronize allocation reclaimer", device_);
    }

  private:
    int device_;
    cudaStream_t stream_ = nullptr;
    std::mutex mutex_;
    RecentWaits waits_;
};

} // namespace detail

namespace
{

class StreamResource {
  public:
    StreamResource(int device, unsigned int flags) : device_(device)
    {
      ScopedDevice guard(device_);
      check(cudaStreamCreateWithFlags(&stream_, flags), "cudaStreamCreateWithFlags", device_);
    }

    StreamResource(StreamResource const&) = delete;
    StreamResource& operator=(StreamResource const&) = delete;
    StreamResource(StreamResource&& other) noexcept
        : device_(other.device_), stream_(other.stream_), history_(std::move(other.history_))
    {
      other.device_ = -1;
      other.stream_ = nullptr;
    }

    StreamResource& operator=(StreamResource&& other) noexcept
    {
      if (this != &other)
      {
        this->reset();
        device_ = other.device_;
        stream_ = other.stream_;
        history_ = std::move(other.history_);
        other.device_ = -1;
        other.stream_ = nullptr;
      }
      return *this;
    }

    ~StreamResource() { this->reset(); }

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] cudaStream_t native_handle() const noexcept { return stream_; }
    Ticket identity() const noexcept { return history_->identity; }
    RecentWaits& waits() noexcept { return history_->waits; }

    void synchronize() const
    {
      CHECK(stream_ != nullptr);
      ScopedDevice guard(device_);
      check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize", device_);
    }

  private:
    // History follows the native stream across lease returns and moves.
    struct History
    {
        Ticket identity = next_ticket();
        RecentWaits waits;
    };
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    std::unique_ptr<History> history_ = std::make_unique<History>();

    void reset() noexcept
    {
      if (stream_ == nullptr || detail::fatal_error_latched(device_))
      {
        return;
      }
      CleanupDeviceGuard guard(device_);
      check_cleanup(cudaStreamDestroy(stream_), "cudaStreamDestroy", device_);
      device_ = -1;
      stream_ = nullptr;
    }
};

} // namespace

class Stream::State {
  public:
    State(StreamPool::Impl& pool, std::size_t slot) noexcept : pool_(&pool), slot_(slot) {}
    State(State const&) = delete;
    State& operator=(State const&) = delete;
    ~State();

    [[nodiscard]] int device() const noexcept;
    [[nodiscard]] cudaStream_t native_handle() const noexcept;
    void synchronize() const;
    [[nodiscard]] PreparedCompletion prepare_completion() const;
    void wait_on(Completion const& completion) const;
    void return_at_once_if_drained() noexcept;

  private:
    StreamPool::Impl* pool_;
    std::size_t slot_;
    bool drained_ = false;
};

Stream::Stream(std::shared_ptr<State> state) noexcept : state_(std::move(state)) {}

int Stream::device() const noexcept
{
  CHECK(state_ != nullptr);
  return state_->device();
}

cudaStream_t Stream::native_handle() const noexcept
{
  CHECK(state_ != nullptr);
  return state_->native_handle();
}

void Stream::synchronize() const
{
  CHECK(state_ != nullptr);
  state_->synchronize();
}

PreparedCompletion Stream::prepare_completion() const
{
  CHECK(state_ != nullptr);
  return state_->prepare_completion();
}

Completion Stream::record_completion() const { return this->prepare_completion().record(); }

void Stream::wait_on(Completion const& completion) const
{
  CHECK(state_ != nullptr);
  state_->wait_on(completion);
}

Completion::Completion(std::shared_ptr<State> state) : state_(std::move(state)) {}

Completion Completion::record(int device, cudaStream_t stream)
{
  auto state = std::make_shared<State>(device, nullptr);
  state->record(stream);
  return Completion(std::move(state));
}

PreparedCompletion PreparedCompletion::for_native_stream(int device, cudaStream_t stream)
{
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
  if (stream == nullptr) stream = cudaStreamPerThread;
#endif
  return PreparedCompletion(device, stream, nullptr);
}

PreparedCompletion::PreparedCompletion(int device, cudaStream_t stream,
                                       std::shared_ptr<detail::CompletionEventPool> pool)
    : stream_(stream), per_thread_stream_id_(stream == cudaStreamPerThread ? per_thread_stream_id(device) : 0),
      state_(std::make_shared<Completion::State>(device, std::move(pool)))
{}

Completion PreparedCompletion::record() &&
{
  CHECK(state_ != nullptr);
  auto state = std::move(state_);
  if (stream_ == cudaStreamPerThread && per_thread_stream_id(state->device()) != per_thread_stream_id_)
    throw std::logic_error(
        "a CUDA per-thread default stream reservation must be recorded on its originating host thread");
  state->record(stream_);
  return Completion(std::move(state));
}

int Completion::device() const noexcept { return state_ == nullptr ? -1 : state_->device(); }

bool Completion::ready() const
{
  CHECK(state_ != nullptr);
  return state_->ready();
}

void Completion::synchronize() const
{
  CHECK(state_ != nullptr);
  state_->synchronize();
}

class StreamPool::Impl {
  public:
    enum class SlotState
    {
      idle,
      leased,
      pending
    };

    struct Slot
    {
        explicit Slot(int device, unsigned int flags) : stream(device, flags) {}

        StreamResource stream;
        SlotState state = SlotState::idle;
    };

    struct ReturnPayload
    {
        Impl* pool;
        std::size_t slot;
    };

    Impl(Config config, std::shared_ptr<detail::CompletionEventPool> events)
        : device_(config.device), events_(std::move(events))
    {
      CHECK(config.device >= 0, config.device);
      CHECK(config.stream_count > 0, config.stream_count);

      int device_count = 0;
      check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
      CHECK(config.device < device_count, config.device, device_count);

      slots_.reserve(config.stream_count);
      for (std::size_t i = 0; i < config.stream_count; ++i)
      {
        slots_.emplace_back(config.device, config.stream_flags);
      }
    }

    ~Impl()
    {
      detail::hold_for_fatal_report(device_);
      {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        CHECK(waiter_head_ == nullptr, "destroying CUDA stream pool with queued waiters");
        CHECK(std::ranges::none_of(slots_, [](Slot const& slot) { return slot.state == SlotState::leased; }),
              "destroying CUDA stream pool with active leases");
      }

      for (auto const& slot : slots_)
      {
        CleanupDeviceGuard guard(device_);
        check_cleanup(cudaStreamSynchronize(slot.stream.native_handle()), "cudaStreamSynchronize", device_);
      }

      std::lock_guard lock(mutex_);
      CHECK(std::ranges::all_of(slots_, [](Slot const& slot) { return slot.state == SlotState::idle; }),
            "CUDA stream pool callback did not return every stream");
    }

    [[nodiscard]] std::optional<std::size_t> try_acquire()
    {
      std::lock_guard lock(mutex_);
      CHECK(!stopping_);
      auto const found = std::ranges::find_if(slots_, [](Slot const& slot) { return slot.state == SlotState::idle; });
      if (found == slots_.end())
      {
        return std::nullopt;
      }
      found->state = SlotState::leased;
      return static_cast<std::size_t>(std::distance(slots_.begin(), found));
    }

    void wait_for_capacity(std::function<bool()> const& reserve) const
    {
      // A context error can suppress every pending pool-return host function.
      // Only a contending host caller needs these events. Never hold a pool
      // lock across a CUDA call: a healthy callback may need it to return a slot.
      std::vector<Completion> tails;
      tails.reserve(slots_.size());
      for (auto const& slot : slots_)
        tails.push_back(Completion::record(device_, slot.stream.native_handle()));
      while (!reserve())
      {
        for (auto const& tail : tails)
          (void)tail.ready();
        std::this_thread::yield();
      }
    }

    [[nodiscard]] std::optional<std::size_t> acquire_or_enqueue(detail::StreamWaiter& waiter) noexcept
    {
      std::lock_guard lock(mutex_);
      CHECK(!stopping_);
      CHECK(!waiter.queued_);

      auto const found = std::ranges::find_if(slots_, [](Slot const& slot) { return slot.state == SlotState::idle; });
      if (found != slots_.end())
      {
        found->state = SlotState::leased;
        return static_cast<std::size_t>(std::distance(slots_.begin(), found));
      }

      waiter.queued_ = true;
      waiter.next_ = nullptr;
      if (waiter_tail_ == nullptr)
      {
        waiter_head_ = &waiter;
      }
      else
      {
        waiter_tail_->next_ = &waiter;
      }
      waiter_tail_ = &waiter;
      return std::nullopt;
    }

    [[nodiscard]] StreamResource& stream(std::size_t slot)
    {
      CHECK(slot < slots_.size(), slot, slots_.size());
      return slots_[slot].stream;
    }

    void release_when_idle(std::size_t slot) noexcept
    {
      if (detail::fatal_error_latched(device_)) return;
      StreamResource& selected = this->stream(slot);
      auto* payload = new (std::nothrow) ReturnPayload{this, slot};
      if (payload == nullptr)
      {
        this->synchronize_and_mark_idle(slot, selected);
        PANIC("failed to allocate CUDA stream-pool return callback payload", device_, slot);
      }

      {
        std::lock_guard lock(mutex_);
        CHECK(slots_[slot].state == SlotState::leased, slot);
        slots_[slot].state = SlotState::pending;
      }

      // The host function is the stream-pool admission boundary. The stream is
      // not leasable again until all preceding CUDA work and buffer-completion
      // events have completed.
      ScopedDevice guard(device_);
      cudaError_t const status = cudaLaunchHostFunc(selected.native_handle(), &Impl::return_stream_callback, payload);
      if (status != cudaSuccess)
      {
        detail::report_if_fatal(status, "cudaLaunchHostFunc stream-pool return", device_);
        delete payload;
        this->synchronize_and_mark_idle(slot, selected);
        check_cleanup(status, "cudaLaunchHostFunc stream-pool return", device_);
      }
    }

    void release_leased_without_work(std::size_t slot) noexcept { this->make_available(slot, SlotState::leased); }

    [[nodiscard]] std::size_t count(SlotState state) const noexcept
    {
      std::lock_guard lock(mutex_);
      return static_cast<std::size_t>(
          std::ranges::count_if(slots_, [state](Slot const& slot) { return slot.state == state; }));
    }

    void synchronize()
    {
      for (auto const& slot : slots_)
      {
        slot.stream.synchronize();
      }

      std::lock_guard lock(mutex_);
      CHECK(std::ranges::none_of(slots_, [](Slot const& slot) { return slot.state == SlotState::pending; }),
            "cudaStreamSynchronize returned before a stream-pool host function completed");
    }

    [[nodiscard]] int device() const noexcept { return device_; }
    [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }
    [[nodiscard]] auto const& events() const noexcept { return events_; }

  private:
    void synchronize_and_mark_idle(std::size_t slot, StreamResource& selected) noexcept
    {
      CleanupDeviceGuard guard(device_);
      check_cleanup(cudaStreamSynchronize(selected.native_handle()),
                    "cudaStreamSynchronize during stream-pool return cleanup", device_);

      std::lock_guard lock(mutex_);
      CHECK(slot < slots_.size(), slot, slots_.size());
      CHECK(slots_[slot].state == SlotState::leased || slots_[slot].state == SlotState::pending, slot);
      slots_[slot].state = SlotState::idle;
    }

    static void CUDART_CB return_stream_callback(void* raw_payload) noexcept
    {
      std::unique_ptr<ReturnPayload> payload(static_cast<ReturnPayload*>(raw_payload));
      payload->pool->return_stream(payload->slot);
    }

    void return_stream(std::size_t slot) noexcept { this->make_available(slot, SlotState::pending); }

    void make_available(std::size_t slot, SlotState expected_state) noexcept
    {
      detail::StreamWaiter* waiter = nullptr;
      {
        std::lock_guard lock(mutex_);
        CHECK(slot < slots_.size(), slot, slots_.size());
        CHECK(slots_[slot].state == expected_state, slot, static_cast<int>(slots_[slot].state),
              static_cast<int>(expected_state));

        if (waiter_head_ == nullptr)
        {
          slots_[slot].state = SlotState::idle;
          return;
        }

        waiter = waiter_head_;
        waiter_head_ = waiter->next_;
        if (waiter_head_ == nullptr) waiter_tail_ = nullptr;
        waiter->next_ = nullptr;
        waiter->queued_ = false;
        slots_[slot].state = SlotState::leased;
      }

      try
      {
        waiter->notify(Stream(std::make_shared<Stream::State>(*this, slot)));
      }
      catch (...)
      {
        PANIC("failed to deliver an available CUDA stream to a queued task", device_, slot);
      }
    }

    int device_;
    std::shared_ptr<detail::CompletionEventPool> events_;
    mutable std::mutex mutex_;
    std::vector<Slot> slots_;
    detail::StreamWaiter* waiter_head_ = nullptr;
    detail::StreamWaiter* waiter_tail_ = nullptr;
    bool stopping_ = false;
};

StreamPool::StreamPool(Config config) : StreamPool(config, {}) {}

StreamPool::StreamPool(Config config, std::shared_ptr<detail::CompletionEventPool> events)
    : impl_(std::make_unique<Impl>(config, std::move(events)))
{}

StreamPool::~StreamPool() = default;

std::optional<Stream> StreamPool::try_acquire()
{
  auto const slot = impl_->try_acquire();
  if (!slot.has_value())
  {
    return std::nullopt;
  }
  try
  {
    return Stream(std::make_shared<Stream::State>(*impl_, *slot));
  }
  catch (...)
  {
    impl_->release_leased_without_work(*slot);
    throw;
  }
}

Stream StreamPool::acquire() { return this->acquire_from(*this); }

void StreamPool::wait_for_capacity(std::function<bool()> const& reserve) const { impl_->wait_for_capacity(reserve); }

std::optional<Stream> StreamPool::acquire_or_enqueue(detail::StreamWaiter& waiter) noexcept
{
  auto const slot = impl_->acquire_or_enqueue(waiter);
  if (!slot) return std::nullopt;

  try
  {
    return Stream(std::make_shared<Stream::State>(*impl_, *slot));
  }
  catch (...)
  {
    impl_->release_leased_without_work(*slot);
    PANIC("failed to construct a CUDA stream lease for a queued task", impl_->device(), *slot);
  }
}

int StreamPool::device() const noexcept { return impl_->device(); }

std::size_t StreamPool::size() const noexcept { return impl_->size(); }

std::size_t StreamPool::idle_stream_count() const noexcept { return impl_->count(Impl::SlotState::idle); }

std::size_t StreamPool::leased_stream_count() const noexcept { return impl_->count(Impl::SlotState::leased); }

std::size_t StreamPool::pending_stream_count() const noexcept { return impl_->count(Impl::SlotState::pending); }

void StreamPool::synchronize() { impl_->synchronize(); }

Stream::State::~State()
{
  if (pool_ == nullptr) return;
  if (drained_)
    pool_->release_leased_without_work(slot_);
  else
    pool_->release_when_idle(slot_);
}

void Stream::State::return_at_once_if_drained() noexcept
{
  StreamResource const& selected = pool_->stream(slot_);
  if (detail::fatal_error_latched(selected.device())) return;
  CleanupDeviceGuard guard(selected.device());
  // Any other status, including a device error, takes the ordinary return path, which reports it.
  drained_ = cudaStreamQuery(selected.native_handle()) == cudaSuccess;
}

void Stream::release_after_host_wait() && noexcept
{
  if (state_ != nullptr && state_.use_count() == 1) state_->return_at_once_if_drained();
  state_.reset();
}

int Stream::State::device() const noexcept { return pool_->stream(slot_).device(); }

cudaStream_t Stream::State::native_handle() const noexcept { return pool_->stream(slot_).native_handle(); }

void Stream::State::synchronize() const { pool_->stream(slot_).synchronize(); }

PreparedCompletion Stream::State::prepare_completion() const
{
  auto const& selected = pool_->stream(slot_);
  PreparedCompletion pending(pool_->device(), selected.native_handle(), pool_->events());
  pending.state_->set_producer(selected.identity());
  return pending;
}

void Stream::State::wait_on(Completion const& completion) const
{
  CHECK(completion.state_ != nullptr);
  auto& selected = pool_->stream(slot_);
  auto const& token = *completion.state_;
  if (token.producer() && token.producer() == selected.identity()) return;
  if (selected.waits().contains(token.ticket())) return;
  ScopedDevice guard(selected.device());
  check(cudaStreamWaitEvent(selected.native_handle(), token.native_handle()), "cudaStreamWaitEvent", selected.device());
  selected.waits().remember(token.ticket());
}

DeviceResources::DeviceResources(Config config)
    : device_(config.device), max_cutensornet_handles_(config.max_cutensornet_handles),
      contraction_pack_bytes_(config.contraction_pack_bytes),
      completion_events_(
          std::make_shared<detail::CompletionEventPool>(config.device.ordinal(), config.max_idle_completion_events)),
      streams_(
          {.device = config.device.ordinal(), .stream_count = config.stream_count, .stream_flags = config.stream_flags},
          completion_events_),
      transfer_streams_({.device = config.device.ordinal(), .stream_count = 1, .stream_flags = config.stream_flags},
                        completion_events_),
      allocation_reclaimer_(std::make_unique<detail::AllocationReclaimer>(config.device.ordinal(), config.stream_flags))
{}

DeviceResources::~DeviceResources() noexcept
{
  detail::hold_for_fatal_report(device_.ordinal());
  try
  {
    streams_.synchronize();
    transfer_streams_.synchronize();
  }
  catch (...)
  {
    PANIC("failed to synchronize CUDA device resources during shutdown", device_.ordinal());
  }

  this->destroy_provider_resources();

  try
  {
    streams_.synchronize();
  }
  catch (...)
  {
    PANIC("failed to synchronize CUDA provider-resource cleanup", device_.ordinal());
  }

  allocation_reclaimer_->synchronize();

  CHECK_EQUAL(this->live_allocation_count(), 0, "destroying CUDA device resources while allocations still borrow them",
              device_.ordinal());
}

std::size_t DeviceResources::idle_completion_event_count() const noexcept { return completion_events_->idle_count(); }

void DeviceResources::unregister_allocation() noexcept
{
  auto const previous = live_allocation_count_.fetch_sub(1, std::memory_order_acq_rel);
  CHECK(previous > 0, "CUDA device-resource allocation count underflow", device_.ordinal());
}

void DeviceResources::defer_allocation_release_after(std::span<Completion const> completions) noexcept
{
  allocation_reclaimer_->defer_after(completions);
}

void DeviceResources::release_allocation(void* allocation, bool blocking) noexcept
{
  if (detail::fatal_error_latched(device_.ordinal())) return;
  CHECK(allocation != nullptr);
  if (device_.capabilities().memory_pools_supported)
  {
    allocation_reclaimer_->release_async(allocation);
    if (blocking) allocation_reclaimer_->synchronize();
    return;
  }

  allocation_reclaimer_->synchronize();
  CleanupDeviceGuard guard(device_.ordinal());
  check_cleanup(cudaFree(allocation), "cudaFree allocation reclaimer fallback", device_.ordinal());
}

void DeviceResources::destroy_provider_resources() noexcept
{
  decltype(provider_resources_) resources;
  {
    std::lock_guard lock(provider_resources_mutex_);
    resources.swap(provider_resources_);
  }
  resources.clear();
}

Runtime::Runtime(RuntimeConfig config, construction_key)
{
  CHECK(active_runtime.load(std::memory_order_acquire) == nullptr, "a process-wide CUDA runtime is already installed");
  CHECK(config.streams_per_device > 0, config.streams_per_device);
  if (config.max_cutensornet_handles_per_device == 0)
    throw std::invalid_argument("cuTensorNet handle limit must be positive");

  auto const retained_bytes =
      configured_bytes(config.pool_retained_bytes, "UNI20_CUDA_POOL_RETAINED_BYTES", 256 * 1024 * 1024);
  auto const pack_bytes = configured_bytes(config.contraction_pack_bytes, "UNI20_CUDA_CONTRACTION_PACK_BYTES",
                                           detail::default_contraction_pack_bytes);
  std::vector<Device> devices;
  if (config.device_ordinals.empty())
  {
    devices = Device::enumerate();
  }
  else
  {
    devices.reserve(config.device_ordinals.size());
    for (int const ordinal : config.device_ordinals)
    {
      CHECK(std::ranges::none_of(devices, [ordinal](Device device) { return device.ordinal() == ordinal; }),
            "CUDA runtime device enrolled more than once", ordinal);
      devices.push_back(Device::get(ordinal));
    }
  }

  device_resources_.reserve(devices.size());
  for (Device device : devices)
  {
    device_resources_.push_back(std::make_unique<DeviceResources>(
        DeviceResources::Config{.device = device,
                                .stream_count = config.streams_per_device,
                                .stream_flags = config.stream_flags,
                                .max_cutensornet_handles = config.max_cutensornet_handles_per_device,
                                .max_idle_completion_events = config.max_idle_completion_events_per_device,
                                .contraction_pack_bytes = pack_bytes}));
  }

  if (config.default_device)
  {
    CHECK(this->has_device(*config.default_device), "default CUDA device is not enrolled", *config.default_device);
    default_device_ = *config.default_device;
  }
  else if (!devices.empty())
  {
    default_device_ = devices.front().ordinal();
  }

  try
  {
    this->raise_pool_thresholds(retained_bytes);
    if (config.peer_access_policy != PeerAccessPolicy::disabled) this->grant_peer_access(config.peer_access_policy);

    Runtime* expected = nullptr;
    CHECK(active_runtime.compare_exchange_strong(expected, this, std::memory_order_release, std::memory_order_relaxed),
          "a process-wide CUDA runtime is already installed");
  }
  catch (...)
  {
    this->revoke_peer_access();
    this->restore_pool_thresholds();
    throw;
  }
}

Runtime::~Runtime() noexcept
{
  Runtime* expected = this;
  CHECK(active_runtime.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel, std::memory_order_relaxed),
        "destroying a CUDA runtime that is not the active installation");
  // Drain and free every allocation before narrowing access to the pools that held them.
  device_resources_.clear();
  this->revoke_peer_access();
  this->restore_pool_thresholds();
}

void Runtime::raise_pool_thresholds(std::uint64_t bytes)
{
  if (bytes == 0) return;
  // Reserve the rollback records before changing any process-wide pool state.
  pool_thresholds_.reserve(device_resources_.size());
  for (auto const& resources : device_resources_)
  {
    auto const device = resources->device();
    if (!device.capabilities().memory_pools_supported) continue;
    int const ordinal = device.ordinal();
    cudaMemPool_t pool{};
    check(cudaDeviceGetDefaultMemPool(&pool, ordinal), "cudaDeviceGetDefaultMemPool", ordinal);
    std::uint64_t previous{};
    check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous), "cudaMemPoolGetAttribute",
          ordinal);
    if (previous >= bytes) continue;
    check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &bytes), "cudaMemPoolSetAttribute", ordinal);
    pool_thresholds_.push_back({ordinal, pool, previous});
  }
}

void Runtime::restore_pool_thresholds() noexcept
{
  for (auto& saved : pool_thresholds_)
  {
    if (detail::fatal_error_latched(saved.device)) continue;
    check_cleanup(cudaMemPoolSetAttribute(saved.pool, cudaMemPoolAttrReleaseThreshold, &saved.previous),
                  "cudaMemPoolSetAttribute restore", saved.device);
    // Lowering the threshold alone can leave idle workspace reserved until the pool is used again.
    check_cleanup(cudaMemPoolTrimTo(saved.pool, saved.previous), "cudaMemPoolTrimTo", saved.device);
  }
  pool_thresholds_.clear();
}

void Runtime::grant_peer_access(PeerAccessPolicy policy)
{
  for (auto const& accessor_resources : device_resources_)
  {
    for (auto const& owner_resources : device_resources_)
    {
      int const accessor = accessor_resources->device().ordinal();
      int const owner = owner_resources->device().ordinal();
      if (accessor == owner) continue;

      int can_access = 0;
      check(cudaDeviceCanAccessPeer(&can_access, accessor, owner), "cudaDeviceCanAccessPeer", accessor);
      if (!can_access) continue;

      // Record the grant before changing state so a later failure can revoke it.
      auto& grant = peer_grants_.emplace_back(PeerGrant{.accessor = accessor, .owner = owner});
      auto const failure =
          this->try_grant_peer_access(grant, owner_resources->device().capabilities().memory_pools_supported);
      if (!failure) continue;

      if (policy == PeerAccessPolicy::required)
      {
        // The constructor revokes every recorded grant, including this partial one.
        check(failure->status, failure->operation, failure->device);
      }
      revoke_peer_grant(grant);
      peer_grants_.pop_back();
      display::warning("CUDA peer access from device {} to device {} was not granted ({}: {}); copies between them "
                       "are staged through host memory",
                       accessor, owner, failure->operation, cudaGetErrorName(failure->status));
    }
  }
}

auto Runtime::try_grant_peer_access(PeerGrant& grant, bool memory_pools_supported) -> std::optional<PeerGrantFailure>
{
  // Recoverable failures can decline a best-effort grant.
  auto failed = [](cudaError_t status, char const* operation, int device,
                   std::source_location where = std::source_location::current()) {
    detail::report_if_fatal(status, operation, device, where);
    (void)cudaGetLastError();
    return std::optional<PeerGrantFailure>{
        PeerGrantFailure{.status = status, .operation = operation, .device = device}};
  };

  {
    // cudaMalloc allocations: access is enabled from the accessing device's context.
    ScopedDevice guard(grant.accessor);
    cudaError_t const status = cudaDeviceEnablePeerAccess(grant.owner, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled)
      (void)cudaGetLastError();
    else if (status != cudaSuccess)
      return failed(status, "cudaDeviceEnablePeerAccess", grant.accessor);
    grant.enabled_device_access = status == cudaSuccess;
  }

  // Stream-ordered allocations ignore cudaDeviceEnablePeerAccess; the owning pool grants access.
  if (!memory_pools_supported) return std::nullopt;
  cudaMemPool_t pool = nullptr;
  if (cudaError_t const status = cudaDeviceGetMemPool(&pool, grant.owner); status != cudaSuccess)
    return failed(status, "cudaDeviceGetMemPool", grant.owner);
  cudaMemLocation location{.type = cudaMemLocationTypeDevice, .id = grant.accessor};
  cudaMemAccessFlags previous = cudaMemAccessFlagsProtNone;
  if (cudaError_t const status = cudaMemPoolGetAccess(&previous, pool, &location); status != cudaSuccess)
    return failed(status, "cudaMemPoolGetAccess", grant.owner);
  if (previous == cudaMemAccessFlagsProtReadWrite) return std::nullopt;

  cudaMemAccessDesc const access{.location = location, .flags = cudaMemAccessFlagsProtReadWrite};
  if (cudaError_t const status = cudaMemPoolSetAccess(pool, &access, 1); status != cudaSuccess)
    return failed(status, "cudaMemPoolSetAccess", grant.owner);
  grant.pool = pool;
  grant.previous_pool_access = previous;
  return std::nullopt;
}

void Runtime::revoke_peer_grant(PeerGrant const& grant) noexcept
{
  if (grant.pool != nullptr && !detail::fatal_error_latched(grant.owner))
  {
    cudaMemAccessDesc const access{.location = {.type = cudaMemLocationTypeDevice, .id = grant.accessor},
                                   .flags = grant.previous_pool_access};
    check_cleanup(cudaMemPoolSetAccess(grant.pool, &access, 1), "cudaMemPoolSetAccess revoke", grant.owner);
  }
  if (grant.enabled_device_access && !detail::fatal_error_latched(grant.accessor))
  {
    CleanupDeviceGuard guard(grant.accessor);
    check_cleanup(cudaDeviceDisablePeerAccess(grant.owner), "cudaDeviceDisablePeerAccess", grant.accessor);
  }
}

void Runtime::revoke_peer_access() noexcept
{
  for (auto const& grant : peer_grants_)
    revoke_peer_grant(grant);
  peer_grants_.clear();
}

bool Runtime::peer_access(int accessor, int owner) const noexcept
{
  if (accessor == owner) return this->has_device(accessor);
  return std::ranges::any_of(peer_grants_, [accessor, owner](PeerGrant const& grant) {
    return grant.accessor == accessor && grant.owner == owner;
  });
}

bool Runtime::has_device(int device) const noexcept
{
  return std::ranges::any_of(device_resources_,
                             [device](auto const& resources) { return resources->device().ordinal() == device; });
}

DeviceResources& Runtime::device_resources(int device) const
{
  auto const found = std::ranges::find_if(
      device_resources_, [device](auto const& resources) { return resources->device().ordinal() == device; });
  CHECK(found != device_resources_.end(), "CUDA device is not enrolled in the active runtime", device);
  return **found;
}

DeviceResources& Runtime::default_device_resources() const
{
  CHECK(default_device_, "the active CUDA runtime has no enrolled default device");
  return this->device_resources(*default_device_);
}

Runtime initialize(RuntimeConfig config) { return Runtime(std::move(config), Runtime::construction_key{}); }

bool is_initialized() noexcept { return active_runtime.load(std::memory_order_acquire) != nullptr; }

Runtime& runtime()
{
  Runtime* installed = active_runtime.load(std::memory_order_acquire);
  CHECK(installed != nullptr, "CUDA runtime is not initialized; retain cuda::initialize() in the startup scope");
  return *installed;
}

DeviceResources& device_resources(int device) { return runtime().device_resources(device); }

DeviceResources& device_resources() { return runtime().default_device_resources(); }

} // namespace uni20::cuda
