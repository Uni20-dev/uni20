#pragma once

/**
 * \file runtime.hpp
 * \ingroup backend_cuda
 * \brief CUDA device, stream, resource, and scoped runtime primitives.
 */

#include <uni20/backend/cuda/device.hpp>
#include <uni20/common/trace.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace uni20::cuda
{

class Completion;
class PreparedCompletion;
class DeviceResources;
class StreamPool;
template <typename T>
  requires std::is_trivially_copyable_v<T>
class CudaBuffer;

namespace detail
{
class AllocationReclaimer;
class CompletionEventPool;
inline constexpr std::size_t default_idle_completion_events = 64;
inline constexpr std::size_t default_contraction_pack_bytes = 512 * 1024 * 1024;
class StreamWaiter;
template <typename T> class CudaAllocation;
} // namespace detail

/// \brief Temporarily select one CUDA device and restore the previous device on destruction.
class ScopedDevice {
  public:
    /// \brief Select `device` for the lifetime of this guard.
    explicit ScopedDevice(int device);
    ScopedDevice(ScopedDevice const&) = delete;
    ScopedDevice& operator=(ScopedDevice const&) = delete;
    ~ScopedDevice();

    /// \brief Return the selected device ordinal.
    [[nodiscard]] int device() const noexcept { return device_; }

  private:
    int device_;
    int previous_device_;
    bool restore_;
};

/// \brief Reference-counted lease of one CUDA stream-pool slot.
/// \details Streams are acquired from `StreamPool`. Copies share the same
///          lease; the stream is returned to the pool only after the last
///          reference is destroyed and all queued CUDA work has completed.
class Stream {
  public:
    class State;

    Stream() = default;
    Stream(Stream const&) noexcept = default;
    Stream& operator=(Stream const&) noexcept = default;
    Stream(Stream&& other) noexcept = default;
    Stream& operator=(Stream&& other) noexcept = default;
    ~Stream() = default;

    /// \brief Return whether this handle refers to a leased CUDA stream.
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(state_); }

    /// \brief Return the device that owns this stream.
    [[nodiscard]] int device() const noexcept;

    /// \brief Return the CUDA runtime stream handle.
    [[nodiscard]] cudaStream_t native_handle() const noexcept;

    /// \brief Wait on all work currently queued in this stream.
    void synchronize() const;

    /// \brief Reserve an event for this stream before submitting work.
    /// \pre Keep the stream lease until the reservation is recorded.
    [[nodiscard]] PreparedCompletion prepare_completion() const;

    /// \brief Record and return an immutable completion for the current stream tail.
    [[nodiscard]] Completion record_completion() const;

    /// \brief Make this stream wait for `completion` before executing subsequent work.
    /// \details The producer completion may belong to a different CUDA device.
    void wait_on(Completion const& completion) const;

    /// \brief Release this handle, returning its slot at once when the stream has no pending work.
    /// \details Ordinary destruction returns the slot through a host function at the stream tail.
    ///          A submitter that has already waited on the host for everything it enqueued can
    ///          skip that round trip. If other handles share the lease, or the stream still has
    ///          pending work, this behaves like ordinary destruction.
    void release_after_host_wait() && noexcept;

  private:
    explicit Stream(std::shared_ptr<State> state) noexcept;

    std::shared_ptr<State> state_;

    friend class StreamPool;
};

/// \brief Shared completion token for one submitted CUDA operation.
class Completion {
  public:
    Completion() = default;

    /// \brief Record a one-shot event at the current tail of a native CUDA stream.
    /// \param device Device ordinal that owns `stream`.
    /// \param stream Native CUDA stream, including the default stream.
    [[nodiscard]] static Completion record(int device, cudaStream_t stream);

    /// \brief Return whether this token refers to a submitted operation.
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(state_); }

    /// \brief Return the producer device ordinal.
    [[nodiscard]] int device() const noexcept;

    /// \brief Return whether the operation has completed.
    [[nodiscard]] bool ready() const;

    /// \brief Wait on the host for the operation to complete.
    void synchronize() const;

  private:
    class State;

    explicit Completion(std::shared_ptr<State> state);

    std::shared_ptr<State> state_;

    friend class PreparedCompletion;
    friend class Stream;
    friend class Stream::State;
    friend class detail::AllocationReclaimer;
};

/// \brief An unpublished completion with its event and shared state already allocated.
/// \details Consume it once to capture the designated stream tail. Destroying an unused reservation
///          releases the event without publishing a dependency.
class PreparedCompletion {
  public:
    PreparedCompletion(PreparedCompletion&&) noexcept = default;
    PreparedCompletion& operator=(PreparedCompletion&&) noexcept = default;

    /// \brief Reserve a one-shot event for a native stream, including the default stream.
    /// \pre Keep the stream valid until recording.
    [[nodiscard]] static PreparedCompletion for_native_stream(int device, cudaStream_t stream);

    /// \brief Record the reserved stream's tail after submission and return the immutable token.
    /// \throws std::logic_error If a per-thread default stream reservation is recorded on a different host thread.
    [[nodiscard]] Completion record() &&;

  private:
    PreparedCompletion(int device, cudaStream_t stream, std::shared_ptr<detail::CompletionEventPool> pool);
    cudaStream_t stream_;
    unsigned long long per_thread_stream_id_;
    std::shared_ptr<Completion::State> state_;
    friend class Stream::State;
};

namespace detail
{

/// \brief Intrusive callback node used by non-blocking stream acquisition.
class StreamWaiter {
  public:
    using notify_type = void (*)(StreamWaiter&, Stream) noexcept;

    explicit StreamWaiter(notify_type notify) noexcept : notify_(notify) { CHECK(notify_ != nullptr); }
    StreamWaiter(StreamWaiter const&) = delete;
    StreamWaiter& operator=(StreamWaiter const&) = delete;

  private:
    void notify(Stream stream) noexcept { notify_(*this, std::move(stream)); }

    notify_type notify_;
    StreamWaiter* next_ = nullptr;
    bool queued_ = false;

    friend class ::uni20::cuda::StreamPool;
};

} // namespace detail

/// \brief Device-local pool whose streams become available only after their queued work completes.
/// \details The pool must outlive every `Stream` handle acquired from it.
class StreamPool {
  public:
    /// \brief Configuration for a device-local idle-stream pool.
    struct Config
    {
        int device;
        std::size_t stream_count;
        unsigned int stream_flags = cudaStreamNonBlocking;
    };

    /// \brief Create `stream_count` streams for one CUDA device.
    explicit StreamPool(Config config);
    StreamPool(StreamPool const&) = delete;
    StreamPool& operator=(StreamPool const&) = delete;
    ~StreamPool();

    /// \brief Try to lease one actually idle stream without waiting.
    [[nodiscard]] std::optional<Stream> try_acquire();

    /// \brief Block until one actually idle stream can be leased.
    /// \details A contending caller checks stream completion events for deferred CUDA failures.
    [[nodiscard]] Stream acquire();

    /// \brief Acquire a stream-dependent resource, observing this device's work while waiting.
    template <class Pool> [[nodiscard]] auto acquire_from(Pool& pool) const
    {
      auto lease = pool.try_acquire();
      if (!lease)
      {
        this->wait_for_capacity([&] {
          lease = pool.try_acquire();
          return lease.has_value();
        });
      }
      return std::move(*lease);
    }

    /// \brief Register an internal awaiter unless a stream is immediately available.
    [[nodiscard]] std::optional<Stream> acquire_or_enqueue(detail::StreamWaiter& waiter) noexcept;

    /// \brief Return the device served by this pool.
    [[nodiscard]] int device() const noexcept;

    /// \brief Return the total number of stream slots.
    [[nodiscard]] std::size_t size() const noexcept;

    /// \brief Return the number of streams whose prior work has completed.
    [[nodiscard]] std::size_t idle_stream_count() const noexcept;

    /// \brief Return the number of streams currently held by submitters.
    [[nodiscard]] std::size_t leased_stream_count() const noexcept;

    /// \brief Return the number of streams awaiting device completion.
    [[nodiscard]] std::size_t pending_stream_count() const noexcept;

    /// \brief Synchronize every stream and process all queued pool-return callbacks.
    void synchronize();

  private:
    StreamPool(Config config, std::shared_ptr<detail::CompletionEventPool> events);
    void wait_for_capacity(std::function<bool()> const& reserve) const;

    class Impl;
    std::unique_ptr<Impl> impl_;
    friend class DeviceResources;

    friend class Stream::State;
};

/// \brief Mutable stream and provider resources associated with one CUDA device.
/// \details Ordinary application code obtains the canonical instance from the
///          installed CUDA runtime. Direct construction remains useful for
///          focused tests and low-level bring-up. The resources object must
///          outlive every buffer, stream lease, and provider lease created from
///          it. A dedicated reclamation stream orders allocation release after
///          buffer completion events without consuming an operation-stream slot.
class DeviceResources {
  public:
    /// \brief Configuration for one device's mutable CUDA resources.
    struct Config
    {
        Device device;
        std::size_t stream_count;
        unsigned int stream_flags = cudaStreamNonBlocking;
        std::optional<std::size_t> max_cutensornet_handles{};
        std::size_t max_idle_completion_events = detail::default_idle_completion_events;
        std::size_t contraction_pack_bytes = detail::default_contraction_pack_bytes;
    };

    /// \brief Create isolated resources for one CUDA device.
    explicit DeviceResources(Config config);
    DeviceResources(DeviceResources const&) = delete;
    DeviceResources& operator=(DeviceResources const&) = delete;
    DeviceResources(DeviceResources&&) = delete;
    DeviceResources& operator=(DeviceResources&&) = delete;
    ~DeviceResources() noexcept;

    /// \brief Return the device served by this resource set.
    [[nodiscard]] Device device() const noexcept { return device_; }

    /// \brief Maximum bytes of packed matrices per block contraction. Zero disables packing.
    [[nodiscard]] std::size_t contraction_pack_bytes() const noexcept { return contraction_pack_bytes_; }

    /// \brief Maximum number of cuTensorNet handle owners on this device, or unlimited.
    [[nodiscard]] std::optional<std::size_t> max_cutensornet_handles() const noexcept
    {
      return max_cutensornet_handles_;
    }

    /// \brief Number of released CUDA events currently available for reuse.
    [[nodiscard]] std::size_t idle_completion_event_count() const noexcept;

    /// \brief Return the device's actually-idle stream pool.
    [[nodiscard]] StreamPool& streams() noexcept { return streams_; }
    [[nodiscard]] StreamPool const& streams() const noexcept { return streams_; }

    /// \brief Return the single-stream pool reserved for pageable host transfers.
    /// \details Blocking host-device copies run on this stream instead of the legacy
    ///          default stream, and the copy takes no operation-stream slot. A transfer
    ///          waits on the host for the buffer's ledger before it leases the stream.
    ///          It then records its completion in the ledger and waits for it before
    ///          returning the lease, so copies on one device run one at a time.
    [[nodiscard]] StreamPool& transfer_streams() noexcept { return transfer_streams_; }
    [[nodiscard]] StreamPool const& transfer_streams() const noexcept { return transfer_streams_; }

    /// \brief Return the resource-owned instance of one provider resource type.
    /// \details The resource is constructed on first use and retained until
    ///          shutdown. A device owns at most one instance of each concrete
    ///          resource type. Provider resources are destroyed before the
    ///          stream pool that they may reference.
    template <class Resource, class... Args> [[nodiscard]] Resource& provider_resource(Args&&... args)
    {
      std::lock_guard lock(provider_resources_mutex_);
      auto const key = std::type_index(typeid(Resource));
      auto found = provider_resources_.find(key);
      if (found != provider_resources_.end())
      {
        return static_cast<ProviderResourceModel<Resource>&>(*found->second).value;
      }

      auto resource = std::make_unique<ProviderResourceModel<Resource>>(std::forward<Args>(args)...);
      Resource& result = resource->value;
      provider_resources_.emplace(key, std::move(resource));
      return result;
    }

    /// \brief Return the number of live CUDA allocations borrowing these resources.
    [[nodiscard]] std::size_t live_allocation_count() const noexcept
    {
      return live_allocation_count_.load(std::memory_order_acquire);
    }

  private:
    struct ProviderResourceBase
    {
        virtual ~ProviderResourceBase() = default;
    };

    template <class Resource> struct ProviderResourceModel final : ProviderResourceBase
    {
        template <class... Args> explicit ProviderResourceModel(Args&&... args) : value(std::forward<Args>(args)...) {}

        Resource value;
    };

    void register_allocation() noexcept { live_allocation_count_.fetch_add(1, std::memory_order_relaxed); }
    void unregister_allocation() noexcept;
    void defer_allocation_release_after(std::span<Completion const> completions) noexcept;
    void release_allocation(void* allocation, bool blocking) noexcept;
    void destroy_provider_resources() noexcept;

    Device device_;
    std::optional<std::size_t> max_cutensornet_handles_;
    std::size_t contraction_pack_bytes_;
    std::shared_ptr<detail::CompletionEventPool> completion_events_;
    StreamPool streams_;
    StreamPool transfer_streams_;
    std::unique_ptr<detail::AllocationReclaimer> allocation_reclaimer_;
    std::mutex provider_resources_mutex_;
    std::unordered_map<std::type_index, std::unique_ptr<ProviderResourceBase>> provider_resources_;
    std::atomic<std::size_t> live_allocation_count_ = 0;

    template <typename T>
      requires std::is_trivially_copyable_v<T>
    friend class CudaBuffer;
    template <typename> friend class detail::CudaAllocation;
};

/// \brief How `cuda::initialize()` treats direct peer access between enrolled devices.
/// \details Policies apply only to pairs that `cudaDeviceCanAccessPeer`
///          reports as capable. Other pairs are never granted and are not
///          failures; copies between them stage through host memory.
enum class PeerAccessPolicy
{
  /// Grant no peer access.
  disabled,
  /// Grant access for every capable pair. A pair whose grant fails is rolled
  /// back, reported with a warning, and left to staged copies.
  best_effort,
  /// Grant access for every capable pair. A failed grant is an error.
  required,
};

/// \brief Configuration for one scoped process-wide CUDA runtime installation.
struct RuntimeConfig
{
    /// CUDA device ordinals to enroll; an empty list enrolls every visible device.
    std::vector<int> device_ordinals{};
    /// Device used by lookup without an explicit ordinal; defaults to the first enrolled device.
    std::optional<int> default_device{};
    /// Number of actually-idle streams owned by each enrolled device.
    std::size_t streams_per_device = 8;
    /// CUDA stream creation flags used by every enrolled device.
    unsigned int stream_flags = cudaStreamNonBlocking;
    /// Direct peer access between enrolled devices, for both `cudaMalloc`
    /// and stream-ordered pool allocations. Peer access is a performance
    /// optimization, so a failed grant is not fatal by default.
    PeerAccessPolicy peer_access_policy = PeerAccessPolicy::best_effort;
    /// Positive capacity of each device's cuTensorNet handle pool. No limit by default.
    std::optional<std::size_t> max_cutensornet_handles_per_device{};
    /// Maximum released completion events retained per device. Live completions may always grow beyond this count.
    std::size_t max_idle_completion_events_per_device = detail::default_idle_completion_events;
    /// Minimum release threshold for each enrolled device's default memory pool, in bytes.
    /// Unset uses UNI20_CUDA_POOL_RETAINED_BYTES or 256 MiB. Zero leaves the pool unchanged.
    std::optional<std::size_t> pool_retained_bytes{};
    /// Packed matrix budget per CUDA block contraction. Zero disables packing.
    /// Unset uses UNI20_CUDA_CONTRACTION_PACK_BYTES or 512 MiB.
    std::optional<std::size_t> contraction_pack_bytes{};
};

/// \brief Scoped owner of the process-wide CUDA resource installation.
/// \details Construction installs globally discoverable per-device resources.
///          Destruction first uninstalls lookup, then drains and destroys those
///          resources. The owner must outlive every CUDA Tensor, buffer, task,
///          stream, and provider-resource lease.
class Runtime {
  public:
    Runtime(Runtime const&) = delete;
    Runtime& operator=(Runtime const&) = delete;
    Runtime(Runtime&&) = delete;
    Runtime& operator=(Runtime&&) = delete;
    ~Runtime() noexcept;

    /// \brief Return whether this runtime enrolled a CUDA device ordinal.
    [[nodiscard]] bool has_device(int device) const noexcept;

    /// \brief Return the canonical resources for an enrolled device.
    [[nodiscard]] DeviceResources& device_resources(int device) const;

    /// \brief Return the canonical resources for the configured default device.
    [[nodiscard]] DeviceResources& default_device_resources() const;

    /// \brief Return the configured default CUDA device ordinal, if any.
    [[nodiscard]] std::optional<int> default_device() const noexcept { return default_device_; }

    /// \brief Return whether code running on `accessor` may directly access memory allocated on `owner`.
    /// \details True when this runtime granted peer access for the enrolled
    ///          pair. Kernels on `accessor` may then dereference `owner`
    ///          allocations, and peer copies between them do not stage
    ///          through host memory. A device always has access to itself.
    [[nodiscard]] bool peer_access(int accessor, int owner) const noexcept;

  private:
    struct construction_key
    {};

    /// \brief Peer access established by this runtime, reverted on destruction.
    struct PeerGrant
    {
        int accessor = -1;
        int owner = -1;
        /// Whether this runtime called `cudaDeviceEnablePeerAccess` for the pair.
        bool enabled_device_access = false;
        /// Pool whose access this runtime changed, or null.
        cudaMemPool_t pool = nullptr;
        /// Access flags the pool granted `accessor` before this runtime changed them.
        cudaMemAccessFlags previous_pool_access = cudaMemAccessFlagsProtNone;
    };

    struct PoolThreshold
    {
        int device;
        cudaMemPool_t pool;
        std::uint64_t previous;
    };

    explicit Runtime(RuntimeConfig config, construction_key);

    /// \brief CUDA call that failed while granting one pair.
    struct PeerGrantFailure
    {
        cudaError_t status = cudaSuccess;
        char const* operation = "";
        int device = -1;
    };

    void raise_pool_thresholds(std::uint64_t bytes);
    void restore_pool_thresholds() noexcept;
    void grant_peer_access(PeerAccessPolicy policy);
    [[nodiscard]] std::optional<PeerGrantFailure> try_grant_peer_access(PeerGrant& grant, bool memory_pools_supported);
    static void revoke_peer_grant(PeerGrant const& grant) noexcept;
    void revoke_peer_access() noexcept;

    std::vector<std::unique_ptr<DeviceResources>> device_resources_;
    std::optional<int> default_device_;
    std::vector<PeerGrant> peer_grants_;
    std::vector<PoolThreshold> pool_thresholds_;

    friend Runtime initialize(RuntimeConfig);
};

/// \brief Install and return a scoped process-wide CUDA runtime owner.
/// \details Only one installation may be active. Retain the returned object at
///          the application startup boundary for as long as CUDA objects exist.
/// \throws std::invalid_argument If the runtime reads an invalid UNI20_CUDA_POOL_RETAINED_BYTES value.
[[nodiscard]] Runtime initialize(RuntimeConfig config = {});

/// \brief Return whether a process-wide CUDA runtime is currently installed.
[[nodiscard]] bool is_initialized() noexcept;

/// \brief Return the installed runtime or fail when CUDA was not initialized.
[[nodiscard]] Runtime& runtime();

/// \brief Return canonical resources for an enrolled CUDA device.
[[nodiscard]] DeviceResources& device_resources(int device);

/// \brief Return canonical resources for the installed runtime's default device.
[[nodiscard]] DeviceResources& device_resources();

} // namespace uni20::cuda
