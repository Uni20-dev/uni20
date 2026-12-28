#include "plan_key.hpp"
#include <uni20/common/display.hpp>
#include <uni20/common/trace.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace uni20::cutensor
{
namespace
{
void check(cutensorStatus_t status, char const* operation)
{
  if (status != CUTENSOR_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cutensorGetErrorString(status));
}

bool supported(cutensorStatus_t status, char const* operation)
{
  if (status == CUTENSOR_STATUS_NOT_SUPPORTED || status == CUTENSOR_STATUS_ARCH_MISMATCH ||
      status == CUTENSOR_STATUS_INSUFFICIENT_DRIVER)
    return false;
  check(status, operation);
  return true;
}

template <class T, auto Destroy> struct Object
{
    T value{};
    Object() = default;
    Object(Object const&) = delete;
    Object& operator=(Object const&) = delete;
    ~Object()
    {
      if (value)
      {
        auto status = Destroy(value);
        CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
      }
    }
};

std::atomic<std::uint64_t> hits{}, misses{}, creations{}, evictions{};

std::size_t cache_capacity()
{
  char const* value = std::getenv("UNI20_CUTENSOR_PLAN_CACHE_SIZE");
  if (!value) return 32'768;
  auto const end = value + std::strlen(value);
  std::size_t capacity{};
  auto [ptr, ec] = std::from_chars(value, end, capacity);
  if (ec != std::errc{} || ptr != end)
    throw std::invalid_argument("UNI20_CUTENSOR_PLAN_CACHE_SIZE must be a nonnegative integer");
  return capacity;
}
} // namespace

PlanCacheStatistics plan_cache_statistics() noexcept
{
  return {hits.load(), misses.load(), creations.load(), evictions.load()};
}

struct detail::Lease
{
    // Only the borrower publishes the stream tail. The cache reads it after
    // the borrower returns the plan, under the cache's lookup lock.
    std::atomic<bool> held{true};
    cuda::Completion tail;

    void release_with_completion(cuda::Completion completion) noexcept { tail = std::move(completion); }
    void release_after_synchronization() noexcept {}
    bool available() const { return !held.load(std::memory_order_acquire) && (!tail || tail.ready()); }
};

namespace
{
using detail::OperationKind;
using detail::PlanKey;

void warn_churn(std::size_t capacity, std::size_t window) noexcept
{
  if (detail::plan_eviction_warned.exchange(true, std::memory_order_relaxed)) return;
  try
  {
    display::warning("uni20: the cuTENSOR plan cache (capacity {}) recreated recently evicted plans "
                     "for more than half of its last {} requests. "
                     "Increase UNI20_CUTENSOR_PLAN_CACHE_SIZE if host memory permits. This warning is shown once.",
                     capacity, window);
  }
  catch (...)
  {} // A diagnostic sink must not prevent submission.
}

class PlanCache {
    struct Entry
    {
        Plan owner;
        std::shared_ptr<detail::Lease> lease = std::make_shared<detail::Lease>();
        PlanKey const* key = nullptr;

        Plan borrow() const
        {
          lease->held.store(true, std::memory_order_relaxed);
          lease->tail = {};
          return {.handle = owner.handle,
                  .plan = {owner.plan.get(), PlanDeleter{owner.plan.get_deleter().device, lease}},
                  .workspace_bytes = owner.workspace_bytes};
        }
    };

    std::size_t const capacity_ = cache_capacity();
    std::mutex mutex_;
    std::list<Entry> lru_, retired_;
    // Several streams can require distinct instances for one layout. Key
    // addresses remain stable across rehash, unlike hash table iterators.
    std::unordered_multimap<PlanKey, std::list<Entry>::iterator, detail::PlanHash> index_;

    // Remember keys only, in two bounded generations. A first sweep over
    // many unique layouts should not produce a warning. Neither should a
    // second simultaneous submission while a matching instance is busy.
    std::unordered_set<PlanKey, detail::PlanHash> recent_, previous_;

    // Count completed requests under the lookup lock. Only recreations
    // can cross the threshold, so hits need only advance the sequence.
    std::size_t const window_ = std::max<std::size_t>(8, capacity_);
    std::uint64_t requests_ = 0;
    std::deque<std::uint64_t> recreations_;

    bool churning() noexcept
    {
      try
      {
        recreations_.push_back(requests_);
      }
      catch (std::bad_alloc const&)
      {
        return false;
      }
      if (recreations_.size() <= window_ / 2) return false;
      auto const oldest = recreations_.front();
      recreations_.pop_front();
      return requests_ - oldest < window_;
    }

    void remember(PlanKey key)
    {
      if (detail::plan_eviction_warned.load(std::memory_order_relaxed))
      {
        if (!recent_.empty()) recent_.clear();
        if (!previous_.empty()) previous_.clear();
        return;
      }
      if (recent_.size() == capacity_)
      {
        previous_.clear();
        previous_.swap(recent_);
      }
      recent_.insert(std::move(key));
    }

    void evict()
    {
      auto last = std::prev(lru_.end());
      auto [first, end] = index_.equal_range(*last->key);
      while (first != end && first->second != last)
        ++first;
      CHECK(first != end);
      bool const idle = last->lease->available();
      auto victim = index_.extract(first);
      if (idle)
        lru_.erase(last);
      else
        retired_.splice(retired_.end(), lru_, last);
      ++evictions;
      try
      {
        this->remember(std::move(victim.key()));
      }
      catch (std::bad_alloc const&)
      {} // Eviction is complete even if the diagnostic history cannot grow.
    }

    void reap()
    {
      // Never wait on another submitter (it may still be acquiring a stream).
      // Rotate a busy victim so it cannot pin all later retirements.
      while (!retired_.empty())
      {
        if (!retired_.front().lease->available())
        {
          retired_.splice(retired_.end(), retired_, retired_.begin());
          break;
        }
        retired_.pop_front();
      }
    }

  public:
    bool enabled() const { return capacity_ != 0; }

    Plan find(PlanKey const& key)
    {
      if (capacity_)
      {
        std::lock_guard lock(mutex_);
        this->reap();
        auto [first, end] = index_.equal_range(key);
        for (; first != end; ++first)
        {
          auto entry = first->second;
          if (!entry->lease->available()) continue;
          lru_.splice(lru_.begin(), lru_, entry);
          ++requests_;
          ++hits;
          return entry->borrow();
        }
      }
      ++misses;
      return {};
    }

    Plan insert(PlanKey key, Plan plan)
    {
      ++creations;
      if (!capacity_) return plan;
      std::list<Entry> pending;
      pending.push_front({std::move(plan)});
      std::unique_lock lock(mutex_);
      bool const recreated = (recent_.contains(key) || previous_.contains(key)) && !index_.contains(key);
      auto it = index_.emplace(std::move(key), pending.begin());
      pending.front().key = &it->first;
      lru_.splice(lru_.begin(), pending);
      if (lru_.size() > capacity_) this->evict();
      ++requests_;
      bool const warn = recreated && this->churning();
      auto result = lru_.front().borrow();
      lock.unlock();
      // A user-installed display sink can itself call the backend.
      if (warn) warn_churn(capacity_, window_);
      return result;
    }
};

class DeviceHandle {
  public:
    explicit DeviceHandle(int device) : device_(device)
    {
      cuda::ScopedDevice guard(device_);
      available_ = supported(cutensorCreate(&handle_), "cutensorCreate");
    }
    ~DeviceHandle()
    {
      if (available_)
      {
        cuda::ScopedDevice guard(device_);
        cache.reset();
        auto status = cutensorDestroy(handle_);
        CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
      }
    }
    DeviceHandle(DeviceHandle const&) = delete;
    DeviceHandle& operator=(DeviceHandle const&) = delete;
    [[nodiscard]] cutensorHandle_t get() const { return available_ ? handle_ : nullptr; }

    std::unique_ptr<PlanCache> cache = std::make_unique<PlanCache>();

  private:
    int device_;
    cutensorHandle_t handle_{};
    bool available_;
};
} // namespace

void PlanDeleter::operator()(cutensorPlan_t plan) const noexcept
{
  if (lease)
  {
    lease->held.store(false, std::memory_order_release);
    return;
  }
  cuda::ScopedDevice guard(device);
  auto status = cutensorDestroyPlan(plan);
  CHECK(status == CUTENSOR_STATUS_SUCCESS, cutensorGetErrorString(status));
}

namespace
{
using Tensor = Object<cutensorTensorDescriptor_t, cutensorDestroyTensorDescriptor>;
using Operation = Object<cutensorOperationDescriptor_t, cutensorDestroyOperationDescriptor>;

bool describe(cutensorHandle_t handle, Tensor& tensor, cutensorDataType_t type, TensorLayout layout)
{
  CHECK_EQUAL(layout.extents.size(), layout.modes.size());
  CHECK_EQUAL(layout.strides.size(), layout.modes.size());
  CHECK(std::in_range<std::uint32_t>(layout.modes.size()));
  return supported(cutensorCreateTensorDescriptor(handle, &tensor.value,
                                                  static_cast<std::uint32_t>(layout.modes.size()),
                                                  layout.extents.data(), layout.strides.data(), type, layout.alignment),
                   "cutensorCreateTensorDescriptor");
}

template <std::size_t N, class DescribeOperation>
Plan prepare_plan(cuda::DeviceResources& resources, PlanKey key, std::array<TensorLayout, N> layouts,
                  DescribeOperation describe_operation)
{
  int const device = resources.device().ordinal();
  cuda::ScopedDevice guard(device);
  auto& provider = resources.provider_resource<DeviceHandle>(device);
  auto handle = provider.get();
  if (!handle) return {};
  if (provider.cache->enabled()) key.set_layouts(layouts);
  if (auto plan = provider.cache->find(key); plan.plan) return plan;

  // Descriptor creation and provider planning do not hold the cache lock.
  std::array<Tensor, N> tensors;
  for (std::size_t i = 0; i < N; ++i)
    if (!describe(handle, tensors[i], key.type, layouts[i])) return {};
  Operation operation;
  if (!describe_operation(handle, operation, tensors, key)) return {};
  Object<cutensorPlanPreference_t, cutensorDestroyPlanPreference> preference;
  check(cutensorCreatePlanPreference(handle, &preference.value, key.algorithm, key.jit),
        "cutensorCreatePlanPreference");
  std::uint64_t limit{};
  if (!supported(cutensorEstimateWorkspaceSize(handle, operation.value, preference.value, key.workspace, &limit),
                 "cutensorEstimateWorkspaceSize"))
    return {};
  cutensorPlan_t native{};
  if (!supported(cutensorCreatePlan(handle, &native, operation.value, preference.value, limit), "cutensorCreatePlan"))
    return {};
  Plan result{.handle = handle, .plan = {native, PlanDeleter{device}}};
  check(cutensorPlanGetAttribute(handle, native, CUTENSOR_PLAN_REQUIRED_WORKSPACE, &result.workspace_bytes,
                                 sizeof(result.workspace_bytes)),
        "cutensorPlanGetAttribute");
  return provider.cache->insert(std::move(key), std::move(result));
}

cuda::AccessCompletion submitted(Plan const& plan, cuda::Stream const& stream)
{
  cuda::AccessCompletion completion(stream);
  if (auto const& lease = plan.plan.get_deleter().lease) completion.release(*lease);
  return completion;
}
} // namespace

Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout lhs, TensorLayout rhs,
             TensorLayout output, ContractionConjugation conjugate)
{
  PlanKey contraction(OperationKind::contraction, type);
  if (conjugate.lhs) contraction.unary[0] = CUTENSOR_OP_CONJ;
  if (conjugate.rhs) contraction.unary[1] = CUTENSOR_OP_CONJ;
  return prepare_plan(
      resources, std::move(contraction), std::array{lhs, rhs, output},
      [&](auto handle, Operation& op, auto const& tensors, PlanKey const& key) {
        auto const& [a, b, c] = tensors;
        return supported(cutensorCreateContraction(handle, &op.value, a.value, lhs.modes.data(), key.unary[0], b.value,
                                                   rhs.modes.data(), key.unary[1], c.value, output.modes.data(),
                                                   key.unary[2], c.value, output.modes.data(), key.compute),
                         "cutensorCreateContraction");
      });
}

Plan prepare(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input, TensorLayout output)
{
  return prepare_plan(resources, {OperationKind::reduction, type}, std::array{input, output},
                      [&](auto handle, Operation& op, auto const& tensors, PlanKey const& key) {
                        auto const& [a, d] = tensors;
                        return supported(cutensorCreateReduction(handle, &op.value, a.value, input.modes.data(),
                                                                 key.unary[0], d.value, output.modes.data(),
                                                                 key.unary[1], d.value, output.modes.data(), key.binary,
                                                                 key.compute),
                                         "cutensorCreateReduction");
                      });
}

Plan prepare_permutation(cuda::DeviceResources& resources, cutensorDataType_t type, TensorLayout input,
                         TensorLayout output, PermutationMode mode)
{
  return prepare_plan(
      resources, {mode == PermutationMode::overwrite ? OperationKind::permutation : OperationKind::addition, type},
      std::array{input, output}, [&](auto handle, Operation& op, auto const& tensors, PlanKey const& key) {
        auto const& [a, d] = tensors;
        if (key.kind == OperationKind::permutation)
          return supported(cutensorCreatePermutation(handle, &op.value, a.value, input.modes.data(), key.unary[0],
                                                     d.value, output.modes.data(), key.compute),
                           "cutensorCreatePermutation");
        return supported(cutensorCreateElementwiseBinary(handle, &op.value, a.value, input.modes.data(), key.unary[0],
                                                         d.value, output.modes.data(), key.unary[1], d.value,
                                                         output.modes.data(), key.binary, key.compute),
                         "cutensorCreateElementwiseBinary");
      });
}

cuda::AccessCompletion permute(Plan plan, cuda::Stream const& stream, void const* alpha, void const* input,
                               void const* beta, void* output)
{
  if (beta)
    check(cutensorElementwiseBinaryExecute(plan.handle, plan.plan.get(), alpha, input, beta, output, output,
                                           stream.native_handle()),
          "cutensorElementwiseBinaryExecute");
  else
    check(cutensorPermute(plan.handle, plan.plan.get(), alpha, input, output, stream.native_handle()),
          "cutensorPermute");
  return submitted(plan, stream);
}

cuda::AccessCompletion reduce(Plan plan, cuda::Stream const& stream, void const* one, void const* input,
                              void const* zero, void* output, void* workspace)
{
  check(cutensorReduce(plan.handle, plan.plan.get(), one, input, zero, output, output, workspace, plan.workspace_bytes,
                       stream.native_handle()),
        "cutensorReduce");
  return submitted(plan, stream);
}

cuda::AccessCompletion execute(Plan plan, cuda::Stream const& stream, void const* alpha, void const* lhs,
                               void const* rhs, void const* beta, void* output, void* workspace)
{
  check(cutensorContract(plan.handle, plan.plan.get(), alpha, lhs, rhs, beta, output, output, workspace,
                         plan.workspace_bytes, stream.native_handle()),
        "cutensorContract");
  return submitted(plan, stream);
}
} // namespace uni20::cutensor
