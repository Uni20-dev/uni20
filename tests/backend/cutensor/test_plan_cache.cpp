#include "../cuda/test_cuda_stream_gate.hpp"
#include <uni20/backend/cutensor/plan_key.hpp>
#include <uni20/common/display.hpp>
#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>
#include <oneapi/tbb/parallel_for.h>

#include <cstdlib>
#include <optional>
#include <string>
#include <unordered_set>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using cutensor::detail::OperationKind;
using cutensor::detail::PlanKey;

constexpr std::array<std::int64_t, 2> extents{4, 4}, strides{1, 4};
constexpr std::array<std::int32_t, 2> lhs{0, 1}, rhs{1, 2}, out{0, 2};
constexpr cutensor::TensorLayout a{extents, strides, lhs, 256}, b{extents, strides, rhs, 256},
    c{extents, strides, out, 256};

TEST(CutensorPlanKey, EveryDescriptorAndPolicyFieldAffectsLookup)
{
  PlanKey key(OperationKind::contraction, CUTENSOR_R_64F);
  std::array layouts{a, b, c};
  key.set_layouts(layouts);
  std::unordered_set<PlanKey, cutensor::detail::PlanHash> index{key};
  EXPECT_TRUE(index.contains(key));
  auto miss = [&](auto change) {
    auto other = key;
    change(other);
    EXPECT_FALSE(index.contains(other));
    EXPECT_NE(key, other);
  };
  miss([](auto& k) { k.kind = OperationKind::reduction; });
  miss([](auto& k) { k.type = CUTENSOR_C_64F; });
  miss([](auto& k) { k.compute = CUTENSOR_COMPUTE_DESC_32F; });
  miss([](auto& k) { k.binary = CUTENSOR_OP_MUL; });
  miss([](auto& k) { k.algorithm = CUTENSOR_ALGO_DEFAULT_PATIENT; });
  miss([](auto& k) { k.jit = CUTENSOR_JIT_MODE_DEFAULT; });
  miss([](auto& k) { k.workspace = CUTENSOR_WORKSPACE_MIN; });
  for (std::size_t i = 0; i < layouts.size(); ++i)
  {
    SCOPED_TRACE(i);
    miss([&](auto& k) { k.unary[i] = CUTENSOR_OP_CONJ; });
    auto layout_miss = [&](auto change) {
      auto other = layouts;
      change(other[i]);
      miss([&](auto& k) { k.set_layouts(other); });
    };
    std::array<std::int64_t, 2> longer{4, 5}, padded{1, 8};
    std::array<std::int32_t, 2> labels{0, 3};
    layout_miss([&](auto& t) { t.extents = longer; });
    layout_miss([&](auto& t) { t.strides = padded; });
    layout_miss([&](auto& t) { t.modes = labels; });
    layout_miss([](auto& t) { t.alignment = 16; });
    layout_miss([](auto& t) { t = {t.extents.first(1), t.strides.first(1), t.modes.first(1), t.alignment}; });
  }
}

class CutensorPlanCache : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
      if (auto const* value = std::getenv(variable)) previous_ = value;
    }
    void TearDown() override
    {
      if (!changed_) return;
      if (previous_)
        EXPECT_EQ(::setenv(variable, previous_->c_str(), 1), 0);
      else
        EXPECT_EQ(::unsetenv(variable), 0);
    }
    void capacity(char const* size)
    {
      changed_ = true;
      ASSERT_EQ(::setenv(variable, size, 1), 0);
    }

    static cutensor::Plan prepare(uni20::cuda::DeviceResources& device, std::uint32_t alignment = 256)
    {
      auto input = a;
      input.alignment = alignment;
      return cutensor::prepare(device, CUTENSOR_R_64F, input, b, c);
    }

  private:
    static constexpr char const* variable = "UNI20_CUTENSOR_PLAN_CACHE_SIZE";
    std::optional<std::string> previous_;
    bool changed_ = false;
};

TEST_F(CutensorPlanCache, ReusesOnlyIdleInstancesAndEvictsLeastRecentlyUsed)
{
  this->capacity("2");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  auto before = cutensor::plan_cache_statistics();
  auto first = prepare(resources);
  ASSERT_TRUE(first.plan);
  auto native = first.plan.get();
  auto bytes = first.workspace_bytes;
  first.plan.reset();
  ASSERT_TRUE(prepare(resources, 128).plan);
  auto again = prepare(resources);
  EXPECT_EQ(native, again.plan.get());
  EXPECT_EQ(bytes, again.workspace_bytes);
  auto concurrent = prepare(resources);
  ASSERT_TRUE(concurrent.plan);
  EXPECT_NE(native, concurrent.plan.get());
  auto now = cutensor::plan_cache_statistics();
  EXPECT_EQ(now.hits - before.hits, 1u);
  EXPECT_EQ(now.misses - before.misses, 3u);
  EXPECT_EQ(now.creations - before.creations, 3u);
  EXPECT_EQ(now.evictions - before.evictions, 1u);
  ASSERT_TRUE(prepare(resources, 128).plan);
  EXPECT_EQ(cutensor::plan_cache_statistics().misses - now.misses, 1u);
}

class ChurnWarnings {
  public:
    ChurnWarnings()
        : sink_([this](display::event const& event) {
            if (auto const* text = std::get_if<presentation::styled_text>(&event.content))
              messages.push_back(presentation::render_plain(*text));
          })
    {
      cutensor::detail::plan_eviction_warned = false;
    }

    std::vector<std::string> messages;

  private:
    display::scoped_sink sink_;
};

TEST_F(CutensorPlanCache, OneTimeSweepDoesNotWarn)
{
  this->capacity("1");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  ChurnWarnings warnings;
  for (auto alignment : {256, 128, 64, 32, 16, 8})
    ASSERT_TRUE(prepare(resources, alignment).plan);
  EXPECT_TRUE(warnings.messages.empty());
}

TEST_F(CutensorPlanCache, OccasionalRecreationBetweenHotLayoutsDoesNotWarn)
{
  this->capacity("2");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  ChurnWarnings warnings;
  auto before = cutensor::plan_cache_statistics();
  for (int cycle = 0; cycle < 5; ++cycle)
    for (auto alignment : {256, 128, 64})
      for (int repeat = 0; repeat < 16; ++repeat)
        ASSERT_TRUE(prepare(resources, alignment).plan);
  auto after = cutensor::plan_cache_statistics();
  EXPECT_EQ(after.hits - before.hits, 225u);
  EXPECT_EQ(after.creations - before.creations, 15u);
  EXPECT_TRUE(warnings.messages.empty());
}

TEST_F(CutensorPlanCache, CyclingBeyondCapacityWarnsOnceAfterAMajorityOfRecreations)
{
  this->capacity("2");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  ChurnWarnings warnings;
  // Three cold layouts, then four recreations in the eight-request window.
  for (auto alignment : {256, 128, 64, 256, 128, 64, 256})
    ASSERT_TRUE(prepare(resources, alignment).plan);
  EXPECT_TRUE(warnings.messages.empty());
  ASSERT_TRUE(prepare(resources, 128).plan);
  ASSERT_EQ(warnings.messages.size(), 1u);
  EXPECT_NE(warnings.messages.front().find("UNI20_CUTENSOR_PLAN_CACHE_SIZE"), std::string::npos);
  EXPECT_NE(warnings.messages.front().find("capacity 2"), std::string::npos);
  for (int cycle = 0; cycle < 6; ++cycle)
    for (auto alignment : {64, 256, 128})
      ASSERT_TRUE(prepare(resources, alignment).plan);
  EXPECT_EQ(warnings.messages.size(), 1u);
}

TEST_F(CutensorPlanCache, ZeroDisablesReuse)
{
  this->capacity("0");
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  auto before = cutensor::plan_cache_statistics();
  ASSERT_TRUE(prepare(resources).plan);
  ASSERT_TRUE(prepare(resources).plan);
  auto now = cutensor::plan_cache_statistics();
  EXPECT_EQ(now.hits, before.hits);
  EXPECT_EQ(now.misses - before.misses, 2u);
  EXPECT_EQ(now.creations - before.creations, 2u);
  EXPECT_EQ(now.evictions, before.evictions);
}

TEST_F(CutensorPlanCache, EvictionRetainsTheInstanceUntilItsStreamCompletes)
{
  this->capacity("1");
  uni20::cuda::ScopedDevice guard(0);
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  auto stream = resources.streams().acquire();
  auto plan = prepare(resources);
  ASSERT_TRUE(plan.plan);
  uni20::cuda::CudaBuffer<double> input(resources, 16, stream), output(resources, 16, stream);
  uni20::cuda::CudaBuffer<std::byte> workspace(resources, std::max<std::uint64_t>(1, plan.workspace_bytes), stream);
  auto in = input.write_synchronized_with(stream);
  auto dest = output.write_synchronized_with(stream);
  auto scratch = workspace.write_synchronized_with(stream);
  std::array<double, 16> host;
  host.fill(2.);
  ASSERT_EQ(cudaMemcpyAsync(in.data(), host.data(), sizeof(host), cudaMemcpyHostToDevice, stream.native_handle()),
            cudaSuccess);
  auto submit = [&](cutensor::Plan p) {
    double const one = 1., zero = 0.;
    return cutensor::execute(std::move(p), stream, &one, in.data(), in.data(), &zero, dest.data(), scratch.data());
  };
  // Force lazy kernel loading before closing the stream gate.
  (void)submit(std::move(plan));
  stream.synchronize();
  plan = prepare(resources);
  std::weak_ptr lease = plan.plan.get_deleter().lease;
  uni20::test::CudaStreamGate gate;
  gate.close(stream.native_handle(), 0);
  (void)submit(std::move(plan));
  ASSERT_TRUE(gate.wait_entered());
  auto before = cutensor::plan_cache_statistics();
  auto other = prepare(resources);
  ASSERT_TRUE(other.plan);
  EXPECT_EQ(cutensor::plan_cache_statistics().evictions - before.evictions, 1u);
  other.plan.reset();
  ASSERT_TRUE(prepare(resources).plan);
  EXPECT_FALSE(lease.expired());
  gate.open();
  stream.synchronize();
  ASSERT_TRUE(prepare(resources).plan);
  EXPECT_TRUE(lease.expired());
  ASSERT_EQ(cudaMemcpy(host.data(), dest.data(), sizeof(host), cudaMemcpyDeviceToHost), cudaSuccess);
  for (auto value : host)
    EXPECT_EQ(value, 16.);
}

TEST_F(CutensorPlanCache, ConcurrentContractionsUseIndependentOutputs)
{
  this->capacity("2");
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 4});
  auto& resources = runtime.device_resources(0);
  oneapi::tbb::parallel_for(0, 32, [&](int i) {
    uni20::cuda::ScopedDevice guard(0);
    Tensor<double, 2> host(4, 4);
    for (int j = 0; j < 4; ++j)
      host[j, j] = i + 1;
    auto input = to_device(host, resources);
    auto result = to_device(host, resources);
    std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};
    contract(CutensorBackend{}, result, 1., input, input, axes, 0.);
    auto got = to_host(result);
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k)
        EXPECT_EQ((got[j, k]), j == k ? (i + 1) * (i + 1) : 0);
  });
}
} // namespace
