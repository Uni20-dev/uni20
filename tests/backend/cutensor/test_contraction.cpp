#include "../cuda/test_cuda_stream_gate.hpp"
#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>
#include <oneapi/tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class S> S sample(int real, int imaginary)
{
  if constexpr (Complex<S>)
    return S(static_cast<make_real_t<S>>(real), static_cast<make_real_t<S>>(imaginary));
  else
    return static_cast<S>(real);
}

class CutensorContraction : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

template <class S> class CutensorTest : public CutensorContraction {};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CutensorTest, Scalars);

TYPED_TEST(CutensorTest, InterleavedAxesUseOriginalLayoutsAndReusePlans)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  using S = TypeParam;
  RowMajorTensor<S, 3> a(2, 3, 4);
  Tensor<S, 3, HostStorage, ColumnMajor> b(4, 5, 2);
  Tensor<S, 2> expected(3, 5);
  for (int p = 0; p < 2; ++p)
    for (int k = 0; k < 4; ++k)
    {
      for (int i = 0; i < 3; ++i)
        a[p, i, k] = sample<S>(1 + p + 2 * i - k, p + k);
      for (int j = 0; j < 5; ++j)
        b[k, j, p] = sample<S>(1 + k - j - p, 2 * p - j);
    }
  auto da = to_device(a, 0);
  auto db = to_device(b, 0);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 5; ++j)
      expected[i, j] = sample<S>(i - j, 1);
  auto out = to_device(expected, 0);
  auto axes = make_contraction_axes<3, 3>(std::array<std::pair<std::size_t, std::size_t>, 2>{{{0, 2}, {2, 0}}});
  auto alpha = sample<S>(2, 1), beta = sample<S>(-1, 1);
  for (int repeat = 0; repeat < 2; ++repeat)
  {
    std::vector<dispatch_diagnostics::event> events;
    dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
    contract(out, alpha, da, db, axes, beta);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), "cutensor");
#endif
    auto got = to_host(out);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 5; ++j)
      {
        S sum{};
        for (int p = 0; p < 2; ++p)
          for (int k = 0; k < 4; ++k)
            sum += a[p, i, k] * b[k, j, p];
        expected[i, j] = alpha * sum + beta * expected[i, j];
        EXPECT_EQ((got[i, j]), (expected[i, j]));
      }
  }
}

TEST_F(CutensorContraction, ReusesWorkspaceOnEachLeasedStream)
{
  namespace ct = uni20::linalg::detail::cutensor_backend;
  constexpr std::size_t stream_count = 3, rounds = 12;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = stream_count});
  auto& resources = runtime.device_resources(0);
  if (!resources.device().capabilities().memory_pools_supported) GTEST_SKIP() << "No stream-ordered allocation";
  uni20::cuda::ScopedDevice guard(0);

  DenseMatrix<double> host(256, 256);
  host[0, 0] = 1.;
  auto const input = to_device(host, 0);
  std::array outputs{to_device(host, 0), to_device(host, 0), to_device(host, 0)};
  auto const axes = make_contraction_axes<2, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  // Load the kernels and prepare independent plans before holding up device work.
  for (auto& output : outputs)
    contract(CutensorBackend{}, output, 1., input, input, axes, 1.);
  auto a = mdspec_of(input);
  std::vector<ct::Submission<double>> jobs;
  std::uint64_t largest = 0;
  for (std::size_t i = 0; i < rounds * stream_count; ++i)
  {
    auto c = mdspec_of(outputs[i % stream_count]);
    auto& job = jobs.emplace_back(c.data_descriptor(), a.data_descriptor(), a.data_descriptor());
    ASSERT_EQ(ct::prepare(job, axes, c, 1., a, a, 1.), KernelAttempt::success);
    // Some plans need no scratch. Supply at least 4 MiB so even those
    // plans exercise reuse and the bound below allows a 32 MiB pool increment.
    auto& bytes = job.contraction.workspace_bytes;
    bytes = std::max<std::uint64_t>(bytes, 4 * 1024 * 1024);
    largest = std::max(largest, bytes);
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  cudaMemPool_t pool{};
  ASSERT_EQ(cudaDeviceGetMemPool(&pool, 0), cudaSuccess);
  std::uint64_t initial{}, zero{}, current{}, peak{};
  ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &initial), cudaSuccess);
  ASSERT_EQ(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &zero), cudaSuccess);
  {
    // Keep all submissions in flight. Only frees ordered on the allocating
    // stream are available for immediate reuse behind the gate.
    std::array<uni20::cuda::Stream, stream_count> streams;
    uni20::test::CudaStreamGate gate;
    for (auto& stream : streams)
    {
      stream = resources.streams().acquire();
      gate.close(stream.native_handle(), 0);
    }
    for (std::size_t i = 0; i < jobs.size(); ++i)
      ct::submit(jobs[i], 1., 1., streams[i % stream_count]);
    ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &current), cudaSuccess);
    gate.open();
  }
  ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &peak), cudaSuccess);
  // Allow for allocation granularity and fragmentation across streams.
  auto const limit = initial + 3 * stream_count * largest;
  EXPECT_LE(current, limit);
  EXPECT_LE(peak, limit);
  for (auto const& output : outputs)
    EXPECT_EQ((to_host(output)[0, 0]), 2. + rounds);
}

TEST_F(CutensorContraction, ChangedModesStridesAndAlignmentOnOneHandle)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(24);
  for (int i = 0; i < 24; ++i)
    host[i] = i + 1;
  auto const input = to_device(host, 0);
  auto output = to_device(host, 0);
  using Extents = dextents<index_type, 2>;
  auto matrix = [](auto& tensor, std::size_t offset, std::array<index_type, 2> strides) {
    auto base = tensor.mdspec();
    using Base = decltype(base);
    using Spec = mdspec<typename Base::element_type, Extents, layout_stride, typename Base::accessor_type,
                        typename Base::data_descriptor_type>;
    return Spec{base.data_descriptor().offset_by(offset), layout_stride::mapping<Extents>(Extents(2, 2), strides),
                base.accessor()};
  };
  for (std::size_t pass = 0; pass < 2; ++pass)
  {
    std::array<index_type, 2> strides = pass ? std::array<index_type, 2>{5, 2} : std::array<index_type, 2>{2, 5};
    auto const offset = 2 * pass;
    auto a = matrix(input, offset, strides), b = matrix(input, 2, {1, 3});
    auto c = matrix(output, offset, {3, 7});
    auto axes = make_contraction_axes<2, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, pass}}});
    auto op = contract_op<2, 2, 1>{axes};
    // One double shifts the address by 8 bytes. Check each operand in
    // isolation, including C as both the old value and the destination.
    auto odd_a = matrix(input, 1, strides), odd_b = matrix(input, 1, {1, 3});
    auto odd_c = matrix(output, 1, {3, 7});
    EXPECT_EQ(try_kernel(CutensorBackend{}, op, c, 1., odd_a, b, 0.), KernelAttempt::unsupported_alignment);
    EXPECT_EQ(try_kernel(CutensorBackend{}, op, c, 1., a, odd_b, 0.), KernelAttempt::unsupported_alignment);
    EXPECT_EQ(try_kernel(CutensorBackend{}, op, odd_c, 1., a, b, 0.), KernelAttempt::unsupported_alignment);
    EXPECT_EQ(try_kernel(CutensorBackend{}, op, odd_c, 1., a, b, 2.), KernelAttempt::unsupported_alignment);
    ASSERT_EQ(try_kernel(CutensorBackend{}, op, c, 1., a, b, 0.), KernelAttempt::success);
    auto got = to_host(output);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j)
      {
        double sum = 0;
        for (int k = 0; k < 2; ++k)
          sum += host[offset + i * strides[0] + k * strides[1]] * host[2 + (pass ? j + 3 * k : k + 3 * j)];
        EXPECT_EQ(got[offset + 3 * i + 7 * j], sum);
      }
    EXPECT_EQ(got[23], host[23]);
  }
}

TEST_F(CutensorContraction, BilinearScalarAndZeroCoefficients)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<cdouble, 1> host(2);
  host[0] = {1, 2};
  host[1] = {3, -1};
  auto a = to_device(host, 0);
  ScalarTensor<cdouble> initial;
  initial[] = {std::numeric_limits<double>::quiet_NaN(), 0};
  auto out = to_device(initial, 0);
  std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{0, 0}}};
  auto c = mdspec_of(out);
  auto raw = mdspec_of(std::as_const(a));
  auto conjugated = uni20::conj(raw);
  auto host_input = mdspec_of(std::as_const(host));
  auto op = contract_op<1, 1, 1>{make_contraction_axes<1, 1>(axes)};
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, op, c, cdouble{}, raw, raw, cdouble{}),
            KernelTypeAcceptance::maybe);
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, op, c, cdouble{}, conjugated, raw, cdouble{}),
            KernelTypeAcceptance::maybe);
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, op, c, cdouble{}, host_input, raw, cdouble{}),
            KernelTypeAcceptance::no);
  contract(CutensorBackend{}, out, cdouble{1}, a, a, axes, cdouble{});
  EXPECT_EQ(to_host(out)[], host[0] * host[0] + host[1] * host[1]);
  auto empty = to_device(Tensor<cdouble, 1>(0), 0);
  contract(CutensorBackend{}, out, cdouble{1}, empty, empty, axes, cdouble{2});
  EXPECT_EQ(to_host(out)[], cdouble{2} * (host[0] * host[0] + host[1] * host[1]));
  contract(CutensorBackend{}, out, cdouble{1}, uni20::conj(a), a, axes, cdouble{});
  EXPECT_EQ(to_host(out)[], cdouble{15});
  host[0] = initial[];
  a = to_device(host, 0);
  out = to_device(initial, 0);
  contract(CutensorBackend{}, out, cdouble{}, a, a, axes, cdouble{});
  EXPECT_EQ(to_host(out)[], cdouble{});
}

TEST_F(CutensorContraction, AsyncWaitsForItsSingleStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  Tensor<double, 2> host(2, 2);
  host[0, 1] = 2;
  host[1, 0] = 3;
  async::Async<CudaTensor<double, 2>> a = to_device(host, 0);
  async::Async<CudaTensor<double, 2>> out = to_device(host, 0);
  auto held = runtime.device_resources(0).streams().acquire();
  std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 0}}};
  contract(CutensorBackend{}, out, 1., a, a, axes, 0.);
  auto reader = out.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  auto got = to_host(reader.get_wait(scheduler));
  EXPECT_EQ((got[0, 0]), 6);
  EXPECT_EQ((got[1, 1]), 6);
  EXPECT_EQ((got[0, 1]), 0);
}

TEST_F(CutensorContraction, PlanCacheHandleIsSharedWithinTheDeviceResources)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  std::array<std::int64_t, 2> extents{4, 4}, strides{1, 4};
  std::array<std::int32_t, 2> lhs{0, 1}, rhs{1, 2}, out{0, 2};
  auto plan_for = [&](uni20::cuda::DeviceResources& device) {
    return cutensor::prepare(device, CUTENSOR_R_64F, {extents, strides, lhs, 256}, {extents, strides, rhs, 256},
                             {extents, strides, out, 256});
  };
  std::array<cutensor::Plan, 8> parallel_plans;
  oneapi::tbb::parallel_for(std::size_t{0}, parallel_plans.size(),
                            [&](std::size_t i) { parallel_plans[i] = plan_for(resources); });
  for (auto const& plan : parallel_plans)
  {
    ASSERT_TRUE(plan.plan);
    EXPECT_EQ(plan.handle, parallel_plans.front().handle);
  }
  uni20::cuda::DeviceResources isolated({.device = uni20::cuda::Device::get(0), .stream_count = 1});
  auto independent = plan_for(isolated);
  ASSERT_TRUE(independent.plan);
  EXPECT_NE(independent.handle, parallel_plans.front().handle);
}

TEST_F(CutensorContraction, PlanAndCacheDestructionRestoreCallingDevice)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "two CUDA devices required";
  uni20::cuda::ScopedDevice caller(0);
  int current = -1;
  {
    uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(1), .stream_count = 1});
    std::array<std::int64_t, 2> extents{4, 4}, strides{1, 4};
    std::array<std::int32_t, 2> lhs{0, 1}, rhs{1, 2}, out{0, 2};
    auto plan = cutensor::prepare(resources, CUTENSOR_R_64F, {extents, strides, lhs, 256}, {extents, strides, rhs, 256},
                                  {extents, strides, out, 256});
    ASSERT_TRUE(plan.plan);
    EXPECT_EQ(plan.plan.get_deleter().device, 1);
    ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
    EXPECT_EQ(current, 0);
    plan.plan.reset();
    ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
    EXPECT_EQ(current, 0);
  }
  ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, 0);
}

TEST_F(CutensorContraction, CrossDeviceDeclinePreservesOutput)
{
  int count{};
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) GTEST_SKIP() << "two CUDA devices required";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}, .streams_per_device = 1});
  Tensor<double, 2> host(2, 2);
  host[0, 1] = 9;
  auto const lhs = to_device(host, 0), rhs = to_device(host, 1);
  auto out = to_device(host, 0);
  auto a = mdspec_of(lhs), b = mdspec_of(rhs);
  auto c = mdspec_of(out);
  auto axes = make_contraction_axes<2, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  EXPECT_EQ(try_kernel(CutensorBackend{}, contract_op<2, 2, 1>{axes}, c, 1., a, b, 0.),
            KernelAttempt::incompatible_devices);
  EXPECT_EQ((to_host(out)[0, 1]), 9);
}
} // namespace
