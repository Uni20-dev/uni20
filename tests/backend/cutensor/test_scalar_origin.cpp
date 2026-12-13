#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/contract.hpp>
#include <uni20/linalg/async/reductions.hpp>
#include <uni20/tensor/copy.hpp>

#include "../../linalg/cuda_padded_scalar_view.hpp"

#include <gtest/gtest.h>

#include <array>
#include <initializer_list>
#include <numeric>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

template <class S> auto device_vector(std::initializer_list<S> values)
{
  Tensor<S, 1> host(values.size());
  index_type i = 0;
  for (auto value : values) host[i++] = value;
  return to_device(host, 0);
}

template <class S> void expect_storage(CudaTensor<S, 1> const& storage, std::initializer_list<S> expected)
{
  auto host = to_host(storage);
  ASSERT_EQ(host.extent(0), expected.size());
  index_type i = 0;
  for (auto value : expected)
  {
    EXPECT_EQ(host[i], value) << "storage element " << i;
    ++i;
  }
}

void expect_cutensor(auto run)
{
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  run();
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().selected_backend(), "cutensor");
#endif
}

class CutensorScalarOrigin : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      auto status = cudaGetDeviceCount(&count);
      if (status == cudaErrorNoDevice || (status == cudaSuccess && !count)) GTEST_SKIP() << "requires CUDA";
      ASSERT_EQ(status, cudaSuccess);
    }
};

TEST_F(CutensorScalarOrigin, FullSumWritesOnlyTheLogicalScalar)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto input = device_vector<double>({1, 2, 3, 4});
  auto backing = device_vector<double>({-9, -1, 20, 37});
  auto output = test::padded_scalar_view(backing, 1);
  expect_cutensor([&] { sum(output, input); });
  expect_storage<double>(backing, {-9, -1, 10, 37});

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto async_backing = device_vector<double>({-9, -1, 20, 37});
  async::Async<decltype(output)> dest = test::padded_scalar_view(async_backing, 1);
  async::Async<decltype(input)> src = std::move(input);
  expect_cutensor([&] {
    sum(dest, src);
    (void)dest.get_wait(scheduler);
  });
  expect_storage<double>(async_backing, {-9, -1, 10, 37});
}

TEST_F(CutensorScalarOrigin, LayoutAlignmentUsesTheSubmittedScalarAddress)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto storage = device_vector<double>({-1, 20, 37});
  auto scalar = test::padded_scalar_view(storage);
  auto spec = scalar.mdspec();
  auto const& base = spec.data_descriptor();
  auto native = base;
  linalg::detail::cutensor_backend::Layout<0> layout;
  ASSERT_TRUE(layout.lower(spec, native));
  EXPECT_EQ(native.element_offset(), base.element_offset() + 1);
  auto bytes = sizeof(double) * (base.buffer().allocation_offset() + base.element_offset() + 1);
  EXPECT_EQ(layout.alignment, std::gcd(CudaStorage::allocation_alignment, bytes));
}

TEST_F(CutensorScalarOrigin, MisalignedScalarSumDeclinesAndDefaultDispatchCompletes)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto input = device_vector<double>({3, 4});
  auto storage = device_vector<double>({-1, 20, 37});
  auto output = test::padded_scalar_view(storage);
  auto dest = output.mdspec();
  auto source = std::as_const(input).mdspec();
  auto op = sum_reduction_op<1, 1>{.axes = all_reduction_axes<1>()};
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, dest, source), KernelAttempt::unsupported_alignment);
  expect_storage<double>(storage, {-1, 20, 37});
  sum(output, input);
  expect_storage<double>(storage, {-1, 7, 37});
}

TEST_F(CutensorScalarOrigin, SumCanReadFromAnAdjacentRangeOfTheSameBuffer)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto storage = device_vector<double>({3, 4, 20, -1});
  auto output = test::padded_scalar_view(storage, 1);
  auto source = std::as_const(storage).mdspec();
  using Spec = decltype(source);
  source =
      Spec{source.data_descriptor(), typename Spec::mapping_type{typename Spec::extents_type{2}}, source.accessor()};
  auto dest = output.mdspec();
  auto op = sum_reduction_op<1, 1>{.axes = all_reduction_axes<1>()};
  expect_cutensor([&] { dispatch_kernel(CutensorBackend{}, op, dest, source); });
  expect_storage<double>(storage, {3, 4, 7, -1});

  auto original = std::as_const(storage).mdspec();
  auto overlap = Spec{original.data_descriptor().offset_by(1), source.mapping(), source.accessor()};
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, dest, overlap), KernelAttempt::unsupported_instance);
  expect_storage<double>(storage, {3, 4, 7, -1});
}

TEST_F(CutensorScalarOrigin, EmptySumAndZeroAlphaScaleUseTheScalarOriginOnce)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto backing = device_vector<double>({-1, 20, 37});
  auto output = test::padded_scalar_view(backing);
  auto input = device_vector<double>({3, 4});
  std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{0, 0}}};
  expect_cutensor([&] { contract(CutensorBackend{}, output, 0., input, input, axes, -2.); });
  expect_storage<double>(backing, {-1, -40, 37});
  auto empty = device_vector<double>({});
  expect_cutensor([&] { sum(CutensorBackend{}, output, empty); });
  expect_storage<double>(backing, {-1, 0, 37});
}

TEST_F(CutensorScalarOrigin, ScalarContractionReadsAndUpdatesOnlyTheLogicalOutput)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto input = device_vector<cdouble>({{1, 2}, {3, -1}});
  auto backing = device_vector<cdouble>({{-1, 6}, {2, 3}, {-9, 4}});
  auto output = test::padded_scalar_view(backing);
  std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{0, 0}}};
  expect_cutensor([&] { contract(output, cdouble{1}, input, input, axes, cdouble{2}); });
  expect_storage<cdouble>(backing, {{-1, 6}, {9, 4}, {-9, 4}});

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto async_backing = device_vector<cdouble>({{-1, 6}, {2, 3}, {-9, 4}});
  async::Async<decltype(output)> dest = test::padded_scalar_view(async_backing);
  async::Async<decltype(input)> src = std::move(input);
  expect_cutensor([&] {
    contract(dest, cdouble{1}, src, src, axes, cdouble{});
    (void)dest.get_wait(scheduler);
  });
  expect_storage<cdouble>(async_backing, {{-1, 6}, {5, -2}, {-9, 4}});
}

TEST_F(CutensorScalarOrigin, ContractionReadsTheLogicalScalarOnEitherSide)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto backing = device_vector<double>({-8, -19, 3, 77});
  auto scalar = test::padded_scalar_view(backing, 1);
  auto input = device_vector<double>({1, -2, 5});
  auto output = device_vector<double>({-7, 11, 12});
  std::array<std::pair<std::size_t, std::size_t>, 0> axes{};
  expect_cutensor([&] { contract(output, 1., scalar, input, axes, 0.); });
  expect_storage<double>(output, {3, -6, 15});

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  async::Async<decltype(output)> dest = device_vector<double>({-7, 11, 12});
  async::Async<decltype(input)> vec = std::move(input);
  async::Async<decltype(scalar)> factor = scalar;
  expect_cutensor([&] {
    contract(dest, 1., vec, factor, axes, 0.);
    (void)dest.get_wait(scheduler);
  });
  expect_storage<double>(dest.get_wait(scheduler), {3, -6, 15});
  expect_storage<double>(backing, {-8, -19, 3, 77});
}
TEST_F(CutensorScalarOrigin, DisjointScalarInputsAndOutputCanShareABuffer)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto storage = device_vector<double>({-10, -11, 3, -12, 4, -13, 5, -14});
  auto lhs = test::padded_scalar_view(storage, 1);
  auto rhs = test::padded_scalar_view(storage, 3);
  auto output = test::padded_scalar_view(storage, 5);
  std::array<std::pair<std::size_t, std::size_t>, 0> axes{};
  expect_cutensor([&] { contract(output, 1., lhs, rhs, axes, 2.); });
  expect_storage<double>(storage, {-10, -11, 3, -12, 4, -13, 22, -14});
}
} // namespace
