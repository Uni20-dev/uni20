#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/async/reductions.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>

#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <limits>
#include <utility>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

class CutensorReduction : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

template <class S> class CutensorReductionScalars : public CutensorReduction {};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CutensorReductionScalars, Scalars);

TYPED_TEST(CutensorReductionScalars, MaterializedPermutationAndInterleavedSums)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  RowMajorTensor<S, 3> host(2, 3, 4);
  std::array<S, 2> partial{};
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 4; ++k)
      {
        auto real = static_cast<make_real_t<S>>(1 + i + 2 * j - k);
        if constexpr (Complex<S>)
          host[i, j, k] = S{real, static_cast<make_real_t<S>>(i - 3 * j + k)};
        else
          host[i, j, k] = real;
        partial[i] += host[i, j, k];
      }
  auto input = to_device(host, 0);
  auto view = permute<2, 0, 1>(input);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  for (int pass = 0; pass < 2; ++pass)
  {
    auto materialized = make_tensor<ColumnMajor>(view);
    auto got = to_host(materialized);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 4; ++k)
          EXPECT_EQ((got[k, i, j]), (host[i, j, k]));
    events.clear();
    auto reduced = sum(view, -1, 0);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), "cutensor");
#endif
    auto values = to_host(reduced);
    ASSERT_EQ(values.extent(0), 2);
    EXPECT_EQ(values[0], partial[0]);
    EXPECT_EQ(values[1], partial[1]);
  }
  ScalarTensor<S> seed;
  seed[] = S{std::numeric_limits<make_real_t<S>>::quiet_NaN()};
  auto full = to_device(seed, 0);
  sum(CutensorBackend{}, full, view);
  EXPECT_EQ(to_host(full)[], partial[0] + partial[1]);
  auto identity = sum(CutensorBackend{}, full);
  EXPECT_EQ(to_host(identity)[], partial[0] + partial[1]);
}

TEST_F(CutensorReduction, RankZeroSumCopiesIntoASignedStrideScalarView)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<double, 1> host(3);
  host[0] = 10.;
  host[1] = 20.;
  host[2] = 30.;
  auto scalar_view = [](auto& backing) {
    auto at_one = [](auto spec) {
      using Base = decltype(spec);
      using Scalar = mdspec<typename Base::element_type, extents<index_type>, layout_signed_stride,
                            typename Base::accessor_type, typename Base::data_descriptor_type>;
      return Scalar{spec.data_descriptor().offset_by(1), typename Scalar::mapping_type{}, spec.accessor()};
    };
    auto out = at_one(backing.mdspec());
    auto in = at_one(std::as_const(backing).mdspec());
    return MdspecTensorView<decltype(out), decltype(in), CudaStorage>{out, in};
  };
  auto check = [](auto const& backing) {
    auto values = to_host(backing);
    EXPECT_EQ(values[0], 10.);
    EXPECT_EQ(std::bit_cast<std::uint64_t>(values[1]), std::bit_cast<std::uint64_t>(-0.));
    EXPECT_EQ(values[2], 30.);
  };

  ScalarTensor<double> scalar;
  scalar[] = -0.;
  auto input = to_device(scalar, 0);
  auto backing = to_device(host, 0);
  auto dest = scalar_view(backing);
  sum(dest, input);
  check(backing);

  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto async_backing = to_device(host, 0);
  async::Async<decltype(dest)> async_dest = scalar_view(async_backing);
  async::Async<decltype(dest)> async_input = dest;
  sum(async_dest, async_input);
  (void)async_dest.get_wait(scheduler);
  check(async_backing);
}

TEST_F(CutensorReduction, PermutationPreservesComplexComponents)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto inf = std::numeric_limits<double>::infinity();
  RowMajorTensor<cdouble, 2> host(2, 2);
  host[0, 0] = {inf, -0.};
  host[1, 0] = {-0., -inf};
  host[0, 1] = {std::bit_cast<double>(UINT64_C(0x7ff8000000000314)), 7.};
  host[1, 1] = {std::bit_cast<double>(UINT64_C(0x7ff0000000000123)), std::numeric_limits<double>::denorm_min()};
  auto input = to_device(host, 0);
  CudaMatrix<cdouble> output(2, 2);
  copy(output, input);
  auto got = to_host(output);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      EXPECT_EQ((std::bit_cast<std::array<std::uint64_t, 2>>(got[i, j])),
                (std::bit_cast<std::array<std::uint64_t, 2>>(host[i, j])));
}

TEST_F(CutensorReduction, SingletonTraceAtOddPackedOffset)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  // A 1 x 2 x 2 x 1 packed block after an odd number of doubles. Tracing
  // the outer legs gives a 2 x 2 x 1 diagonal with just one term per sum.
  Tensor<double, 1> host(6);
  for (index_type i = 0; i < 6; ++i) host[i] = 10 + i;
  auto input = to_device(host, 0);
  auto const base = input.mdspec();
  using E = dextents<index_type, 3>;
  using Base = decltype(base);
  using Spec = mdspec<typename Base::element_type, E, layout_stride, typename Base::accessor_type,
                      typename Base::data_descriptor_type>;
  Spec diagonal{base.data_descriptor().offset_by(1),
                layout_stride::mapping<E>{E{2, 2, 1}, std::array<index_type, 3>{1, 2, 5}}, base.accessor()};
  CudaMatrix<double> result(2, 2);
  auto out = result.mdspec();
  auto op = sum_reduction_op<3, 1>{.axes = make_reduction_axes<3>(2)};
  ASSERT_TRUE(try_dispatch_kernel(CutensorBackend{}, op, out, diagonal));
  auto actual = to_host(result);
  for (index_type j = 0; j < 2; ++j)
    for (index_type i = 0; i < 2; ++i) EXPECT_EQ((actual[i, j]), host[1 + i + 2 * j]);
}

TEST_F(CutensorReduction, SingletonSumKeepsInputStridesWithNarrowOutputIndices)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto check = []<class OutIndex>(int count, int stride) {
    Tensor<float, 1> host(1 + (count - 1) * stride);
    for (int i = 0; i < host.extent(0); ++i)
      host[i] = static_cast<float>(i + 1);
    auto const input = to_device(host, 0);
    auto base = input.mdspec();
    using Base = decltype(base);
    using E = dextents<int, 2>;
    using In = mdspec<typename Base::element_type, E, layout_stride, typename Base::accessor_type,
                      typename Base::data_descriptor_type>;
    In in{base.data_descriptor(), layout_stride::mapping<E>{E{count, 1}, std::array{stride, 1}}, base.accessor()};

    CudaTensor<float, 1> result(count);
    auto dest = result.mdspec();
    using Dest = decltype(dest);
    using Out = mdspec<float, dextents<OutIndex, 1>, layout_left, typename Dest::accessor_type,
                       typename Dest::data_descriptor_type>;
    Out out{dest.data_descriptor(), typename Out::mapping_type{dextents<OutIndex, 1>{count}}, dest.accessor()};
    auto op = sum_reduction_op<2, 1>{.axes = make_reduction_axes<2>(1)};
    ASSERT_EQ(try_kernel(CutensorBackend{}, op, out, in), KernelAttempt::success);
    auto actual = to_host(result);
    for (int i = 0; i < count; ++i)
      EXPECT_EQ(actual[i], host[i * stride]);
  };
  check.operator()<std::uint8_t>(2, 257); // The input stride would narrow to 1.
  check.operator()<std::int8_t>(3, 64);   // The stride fits, but the input span of 129 does not.
}

TEST_F(CutensorReduction, PackedPartitionAndSliceOffsetsCombineBeforeAlignmentCheck)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(10);
  for (index_type i = 0; i < 10; ++i)
    host[i] = 10 + i;
  auto storage = to_device(host, 0).release_storage();
  std::array<uni20::cuda::CudaBufferRange, 2> ranges{{{0, 1}, {1, 9}}};
  auto blocks = std::move(storage).partition(ranges);

  // The second block starts at byte 8. Slicing one more element into
  // that block restores 16-byte alignment for the same two-term sum.
  auto base = uni20::cuda::CudaBufferView<double const>{blocks[1]};
  using Spec = mdspec<const double, dextents<index_type, 3>, layout_stride,
                      uni20::cuda::CudaPointerAccessor<double const>, decltype(base)>;
  Spec::mapping_type mapping{Spec::extents_type{2, 2, 2}, std::array<index_type, 3>{1, 2, 4}};
  Spec odd{base, mapping, {}};
  Spec aligned{base.offset_by(1), mapping, {}};
  CudaMatrix<double> result(2, 2);
  auto out = result.mdspec();
  auto op = sum_reduction_op<3, 1>{.axes = make_reduction_axes<3>(2)};
  auto check = [&](index_type offset) {
    auto got = to_host(result);
    for (index_type j = 0; j < 2; ++j)
      for (index_type i = 0; i < 2; ++i)
      {
        auto const k = offset + i + 2 * j;
        EXPECT_EQ((got[i, j]), host[k] + host[k + 4]);
      }
  };
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, out, odd), KernelAttempt::unsupported_alignment);
  auto view = MdspecTensorView<Spec, Spec, CudaStorage>{odd, odd};
  sum(result, view, -1);
  check(1);
  ASSERT_EQ(try_kernel(CutensorBackend{}, op, out, aligned), KernelAttempt::success);
  check(2);
}

TEST_F(CutensorReduction, OffsetAndPaddedOutputInSharedBuffer)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(28);
  for (int i = 0; i < 28; ++i)
    host[i] = i + 1;
  auto device = to_device(host, 0);
  auto base = device.mdspec();
  auto view = [&]<std::size_t Rank>(std::size_t offset, std::array<index_type, Rank> dims,
                                    std::array<index_type, Rank> strides) {
    using Extents = dextents<index_type, Rank>;
    using Base = decltype(base);
    using Spec = mdspec<typename Base::element_type, Extents, layout_stride, typename Base::accessor_type,
                        typename Base::data_descriptor_type>;
    return Spec{base.data_descriptor().offset_by(offset), layout_stride::mapping<Extents>(Extents(dims), strides),
                base.accessor()};
  };
  auto make_input = [&](std::size_t offset) {
    return view(offset, std::array<index_type, 2>{2, 3}, std::array<index_type, 2>{2, 5});
  };
  auto input = make_input(2);
  auto odd_input = make_input(1);
  auto make_output = [&](std::size_t offset) {
    return view(offset, std::array<index_type, 1>{2}, std::array<index_type, 1>{3});
  };
  auto output = make_output(16);
  auto odd_output = make_output(17);
  auto overlap = make_output(4);
  auto op = sum_reduction_op<2, 1>{.axes = make_reduction_axes<2>(1)};
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, overlap, input), KernelAttempt::unsupported_instance);
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, output, odd_input), KernelAttempt::unsupported_alignment);
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, odd_output, input), KernelAttempt::unsupported_alignment);
  ASSERT_EQ(try_kernel(CutensorBackend{}, op, output, input), KernelAttempt::success);
  auto got = to_host(device);
  for (int i = 0; i < 28; ++i)
    EXPECT_EQ(got[i], i == 16 ? 3 + 8 + 13 : i == 19 ? 5 + 10 + 15 : i + 1);
}

TEST_F(CutensorReduction, ComplexSumKeepsIndependentComponents)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<cdouble, 2> host(2, 2);
  host[0, 0] = {2., std::numeric_limits<double>::infinity()};
  host[0, 1] = {-3., 1.};
  host[1, 0] = {std::numeric_limits<double>::quiet_NaN(), 4.};
  host[1, 1] = {1., 2.};
  auto input = to_device(host, 0);
  auto got = to_host(sum(CutensorBackend{}, input, 1));
  EXPECT_EQ(got[0].real(), -1.);
  EXPECT_EQ(got[0].imag(), std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isnan(got[1].real()));
  EXPECT_EQ(got[1].imag(), 6.);
}

TEST_F(CutensorReduction, AsyncResultAllocationWaitsForDeviceStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  Tensor<double, 2> host(3, 2);
  host[1, 1] = 9;
  async::Async<CudaMatrix<double>> input = to_device(host, 0);
  auto held = runtime.device_resources(0).streams().acquire();
  auto reduced = sum(input, 1);
  auto reader = reduced.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  auto got = to_host(reader.get_wait(scheduler));
  EXPECT_EQ(got[1], 9);
}

TEST_F(CutensorReduction, EmptyAxesAndHostScalarDispatch)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  CudaTensor<double, 3> empty(2, 0, 3);
  Tensor<double, 2> initial(2, 3);
  initial[1, 2] = 17.;
  auto output = to_device(initial, 0);
  sum(CutensorBackend{}, output, empty, 1);
  auto got = to_host(output);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      EXPECT_EQ((got[i, j]), 0.);
  EXPECT_EQ(sum(CutensorBackend{}, empty, 0).extent(0), 0);
  auto total = sum(CutensorBackend{}, empty);
  EXPECT_EQ(to_host(total)[], 0.);
  double host_output{};
  auto raw = mdspec_of(std::as_const(output));
  auto op = sum_reduction_op<2, 2>{.axes = all_reduction_axes<2>()};
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, op, host_output, raw), KernelTypeAcceptance::no);
}

TEST_F(CutensorReduction, AsyncCopyAndAxisSumWaitForDeviceStream)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(0));
  async::ScopedScheduler scoped(&scheduler);
  RowMajorTensor<double, 2> host(2, 3);
  host[0, 1] = 5;
  host[1, 2] = -3;
  async::Async<CudaMatrix<double, RowMajor>> input = to_device(host, 0);
  async::Async<CudaMatrix<double>> output = CudaMatrix<double>(2, 3);
  auto held = runtime.device_resources(0).streams().acquire();
  copy(output, input);
  auto reduced = sum(CutensorBackend{}, output, 0);
  auto reader = reduced.read();
  scheduler.run_all(async::ExternalWaitPolicy::allow);
  EXPECT_FALSE(reader.await_ready());
  EXPECT_EQ(scheduler.external_waits(), 1U);
  held = {};
  auto got = to_host(reader.get_wait(scheduler));
  EXPECT_EQ(got[0], 0);
  EXPECT_EQ(got[1], 5);
  EXPECT_EQ(got[2], -3);
}

TEST_F(CutensorReduction, ReductionKeepsSourcePlacementAndDeclinesMixedDevices)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "two CUDA devices required";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}});
  Tensor<double, 2> host(3, 2);
  host[2, 0] = 7.;
  auto input = to_device(host, 1);
  auto partial = sum(input, 0);
  auto total = sum(input);
  EXPECT_EQ(mdspec_of(total).data_descriptor().buffer().device().ordinal(), 1);
  EXPECT_EQ(mdspec_of(partial).data_descriptor().buffer().device().ordinal(), 1);
  EXPECT_EQ(to_host(partial)[0], 7.);
  Tensor<double, 1> sentinel(2);
  sentinel[0] = 42.;
  auto wrong = to_device(sentinel, 0);
  auto out = mdspec_of(wrong);
  auto in = mdspec_of(std::as_const(input));
  auto op = sum_reduction_op<2, 1>{.axes = make_reduction_axes<2>(0)};
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, out, in), KernelAttempt::incompatible_devices);
  EXPECT_EQ(to_host(wrong)[0], 42.);

  async::DebugCudaScheduler scheduler(uni20::cuda::Device::get(1));
  async::ScopedScheduler scoped(&scheduler);
  async::Async<CudaMatrix<double>> async_input = std::move(input);
  auto result = sum(async_input, 0);
  auto reader = result.read();
  auto const& ready = reader.get_wait(scheduler);
  EXPECT_EQ(mdspec_of(ready).data_descriptor().buffer().device().ordinal(), 1);
  EXPECT_EQ(to_host(ready)[0], 7.);
}
} // namespace
