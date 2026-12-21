#include "cuda_padded_scalar_view.hpp"

#include <uni20/async/debug_cuda_scheduler.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/async/copy.hpp>
#include <uni20/linalg/async/transform.hpp>
#include <uni20/linalg/backends/cuda/conjugate_inplace.hpp>
#include <uni20/linalg/backends/cuda/copy.hpp>
#include <uni20/linalg/backends/cuda/tiled_permutation.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/linalg/elementwise_functions.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/mdspan/mdspec.hpp>
#include <uni20/mdspan/repeat_axis.hpp>
#include <uni20/tensor/conjugate_inplace.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

using uni20::test::PaddedScalarLayout;

using extents_type = uni20::dextents<uni20::index_type, 2>;

template <class Tensor>
auto make_strided_mdspec(Tensor& tensor, std::size_t offset, extents_type extents,
                         std::array<uni20::index_type, 2> const& strides)
{
  auto base = tensor.mdspec();
  using base_type = decltype(base);
  using layout_type = uni20::layout_stride;
  using mapping_type = layout_type::mapping<extents_type>;
  using result_type = uni20::mdspec<typename base_type::element_type, extents_type, layout_type,
                                    typename base_type::accessor_type, typename base_type::data_descriptor_type>;
  return result_type{base.data_descriptor().offset_by(offset), mapping_type{extents, strides}, base.accessor()};
}

class CudaTransformTest : public ::testing::Test {
  protected:
    void SetUp() override
    {
      auto status = cudaGetDeviceCount(&device_count_);
      if (status != cudaSuccess)
      {
        cudaGetLastError();
        GTEST_SKIP() << "CUDA runtime unavailable: " << cudaGetErrorString(status);
      }
      if (device_count_ == 0) GTEST_SKIP() << "No CUDA devices available";
    }

    int device_count_ = 0;
};

using real_cuda_matrix = uni20::CudaTensor<double, 2>;
using const_real_cuda_mdspec = decltype(std::declval<real_cuda_matrix const&>().mdspec());
using mutable_real_cuda_mdspec = decltype(std::declval<real_cuda_matrix&>().mdspec());

static_assert(uni20::linalg::detail::cuda_reference::is_raw_mutable_cuda_mdspec<mutable_real_cuda_mdspec>);
static_assert(uni20::linalg::detail::cuda_reference::is_raw_const_cuda_mdspec<const_real_cuda_mdspec>);
static_assert(!uni20::linalg::detail::cuda_reference::is_raw_const_cuda_mdspec<mutable_real_cuda_mdspec>);
static_assert(!uni20::linalg::detail::cuda_reference::is_raw_mutable_cuda_mdspec<const_real_cuda_mdspec>);
static_assert(uni20::linalg::detail::cuda_reference::SupportedStatelessUnaryMdspecs<
              mutable_real_cuda_mdspec, const_real_cuda_mdspec, uni20::linalg::negate>);

template <std::size_t Rank, class Tensor>
auto cuda_strided_view(Tensor& tensor, std::array<uni20::index_type, Rank> const& extents,
                       std::array<uni20::index_type, Rank> const& strides)
{
  auto mutable_base = tensor.mdspec();
  auto const_base = std::as_const(tensor).mdspec();
  using mutable_base_type = decltype(mutable_base);
  using const_base_type = decltype(const_base);
  using view_extents = uni20::dextents<uni20::index_type, Rank>;
  using mapping_type = uni20::layout_stride::mapping<view_extents>;
  using mutable_type =
      uni20::mdspec<typename mutable_base_type::element_type, view_extents, uni20::layout_stride,
                    typename mutable_base_type::accessor_type, typename mutable_base_type::data_descriptor_type>;
  using const_type =
      uni20::mdspec<typename const_base_type::element_type, view_extents, uni20::layout_stride,
                    typename const_base_type::accessor_type, typename const_base_type::data_descriptor_type>;
  mapping_type const mapping(view_extents(extents), strides);
  return uni20::MdspecTensorView<mutable_type, const_type, uni20::CudaStorage>{
      mutable_type{mutable_base.data_descriptor(), mapping, mutable_base.accessor()},
      const_type{const_base.data_descriptor(), mapping, const_base.accessor()}};
}

// Rank-9 view with extent 2 and stride 3^k on axis k: no two axes merge, so the
// compact rank exceeds the kernel's eight dimensions.
constexpr std::size_t unmergeable_rank = 9;
constexpr std::size_t unmergeable_span = 19683; // 3^9

constexpr std::array<uni20::index_type, unmergeable_rank> unmergeable_extents()
{
  std::array<uni20::index_type, unmergeable_rank> extents{};
  extents.fill(2);
  return extents;
}

constexpr std::array<uni20::index_type, unmergeable_rank> unmergeable_strides()
{
  std::array<uni20::index_type, unmergeable_rank> strides{};
  uni20::index_type stride = 1;
  for (auto& value : strides)
  {
    value = stride;
    stride *= 3;
  }
  return strides;
}

// Offsets the view addresses: base-3 numbers whose digits are all 0 or 1.
bool is_unmergeable_view_offset(std::size_t offset)
{
  for (; offset != 0; offset /= 3)
  {
    if (offset % 3 == 2) return false;
  }
  return true;
}

template <class Tensor> auto element_at(Tensor const& tensor, std::size_t linear)
{
  std::array<uni20::index_type, unmergeable_rank> index{};
  for (auto& coordinate : index)
  {
    coordinate = static_cast<uni20::index_type>(linear % 2);
    linear /= 2;
  }
  return std::apply([&](auto... coordinate) { return tensor[coordinate...]; }, index);
}

TEST(CudaTransformPlanningTest, UnaryPlanDecodesDifferentPaddedStrides)
{
  using mapping_type = uni20::layout_stride::mapping<extents_type>;
  extents_type const extents{2, 3};
  mapping_type output_mapping{extents, std::array<uni20::index_type, 2>{1, 3}};
  mapping_type input_mapping{extents, std::array<uni20::index_type, 2>{4, 1}};
  double value = 0.0;
  uni20::mdspan output{&value, output_mapping};
  uni20::mdspan input{&value, input_mapping};
  uni20::linalg::detail::cuda_reference::LoweredElementwiseUnaryPlan plan;

  ASSERT_TRUE(uni20::linalg::detail::cuda_reference::try_make_elementwise_transform_plan<
              uni20::linalg::detail::cuda_reference::elementwise_arithmetic_maximum_rank>(output, plan, input));
  ASSERT_EQ(plan.index_kind, uni20::linalg::detail::cuda_reference::ElementwiseIndexKind::index_32);
  auto const& layout = plan.plan_32;
  EXPECT_EQ(layout.compact_rank, 2);
  EXPECT_EQ(layout.element_count, 6);
  EXPECT_EQ(layout.offsets(0), (std::array<std::int32_t, 2>{0, 0}));
  EXPECT_EQ(layout.offsets(1), (std::array<std::int32_t, 2>{1, 4}));
  EXPECT_EQ(layout.offsets(2), (std::array<std::int32_t, 2>{3, 1}));
  EXPECT_EQ(layout.offsets(5), (std::array<std::int32_t, 2>{7, 6}));
}

TEST(CudaTransformPlanningTest, RankZeroUnaryPlanVisitsOneElement)
{
  using scalar_extents = uni20::extents<uni20::index_type>;
  double output_value = 0.0;
  double input_value = 1.0;
  uni20::mdspan<double, scalar_extents> output{&output_value};
  uni20::mdspan<double const, scalar_extents> input{&input_value};
  uni20::linalg::detail::cuda_reference::LoweredElementwiseUnaryPlan plan;

  ASSERT_TRUE(uni20::linalg::detail::cuda_reference::try_make_elementwise_transform_plan<
              uni20::linalg::detail::cuda_reference::elementwise_arithmetic_maximum_rank>(output, plan, input));
  ASSERT_EQ(plan.index_kind, uni20::linalg::detail::cuda_reference::ElementwiseIndexKind::index_32);
  EXPECT_EQ(plan.plan_32.compact_rank, 0);
  EXPECT_EQ(plan.plan_32.element_count, 1);
  EXPECT_EQ(plan.plan_32.offsets(0), (std::array<std::int32_t, 2>{0, 0}));
}

TEST(CudaTransformPlanningTest, DimensionsBeyondTheKernelRankBecomeHostLoops)
{
  using extents_type = uni20::dextents<uni20::index_type, 10>;
  extents_type const extents{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
  double value = 0.0;
  // Column-major output from a row-major input: no two axes merge.
  uni20::mdspan<double, extents_type, uni20::layout_left> output{&value, extents};
  uni20::mdspan<double const, extents_type, uni20::layout_right> input{&value, extents};
  uni20::linalg::detail::cuda_reference::LoweredElementwiseUnaryPlan plan;

  ASSERT_TRUE(uni20::linalg::detail::cuda_reference::try_make_elementwise_transform_plan<
              uni20::linalg::detail::cuda_reference::elementwise_arithmetic_maximum_rank>(output, plan, input));
  EXPECT_EQ(plan.plan_32.compact_rank, 8);
  EXPECT_EQ(plan.plan_32.element_count, 256);
  ASSERT_EQ(plan.host_loop_dimensions.size(), 2);
  EXPECT_EQ(plan.element_count(), 1024);

  // Every element is visited exactly once across the host-loop slices.
  std::vector<int> output_hits(1024, 0);
  std::vector<int> input_hits(1024, 0);
  int slices = 0;
  plan.visit([&](auto const& slice) {
    ++slices;
    for (std::uint64_t index = 0; index < slice.element_count; ++index)
    {
      auto const offsets =
          slice.offsets(static_cast<typename std::remove_cvref_t<decltype(slice)>::logical_index_type>(index));
      ++output_hits[static_cast<std::size_t>(offsets[0])];
      ++input_hits[static_cast<std::size_t>(offsets[1])];
    }
  });
  EXPECT_EQ(slices, 4);
  EXPECT_EQ(std::count(output_hits.begin(), output_hits.end(), 1), 1024);
  EXPECT_EQ(std::count(input_hits.begin(), input_hits.end(), 1), 1024);
}

TEST(CudaTransformPlanningTest, BinaryPlanDecodesThreeIndependentMappings)
{
  using mapping_type = uni20::layout_stride::mapping<extents_type>;
  extents_type const extents{2, 3};
  mapping_type output_mapping{extents, std::array<uni20::index_type, 2>{1, 3}};
  mapping_type lhs_mapping{extents, std::array<uni20::index_type, 2>{4, 1}};
  mapping_type rhs_mapping{extents, std::array<uni20::index_type, 2>{5, 2}};
  double value = 0.0;
  uni20::mdspan output{&value, output_mapping};
  uni20::mdspan lhs{&value, lhs_mapping};
  uni20::mdspan rhs{&value, rhs_mapping};
  uni20::linalg::detail::cuda_reference::LoweredElementwiseBinaryPlan plan;

  ASSERT_TRUE(uni20::linalg::detail::cuda_reference::try_make_elementwise_transform_plan<
              uni20::linalg::detail::cuda_reference::elementwise_arithmetic_maximum_rank>(output, plan, lhs, rhs));
  ASSERT_EQ(plan.index_kind, uni20::linalg::detail::cuda_reference::ElementwiseIndexKind::index_32);
  auto const& layout = plan.plan_32;
  EXPECT_EQ(layout.compact_rank, 2);
  EXPECT_EQ(layout.element_count, 6);
  EXPECT_EQ(layout.offsets(0), (std::array<std::int32_t, 3>{0, 0, 0}));
  EXPECT_EQ(layout.offsets(1), (std::array<std::int32_t, 3>{1, 4, 5}));
  EXPECT_EQ(layout.offsets(2), (std::array<std::int32_t, 3>{3, 1, 2}));
  EXPECT_EQ(layout.offsets(5), (std::array<std::int32_t, 3>{7, 6, 9}));
}

TEST(CudaTransformPlanningTest, RegisteredCallablesHaveExactCudaTypeAcceptance)
{
  using negate_operation = uni20::linalg::transform_op<uni20::linalg::negate>;
  using square_operation = uni20::linalg::transform_op<uni20::linalg::square>;
  using reciprocal_operation = uni20::linalg::transform_op<uni20::linalg::reciprocal>;
  using scale_operation = uni20::linalg::transform_op<uni20::linalg::scale<double>>;
  using integer_scale_operation = uni20::linalg::transform_op<uni20::linalg::scale<int>>;
  using add_operation = uni20::linalg::transform_op<uni20::linalg::add>;
  using subtract_operation = uni20::linalg::transform_op<uni20::linalg::subtract>;
  using multiply_operation = uni20::linalg::transform_op<uni20::linalg::multiply>;
  using divide_operation = uni20::linalg::transform_op<uni20::linalg::divide>;
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, negate_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, scale_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, square_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, reciprocal_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ(
      (uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, integer_scale_operation,
                                                      mutable_real_cuda_mdspec, const_real_cuda_mdspec>()),
      uni20::linalg::KernelTypeAcceptance::no);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, add_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec,
                                                            const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, subtract_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec,
                                                            const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, multiply_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec,
                                                            const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);
  EXPECT_EQ((uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, divide_operation,
                                                            mutable_real_cuda_mdspec, const_real_cuda_mdspec,
                                                            const_real_cuda_mdspec>()),
            uni20::linalg::KernelTypeAcceptance::maybe);

  auto function = [](double value) { return 2.0 * value; };
  using unregistered_operation = uni20::linalg::transform_op<decltype(function)>;
  auto const unregistered =
      uni20::linalg::detail::backend_type_acceptance<uni20::linalg::CudaReferenceBackend, unregistered_operation,
                                                     mutable_real_cuda_mdspec, const_real_cuda_mdspec>();
  EXPECT_EQ(unregistered, uni20::linalg::KernelTypeAcceptance::no);
}

TEST_F(CudaTransformTest, ElementwiseOperationsCoverRanksBeyondTheKernelRank)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  uni20::Tensor<double, unmergeable_rank> host(2, 2, 2, 2, 2, 2, 2, 2, 2);
  for (std::size_t linear = 0; linear < 512; ++linear)
    host.mdspan().data_handle()[linear] = 1.0 + static_cast<double>(linear);
  auto const input = uni20::to_device(host, 0);

  using row_major_tensor = uni20::CudaTensor<double, unmergeable_rank, uni20::RowMajor>;
  row_major_tensor copied(resources, 2, 2, 2, 2, 2, 2, 2, 2, 2);
  uni20::copy(copied, input);
  row_major_tensor negated(resources, 2, 2, 2, 2, 2, 2, 2, 2, 2);
  uni20::assign_transform(negated, uni20::linalg::negate{}, input);
  auto const copied_result = uni20::to_host(copied);
  auto const negated_result = uni20::to_host(negated);
  for (std::size_t linear = 0; linear < 512; ++linear)
  {
    EXPECT_DOUBLE_EQ(element_at(copied_result, linear), element_at(host, linear));
    EXPECT_DOUBLE_EQ(element_at(negated_result, linear), -element_at(host, linear));
  }

  uni20::CudaTensor<double, 1> storage(resources, unmergeable_span);
  auto view = cuda_strided_view<unmergeable_rank>(storage, unmergeable_extents(), unmergeable_strides());
  uni20::fill(view.backend_selector(), view, 2.0);
  uni20::transform_inplace(view, uni20::linalg::scale{3.0});
  auto const filled = uni20::to_host(storage);
  for (std::size_t offset = 0; offset < unmergeable_span; ++offset)
    ASSERT_DOUBLE_EQ(filled[offset], is_unmergeable_view_offset(offset) ? 6.0 : 0.0) << "offset " << offset;

  uni20::Tensor<uni20::complex<double>, 1> complex_host(unmergeable_span);
  for (std::size_t offset = 0; offset < unmergeable_span; ++offset)
    complex_host[offset] = uni20::complex<double>{1.0, static_cast<double>(offset)};
  auto complex_storage = uni20::to_device(complex_host, 0);
  auto complex_view =
      cuda_strided_view<unmergeable_rank>(complex_storage, unmergeable_extents(), unmergeable_strides());
  uni20::conjugate_inplace(complex_view.backend_selector(), complex_view);
  auto const conjugated = uni20::to_host(complex_storage);
  for (std::size_t offset = 0; offset < unmergeable_span; ++offset)
  {
    auto const expected = is_unmergeable_view_offset(offset) ? uni20::conj(complex_host[offset]) : complex_host[offset];
    ASSERT_EQ(conjugated[offset], expected) << "offset " << offset;
  }
}

TEST_F(CudaTransformTest, ScalesByRetainedFactor)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 1> host_input(3);
  host_input[0] = 1.0;
  host_input[1] = -2.0;
  host_input[2] = 3.5;

  auto input = uni20::to_device(host_input, 0);
  uni20::CudaTensor<double, 1> output(runtime.device_resources(0), 3);

  uni20::assign_transform(output, uni20::linalg::scale{2.5}, input);

  auto result = uni20::to_host(output);
  EXPECT_DOUBLE_EQ(result[0], 2.5);
  EXPECT_DOUBLE_EQ(result[1], -5.0);
  EXPECT_DOUBLE_EQ(result[2], 8.75);
}

TEST_F(CudaTransformTest, FillsRealAndComplexStridedTensors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::CudaTensor<double, 2> real(runtime.device_resources(0), 2, 3);
  uni20::CudaTensor<uni20::cfloat, 2> complex(runtime.device_resources(0), 2, 3);

  uni20::fill(real, 2.5);
  uni20::fill(complex, uni20::cfloat{-1.0F, 3.0F});

  auto real_result = uni20::to_host(real);
  auto complex_result = uni20::to_host(complex);
  for (uni20::index_type column = 0; column < 3; ++column)
  {
    for (uni20::index_type row = 0; row < 2; ++row)
    {
      EXPECT_DOUBLE_EQ((real_result[row, column]), 2.5);
      EXPECT_EQ((complex_result[row, column]), (uni20::cfloat{-1.0F, 3.0F}));
    }
  }
}

TEST_F(CudaTransformTest, UpdatesScaleAddAndAxpyInPlace)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 1> host_lhs(3);
  uni20::Tensor<double, 1> host_rhs(3);
  host_lhs[0] = 1.0;
  host_lhs[1] = -2.0;
  host_lhs[2] = 3.0;
  host_rhs[0] = 4.0;
  host_rhs[1] = 5.0;
  host_rhs[2] = -6.0;
  auto lhs = uni20::to_device(host_lhs, 0);
  auto rhs = uni20::to_device(host_rhs, 0);

  uni20::transform_inplace(lhs, uni20::linalg::scale{2.0});
  uni20::transform_inplace(lhs, uni20::linalg::add{}, rhs);
  uni20::transform_inplace(lhs, uni20::linalg::add_scaled{-0.5}, rhs);

  auto result = uni20::to_host(lhs);
  EXPECT_DOUBLE_EQ(result[0], 4.0);
  EXPECT_DOUBLE_EQ(result[1], -1.5);
  EXPECT_DOUBLE_EQ(result[2], 3.0);
}

TEST_F(CudaTransformTest, ScalesComplexValuesByRealAndComplexFactors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<uni20::cfloat, 1> host_input(2);
  host_input[0] = uni20::cfloat{1.0F, 2.0F};
  host_input[1] = uni20::cfloat{-3.0F, 4.0F};

  auto input = uni20::to_device(host_input, 0);
  uni20::CudaTensor<uni20::cfloat, 1> real_scaled(runtime.device_resources(0), 2);
  uni20::CudaTensor<uni20::cfloat, 1> complex_scaled(runtime.device_resources(0), 2);

  uni20::assign_transform(real_scaled, uni20::linalg::scale{2.0F}, input);
  uni20::assign_transform(complex_scaled, uni20::linalg::scale{uni20::cfloat{0.0F, 1.0F}}, input);

  auto real_result = uni20::to_host(real_scaled);
  auto complex_result = uni20::to_host(complex_scaled);
  EXPECT_EQ(real_result[0], (uni20::cfloat{2.0F, 4.0F}));
  EXPECT_EQ(real_result[1], (uni20::cfloat{-6.0F, 8.0F}));
  EXPECT_EQ(complex_result[0], (uni20::cfloat{-2.0F, 1.0F}));
  EXPECT_EQ(complex_result[1], (uni20::cfloat{-4.0F, -3.0F}));
}

TEST_F(CudaTransformTest, AppliesRegisteredUnaryArithmetic)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 1> host_input(3);
  host_input[0] = 2.0;
  host_input[1] = -4.0;
  host_input[2] = 0.5;

  auto input = uni20::to_device(host_input, 0);
  uni20::CudaTensor<double, 1> squared(runtime.device_resources(0), 3);
  uni20::CudaTensor<double, 1> reciprocals(runtime.device_resources(0), 3);
  uni20::assign_transform(squared, uni20::linalg::square{}, input);
  uni20::assign_transform(reciprocals, uni20::linalg::reciprocal{}, input);

  auto squared_result = uni20::to_host(squared);
  auto reciprocal_result = uni20::to_host(reciprocals);
  EXPECT_DOUBLE_EQ(squared_result[0], 4.0);
  EXPECT_DOUBLE_EQ(squared_result[1], 16.0);
  EXPECT_DOUBLE_EQ(squared_result[2], 0.25);
  EXPECT_DOUBLE_EQ(reciprocal_result[0], 0.5);
  EXPECT_DOUBLE_EQ(reciprocal_result[1], -0.25);
  EXPECT_DOUBLE_EQ(reciprocal_result[2], 2.0);
}

TEST_F(CudaTransformTest, AppliesRegisteredBinaryArithmetic)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 1> host_lhs(3);
  uni20::Tensor<double, 1> host_rhs(3);
  host_lhs[0] = 2.0;
  host_lhs[1] = -4.0;
  host_lhs[2] = 8.0;
  host_rhs[0] = 0.5;
  host_rhs[1] = 2.0;
  host_rhs[2] = -4.0;

  auto lhs = uni20::to_device(host_lhs, 0);
  auto rhs = uni20::to_device(host_rhs, 0);
  uni20::CudaTensor<double, 1> differences(runtime.device_resources(0), 3);
  uni20::CudaTensor<double, 1> products(runtime.device_resources(0), 3);
  uni20::CudaTensor<double, 1> quotients(runtime.device_resources(0), 3);
  uni20::assign_transform(differences, uni20::linalg::subtract{}, lhs, rhs);
  uni20::assign_transform(products, uni20::linalg::multiply{}, lhs, rhs);
  uni20::assign_transform(quotients, uni20::linalg::divide{}, lhs, rhs);

  auto difference_result = uni20::to_host(differences);
  auto product_result = uni20::to_host(products);
  auto quotient_result = uni20::to_host(quotients);
  EXPECT_DOUBLE_EQ(difference_result[0], 1.5);
  EXPECT_DOUBLE_EQ(difference_result[1], -6.0);
  EXPECT_DOUBLE_EQ(difference_result[2], 12.0);
  EXPECT_DOUBLE_EQ(product_result[0], 1.0);
  EXPECT_DOUBLE_EQ(product_result[1], -8.0);
  EXPECT_DOUBLE_EQ(product_result[2], -32.0);
  EXPECT_DOUBLE_EQ(quotient_result[0], 4.0);
  EXPECT_DOUBLE_EQ(quotient_result[1], -2.0);
  EXPECT_DOUBLE_EQ(quotient_result[2], -2.0);
}

TEST_F(CudaTransformTest, AppliesRegisteredComplexArithmetic)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<uni20::cfloat, 1> host_lhs(2);
  uni20::Tensor<uni20::cfloat, 1> host_rhs(2);
  host_lhs[0] = uni20::cfloat{0.0F, 1.0F};
  host_lhs[1] = uni20::cfloat{2.0F, 0.0F};
  host_rhs[0] = uni20::cfloat{0.0F, -1.0F};
  host_rhs[1] = uni20::cfloat{0.5F, 0.0F};

  auto lhs = uni20::to_device(host_lhs, 0);
  auto rhs = uni20::to_device(host_rhs, 0);
  uni20::CudaTensor<uni20::cfloat, 1> squared(runtime.device_resources(0), 2);
  uni20::CudaTensor<uni20::cfloat, 1> reciprocals(runtime.device_resources(0), 2);
  uni20::CudaTensor<uni20::cfloat, 1> products(runtime.device_resources(0), 2);
  uni20::CudaTensor<uni20::cfloat, 1> quotients(runtime.device_resources(0), 2);
  uni20::assign_transform(squared, uni20::linalg::square{}, lhs);
  uni20::assign_transform(reciprocals, uni20::linalg::reciprocal{}, lhs);
  uni20::assign_transform(products, uni20::linalg::multiply{}, lhs, rhs);
  uni20::assign_transform(quotients, uni20::linalg::divide{}, lhs, rhs);

  auto squared_result = uni20::to_host(squared);
  auto reciprocal_result = uni20::to_host(reciprocals);
  auto product_result = uni20::to_host(products);
  auto quotient_result = uni20::to_host(quotients);
  EXPECT_EQ(squared_result[0], (uni20::cfloat{-1.0F, 0.0F}));
  EXPECT_EQ(squared_result[1], (uni20::cfloat{4.0F, 0.0F}));
  EXPECT_EQ(reciprocal_result[0], (uni20::cfloat{0.0F, -1.0F}));
  EXPECT_EQ(reciprocal_result[1], (uni20::cfloat{0.5F, 0.0F}));
  EXPECT_EQ(product_result[0], (uni20::cfloat{1.0F, 0.0F}));
  EXPECT_EQ(product_result[1], (uni20::cfloat{1.0F, 0.0F}));
  EXPECT_EQ(quotient_result[0], (uni20::cfloat{-1.0F, 0.0F}));
  EXPECT_EQ(quotient_result[1], (uni20::cfloat{4.0F, 0.0F}));
}

TEST_F(CudaTransformTest, AddsInputsWithDifferentCanonicalLayouts)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 2> host_lhs(2, 3);
  uni20::RowMajorTensor<double, 2> host_rhs(2, 3);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
    {
      host_lhs[row, column] = 10.0 * row + column;
      host_rhs[row, column] = 100.0 + 2.0 * row + 3.0 * column;
    }

  auto lhs = uni20::to_device(host_lhs, 0);
  auto rhs = uni20::to_device(host_rhs, 0);
  real_cuda_matrix output(runtime.device_resources(0), 2, 3);

  uni20::assign_transform(output, uni20::linalg::add{}, lhs, rhs);

  auto result = uni20::to_host(output);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      EXPECT_DOUBLE_EQ((result[row, column]), (100.0 + 12.0 * row + 4.0 * column));
}

TEST_F(CudaTransformTest, BinaryAddSharesOneLeaseForRepeatedInput)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  uni20::Tensor<double, 1> host_input(3);
  host_input[0] = 1.0;
  host_input[1] = 2.0;
  host_input[2] = 3.0;

  auto input = uni20::to_device(host_input, 0);
  uni20::CudaTensor<double, 1> output(runtime.device_resources(0), 3);
  uni20::assign_transform(output, uni20::linalg::add{}, input, input);

  auto result = uni20::to_host(output);
  EXPECT_DOUBLE_EQ(result[0], 2.0);
  EXPECT_DOUBLE_EQ(result[1], 4.0);
  EXPECT_DOUBLE_EQ(result[2], 6.0);
}

TEST_F(CudaTransformTest, NegatesDifferentCanonicalLayouts)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::RowMajorTensor<double, 2> host_input(2, 3);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      host_input[row, column] = 10.0 * row + column + 1.0;

  auto input = uni20::to_device(host_input, 0);
  real_cuda_matrix output(runtime.device_resources(0), 2, 3);

  uni20::assign_transform(output, uni20::linalg::negate{}, input);

  auto result = uni20::to_host(output);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      EXPECT_DOUBLE_EQ((result[row, column]), -(10.0 * row + column + 1.0));
}

TEST_F(CudaTransformTest, NegatesComplexExecutionValues)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<uni20::cfloat, 1> host_input(3);
  host_input[0] = uni20::cfloat{1.0F, 2.0F};
  host_input[1] = uni20::cfloat{-3.0F, 4.0F};
  host_input[2] = uni20::cfloat{5.0F, -6.0F};

  auto input = uni20::to_device(host_input, 0);
  uni20::CudaTensor<uni20::cfloat, 1> output(runtime.device_resources(0), 3);

  uni20::assign_transform(output, uni20::linalg::negate{}, input);

  auto result = uni20::to_host(output);
  EXPECT_EQ(result[0], (uni20::cfloat{-1.0F, -2.0F}));
  EXPECT_EQ(result[1], (uni20::cfloat{3.0F, -4.0F}));
  EXPECT_EQ(result[2], (uni20::cfloat{-5.0F, 6.0F}));
}

TEST_F(CudaTransformTest, HandlesPaddedMappingsAndBufferOffsets)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  uni20::Tensor<double, 1> host_input(12);
  for (std::size_t index = 0; index < 12; ++index)
    host_input[index] = static_cast<double>(index + 1);
  uni20::Tensor<double, 1> host_output(12);
  for (std::size_t index = 0; index < 12; ++index)
    host_output[index] = 0.0;

  auto input_storage = uni20::to_device(host_input, 0);
  auto output_storage = uni20::to_device(host_output, 0);
  auto output = make_strided_mdspec(output_storage, 1, extents_type{2, 3}, std::array<uni20::index_type, 2>{1, 4});
  auto input =
      make_strided_mdspec(std::as_const(input_storage), 2, extents_type{2, 3}, std::array<uni20::index_type, 2>{4, 1});

  uni20::linalg::dispatch_kernel(uni20::linalg::CudaReferenceBackend{},
                                 uni20::linalg::transform_op{uni20::linalg::negate{}}, output, input);

  auto result = uni20::to_host(output_storage);
  std::array<bool, 12> written{};
  for (auto index : {1U, 2U, 5U, 6U, 9U, 10U})
    written[index] = true;
  std::array<std::size_t, 6> const input_indices{2, 6, 3, 7, 4, 8};
  std::size_t input_index = 0;
  for (std::size_t index = 0; index < 12; ++index)
  {
    if (written[index])
      EXPECT_DOUBLE_EQ(result[index], -host_input[input_indices[input_index++]]);
    else
      EXPECT_DOUBLE_EQ(result[index], 0.0);
  }
}

TEST_F(CudaTransformTest, SameOffsetOverwriteDeclinesBeforeAccess)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  real_cuda_matrix tensor(runtime.device_resources(0), 2, 2);
  auto output = tensor.mdspec();
  auto input = std::as_const(tensor).mdspec();

  auto plan = uni20::linalg::detail::cuda_reference::prepare_stateless_unary<uni20::linalg::negate>(output, input);

  EXPECT_EQ(plan.attempt, uni20::linalg::KernelAttempt::unsupported_instance);
  EXPECT_TRUE(plan.has_work);
}

TEST_F(CudaTransformTest, MultiplyAddUsesFourMappingsAndSharesRepeatedAllocations)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<double, 1> host(48);
  for (index_type i = 0; i < host.extent(0); ++i)
    host[i] = double(i + 1);
  auto dst_store = to_device(host, 0);
  auto inputs = to_device(host, 0);
  extents_type shape{2, 3};
  auto dst = make_strided_mdspec(dst_store, 2, shape, {1, 4});
  auto x = make_strided_mdspec(std::as_const(inputs), 1, shape, {5, 1});
  auto y = make_strided_mdspec(std::as_const(dst_store), 20, shape, {8, 2});
  auto z = make_strided_mdspec(std::as_const(inputs), 12, shape, {1, 5});
  dispatch_kernel(CudaReferenceBackend{}, transform_op{multiply_add{}}, dst, x, y, z);
  auto expected = host;
  for (index_type row = 0; row < 2; ++row)
    for (index_type col = 0; col < 3; ++col)
      expected[2 + row + 4 * col] = host[1 + row * 5 + col] * host[20 + row * 8 + col * 2] + host[12 + row + 5 * col];
  auto got = to_host(dst_store);
  for (index_type i = 0; i < host.extent(0); ++i)
    EXPECT_EQ(got[i], expected[i]) << i;
}

TEST_F(CudaTransformTest, MultiplyAddOverwritesComplexScalarAndEmptyTensor)
{
  using namespace uni20;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  ScalarTensor<cdouble> host;
  host[] = cdouble{2, -1};
  auto x = to_device(host, 0);
  CudaTensor<cdouble, 0> result(device, extents<index_type>{});
  fill(result, cdouble{std::numeric_limits<double>::quiet_NaN(), 0});
  assign_transform(result, linalg::multiply_add{}, x, x, x);
  EXPECT_EQ(to_host(result)[], (cdouble{5, -5}));
  CudaMatrix<float> empty(device, 3, 0), out(device, 3, 0);
  assign_transform(out, linalg::multiply_add{}, empty, empty, empty);
  EXPECT_EQ(out.size(), 0U);
}

TEST(CudaTransformPlanningTest, LastMultiplyAddOperandCanRequireWideOffsets)
{
  using namespace uni20;
  using namespace uni20::linalg::detail::cuda_reference;
  using Map = layout_stride::mapping<extents_type>;
  extents_type shape{2, 2};
  auto run = [&](index_type stride) {
    double value{};
    mdspan dense(&value, Map{shape, std::array<index_type, 2>{1, 2}});
    mdspan last(&value, Map{shape, std::array<index_type, 2>{1, stride}});
    LoweredStridedElementwisePlan<4, 8> plan;
    EXPECT_TRUE(try_make_elementwise_transform_plan<8>(dense, plan, dense, dense, last));
    plan.visit([&](auto const& payload) { EXPECT_EQ(payload.offsets(3)[3], stride + 1); });
    return plan.index_kind;
  };
  index_type limit = std::numeric_limits<std::int32_t>::max();
  EXPECT_EQ(run(limit - 1), ElementwiseIndexKind::index_32);
  EXPECT_EQ(run(limit), ElementwiseIndexKind::index_64);
}

TEST_F(CudaTransformTest, AsyncMultiplyAddConsumesPendingEpochBeforeDownload)
{
  using namespace uni20;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::DebugCudaScheduler scheduler;
  async::ScopedScheduler scope(&scheduler);
  Tensor<float, 1> host(3);
  for (index_type i = 0; i < 3; ++i)
    host[i] = float(i + 1);
  async::Async<CudaTensor<float, 1>> input = to_device(host, 0);
  async::Async<CudaTensor<float, 1>> out;
  transform_inplace(input, linalg::scale{2.0f});
  assign_transform(out, linalg::multiply_add{}, input, input, input);
  auto result = to_host(out);
  auto const& got = result.get_wait(scheduler);
  for (index_type i = 0; i < 3; ++i)
    EXPECT_EQ(got[i], (2 * host[i]) * (2 * host[i]) + 2 * host[i]);
}
TEST(CudaTransformPlanningTest, AcquiresOneStrongestGuardPerDistinctBuffer)
{
  using namespace uni20::linalg::detail::cuda_reference;
  struct Buffer
  {
      int writes = 0;
      mutable int reads = 0;
      int storage{};
  } out, x, y;
  struct Read
  {
      int const* ptr;
      int const* data() const { return ptr; }
  };
  struct Write
  {
      int* ptr;
      int* data() const { return ptr; }
  };
  std::array<Buffer const*, 5> inputs{&x, &out, &x, &y, &out};
  with_transform_buffer_access(
      out, inputs,
      [](Buffer& b) {
        ++b.writes;
        return Write{&b.storage};
      },
      [](Buffer const& b) {
        ++b.reads;
        return Read{&b.storage};
      },
      [&](auto& writer, auto& readers, auto const& bases) {
        EXPECT_EQ(writer.data(), &out.storage);
        EXPECT_EQ(std::count_if(readers.begin(), readers.end(), [](auto const& r) { return r.has_value(); }), 2);
        for (std::size_t i = 0; i < inputs.size(); ++i)
          EXPECT_EQ(bases[i], &inputs[i]->storage);
      });
  EXPECT_EQ(out.writes, 1);
  EXPECT_EQ(out.reads, 0);
  EXPECT_EQ(x.writes, 0);
  EXPECT_EQ(x.reads, 1);
  EXPECT_EQ(y.writes, 0);
  EXPECT_EQ(y.reads, 1);
}

TEST_F(CudaTransformTest, ConjugatedInputsRespectIndependentLayoutsAndComplexCoefficients)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  using S = cdouble;
  Tensor<S, 1> host(64);
  for (index_type i = 0; i < 64; ++i)
    host[i] = S(double(i - 11), double(3 - i));
  auto allocation = to_device(host, 0);
  auto other = to_device(host, 0);
  auto dst = make_strided_mdspec(allocation, 1, extents_type{2, 3}, {1, 5});
  auto x = make_strided_mdspec(std::as_const(allocation), 27, extents_type{2, 3}, {4, 1});
  auto y = make_strided_mdspec(std::as_const(other), 3, extents_type{2, 3}, {1, 6});
  auto cx = uni20::conj(x), cy = uni20::conj(y);
  auto expected = host;
  auto check = [&](auto operation, auto&& at, auto&... input) {
    dispatch_kernel(CudaReferenceBackend{}, operation, dst, input...);
    for (index_type r = 0; r < 2; ++r)
      for (index_type c = 0; c < 3; ++c)
      {
        auto i = 1 + r + 5 * c;
        expected[i] = at(expected[i], host[27 + 4 * r + c], host[3 + r + 6 * c]);
      }
    auto got = to_host(allocation);
    for (index_type i = 0; i < 64; ++i)
      ASSERT_EQ(got[i], expected[i]) << i;
  };
  S const factor{-2, 3};
  check(transform_op{scale{factor}}, [&](S, S x, S) { return factor * uni20::conj(x); }, cx);
  check(transform_op{square{}}, [](S, S, S y) { return uni20::conj(y) * uni20::conj(y); }, cy);
  check(transform_op{multiply_add{}}, [](S, S x, S y) { return uni20::conj(y) * x + uni20::conj(x); }, cy, x, cx);
  check(transform_inplace_op{axpby{factor, S{2}}}, [&](S d, S x, S) { return factor * uni20::conj(x) + S{2} * d; }, cx);
  check(transform_inplace_op{add_scaled{0.5}}, [](S d, S, S y) { return d + 0.5 * uni20::conj(y); }, cy);
  check(transform_op{subtract{}}, [](S, S x, S y) { return x - uni20::conj(y); }, x, cy);
}

TEST_F(CudaTransformTest, LvalueCoefficientsOnRawAndConjugatedInputs)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<cfloat, 1> host(1);
  host[0] = cfloat{3, -4};
  auto input = to_device(host, 0);
  CudaTensor<cfloat, 1> output(runtime.device_resources(0), 1);
  auto raw = std::as_const(input).mdspec();
  auto conjugated = uni20::conj(raw);
  auto dst = output.mdspec();

  auto check = [&](auto& src, cfloat x, auto& factor, auto& alpha, auto& beta) {
    dispatch_kernel(CudaReferenceBackend{}, transform_op{scale{factor}}, dst, src);
    EXPECT_EQ(to_host(output)[0], factor * x);
    dispatch_kernel(CudaReferenceBackend{}, transform_inplace_op{add_scaled{factor}}, dst, src);
    auto const y = factor * x + factor * x;
    EXPECT_EQ(to_host(output)[0], y);
    dispatch_kernel(CudaReferenceBackend{}, transform_inplace_op{axpby{alpha, beta}}, dst, src);
    EXPECT_EQ(to_host(output)[0], alpha * x + beta * y);
  };
  float factor = 2;
  cfloat alpha{1, -2}, beta{-3, 1};
  check(raw, host[0], factor, alpha, beta);
  check(conjugated, uni20::conj(host[0]), factor, alpha, beta);
  check(raw, host[0], std::as_const(factor), std::as_const(alpha), std::as_const(beta));
  check(conjugated, uni20::conj(host[0]), std::as_const(factor), std::as_const(alpha), std::as_const(beta));
}

TEST_F(CudaTransformTest, SeparateSameOffsetDeclinesAndExplicitUpdateOwnsTheDestination)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  ScalarTensor<cfloat> host;
  host[] = cfloat{3, -4};
  auto scalar = to_device(host, 0);
  auto dst = scalar.mdspec();
  auto input = std::as_const(scalar).mdspec();
  auto conjugated = uni20::conj(input);
  // A derived pointer accessor still presents a different execution type.
  struct Unregistered : uni20::cuda::CudaPointerAccessor<cfloat const>
  {};
  using In = decltype(input);
  using Custom = mdspec<cfloat const, typename In::extents_type, typename In::layout_type, Unregistered,
                        typename In::data_descriptor_type>;
  Custom custom{input.data_descriptor(), input.mapping(), Unregistered{}};
  EXPECT_EQ(probe_dispatch_kernel(CudaReferenceBackend{}, transform_op{scale{2.f}}, dst, custom),
            KernelTypeAcceptance::no);
  EXPECT_EQ(probe_dispatch_kernel(CudaReferenceBackend{}, transform_op{std::identity{}}, dst, conjugated),
            KernelTypeAcceptance::no);
  {
    auto held = runtime.device_resources(0).streams().acquire();
    EXPECT_EQ(try_kernel(CudaTilingBackend{}, transform_op{scale{1.f}}, dst, input),
              KernelAttempt::unsupported_instance);
    EXPECT_EQ(try_kernel(CudaTilingBackend{}, copy_op{}, dst, input), KernelAttempt::success);
    EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{scale{1.f}}, dst, input),
              KernelAttempt::unsupported_instance);
    EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{square{}}, dst, conjugated),
              KernelAttempt::unsupported_instance);
    EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_inplace_op{add{}}, dst, conjugated),
              KernelAttempt::unsupported_instance);
  }
  CudaTensor<cfloat, 0> out(runtime.device_resources(0), extents<index_type>{});
  assign_transform(CudaReferenceBackend{}, out, scale{2.f}, uni20::conj(scalar));
  EXPECT_EQ(to_host(out)[], 2.f * uni20::conj(host[]));
  transform_inplace(CudaReferenceBackend{}, scalar, scale{-2.f});
  EXPECT_EQ(to_host(scalar)[], -2.f * host[]);
  CudaTensor<cfloat, 1> empty(runtime.device_resources(0), 0), empty_out(runtime.device_resources(0), 0);
  auto empty_input = uni20::conj(std::as_const(empty).mdspec());
  auto empty_dst = empty_out.mdspec();
  auto held = runtime.device_resources(0).streams().acquire();
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{scale{2.f}}, empty_dst, empty_input),
            KernelAttempt::success);
}

TEST_F(CudaTransformTest, BroadcastInputsAtEveryRegisteredOverwriteArityAndInUpdates)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  constexpr index_type rows = 35, cols = 37, pitch = rows + 2;
  extents_type const shape{rows, cols};
  Tensor<double, 1> factors(cols), values(rows * cols);
  for (index_type c = 0; c < cols; ++c)
    factors[c] = c - 7;
  for (index_type k = 0; k < rows * cols; ++k)
    values[k] = k + 2;
  auto device_factors = to_device(factors, 0), device_values = to_device(values, 0);
  auto repeated = uni20::detail::repeat_first_axis(std::as_const(device_factors).mdspec(), shape);
  auto matrix = make_strided_mdspec(std::as_const(device_values), 0, shape, {cols, 1});
  CudaTensor<double, 1> storage(runtime.device_resources(0), pitch * cols);
  auto out = make_strided_mdspec(storage, 1, shape, {1, pitch});
  auto run = [&](auto backend) {
    constexpr double padding = -12345;
    fill(storage, padding);
    auto check = [&](auto expected) {
      auto result = to_host(storage);
      for (index_type c = 0; c < cols; ++c)
      {
        EXPECT_EQ(result[pitch * c], padding);
        EXPECT_EQ(result[pitch * c + rows + 1], padding);
        for (index_type r = 0; r < rows; ++r)
          ASSERT_EQ(result[1 + r + pitch * c], expected(factors[c], values[r * cols + c])) << r << ", " << c;
      }
    };
    dispatch_kernel(backend, transform_op{negate{}}, out, repeated);
    check([](double x, double) { return -x; });
    dispatch_kernel(backend, transform_op{subtract{}}, out, matrix, repeated);
    check([](double x, double y) { return y - x; });
    dispatch_kernel(backend, transform_op{multiply_add{}}, out, repeated, matrix, repeated);
    check([](double x, double y) { return x * y + x; });
    dispatch_kernel(backend, transform_inplace_op{axpby{2., -1.}}, out, repeated);
    check([](double x, double y) { return 2 * x - (x * y + x); });
  };
  {
    SCOPED_TRACE("CudaReferenceBackend");
    run(CudaReferenceBackend{});
  }
  {
    SCOPED_TRACE("CudaTilingBackend");
    run(CudaTilingBackend{});
  }
}

TEST_F(CudaTransformTest, SpectralWeightsUseTheBroadcastReferenceAndRetainedTolerance)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(4);
  host[0] = 0;
  host[1] = 1;
  host[2] = 4;
  host[3] = 16;
  auto input = to_device(host, 0);
  CudaTensor<double, 1> output(runtime.device_resources(0), 4);
  auto out = output.mdspec();
  auto in = std::as_const(input).mdspec();
  auto reference = uni20::detail::repeat_vector_element(in, 3);
  for (double tolerance : {0.0625, 0.25})
  {
    dispatch_kernel(CudaReferenceBackend{}, transform_op{relative_inverse_sqrt{tolerance}}, out, in, reference);
    auto result = to_host(output);
    EXPECT_EQ(result[0], 0.);
    EXPECT_EQ(result[1], 0.);
    EXPECT_EQ(result[2], tolerance == 0.25 ? 0. : 0.5);
    EXPECT_EQ(result[3], 0.25);
  }
}

TEST_F(CudaTransformTest, ConjugatedBroadcastRetainsScaleAndObservesEachInputAccessor)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<cfloat, 1> host(3);
  for (index_type c = 0; c < 3; ++c)
    host[c] = cfloat{float(c - 1), float(2 + c)};
  auto input = to_device(host, 0);
  CudaMatrix<cfloat> result(runtime.device_resources(0), 2, 3);
  auto out = result.mdspec();
  auto repeated = uni20::detail::repeat_first_axis(std::as_const(input).mdspec(), out.extents());
  auto conjugated = uni20::conj(repeated);
  cfloat const alpha{2, -3};
  dispatch_kernel(CudaReferenceBackend{}, transform_op{scale{alpha}}, out, conjugated);
  auto scaled = to_host(result);
  dispatch_kernel(CudaReferenceBackend{}, transform_op{multiply_add{}}, out, repeated, conjugated, conjugated);
  auto combined = to_host(result);
  for (index_type r = 0; r < 2; ++r)
    for (index_type c = 0; c < 3; ++c)
    {
      auto const x = uni20::conj(host[c]);
      EXPECT_EQ((scaled[r, c]), alpha * x);
      EXPECT_EQ((combined[r, c]), host[c] * x + x);
    }
}

TEST_F(CudaTransformTest, ScalarTiledMultiplyAddAndEmptyTransformsWithTheOnlyStreamHeld)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& device = runtime.device_resources(0);
  CudaTensor<cfloat, 0> scalar(device, extents<index_type>{}), result(device, extents<index_type>{});
  fill(scalar, cfloat{2, 1});
  assign_transform(CudaTilingBackend{}, result, multiply_add{}, scalar, scalar, scalar);
  EXPECT_EQ(to_host(result)[], (cfloat{5, 5}));

  CudaTensor<cfloat, 1> empty(device, 0);
  auto out = empty.mdspec();
  auto repeated = uni20::detail::repeat_first_axis(std::as_const(scalar).mdspec(), out.extents());
  auto conjugated = uni20::conj(repeated);
  auto held = device.streams().acquire();
  EXPECT_EQ(try_kernel(CudaTilingBackend{}, transform_op{multiply_add{}}, out, repeated, repeated, repeated),
            KernelAttempt::success);
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{multiply_add{}}, out, conjugated, repeated, conjugated),
            KernelAttempt::success);
}

TEST(CudaTransformPlanningTest, RemovedTileAxesStillSelectWidthForLastInput)
{
  using namespace uni20;
  using namespace uni20::linalg::detail;
  using Map = layout_stride::mapping<extents_type>;
  extents_type shape{2, 2};
  Map dense{shape, std::array<index_type, 2>{1, 2}};
  index_type const limit = std::numeric_limits<std::int32_t>::max();
  for (index_type stride : {limit - 1, limit})
  {
    Map transposed{shape, std::array<index_type, 2>{stride, 1}};
    auto compact = make_multi_iteration_plan(std::tuple{dense, dense, dense, transposed});
    cuda_tiling::TiledTraversal<4> traversal;
    ASSERT_TRUE(cuda_tiling::lower_tile_planes<true>(
        compact, std::array{sizeof(double), sizeof(double), sizeof(double)}, traversal.axes, traversal.outer));
    ASSERT_EQ(compact.rank(), 0U);
    EXPECT_EQ(traversal.axes.input, 2U);
    EXPECT_EQ(traversal.outer.index_kind, stride == limit ? cuda_reference::ElementwiseIndexKind::index_64
                                                          : cuda_reference::ElementwiseIndexKind::index_32);
  }
}

TEST_F(CudaTransformTest, PaddedScalarSpanStartsBeforeTheLogicalOrigin)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  uni20::Tensor<double, 1> host(2);
  host[0] = 43.0;
  host[1] = -3.0;
  auto storage = uni20::to_device(host, 0);

  using scalar_shape = uni20::extents<uni20::index_type>;
  auto padded = uni20::test::padded_scalar_view(storage);

  uni20::linalg::CudaReferenceBackend backend;
  uni20::fill(backend, padded, 7.0);
  auto const filled = uni20::to_host(storage);
  EXPECT_EQ(filled[0], 43.0);
  EXPECT_EQ(filled[1], 7.0);

  uni20::CudaTensor<double, 0> negated(runtime.device_resources(0), scalar_shape{});
  uni20::assign_transform(backend, negated, uni20::linalg::negate{}, padded);
  EXPECT_EQ(uni20::to_host(negated)[], -7.0);

  uni20::copy(uni20::linalg::CudaTilingBackend{}, padded, negated);
  auto const copied = uni20::to_host(storage);
  EXPECT_EQ(copied[0], 43.0);
  EXPECT_EQ(copied[1], -7.0);
  uni20::assign_transform(uni20::linalg::CudaTilingBackend{}, negated, uni20::linalg::scale{3.0}, padded);
  EXPECT_EQ(uni20::to_host(negated)[], -21.0);
}

TEST_F(CudaTransformTest, ScalesRankZeroInputsWithNonStridedMappings)
{
  using namespace uni20;
  using namespace uni20::linalg;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Tensor<double, 1> host(2);
  host[0] = 3;
  host[1] = -7;
  auto storage = to_device(host, 0);
  using Shape = extents<index_type>;
  CudaTensor<double, 0> output(runtime.device_resources(0), Shape{});
  auto dst = output.mdspec();
  auto base = std::as_const(storage).mdspec();

  auto check = [&](auto mapping, double value) {
    using Layout = typename decltype(mapping)::layout_type;
    using Base = decltype(base);
    using Input =
        mdspec<double const, Shape, Layout, typename Base::accessor_type, typename Base::data_descriptor_type>;
    Input src{base.data_descriptor(), mapping, base.accessor()};
    static_assert(!StridedMdspecLike<Input>);
    static_assert(
        probe_dispatch_kernel_types<CudaReferenceBackend, transform_op<scale<double>>, decltype(dst), Input>() ==
        KernelTypeAcceptance::maybe);
    static_assert(probe_dispatch_kernel_types<CudaReferenceBackend, transform_inplace_op<axpby<double>>, decltype(dst),
                                              Input>() == KernelTypeAcceptance::maybe);
    for (double alpha : {2., 1.})
    {
      dispatch_kernel(CudaReferenceBackend{}, transform_op{scale{alpha}}, dst, src);
      EXPECT_EQ(to_host(output)[], alpha * value);
    }
    for (double alpha : {3., 1.})
    {
      dispatch_kernel(CudaReferenceBackend{}, transform_inplace_op{axpby{alpha, 0.}}, dst, src);
      EXPECT_EQ(to_host(output)[], alpha * value);
    }
  };
  check(PaddedScalarLayout::mapping<Shape>{}, -7.);
  check(layout_signed_stride::mapping<Shape>{}, 3.);
}

TEST_F(CudaTransformTest, RankZeroUnitScaleCopiesRawAndConjugatedComponents)
{
  using namespace uni20;
  using namespace uni20::linalg;
  using Shape = extents<index_type>;
  using Bits = std::array<std::uint64_t, 2>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto scalar = [](auto const& base, auto mapping) {
    using Base = std::remove_cvref_t<decltype(base)>;
    using Spec = mdspec<typename Base::element_type, Shape, typename decltype(mapping)::layout_type,
                        typename Base::accessor_type, typename Base::data_descriptor_type>;
    return Spec{base.data_descriptor().offset_by(1), mapping, base.accessor()};
  };
  cdouble const sentinel{17, 23};
  auto check = [&](auto input_mapping, auto output_mapping, cdouble value) {
    Tensor<cdouble, 1> host(4);
    fill(host, sentinel);
    auto output = to_device(host, 0);
    host[1 + input_mapping()] = value;
    auto input = to_device(host, 0);
    auto raw = scalar(std::as_const(input).mdspec(), input_mapping);
    auto conjugated = uni20::conj(raw);
    auto dst = scalar(output.mdspec(), output_mapping);
    auto alias = scalar(std::as_const(output).mdspec(), input_mapping);
    EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{scale{cdouble{1}}}, dst, alias),
              KernelAttempt::unsupported_instance);
    auto check_op = [&](auto op, auto& src, cdouble expected) {
      fill(output, sentinel);
      dispatch_kernel(CudaReferenceBackend{}, op, dst, src);
      auto got = to_host(output);
      for (index_type i = 0; i < 4; ++i)
        EXPECT_EQ(std::bit_cast<Bits>(got[i]), std::bit_cast<Bits>(i == 1 + output_mapping() ? expected : sentinel));
    };
    auto check_both_inputs = [&](auto op) {
      check_op(op, raw, value);
      check_op(op, conjugated, uni20::conj(value));
    };
    check_both_inputs(transform_op{scale{cdouble{1}}});
    check_both_inputs(transform_inplace_op{axpby{cdouble{1}, cdouble{0}}});
  };
  layout_signed_stride::mapping<Shape> signed_stride;
  PaddedScalarLayout::mapping<Shape> padded;
  for (cdouble value : {cdouble{std::numeric_limits<double>::infinity(), 2.}, cdouble{-0., 0.}, cdouble{0., -0.}})
  {
    check(signed_stride, padded, value);
    check(padded, signed_stride, value);
  }
}
} // namespace
