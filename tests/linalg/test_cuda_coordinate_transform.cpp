#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/mdspan/repeat_axis.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <functional>
#include <limits>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

using Shape = dextents<index_type, 2>;
template <class Tensor, class Map> auto mapped(Tensor& storage, std::size_t offset, Map map)
{
  auto base = storage.mdspec();
  using B = decltype(base);
  using Spec = mdspec<typename B::element_type, Shape, typename Map::layout_type, typename B::accessor_type,
                      typename B::data_descriptor_type>;
  return Spec{base.data_descriptor().offset_by(offset), map, base.accessor()};
}

// An unregistered host-only mapping with the same interface as the blocked layout.
struct HostOnlyLayout
{
    template <class E> struct mapping : layout_blocked<2, 3>::mapping<E>
    {
        using layout_type = HostOnlyLayout;
        using Base = layout_blocked<2, 3>::mapping<E>;
        using Base::Base;
        index_type operator()(index_type r, index_type c) const { return r * this->extents().extent(1) + c; }
    };
};

TEST(CudaCoordinatePlan, CompactEdgeTilesAndLastOperandSelectIndexWidth)
{
  using namespace uni20::linalg::detail::cuda_reference;
  Shape shape{3, 5};
  layout_blocked<2, 3>::mapping<Shape> tiles{shape};
  EXPECT_FALSE(tiles.is_strided());
  EXPECT_EQ(tiles.required_span_size(), 15);
  std::array<index_type, 15> offsets{0, 1, 2, 6, 7, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14};
  for (index_type r = 0; r < 3; ++r)
    for (index_type c = 0; c < 5; ++c)
      EXPECT_EQ(tiles(r, c), offsets[r * 5 + c]);
  layout_blocked<4, 1>::mapping<Shape> one_tile_row{Shape{3, 5}};
  EXPECT_TRUE(one_tile_row.is_strided());
  EXPECT_EQ(one_tile_row.stride(0), 1);
  EXPECT_EQ(one_tile_row.stride(1), 3);
  layout_blocked<2, 8>::mapping<Shape> one_tile_column{shape};
  EXPECT_TRUE(one_tile_column.is_strided());
  EXPECT_EQ(one_tile_column.stride(0), 5);
  EXPECT_EQ(one_tile_column.stride(1), 1);
  Shape small{2, 2};
  auto make = [&](index_type s) {
    double value{};
    mdspan blocked(&value, layout_blocked<2, 1>::mapping<Shape>{small});
    mdspan affine(&value, layout_stride::mapping<Shape>{small, std::array<index_type, 2>{1, s}});
    LoweredCoordinatePlan<2> plan;
    EXPECT_TRUE(try_make_elementwise_transform_plan<2>(blocked, plan, affine));
    plan.visit([&](auto const& p) { EXPECT_EQ(p.offsets(3)[1], s + 1); });
    return plan.payload.index();
  };
  index_type limit = std::numeric_limits<std::int32_t>::max();
  EXPECT_EQ(make(limit - 1), 0U);
  EXPECT_EQ(make(limit), 1U);
}

TEST(CudaCoordinateTransform, IndependentBlockedAndPaddedOperands)
{
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || !n) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Shape shape{5, 7};
  layout_blocked<2, 3>::mapping<Shape> dest{shape};
  layout_blocked<3, 2>::mapping<Shape> src{shape};
  layout_stride::mapping<Shape> strides{shape, std::array<index_type, 2>{1, 9}};
  Tensor<double, 1> host(104);
  for (index_type i = 0; i < 104; ++i)
    host[i] = double(i - 47);
  auto storage = to_device(host, 0), input = to_device(host, 0);
  auto dst = mapped(storage, 3, dest);
  auto a = mapped(std::as_const(input), 5, src);
  auto b = mapped(std::as_const(storage), 44, strides);
  dispatch_kernel(CudaReferenceBackend{}, transform_op{subtract{}}, dst, a, b);
  auto expected = host;
  for (index_type r = 0; r < 5; ++r)
    for (index_type c = 0; c < 7; ++c)
      expected[3 + dest(r, c)] = host[5 + src(r, c)] - host[44 + strides(r, c)];
  auto result = to_host(storage);
  for (index_type i = 0; i < 104; ++i)
    ASSERT_EQ(result[i], expected[i]) << i;

  auto gapped = mapped(storage, 44, strides);
  dispatch_kernel(CudaReferenceBackend{}, transform_op{square{}}, gapped, a);
  for (index_type r = 0; r < 5; ++r)
    for (index_type c = 0; c < 7; ++c)
    {
      auto x = host[5 + src(r, c)];
      expected[44 + strides(r, c)] = x * x;
    }
  result = to_host(storage);
  for (index_type i = 0; i < 104; ++i)
    ASSERT_EQ(result[i], expected[i]) << i;

  Tensor<double, 2> matrix(5, 7);
  for (index_type r = 0; r < 5; ++r)
    for (index_type c = 0; c < 7; ++c)
      matrix[r, c] = 7 * r + c;
  auto canonical = to_device(matrix, 0);
  auto read = mapped(std::as_const(storage), 3, dest);
  MdspecTensorView<decltype(dst), decltype(read), CudaStorage> blocked{dst, read};
  assign_transform(blocked, negate{}, canonical);
  assign_transform(canonical, square{}, blocked);
  auto squared = to_host(canonical);
  for (index_type r = 0; r < 5; ++r)
    for (index_type c = 0; c < 7; ++c)
      EXPECT_EQ((squared[r, c]), (matrix[r, c] * matrix[r, c]));

  auto host_only = mapped(std::as_const(input), 0, HostOnlyLayout::mapping<Shape>{shape});
  EXPECT_EQ(probe_dispatch_kernel(CudaReferenceBackend{}, transform_op{square{}}, dst, host_only),
            KernelTypeAcceptance::no);
  EXPECT_EQ(probe_dispatch_kernel(CudaReferenceBackend{}, transform_op{std::identity{}}, dst, a),
            KernelTypeAcceptance::no);
  auto empty = mapped(storage, 0, layout_blocked<2, 3>::mapping<Shape>{Shape{0, 7}});
  auto empty_src = mapped(std::as_const(input), 0, layout_blocked<3, 2>::mapping<Shape>{Shape{0, 7}});
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{square{}}, empty, empty_src), KernelAttempt::success);
}

TEST(CudaCoordinateTransform, BlockedOutputReadsBroadcastAtBothRegisteredArities)
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Shape shape{5, 7};
  layout_blocked<2, 3>::mapping<Shape> tiles{shape};
  Tensor<double, 1> factors(7), values(35);
  for (index_type c = 0; c < 7; ++c)
    factors[c] = c - 3;
  for (index_type i = 0; i < 35; ++i)
    values[i] = 2 * i + 1;
  auto x = to_device(factors, 0), y = to_device(values, 0);
  CudaTensor<double, 1> storage(runtime.device_resources(0), 35);
  auto out = mapped(storage, 0, tiles);
  auto repeated = uni20::detail::repeat_first_axis(std::as_const(x).mdspec(), shape);
  auto matrix = mapped(std::as_const(y), 0, layout_right::mapping<Shape>{shape});
  dispatch_kernel(CudaReferenceBackend{}, transform_op{negate{}}, out, repeated);
  auto unary = to_host(storage);
  dispatch_kernel(CudaReferenceBackend{}, transform_op{subtract{}}, out, repeated, matrix);
  auto binary = to_host(storage);
  for (index_type r = 0; r < 5; ++r)
    for (index_type c = 0; c < 7; ++c)
    {
      EXPECT_EQ(unary[tiles(r, c)], -factors[c]);
      EXPECT_EQ(binary[tiles(r, c)], factors[c] - values[7 * r + c]);
    }
  EXPECT_EQ(
      probe_dispatch_kernel(CudaReferenceBackend{}, transform_op{multiply_add{}}, out, repeated, matrix, repeated),
      KernelTypeAcceptance::no);
}
} // namespace
