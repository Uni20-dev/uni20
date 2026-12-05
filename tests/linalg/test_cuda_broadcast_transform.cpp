#include "cuda_transform_test.hpp"

#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/linalg/backends/cuda/tiled_permutation.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/mdspan/repeat_axis.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/transform.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>

namespace
{

using uni20::test::cuda_transform::CudaTransformTest;
using uni20::test::cuda_transform::extents_type;
using uni20::test::cuda_transform::make_strided_mdspec;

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

} // namespace
