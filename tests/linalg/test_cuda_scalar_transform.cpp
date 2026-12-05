#include "cuda_padded_scalar_view.hpp"
#include "cuda_transform_test.hpp"

#include <uni20/linalg/backends/cuda/tiled_permutation.hpp>
#include <uni20/linalg/backends/cuda/transform.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/mdspec_tensor_view.hpp>
#include <uni20/tensor/transform.hpp>

#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace
{
using uni20::test::cuda_transform::CudaTransformTest;
using uni20::test::PaddedScalarLayout;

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
  for (cdouble value : {cdouble{std::numeric_limits<double>::infinity(), 2.}, cdouble{-0., 0.},
                        cdouble{0., -0.}})
  {
    check(signed_stride, padded, value);
    check(padded, signed_stride, value);
  }
}

} // namespace
