#include <uni20/linalg/linalg.hpp>
#include <uni20/tensor/generated.hpp>
#include <uni20/tensor/tensor.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include "deferred_host_tensor.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace
{

template <template <class> class Operation, class F>
concept CanNameCoefficientOperation = requires { typename Operation<F>; };

template <template <class> class Operation>
constexpr bool requires_value_coefficient =
    CanNameCoefficientOperation<Operation, float> && !CanNameCoefficientOperation<Operation, float const> &&
    !CanNameCoefficientOperation<Operation, float volatile> && !CanNameCoefficientOperation<Operation, float&> &&
    !CanNameCoefficientOperation<Operation, float const&> && !CanNameCoefficientOperation<Operation, float&&>;

static_assert(requires_value_coefficient<uni20::linalg::scale>);
static_assert(requires_value_coefficient<uni20::linalg::add_scaled>);
static_assert(requires_value_coefficient<uni20::linalg::axpby>);

TEST(TensorTransformTest, CoefficientOperationsOwnDeducedLvalues)
{
  using namespace uni20::linalg;
  float alpha = 2, beta = 3;
  auto const& const_alpha = std::as_const(alpha);
  auto const& const_beta = std::as_const(beta);
  auto multiply = scale{alpha};
  auto add = add_scaled{const_alpha};
  auto update = axpby{alpha, const_beta};
  static_assert(std::same_as<decltype(multiply), decltype(scale{const_alpha})>);
  static_assert(std::same_as<decltype(add), decltype(add_scaled{alpha})>);
  static_assert(std::same_as<decltype(update), decltype(axpby{const_alpha, beta})>);
  static_assert(std::same_as<decltype(multiply), scale<float>>);
  static_assert(std::same_as<decltype(add), add_scaled<float>>);
  static_assert(std::same_as<decltype(update), axpby<float>>);
  alpha = 7;
  beta = 11;
  EXPECT_FLOAT_EQ(multiply(4.f), 8.f);
  EXPECT_FLOAT_EQ(add(1.f, 4.f), 9.f);
  EXPECT_FLOAT_EQ(update(1.f, 4.f), 11.f);
}

struct affine_transform
{
    double scale;
    double offset;

    double operator()(double value) const { return scale * value + offset; }
};

struct move_only_scale
{
    std::unique_ptr<double> scale;

    move_only_scale(double value) : scale(std::make_unique<double>(value)) {}
    move_only_scale(move_only_scale&&) = default;
    move_only_scale& operator=(move_only_scale&&) = default;
    move_only_scale(move_only_scale const&) = delete;
    move_only_scale& operator=(move_only_scale const&) = delete;

    double operator()(double value) const { return *scale * value; }
};

TEST(TensorTransformTest, CpuReferenceDispatchSupportsVariadicMixedStridedMappings)
{
  using extents_type = uni20::dextents<uni20::index_type, 2>;

  std::vector<double> output_storage(12, 0.0);
  std::vector<double> lhs_storage(12, 0.0);
  std::vector<double> rhs_storage(24, 0.0);
  std::vector<double> bias_storage(12, 0.0);

  uni20::mdspan<double, extents_type, uni20::layout_right> output(output_storage.data(), 3, 4);
  uni20::mdspan<double, extents_type, uni20::layout_left> lhs(lhs_storage.data(), 3, 4);
  auto rhs_mapping =
      uni20::layout_stride::mapping<extents_type>(extents_type{3, 4}, std::array<uni20::index_type, 2>{8, 2});
  uni20::mdspan<double, extents_type, uni20::layout_stride> rhs(rhs_storage.data(), rhs_mapping);
  uni20::mdspan<double, extents_type, uni20::layout_right> bias(bias_storage.data(), 3, 4);

  for (uni20::index_type row = 0; row < 3; ++row)
    for (uni20::index_type column = 0; column < 4; ++column)
    {
      lhs[row, column] = 10.0 * row + column;
      rhs[row, column] = 100.0 + row - column;
      bias[row, column] = 0.5 * column;
    }

  uni20::assign_transform(
      uni20::linalg::CpuReferenceBackend{}, output,
      [](double left, double right, double bias_value) { return left - right + bias_value; }, lhs, rhs, bias);
  uni20::transform_inplace(
      uni20::linalg::CpuReferenceBackend{}, output,
      [](double current, double bias_value) { return current + bias_value; }, bias);

  for (uni20::index_type row = 0; row < 3; ++row)
    for (uni20::index_type column = 0; column < 4; ++column)
      EXPECT_DOUBLE_EQ((output[row, column]), (lhs[row, column] - rhs[row, column] + 2.0 * bias[row, column]));
}

TEST(TensorTransformTest, AxpbyUsesBothCoefficientsAndOverwritesAtZeroBeta)
{
  using S = uni20::cdouble;
  uni20::DenseMatrix<S> input(2, 2), output(2, 2);
  input[0, 1] = S{-3., 4.};
  output[1, 0] = S{1., -2.};
  auto view = uni20::permute<1, 0>(input);
  uni20::transform_inplace(output, uni20::linalg::axpby{-2., 3.}, view);
  EXPECT_EQ((output[1, 0]), (S{9., -14.}));
  input[1, 0] = S{std::bit_cast<double>(UINT64_C(0x7ff00000000abcde)), -0.};
  uni20::transform_inplace(output, uni20::linalg::axpby{S{1}, S{}}, view);
  using Bits = std::array<std::uint64_t, 2>;
  EXPECT_EQ((std::bit_cast<Bits>(output[0, 1])), (std::bit_cast<Bits>(input[1, 0])));
}

TEST(TensorTransformTest, TensorOverwriteResizesAndReadsGeneratedInput)
{
  uni20::DenseMatrix<double, uni20::RowMajor> input(2, 3);
  uni20::DenseMatrix<double> output;
  auto bias = uni20::ones<double>(2, 3);

  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      input[row, column] = 10.0 * row + column;

  uni20::assign_transform(output, affine_transform{.scale = 2.0, .offset = -1.0}, input);
  uni20::transform_inplace(output, std::plus<>{}, bias);

  EXPECT_EQ(output.rows(), 2);
  EXPECT_EQ(output.cols(), 3);
  for (uni20::index_type row = 0; row < 2; ++row)
    for (uni20::index_type column = 0; column < 3; ++column)
      EXPECT_DOUBLE_EQ((output[row, column]), (2.0 * input[row, column]));
}

TEST(TensorTransformTest, UnaryTensorUpdateUsesExistingOutputValue)
{
  uni20::Tensor<double, 1> values(4);
  for (uni20::index_type index = 0; index < 4; ++index)
    values[index] = static_cast<double>(index + 1);

  uni20::transform_inplace(values, [](double value) { return value * value; });

  EXPECT_DOUBLE_EQ(values[0], 1.0);
  EXPECT_DOUBLE_EQ(values[1], 4.0);
  EXPECT_DOUBLE_EQ(values[2], 9.0);
  EXPECT_DOUBLE_EQ(values[3], 16.0);
}

TEST(TensorTransformTest, FillOverwritesWithoutReadingExistingValues)
{
  uni20::Tensor<double, 1> values(4);
  uni20::fill(values, std::numeric_limits<double>::quiet_NaN());
  uni20::fill(values, 0.0);

  for (uni20::index_type index = 0; index < 4; ++index)
    EXPECT_DOUBLE_EQ(values[index], 0.0);
}

TEST(TensorTransformTest, NamedNegateFunctorUsesTheGenericCpuBackend)
{
  uni20::Tensor<double, 1> input(3);
  uni20::Tensor<double, 1> output;
  input[0] = 1.0;
  input[1] = -2.0;
  input[2] = 3.0;

  uni20::assign_transform(output, uni20::linalg::negate{}, input);

  EXPECT_DOUBLE_EQ(output[0], -1.0);
  EXPECT_DOUBLE_EQ(output[1], 2.0);
  EXPECT_DOUBLE_EQ(output[2], -3.0);
}

TEST(TensorTransformTest, NamedScaleAndAddFunctorsUseTheGenericCpuBackend)
{
  uni20::Tensor<double, 1> lhs(3);
  uni20::Tensor<double, 1> rhs(3);
  uni20::Tensor<double, 1> scaled;
  uni20::Tensor<double, 1> sum;
  lhs[0] = 1.0;
  lhs[1] = -2.0;
  lhs[2] = 3.0;
  rhs[0] = 4.0;
  rhs[1] = 5.0;
  rhs[2] = -6.0;

  uni20::assign_transform(scaled, uni20::linalg::scale{2.5}, lhs);
  uni20::assign_transform(sum, uni20::linalg::add{}, scaled, rhs);

  EXPECT_DOUBLE_EQ(scaled[0], 2.5);
  EXPECT_DOUBLE_EQ(scaled[1], -5.0);
  EXPECT_DOUBLE_EQ(scaled[2], 7.5);
  EXPECT_DOUBLE_EQ(sum[0], 6.5);
  EXPECT_DOUBLE_EQ(sum[1], 0.0);
  EXPECT_DOUBLE_EQ(sum[2], 1.5);
}

TEST(TensorTransformTest, NamedArithmeticFunctorsUseTheGenericCpuBackend)
{
  uni20::Tensor<double, 1> lhs(3);
  uni20::Tensor<double, 1> rhs(3);
  lhs[0] = 2.0;
  lhs[1] = -4.0;
  lhs[2] = 8.0;
  rhs[0] = 0.5;
  rhs[1] = 2.0;
  rhs[2] = -4.0;

  uni20::Tensor<double, 1> squared;
  uni20::Tensor<double, 1> reciprocals;
  uni20::Tensor<double, 1> differences;
  uni20::Tensor<double, 1> products;
  uni20::Tensor<double, 1> quotients;
  uni20::assign_transform(squared, uni20::linalg::square{}, lhs);
  uni20::assign_transform(reciprocals, uni20::linalg::reciprocal{}, lhs);
  uni20::assign_transform(differences, uni20::linalg::subtract{}, lhs, rhs);
  uni20::assign_transform(products, uni20::linalg::multiply{}, lhs, rhs);
  uni20::assign_transform(quotients, uni20::linalg::divide{}, lhs, rhs);

  EXPECT_TRUE(std::ranges::equal(squared.storage(), std::array{4.0, 16.0, 64.0}));
  EXPECT_TRUE(std::ranges::equal(reciprocals.storage(), std::array{0.5, -0.25, 0.125}));
  EXPECT_TRUE(std::ranges::equal(differences.storage(), std::array{1.5, -6.0, 12.0}));
  EXPECT_TRUE(std::ranges::equal(products.storage(), std::array{1.0, -8.0, -32.0}));
  EXPECT_TRUE(std::ranges::equal(quotients.storage(), std::array{4.0, -2.0, -2.0}));
}

TEST(TensorTransformTest, DeferredTensorsResolveAllLeasesAtTheCpuBoundary)
{
  uni20::test::DeferredHostTensor<double, 1> lhs(3);
  uni20::test::DeferredHostTensor<double, 1> rhs(3);
  uni20::test::DeferredHostTensor<double, 1> output(3);
  lhs.storage() = {1.0, 2.0, 3.0};
  rhs.storage() = {4.0, 5.0, 6.0};

  uni20::assign_transform(output, std::plus<>{}, lhs, rhs);
  uni20::transform_inplace(output, [](double value) { return 2.0 * value; });

  EXPECT_EQ(output.storage(), (std::vector<double>{10.0, 14.0, 18.0}));
}

TEST(TensorTransformTest, DispatchRetainsMoveOnlyCallableState)
{
  uni20::Tensor<double, 1> input(3);
  uni20::Tensor<double, 1> output;
  input[0] = 1.0;
  input[1] = 2.0;
  input[2] = 3.0;

  uni20::assign_transform(output, move_only_scale{4.0}, input);

  EXPECT_DOUBLE_EQ(output[0], 4.0);
  EXPECT_DOUBLE_EQ(output[1], 8.0);
  EXPECT_DOUBLE_EQ(output[2], 12.0);
}

TEST(TensorTransformTest, TypeProbeRequiresConstCallable)
{
  uni20::Tensor<double, 1> input(2);
  uni20::Tensor<double, 1> output(2);
  auto input_span = std::as_const(input).mdspan();
  auto output_span = output.mdspan();

  auto const_callable = [](double value) { return value + 1.0; };
  auto mutable_callable = [count = 0](double value) mutable { return value + count++; };
  auto mutating_input_callable = [](double& value) { return ++value; };

  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CpuReferenceBackend{},
                                                 uni20::linalg::transform_op{const_callable}, output_span, input_span),
            uni20::linalg::KernelTypeAcceptance::yes);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CpuReferenceBackend{},
                                                 uni20::linalg::transform_op{mutable_callable}, output_span,
                                                 input_span),
            uni20::linalg::KernelTypeAcceptance::no);
  EXPECT_EQ(uni20::linalg::probe_dispatch_kernel(uni20::linalg::CpuReferenceBackend{},
                                                 uni20::linalg::transform_op{mutating_input_callable}, output_span,
                                                 input_span),
            uni20::linalg::KernelTypeAcceptance::no);
}

} // namespace
