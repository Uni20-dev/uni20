#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

using MatrixOutput = decltype(std::declval<CudaMatrix<double>&>().mdspec());
static_assert(probe_dispatch_kernel_types<CutensorBackend, transform_op<scale<double>>, MatrixOutput, double>() ==
              KernelTypeAcceptance::no);
static_assert(probe_dispatch_kernel_types<CutensorBackend, transform_inplace_op<axpby<double>>, MatrixOutput, double>() ==
              KernelTypeAcceptance::no);

class ArithmeticPermutation : public testing::Test {
  protected:
    void SetUp() override
    {
      int count{};
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};
template <class S> class ArithmeticPermutationScalars : public ArithmeticPermutation {};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(ArithmeticPermutationScalars, Scalars);

TYPED_TEST(ArithmeticPermutationScalars, ScaledOverwriteAndUpdatesMatchHost)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  RowMajorTensor<S, 3> input(2, 3, 4), host(4, 2, 3);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 4; ++k)
      {
        R value = static_cast<R>(i * 12 + j * 4 + k - 11);
        if constexpr (Complex<S>)
          input[i, j, k] = S{value, value + R{3}};
        else
          input[i, j, k] = value;
        host[k, i, j] = S{std::numeric_limits<R>::quiet_NaN()};
      }
  auto device_input = to_device(input, 0);
  auto output = to_device(host, 0);
  auto view = permute<2, 0, 1>(device_input);
  auto host_view = permute<2, 0, 1>(input);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  auto compare = [&](auto operation) {
    operation(host, host_view);
    events.clear();
    operation(output, view);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), "cutensor");
#endif
    auto got = to_host(output);
    for (int k = 0; k < 4; ++k)
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
          EXPECT_EQ((got[k, i, j]), (host[k, i, j]));
  };
  compare([](auto& b, auto& a) { transform_inplace(b, axpby{S{-2}, S{0}}, a); });
  compare([](auto& b, auto& a) { assign_transform(b, scale{S{3}}, a); });
  compare([](auto& b, auto& a) { transform_inplace(b, axpby{S{-3}, S{5}}, a); });
  if constexpr (Complex<S>) compare([](auto& b, auto& a) { transform_inplace(b, axpby{S{1, -2}, S{-3, 1}}, a); });
}

TYPED_TEST(ArithmeticPermutationScalars, UnitBetaAddsToUnscaledNonfiniteDestination)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  RowMajorTensor<S, 2> input(2, 2), initial(2, 2);
  input[0, 1] = S{1};
  input[1, 0] = S{2};
  initial[0, 1] = S{5};
  R const inf = std::numeric_limits<R>::infinity();
  if constexpr (Complex<S>)
    initial[1, 0] = S{inf, 7};
  else
    initial[1, 0] = inf;
  auto device = to_device(input, 0);
  auto view = permute<1, 0>(device);
  auto host_view = permute<1, 0>(input);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });

  auto check = [&](auto op, S expected) {
    auto output = to_device(initial, 0);
    auto host = initial;
    transform_inplace(host, op, host_view);
    ASSERT_EQ((host[1, 0]), expected);
    events.clear();
    transform_inplace(output, op, view);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), "cuda_tiling");
#endif
    auto got = to_host(output);
    EXPECT_EQ((got[1, 0]), expected);
    EXPECT_EQ((got[0, 1]), (host[0, 1]));
  };
  check(add_scaled{R{2}}, initial[1, 0]);
  check(axpby{R{2}, R{1}}, initial[1, 0]);
  if constexpr (Complex<S>)
  {
    check(add_scaled{S{2, 1}}, S(inf, 8));
    check(axpby{S{2, 1}, S{1}}, S(inf, 8));
  }
}

TEST_F(ArithmeticPermutation, IdentityCoefficientsPreserveBothComponents)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  using S = cdouble;
  using Bits = std::array<std::uint64_t, 2>;
  RowMajorTensor<S, 2> input(2, 3);
  input[0, 0] = {std::bit_cast<double>(UINT64_C(0x7ff0000000000123)), -0.};
  input[0, 1] = {std::numeric_limits<double>::infinity(), 7.};
  input[1, 0] = {-0., -std::numeric_limits<double>::infinity()};
  input[1, 2] = {2., std::bit_cast<double>(UINT64_C(0xfff00000abcd1234))};
  auto device = to_device(input, 0);
  auto view = permute<1, 0>(device);
  CudaMatrix<S, RowMajor> output(3, 2);
  auto src = mdspec_of(std::as_const(view));
  auto dst = mdspec_of(output);
  auto identity = transform_inplace_op{axpby{S{1}, S{0}}};
  EXPECT_EQ(try_kernel(CutensorBackend{}, identity, dst, src), KernelAttempt::unsupported_transform);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  auto check = [&](auto backend, auto operation) {
    fill(output, S{19., -5.});
    events.clear();
    operation();
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), backend.name);
#endif
    auto got = to_host(output);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j)
        EXPECT_EQ((std::bit_cast<Bits>(got[j, i])), (std::bit_cast<Bits>(input[i, j])));
  };
  check(CudaTilingBackend{}, [&] { assign_transform(output, scale{1.}, view); });
  check(CudaTilingBackend{}, [&] { transform_inplace(output, identity.function, view); });
  check(CudaReferenceBackend{}, [&] { copy(output, view); });
}

template <class S> class ComplexArithmeticPermutation : public ArithmeticPermutation {};
using ComplexScalars = testing::Types<cfloat, cdouble>;
TYPED_TEST_SUITE(ComplexArithmeticPermutation, ComplexScalars);

TYPED_TEST(ComplexArithmeticPermutation, ConjugatedPermutationsUseReferenceArithmetic)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  RowMajorTensor<S, 2> input(2, 3), initial(3, 2);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j)
    {
      input[i, j] = S{R(3 * i + j), R(2 + i - 3 * j)};
      initial[j, i] = S{R(i - j), R(1 + i + j)};
    }
  auto device = to_device(input, 0);
  S const alpha{1, -2}, beta{-3, 1};
  auto check_view = [&](auto const& view) {
    auto check = [&](auto operation, S weight) {
      auto output = to_device(initial, 0);
      std::vector<dispatch_diagnostics::event> events;
      {
        dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
        operation(output, view);
      }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events.back().selected_backend(), CudaReferenceBackend::name);
#endif
      auto result = to_host(output);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
          EXPECT_EQ((result[j, i]), (alpha * uni20::conj(input[i, j]) + weight * initial[j, i]));
    };
    check([&](auto& out, auto const& in) { assign_transform(out, scale{alpha}, in); }, S{});
    for (S weight : {S{}, beta})
      check([&](auto& out, auto const& in) { transform_inplace(out, axpby{alpha, weight}, in); }, weight);
  };
  auto conjugated = uni20::conj(device);
  auto permuted = permute<1, 0>(device);
  {
    SCOPED_TRACE("permute(conj(input))");
    check_view(permute<1, 0>(conjugated));
  }
  {
    SCOPED_TRACE("conj(permute(input))");
    check_view(uni20::conj(permuted));
  }
}

TYPED_TEST(ComplexArithmeticPermutation, RealCoefficientsUseComponentwiseCudaArithmetic)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  R const inf = std::numeric_limits<R>::infinity();
  RowMajorTensor<S, 2> input(2, 2), initial(2, 2);
  input[0, 1] = S{inf, 7};
  input[1, 0] = S{1, 2};
  initial[0, 1] = S{inf, 7};
  auto device = to_device(input, 0);
  auto view = permute<1, 0>(device);
  auto host_view = permute<1, 0>(input);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });

  auto check = [&](auto operation, S expected_at_01) {
    auto host = initial;
    auto output = to_device(initial, 0);
    operation(host, host_view);
    ASSERT_EQ((host[1, 0]), (S{inf, 14}));
    ASSERT_EQ((host[0, 1]), expected_at_01);
    events.clear();
    operation(output, view);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), "cuda_tiling");
#endif
    auto got = to_host(output);
    EXPECT_EQ((got[1, 0]), (host[1, 0]));
    EXPECT_EQ((got[0, 1]), (host[0, 1]));
  };
  check([](auto& out, auto& in) { assign_transform(out, scale{R{2}}, in); }, S{2, 4});
  check([](auto& out, auto& in) { transform_inplace(out, axpby{R{2}, R{3}}, in); }, S{inf, 25});

  auto dst = mdspec_of(device);
  auto src = mdspec_of(std::as_const(view));
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, transform_op{scale{R{2}}}, dst, src), KernelTypeAcceptance::no);
  EXPECT_EQ(probe_dispatch_kernel(CutensorBackend{}, transform_inplace_op{axpby{R{2}, R{3}}}, dst, src),
            KernelTypeAcceptance::no);
}

TYPED_TEST(ComplexArithmeticPermutation, ComplexInfinityRecoveryDependsOnBackend)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  R const inf = std::numeric_limits<R>::infinity();
  R const nan = std::numeric_limits<R>::quiet_NaN();
  RowMajorTensor<S, 2> input(2, 2), initial(2, 2);
  input[0, 0] = S(inf, nan);
  input[1, 1] = S(nan, inf);
  input[0, 1] = S{1};
  input[1, 0] = S{2};
  initial[0, 1] = S(inf, nan);
  auto device = to_device(input, 0);
  S const alpha{2, 1}, beta{3, -1};
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  auto check_layout = [&](bool permuted, auto const& host_in, auto const& device_in) {
    SCOPED_TRACE(permuted ? "permuted axes" : "original axes");
    auto check = [&](char const* operation, auto apply, S expected_off_diagonal) {
      SCOPED_TRACE(operation);
      auto host = initial;
      auto reference = to_device(initial, 0);
      auto out = to_device(initial, 0);
      apply(host, host_in);
      ASSERT_EQ((host[0, 0]), S(inf, inf));
      ASSERT_EQ((host[1, 1]), S(-inf, inf));
      ASSERT_EQ((host[0, 1]), expected_off_diagonal);
      apply(reference, device_in, CudaReferenceBackend{});
      events.clear();
      apply(out, device_in);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events.back().selected_backend(), permuted ? "cutensor" : "cuda_tiling");
#endif
      auto recovered = to_host(reference);
      auto got = to_host(out);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
        {
          S const expected = host[i, j];
          S const actual = got[i, j];
          EXPECT_EQ((recovered[i, j]), expected);
          // Optimized backends may use the plain complex product where Annex G recovers infinities.
          if (std::isinf(expected.real()) && std::isnan(actual.real()) && std::isnan(actual.imag()))
            continue;
          EXPECT_EQ(actual, expected);
        }
    };
    check(
        "scale",
        [&](auto& out, auto const& in, auto... selector) { assign_transform(selector..., out, scale{alpha}, in); },
        alpha * host_in[0, 1]);
    check(
        "axpby",
        [&](auto& out, auto const& in, auto... selector) {
          transform_inplace(selector..., out, axpby{alpha, beta}, in);
        },
        S(inf, -inf));
  };
  check_layout(false, input, device);
  check_layout(true, permute<1, 0>(input), permute<1, 0>(device));
}

TEST_F(ArithmeticPermutation, RunsOnOperandDeviceAndDeclinesMixedDevices)
{
  int count{};
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "two CUDA devices required";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0, 1}});
  uni20::cuda::ScopedDevice caller(0);
  RowMajorTensor<double, 2> host(2, 2);
  host[0, 1] = 7.;
  auto in = to_device(host, 1);
  auto out = to_device(host, 1);
  auto other = to_device(host, 0);
  auto view = permute<1, 0>(in);
  assign_transform(CutensorBackend{}, out, scale{2.}, view);
  int current{};
  ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
  EXPECT_EQ(current, 0);
  EXPECT_EQ((to_host(out)[1, 0]), 14.);
  auto src = mdspec_of(std::as_const(view));
  auto dst = mdspec_of(other);
  auto op = transform_inplace_op{axpby{2., 3.}};
  EXPECT_EQ(try_kernel(CutensorBackend{}, op, dst, src), KernelAttempt::incompatible_devices);
  EXPECT_EQ(try_kernel(CudaReferenceBackend{}, transform_op{scale{1.}}, dst, src), KernelAttempt::incompatible_devices);
  EXPECT_EQ(try_kernel(CudaTilingBackend{}, op, dst, src), KernelAttempt::incompatible_devices);
  EXPECT_EQ((to_host(other)[1, 0]), 0.);
}

TEST_F(ArithmeticPermutation, SameOrderAndZeroInputFactorUseCudaTiling)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  RowMajorTensor<double, 2> input(2, 2);
  input[0, 1] = std::numeric_limits<double>::infinity();
  input[1, 1] = 3.;
  auto device = to_device(input, 0);
  CudaMatrix<double, RowMajor> output(2, 2);
  auto src = mdspec_of(std::as_const(device));
  auto dst = mdspec_of(output);
  EXPECT_EQ(try_kernel(CutensorBackend{}, transform_op{scale{2.}}, dst, src), KernelAttempt::unsupported_layout);
  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  fill(output, 4.);
  transform_inplace(output, axpby{2., -3.}, device);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_FALSE(events.empty());
  EXPECT_EQ(events.back().selected_backend(), "cuda_tiling");
#endif
  EXPECT_EQ((to_host(output)[1, 1]), -6.);
  assign_transform(output, scale{0.}, permute<1, 0>(device));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(events.back().selected_backend(), "cuda_tiling");
#endif
  EXPECT_TRUE((std::isnan(to_host(output)[1, 0])));
}
} // namespace
