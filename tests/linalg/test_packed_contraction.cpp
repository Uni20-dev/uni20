#include <uni20/linalg/ops/contract.hpp>
#include <uni20/tensor/conjugate.hpp>
#include <uni20/tensor/permute.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <string_view>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
namespace diag = uni20::linalg::dispatch_diagnostics;

auto gram_axes()
{
  using Pair = std::pair<std::size_t, std::size_t>;
  return make_contraction_axes<6, 6>(std::array<Pair, 4>{{{1, 1}, {2, 2}, {4, 4}, {5, 5}}});
}

template <class S, std::size_t R> void fill_tensor(Tensor<S, R>& tensor)
{
  for (index_type i = 0; i < tensor.size(); ++i)
    if constexpr (Complex<S>)
      tensor.data()[i] = S{double(i % 5 - 2), double(i % 7 - 3)};
    else
      tensor.data()[i] = double(i % 5 - 2);
}

template <class TensorType, class S, std::size_t R>
void expect_values(TensorType const& tensor, Tensor<S, R> const& expected)
{
  Tensor<S, R> actual(expected.extents());
  copy(actual, tensor);
  EXPECT_TRUE(std::equal(actual.data(), actual.data() + actual.size(), expected.data()));
}

template <class Storage, class Provider, class S> void gram()
{
  constexpr int n = 3;
  Tensor<S, 6> data(n, n, n, n, n, n);
  fill_tensor(data);
  Tensor<S, 6, Storage> a(data.extents());
  copy(a, data);
  Tensor<S, 4> expected(n, n, n, n);
  Tensor<S, 4, Storage> c(expected.extents());
  auto axes = gram_axes();
  auto bytes = std::size_t(data.size()) * sizeof(S);
  auto packed = PackedGemmContractionBackend{Provider{}, bytes};

  // The bilinear Gram needs one pack, and the exact byte limit admits it.
  contract(CpuReferenceBackend{}, expected, S{2}, data, data, axes, S{});
  std::vector<diag::event> events;
  {
    diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
    contract(packed, c, S{2}, a, a, axes, S{});
  }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  EXPECT_EQ(std::ranges::count(events, "copy", &diag::event::operation), 1);
#endif
  expect_values(c, expected);

  if constexpr (std::same_as<Storage, HostStorage> || !UNI20_BACKEND_CUTENSOR)
  {
    events.clear();
    {
      diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
      contract(c, S{2}, a, a, axes, S{});
    }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().selected_backend(), packed.name);
#endif
    expect_values(c, expected);
  }

  using Reference = std::conditional_t<std::same_as<Storage, HostStorage>, CpuReferenceBackend, CudaReferenceBackend>;
  auto limited = backend_list{PackedGemmContractionBackend{Provider{}, bytes - 1}, Reference{}};
  events.clear();
  {
    diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
    contract(limited, c, S{2}, a, a, axes, S{});
  }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1u);
  ASSERT_EQ(events[0].backend_attempts.size(), 2u);
  EXPECT_EQ(events[0].backend_attempts.front().runtime_result, KernelAttempt::scratch_limit_exceeded);
  EXPECT_EQ(events[0].selected_backend(), Reference::name);
#endif
  expect_values(c, expected);

  // Alternating free axes force a scratch destination. Compare its physical
  // storage after scatter and start the overwrite from NaNs to expose reads.
  auto dst = permute<0, 2, 1, 3>(c);
  auto ref = permute<0, 2, 1, 3>(expected);
  packed.max_scratch_bytes += expected.size() * sizeof(S);
  for (S beta : {S{}, S{3}})
  {
    if (beta == S{})
      std::fill_n(expected.data(), expected.size(), S{std::numeric_limits<double>::quiet_NaN()});
    else
      fill_tensor(expected);
    copy(c, expected);
    contract(CpuReferenceBackend{}, ref, S{2}, data, data, axes, beta);
    contract(packed, dst, S{2}, a, a, axes, beta);
    expect_values(c, expected);
  }

  if constexpr (Complex<S>)
  {
    // These inputs share storage but only one is conjugated.
    packed.max_scratch_bytes = 2 * bytes;
    contract(CpuReferenceBackend{}, expected, S{1}, conj(data), data, axes, S{});
    events.clear();
    {
      diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
      contract(packed, c, S{1}, conj(a), a, axes, S{});
    }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(std::ranges::count(events, "copy", &diag::event::operation), 2);
#endif
    expect_values(c, expected);
  }
}

template <class Storage, class Provider> void one_sided()
{
  Tensor<double, 3> interleaved(4, 4, 4);
  Tensor<double, 2> contiguous(4, 8);
  fill_tensor(interleaved);
  fill_tensor(contiguous);
  Tensor<double, 3, Storage> a(interleaved.extents());
  Tensor<double, 2, Storage> b(contiguous.extents());
  copy(a, interleaved);
  copy(b, contiguous);
  auto packed = PackedGemmContractionBackend{Provider{}, 64 * sizeof(double)};
  auto run = [&](auto const& lhs, auto const& rhs, auto const& h_lhs, auto const& h_rhs, auto axes, auto shape) {
    Tensor<double, 3> expected(shape);
    fill_tensor(expected);
    Tensor<double, 3, Storage> c(shape);
    copy(c, expected);
    contract(CpuReferenceBackend{}, expected, 2., h_lhs, h_rhs, axes, 3.);
    std::vector<diag::event> events;
    {
      diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
      contract(packed, c, 2., lhs, rhs, axes, 3.);
    }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    EXPECT_EQ(std::ranges::count(events, "copy", &diag::event::operation), 1);
#endif
    expect_values(c, expected);
  };
  using Pair = std::pair<std::size_t, std::size_t>;
  run(a, b, interleaved, contiguous, std::array<Pair, 1>{{{1, 0}}}, dextents<index_type, 3>{4, 4, 8});
  run(b, a, contiguous, interleaved, std::array<Pair, 1>{{{0, 1}}}, dextents<index_type, 3>{8, 4, 4});

  // Both operands group K contiguously, in opposite orders. Only the smaller
  // left pack fits, so the planner must try the right operand's K order.
  Tensor<double, 3> hl(8, 3, 4), hr(4, 3, 16);
  fill_tensor(hl);
  fill_tensor(hr);
  Tensor<double, 3, Storage> left(hl.extents()), right(hr.extents());
  copy(left, hl);
  copy(right, hr);
  Tensor<double, 2> expected(8, 16);
  Tensor<double, 2, Storage> output(expected.extents());
  auto axes = std::array<Pair, 2>{{{1, 1}, {2, 0}}};
  packed.max_scratch_bytes = hl.size() * sizeof(double);
  contract(CpuReferenceBackend{}, expected, 1., hl, hr, axes, 0.);
  contract(packed, output, 1., left, right, axes, 0.);
  expect_values(output, expected);
}

#if UNI20_BACKEND_BLAS
TEST(PackedContraction, RealGram) { gram<HostStorage, BlasBackend, double>(); }
TEST(PackedContraction, ComplexGram) { gram<HostStorage, BlasBackend, cdouble>(); }
TEST(PackedContraction, OneSided) { one_sided<HostStorage, BlasBackend>(); }

// The middle product in the three-site ring has two K axes in different
// physical orders. Its output interleaves the free axes of both inputs.
template <class S> void split_reduction()
{
  using Pair = std::pair<std::size_t, std::size_t>;
  auto const axes = make_contraction_axes<5, 4>(std::array<Pair, 2>{{{3, 0}, {4, 1}}});
  // 128 and 256 products. The second case misses only the packing ratio.
  for (int extent : {2, 4})
  {
    Tensor<S, 5> a(2, 2, 2, extent, 2);
    Tensor<S, 4> b(2, 2, 2, 2);
    Tensor<S, 5> c(2, extent, 2, 2, 2), expected(c.extents());
    fill_tensor(a);
    fill_tensor(b);
    auto lhs = permute<3, 4, 2, 1, 0>(a);
    auto rhs = permute<1, 3, 0, 2>(b);
    auto out = permute<1, 2, 3, 0, 4>(c);
    auto ref = permute<1, 2, 3, 0, 4>(expected);
    auto ma = std::as_const(lhs).mdspec();
    auto mb = std::as_const(rhs).mdspec();
    auto mc = out.mdspec();
    auto packed = PackedGemmContractionBackend{BlasBackend{}, 0};
    EXPECT_EQ(try_kernel(packed, contract_op<5, 4, 2>{axes}, mc, S{2}, ma, mb, S{}),
              KernelAttempt::scratch_limit_exceeded);
    packed.max_scratch_bytes = 256 * sizeof(S);
    EXPECT_EQ(try_kernel(packed, contract_op<5, 4, 2>{axes}, mc, S{2}, ma, mb, S{}), KernelAttempt::success);
    for (S beta : {S{}, S{1}, S{-2}})
    {
      if (beta == S{})
        std::fill_n(expected.data(), expected.size(), std::numeric_limits<S>::quiet_NaN());
      else
        fill_tensor(expected);
      copy(c, expected);
      contract(CpuReferenceBackend{}, ref, S{2}, lhs, rhs, axes, beta);
      std::vector<diag::event> events;
      {
        diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
        contract(out, S{2}, lhs, rhs, axes, beta);
      }
      expect_values(c, expected);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events.back().selected_backend(), "packed_gemm_contraction");
      auto gemm = std::ranges::find(events, "gemm", &diag::event::operation);
      ASSERT_NE(gemm, events.end());
      EXPECT_EQ(gemm->selected_backend(), "blas");
#endif
    }
  }
}

TEST(PackedContraction, SmallSplitReductionOnPermutedViews)
{
  split_reduction<float>();
  split_reduction<double>();
}

TEST(PackedContraction, InterleavedBatchRepairsOnlyTheStridedMatrix)
{
  // Keep m=3 as the larger free group and batch over the other two slices.
  // Swapping just one pair of axes puts the batch index at unit stride in A or C.
  auto axes = std::array<std::pair<std::size_t, std::size_t>, 1>{{{2, 0}}};
  Tensor<double, 2> b(4, 3);
  fill_tensor(b);
  auto run = [&](auto& out, auto& lhs, auto& ref, [[maybe_unused]] std::string_view role) {
    for (double beta : {0., 3.})
    {
      contract(CpuReferenceBackend{}, ref, 2., lhs, b, axes, beta);
      std::vector<diag::event> events;
      {
        diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
        contract(out, 2., lhs, b, axes, beta);
      }
      for (int m = 0; m < 3; ++m)
        for (int batch = 0; batch < 2; ++batch)
          for (int n = 0; n < 3; ++n)
            EXPECT_EQ((out[m, batch, n]), (ref[m, batch, n]));
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events.back().selected_backend(), "looped_gemm_contraction");
      int products = 0;
      for (auto const& e : events)
      {
        if (e.operation != "gemm" || !e.succeeded()) continue;
        ++products;
        if constexpr (UNI20_HAS_BLIS_GEMM)
          EXPECT_EQ(e.selected_backend(), "blas");
        else
        {
          ASSERT_EQ(e.selected_backend(), "layout_repair_blas");
          auto const& transfers = e.backend_attempts.back().operand_transfers;
          ASSERT_EQ(transfers.size(), 1u);
          EXPECT_EQ(transfers[0].operand, role);
          EXPECT_EQ(transfers[0].gathered, role == "A" || beta != 0.);
          EXPECT_EQ(transfers[0].scattered, role == "C");
        }
      }
      EXPECT_EQ(products, 2);
#endif
    }
  };
  Tensor<double, 3> a(2, 3, 4), c(3, 2, 3), expected(c.extents());
  fill_tensor(a);
  auto lhs = permute<1, 0, 2>(a);
  run(c, lhs, expected, "A");

  Tensor<double, 3> input(3, 2, 4), result(2, 3, 3);
  fill_tensor(input);
  std::fill_n(result.data(), result.size(), std::numeric_limits<double>::quiet_NaN());
  auto out = permute<1, 0, 2>(result);
  run(out, input, expected, "C");
}

TEST(PackedContraction, CostFloorsAreIndependent)
{
  // M=16, K=8: packing the 128-element interleaved input costs more
  // than one element per four MACs until N reaches four.
  Tensor<double, 3> a(4, 8, 4);
  auto axes = make_contraction_axes<3, 2>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{1, 0}}});
  auto op = contract_op<3, 2, 1>{axes};
  auto left = std::as_const(a).mdspec();
  auto packed = PackedGemmContractionBackend{BlasBackend{}};
  for (int n : {3, 4})
  {
    Tensor<double, 2> b(8, n);
    Tensor<double, 3> c(4, 4, n);
    auto right = std::as_const(b).mdspec();
    auto out = c.mdspec();
    EXPECT_EQ(try_kernel(packed, op, out, 1., left, right, 0.),
              n == 3 ? KernelAttempt::unsupported_shape : KernelAttempt::success);
  }

  // Here eight MACs per packed element clears the ratio, but the whole
  // contraction has only 2*2*2*8 = 64 MACs.
  Tensor<double, 3> small(2, 2, 2), result(2, 2, 8);
  Tensor<double, 2> rhs(2, 8);
  auto lhs_span = std::as_const(small).mdspec();
  auto out = result.mdspec();
  auto rhs_span = std::as_const(rhs).mdspec();
  EXPECT_EQ(try_kernel(packed, op, out, 1., lhs_span, rhs_span, 0.), KernelAttempt::unsupported_shape);
}

struct DecliningProvider
{
    static constexpr std::string_view name = "declining_gemm";
    bool* probed;
};

template <class... Args> KernelAttempt packed_gemm_probe(DecliningProvider p, Args&&...)
{
  *p.probed = true;
  return KernelAttempt::unavailable;
}
template <class... Args> consteval auto kernel_accepts_types(DecliningProvider, gemm_op, Args&&...)
{
  return kernel_types_maybe;
}
template <class... Args> KernelAttempt try_kernel(DecliningProvider, gemm_op, Args&&...)
{
  ADD_FAILURE() << "declined GEMM was executed";
  return KernelAttempt::success;
}

TEST(PackedContraction, ForcedProviderDeclinesBeforeAnyCopy)
{
  Tensor<double, 6> a(2, 2, 2, 2, 2, 2);
  Tensor<double, 4> c(2, 2, 2, 2);
  fill_tensor(c);
  Tensor<double, 4> original(c);
  bool probed = false;
  auto backend = PackedGemmContractionBackend{DecliningProvider{&probed}};
  auto lhs = std::as_const(a).mdspec();
  auto out = c.mdspec();
  auto op = contract_op<6, 6, 4>{gram_axes()};
  std::vector<diag::event> events;
  {
    diag::scoped_sink capture([&](auto const& e) { events.push_back(e); });
    EXPECT_FALSE(try_dispatch_kernel(backend, op, out, 1., lhs, lhs, 2.));
  }
  EXPECT_TRUE(probed);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events.front().backend_attempts.front().runtime_result, KernelAttempt::unavailable);
#endif
  expect_values(c, original);
}
#endif

#if UNI20_BACKEND_CUBLAS
class PackedCudaContraction : public ::testing::Test {
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "requires a CUDA device";
    }
};
TEST_F(PackedCudaContraction, RealGram)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  gram<CudaStorage, CublasBackend, double>();
}
TEST_F(PackedCudaContraction, ComplexGram)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  gram<CudaStorage, CublasBackend, cdouble>();
}
TEST_F(PackedCudaContraction, OneSided)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  one_sided<CudaStorage, CublasBackend>();
}
#endif
} // namespace
