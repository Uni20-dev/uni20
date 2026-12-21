#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/linalg/ops/scale_columns.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/tensor/diagonal.hpp>

namespace
{
using namespace uni20;
using Key = BlockKey<4>;

template <typename T> auto sample_map()
{
  symmetry::Symmetry const sym{"N:U(1)"};
  auto zero = symmetry::QNum::identity(sym);
  auto one = symmetry::make_qnum(sym, {{"N", 1}});
  BlockSpace const x(sym, {{zero, 2}, {one, 1}}, "x");
  using Map =
      BlockTensor<T, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedCompleteBlockStorage<>>;
  Map a(sym, Codomain{x, x}, Domain{x, x});
  // The global top three contain one state of charge zero and two of charge one.
  auto const phase = [] {
    if constexpr (Complex<T>)
      return T{0.6, 0.8};
    else
      return T{-1};
  }();
  a.block(Key{{0, 0, 0, 0}})[1, 0, 0, 1] = 8.0 * phase;
  a.block(Key{{0, 1, 1, 0}})[0, 0, 0, 1] = 6.0 * phase;
  a.block(Key{{1, 0, 0, 1}})[0, 1, 0, 0] = 4.0 * phase;
  a.block(Key{{1, 1, 1, 1}})[0, 0, 0, 0] = 2.0 * phase;
  return a;
}

template <class A, class Reference> void check_factors(A const& a, Reference const& reference)
{
  auto verify = [&](auto const& u, auto const& s, auto const& vh, bool truncated) {
    static_assert(std::same_as<block_tensor_value_t<decltype(s)>, double>);
    EXPECT_EQ(u.codomain(), a.codomain());
    EXPECT_EQ(vh.domain(), a.domain());
    auto const& bond = u.domain().template space<0>();
    EXPECT_EQ(s.domain().template space<0>(), bond);
    EXPECT_EQ(s.codomain().template space<0>(), bond);
    EXPECT_EQ(vh.codomain().template space<0>(), bond);
    if (truncated)
    {
      ASSERT_EQ(bond.size(), 2u);
      EXPECT_EQ(bond[0].q, symmetry::QNum::identity(a.symmetry()));
      EXPECT_EQ(bond[0].dim, 1u);
      EXPECT_EQ(bond[1].q, symmetry::make_qnum(a.symmetry(), {{"N", 1}}));
      EXPECT_EQ(bond[1].dim, 2u);
    }
#if UNI20_BACKEND_CUSOLVER
    if constexpr (!ImmediateBlockTensorView<A>)
    {
      EXPECT_EQ(&u.allocation_context(), &a.allocation_context());
      EXPECT_EQ(&s.allocation_context(), &a.allocation_context());
      EXPECT_EQ(&vh.allocation_context(), &a.allocation_context());
    }
#endif
    auto reconstructed = [&] {
#if UNI20_BACKEND_CUSOLVER
      if constexpr (!ImmediateBlockTensorView<A> && Complex<block_tensor_value_t<A>>)
      {
        using Scalar = block_tensor_value_t<A>;
        using Matrix =
            BlockTensor<Scalar, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<CudaStorage>>;
        auto keys = s.stored_keys();
        Matrix promoted(s.symmetry(), s.codomain(), s.domain(), {keys.begin(), keys.end()}, s.allocation_context());
        for (auto key : keys)
        {
          auto block = promoted.block(key);
          linalg::set_matrix(block, Scalar{1}, Scalar{});
          auto real_block = s.block(key);
          linalg::scale_columns(block, diagonal_view<0, 1>(real_block));
        }
        return contract(u, contract(promoted, vh));
      }
      else
#endif
        return contract(u, contract(s, vh));
    }();
    auto host = [&] {
#if UNI20_BACKEND_CUSOLVER
      if constexpr (!ImmediateBlockTensorView<A>)
        return to_host(reconstructed);
      else
#endif
        return std::move(reconstructed);
    }();
    for (auto key : reference.stored_keys())
    {
      if (truncated && (key == Key{{1, 1, 1, 1}}))
      {
        EXPECT_FALSE(host.find_block(key));
        continue;
      }
      auto actual = host.block(key);
      auto expected = reference.block(key);
      test::for_each_block_index(actual,
                                 [&](auto... i) { EXPECT_LT(math::abs(actual[i...] - expected[i...]), 1e-11); });
    }
  };
  auto [u, s, vh] = linalg::svd(a);
  verify(u, s, vh, false);
  auto [left, values, right, info] = linalg::truncated_svd(a, {.maximum_retained_extent = 3});
  ASSERT_EQ(info.available_rank, 9u);
  EXPECT_EQ(info.retained_rank, 3u);
  EXPECT_NEAR(info.discarded_weight, 4. / 120., 1e-13);
  verify(left, values, right, true);
}

TEST(BlockSvdMaps, RealAndComplexReconstructAcrossBothBoundaries)
{
  auto a = sample_map<double>();
  auto b = sample_map<cdouble>();
  check_factors(a, a);
  check_factors(b, b);
  EXPECT_THROW((void)linalg::svd(a, {.left = linalg::SvdVectorExtent::Full}), std::invalid_argument);
  EXPECT_THROW((void)linalg::truncated_svd(b, {}, {.right = linalg::SvdVectorExtent::Full}), std::invalid_argument);
  auto [u, s, vh, info] = linalg::truncated_svd(b, {.maximum_retained_extent = 0});
  EXPECT_EQ(info.retained_rank, 0U);
  EXPECT_TRUE(s.stored_keys().empty());
}

#if UNI20_BACKEND_CUSOLVER
TEST(BlockSvdMaps, CudaReconstructsOnTheSourceDevice)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  int device = count - 1;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = device == 0 ? std::vector{0} : std::vector{0, device}, .streams_per_device = 2});
  auto a = sample_map<double>();
  auto b = sample_map<cdouble>();
  check_factors(to_device(a, runtime.device_resources(device)), a);
  check_factors(to_device(b, runtime.device_resources(device)), b);
}
#endif
} // namespace