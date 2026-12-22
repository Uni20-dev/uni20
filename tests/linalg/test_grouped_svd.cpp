#include <gtest/gtest.h>
#include <uni20/linalg/ops/truncated_svd.hpp>

namespace
{
using namespace uni20;
using namespace uni20::linalg;

auto trg_tensor()
{
  Tensor<cdouble, 4, HostStorage, RowMajor> result(2, 3, 2, 4);
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j)
      for (index_type k = 0; k < 2; ++k)
        for (index_type l = 0; l < 4; ++l)
        {
          auto const t = i + 2 * (j + 3 * (k + 2 * l));
          result[i, j, k, l] = {double((t * t + 3 * t + 1) % 17), double((t * t + 2 * t + 4) % 13)};
        }
  return result;
}

template <class Factor> auto inspect(Factor const& value, [[maybe_unused]] int device)
{
#if UNI20_BACKEND_CUSOLVER
  if constexpr (!ImmediateTensorView<Factor>)
  {
    EXPECT_EQ(mdspec_of(value).data_descriptor().buffer().device().ordinal(), device);
    return to_host(value);
  }
  else
#endif
    return value;
}

template <class Input> void check_cuts(Input const& input, int device, SvdOptions options = {})
{
  auto host = trg_tensor();
  for (bool interleaved : {false, true})
  {
    auto rows = std::array{0, interleaved ? 2 : 1};
    auto cols = std::array{interleaved ? 1 : 2, 3};
    auto const m = 2 * host.extent(rows[1]), n = 4 * host.extent(cols[0]);
    DenseMatrix<cdouble> packed(m, n);
    auto visit = [&](auto f) {
      for (index_type i = 0; i < 2; ++i)
        for (index_type j = 0; j < 3; ++j)
          for (index_type k = 0; k < 2; ++k)
            for (index_type l = 0; l < 4; ++l)
              f(i, interleaved ? k : j, interleaved ? j : k, l, host[i, j, k, l]);
    };
    visit([&](auto a, auto b, auto c, auto d, auto z) { packed[a + 2 * b, c + (n / 4) * d] = z; });
    auto ref = svd(packed);
    auto verify = [&](auto const& result, index_type rank) {
      auto u = inspect(result.left_singular_vectors, device);
      auto s = inspect(result.singular_values, device);
      auto vh = inspect(result.right_singular_vectors_adjoint, device);
      ASSERT_EQ(u.extents(), (dextents<index_type, 3>{2, m / 2, rank}));
      ASSERT_EQ(vh.extents(), (dextents<index_type, 3>{rank, n / 4, 4}));
      ASSERT_EQ(s.extent(0), rank);
      for (index_type q = 0; q < rank; ++q)
        EXPECT_NEAR(s[q], ref.singular_values[q], 1e-10);
      visit([&](auto a, auto b, auto c, auto d, auto z) {
        cdouble got{}, expected{};
        for (index_type q = 0; q < rank; ++q)
        {
          got += u[a, b, q] * s[q] * vh[q, c, d];
          expected += ref.left_singular_vectors[a + 2 * b, q] * ref.singular_values[q] *
                      ref.right_singular_vectors_adjoint[q, c + (n / 4) * d];
        }
        EXPECT_LT(math::abs(got - expected), 1e-10);
        if (rank == m)
        {
          EXPECT_LT(math::abs(got - z), 1e-10);
        }
      });
    };
    verify(svd(input, rows, cols, options), m);
    SvdTruncationPolicy<double> policy{.maximum_retained_extent = 2};
    auto cut = truncated_svd(input, rows, cols, policy, options);
    auto info =
        select_svd_truncation(std::span<double const>{ref.singular_values.data(), static_cast<std::size_t>(m)}, policy);
    ASSERT_EQ(cut.truncation.retained_rank, info.retained_rank);
    EXPECT_NEAR(cut.truncation.discarded_weight, info.discarded_weight, 1e-12);
    verify(cut, 2);
  }
}

TEST(GroupedSvd, BothTrgDiagonals)
{
  check_cuts(trg_tensor(), -1);
  check_cuts(trg_tensor(), -1, {.driver = SvdDriver::DivideAndConquer});
}

TEST(GroupedSvd, ValidatesAxesAndKeepsTheirOrder)
{
  Tensor<double, 3> input(2, 3, 4);
  EXPECT_THROW((void)svd(input, std::array{0, 2}, std::array{2}), std::invalid_argument);
  EXPECT_THROW((void)svd(input, std::array{-1, 2}, std::array{0}), std::invalid_argument);
  input[1, 2, 3] = 2;
  auto [u, s, vh] = svd(permute<1, 0, 2>(input), std::array{2, 1}, std::array{0}, {.left = SvdVectorExtent::Full});
  ASSERT_EQ(u.extents(), (dextents<index_type, 3>{4, 2, 8}));
  EXPECT_NEAR((u[3, 1, 0] * s[0] * vh[0, 2]), 2., 1e-12);
}

#if UNI20_BACKEND_CUSOLVER
TEST(GroupedSvd, CudaBothTrgDiagonalsOnInputDevice)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  int const device = count - 1;
  auto runtime = uni20::cuda::initialize(
      {.device_ordinals = device == 0 ? std::vector{0} : std::vector{0, device}, .streams_per_device = 1});
  auto host = trg_tensor();
  auto input = to_device(host, device);
  check_cuts(input, device);
  auto dc = SvdOptions{.driver = SvdDriver::DivideAndConquer};
  EXPECT_THROW((void)svd(input, std::array{0, 2}, std::array{1, 3}, dc), std::invalid_argument);
  EXPECT_THROW((void)truncated_svd(input, std::array{0, 2}, std::array{1, 3}, {}, dc), std::invalid_argument);
}
#endif
} // namespace
