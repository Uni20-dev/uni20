#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/u1.hpp>

#include "../numerics/scalar_precision_context.hpp"

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
template <class S> using Matrix = BlockTensor<S, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
template <class S>
concept CanFactor = requires(Matrix<S> const& input) { block_svd(input); };

template <class C> void check_sector_svd()
{
  using S = typename C::scalar_type;
  auto const p = C::precision();
  Symmetry symmetry{"N:U(1)"};
  auto const q0 = QNum::identity(symmetry);
  auto const q1 = make_qnum(symmetry, {{"N", 1}});
  BlockSpace space(symmetry, {{q0, 2}, {q1, 1}}, "bond");
  using Key = typename Matrix<S>::key_type;
  // The second legal sector has no stored source block and must yield a zero singular value.
  Key const key{{0, 0}};
  Matrix<S> input(symmetry, Codomain{space}, Domain{space}, {key}, p);
  DenseMatrix<S> dense(2, 2, p);
  dense[0, 0] = C::scalar(1) + C::scalar(C::gap(), C::real(0));
  dense[1, 0] = C::scalar(2, 1);
  dense[0, 1] = C::scalar(3, -1);
  dense[1, 1] = C::scalar(1);
  auto block = input.block(key);
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      block[i, j] = dense[i, j];

  auto const reference = linalg::svd(dense);
  auto const decomposition = block_svd(input);
  ASSERT_EQ(decomposition.spectrum().size(), 3);
  EXPECT_EQ(decomposition.spectrum()[2].singular_value, C::real(0));
  C::expect_precision(decomposition.spectrum()[2].singular_value);
  auto const selection = select_svd_states(
      decomposition.spectrum(), linalg::SvdTruncationPolicy<typename C::real_type>{.maximum_retained_extent = 2});
  auto factors = materialize_svd(decomposition, selection);
  EXPECT_EQ(factors.truncation.retained_rank, 2);
  EXPECT_EQ(factors.truncation.discarded_weight, C::real(0));
  EXPECT_EQ(precision_of(factors.left_singular_vectors), p);
  EXPECT_EQ(precision_of(factors.singular_values), p);
  EXPECT_EQ(precision_of(factors.right_singular_vectors_adjoint), p);
  auto values = factors.singular_values.diagonal_values(key);
  auto left = factors.left_singular_vectors.block(key);
  auto right = factors.right_singular_vectors_adjoint.block(key);
  for (int i = 0; i < 2; ++i)
  {
    C::expect_precision(values[i]);
    EXPECT_LE(math::abs(values[i] - reference.singular_values[i]), C::real(16) * C::epsilon());
    for (int j = 0; j < 2; ++j)
    {
      auto sum = C::scalar(0);
      for (int k = 0; k < 2; ++k)
        sum += left[i, k] * values[k] * right[k, j];
      EXPECT_LE(math::abs(sum - dense[i, j]), C::real(64) * C::epsilon());
    }
  }
}

#if UNI20_HAS_FLOAT80
static_assert(CanFactor<float80> == bool(UNI20_HAS_MPLAPACK_FLOAT80));
#if UNI20_HAS_MPLAPACK_FLOAT80
TEST(BlockSvdPrecision, Binary80) { check_sector_svd<test::ScalarPrecisionContext<float80, false>>(); }
#endif
static_assert(CanFactor<complex<float80>> == bool(UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX));
#if UNI20_HAS_MPLAPACK_FLOAT80_COMPLEX
TEST(BlockSvdPrecision, ComplexBinary80) { check_sector_svd<test::ScalarPrecisionContext<float80, true>>(); }
#endif
#endif
#if UNI20_HAS_MPREAL
static_assert(CanFactor<mpreal> == bool(UNI20_HAS_MPLAPACK_MPREAL));
#if UNI20_HAS_MPLAPACK_MPREAL
TEST(BlockSvdPrecision, Mpfr128) { check_sector_svd<test::ScalarPrecisionContext<mpreal, false, 128>>(); }
TEST(BlockSvdPrecision, Mpc256) { check_sector_svd<test::ScalarPrecisionContext<mpreal, true, 256>>(); }
#endif
#endif
} // namespace
