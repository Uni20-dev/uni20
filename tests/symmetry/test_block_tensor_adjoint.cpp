#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>

#include <gtest/gtest.h>

namespace
{
using namespace uni20;

template <class T>
concept CanBorrowAdjoint = requires(T&& t) { uni20::adjoint(std::forward<T>(t)); };
template <class T>
concept CanBorrowConjugate = requires(T&& t) { uni20::conj(std::forward<T>(t)); };

template <class S> auto sample(int r, int c) -> S
{
  if constexpr (Complex<S>)
    return S(2 * r + c + 1, r - 3 * c + 2);
  else
    return S(2 * r + c + 1);
}

template <class S> class BlockAdjoint : public ::testing::Test {};
using Scalars = ::testing::Types<double, complex<double>>;
TYPED_TEST_SUITE(BlockAdjoint, Scalars);

TYPED_TEST(BlockAdjoint, ReordersKeysAndDenseAxesAndRetainsBorrowedPayload)
{
  using S = TypeParam;
  Symmetry sym{"N:U(1)"};
  auto zero = QNum::identity(sym);
  auto one = make_qnum(sym, {{"N", 1}});
  BlockSpace row(sym, {{zero, 2}, {one, 3}}, "row"), col(sym, {{zero, 4}, {one, 2}}, "col");
  auto physical = dual(LocalSpace(sym, {zero, one}, "physical"));
  using Tensor = BlockTensor<S, decltype(Domain{row, physical}), decltype(Codomain{col}), SeparateSparseBlockStorage<>>;
  using Key = typename Tensor::key_type;
  Key first{{0, 0, 0}}, second{{1, 0, 1}}, third{{1, 1, 0}};
  Tensor a(sym, Domain{row, physical}, Codomain{col}, {first, second, third});
  static_assert(!CanBorrowAdjoint<Tensor> && !CanBorrowConjugate<Tensor>);
  auto v = adjoint(a);
  auto c = conj(a);
  static_assert(!MutableBlockTensorView<decltype(c)>);
  static_assert(MutableBlockTensorView<decltype(v)> == !Complex<S>);
  EXPECT_EQ(v.domain(), Domain{col});
  EXPECT_EQ(v.codomain(), (Codomain{row, physical}));
  EXPECT_EQ(c.domain(), a.domain());
  EXPECT_EQ(c.codomain(), a.codomain());
  Key swapped{{0, 1, 1}};
  ASSERT_TRUE(v.is_legal(swapped));
  ASSERT_EQ(v.stored_keys()[1], swapped);
  auto original = a.block(third);
  auto transposed = v.block(swapped);
  EXPECT_EQ(transposed.mdspan().data_handle(), original.mdspan().data_handle());
  EXPECT_EQ(c.block(third).mdspan().data_handle(), original.mdspan().data_handle());
  EXPECT_EQ(transposed.stride(0), original.stride(1));
  EXPECT_EQ(transposed.stride(1), original.stride(0));
  auto restored = adjoint(adjoint(std::as_const(a)));
  auto twice_conjugated = conj(conj(a));
  EXPECT_EQ(restored.domain(), a.domain());
  EXPECT_EQ(restored.codomain(), a.codomain());
  ASSERT_TRUE(std::ranges::equal(restored.stored_keys(), a.stored_keys()));
  original[2, 3] = sample<S>(2, 3);
  EXPECT_EQ((transposed[3, 2]), uni20::conj(sample<S>(2, 3)));
  EXPECT_EQ((c.block(third)[2, 3]), uni20::conj(sample<S>(2, 3)));
  EXPECT_EQ((restored.block(third)[2, 3]), sample<S>(2, 3));
  EXPECT_EQ((twice_conjugated.block(third)[2, 3]), sample<S>(2, 3));
  auto permuted = permute<0, 2, 1>(adjoint(a));
  EXPECT_EQ((permuted.block(Key{{0, 1, 1}})[3, 2]), uni20::conj(sample<S>(2, 3)));
}

TYPED_TEST(BlockAdjoint, RectangularCompressedDiagonalRetainsItsComponents)
{
  using S = TypeParam;
  Symmetry sym{"N:U(1)"};
  auto q = QNum::identity(sym);
  BlockSpace row(sym, {{q, 2}}, "row"), col(sym, {{q, 4}}, "col");
  using Matrix = BlockTensor<S, Domain<BlockSpace>, Codomain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  BlockKey<2> key{{0, 0}};
  Matrix a(sym, Domain{row}, Codomain{col}, {key});
  a.diagonal_values(key)[1] = sample<S>(1, 1);
  auto dagger = adjoint(a);
  auto block = dagger.block(key);
  EXPECT_EQ(block.extent(0), 4);
  EXPECT_EQ(block.extent(1), 2);
  EXPECT_EQ(block.mdspan().data_handle().data, a.diagonal_values(key).data());
  EXPECT_EQ(S(block[3, 1]), S{});
  EXPECT_EQ(S(block[1, 1]), uni20::conj(sample<S>(1, 1)));
  auto restored = adjoint(dagger);
  EXPECT_EQ((restored.block(key)[1, 1]), sample<S>(1, 1));
  auto product = contract<1, 0>(dagger, a);
  auto gram = product.block(key);
  EXPECT_EQ((gram[1, 1]), uni20::conj(sample<S>(1, 1)) * sample<S>(1, 1));
  EXPECT_EQ((gram[3, 1]), S{});
}

TEST(BlockAdjointScalar, ConjugatesTheSingleCoefficient)
{
  using S = complex<double>;
  using ScalarTensor = BlockTensor<S, Domain<>, Codomain<>, PackedSparseBlockStorage<>>;
  Symmetry sym{"N:U(1)"};
  BlockKey<0> key{};
  ScalarTensor scalar(sym, Domain<>{}, Codomain<>{}, {key});
  scalar.block(key)[] = S(1, 2);
  EXPECT_EQ(adjoint(scalar).block(key)[], S(1, -2));
  EXPECT_EQ(conj(adjoint(scalar)).block(key)[], S(1, 2));
}

#if UNI20_HAS_MPREAL
TEST(BlockAdjointPrecision, NestedViewsFollowOwnerPrecision)
{
  using S = complex<mpreal>;
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}}, "leg");
  using Matrix = BlockTensor<S, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<2> key{{0, 0}};
  auto p = Precision::bits(128), q = Precision::bits(256);
  Matrix a(sym, Domain{leg}, Codomain{leg}, {key}, p);
  auto view = conj(adjoint(a));
  auto block = view.block(key);
  a.default_precision(q);
  EXPECT_EQ(precision_of(view), q);
  EXPECT_EQ(precision_of(block), q);
  EXPECT_EQ(precision_of(block[0, 1]), p);
}
#endif

template <class A, class B> void expect_matrix_blocks(A const& a, B const& b)
{
  ASSERT_EQ(a.domain(), b.domain());
  ASSERT_EQ(a.codomain(), b.codomain());
  ASSERT_EQ(a.stored_block_count(), 1);
  ASSERT_TRUE(std::ranges::equal(a.stored_keys(), b.stored_keys()));
  auto actual = a.block_by_ordinal(0);
  auto ref = b.block_by_ordinal(0);
  ASSERT_EQ(actual.extents(), ref.extents());
  for (index_type i = 0; i < ref.extent(0); ++i)
    for (index_type j = 0; j < ref.extent(1); ++j)
      EXPECT_EQ((actual[i, j]), (ref[i, j]));
}

TYPED_TEST(BlockAdjoint, ContractsEitherSideAgainstIndependentlyFilledMatrices)
{
  using S = TypeParam;
  Symmetry sym{"N:U(1)"};
  auto q = make_qnum(sym, {{"N", 1}});
  BlockSpace rows(sym, {{q, 3}}, "rows"), cols(sym, {{q, 2}}, "cols");
  using Matrix = BlockTensor<S, Domain<BlockSpace>, Codomain<BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<2> key{{0, 0}};
  Matrix a(sym, Domain{rows}, Codomain{cols}, {key});
  Matrix dagger(sym, Domain{cols}, Codomain{rows}, {key});
  Matrix conjugate(sym, Domain{rows}, Codomain{cols}, {key});
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 2; ++j)
    {
      S value = sample<S>(i, j);
      a.block(key)[i, j] = value;
      dagger.block(key)[j, i] = uni20::conj(value);
      conjugate.block(key)[i, j] = uni20::conj(value);
    }
  expect_matrix_blocks(contract<1, 0>(adjoint(a), a), contract<1, 0>(dagger, a));
  expect_matrix_blocks(contract<1, 0>(a, adjoint(a)), contract<1, 0>(a, dagger));
  expect_matrix_blocks(contract_adjacent<1>(conj(a), adjoint(a)), contract_adjacent<1>(conjugate, dagger));
  expect_matrix_blocks(contract_adjacent<1>(adjoint(a), conj(a)), contract_adjacent<1>(dagger, conjugate));
}
} // namespace
