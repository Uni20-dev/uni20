#include "block_tensor_planar_cases.hpp"

namespace uni20::test::planar
{
TEST(BlockTensorCategories, FermionParityMatchesParityWithoutCrossings)
{
  auto const a = matrix<Fermionic>();
  auto const b = matrix<BosonicAbelian>();
  check_maps(a, b);
  check_linear(a, b);
  check_svd(a, b);

  auto stored = []<class T>(T const& t) {
    auto const& leg = t.codomain().template space<0>();
    return materialize_join<cdouble, block_tensor_category_t<T>>(join_legs(leg, leg));
  };
  expect_equal(stored(a), stored(b));
}

TEST(BlockTensorCategories, SelfAdjointSpectraKeepTheirCategory)
{
  check_eigh(matrix<Fermionic>(), matrix<BosonicAbelian>());
}

TEST(BlockTensorCategories, NoBraidingAdmitsFermionParity)
{
  using None = Category<FusionStyle::unique, BraidingStyle::none>;
  auto const m = matrix<None>();
  auto const result = contract(adjoint(m), m);
  static_assert(std::same_as<block_tensor_category_t<decltype(result)>, None>);
  EXPECT_EQ((result.block(BlockKey<2>{{1, 1}})[0, 0]), cdouble(30));
}
} // namespace uni20::test::planar
