#include "block_tensor_planar_cases.hpp"
#include <uni20/symmetry/block_tensor_eigh.hpp>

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
  auto eig = []<class T>(T const& t) {
    auto d = block_eigh(t);
    using Cat = block_tensor_category_t<T>;
    static_assert(std::same_as<typename decltype(d)::category_type, Cat>);
    static_assert(std::same_as<typename decltype(d.spectrum())::value_type::category_type, Cat>);
    auto selected = select_eigh_states(d);
    return materialize_eigh(d, make_eigh_selection(d.spectrum(), selected.state_ids()));
  };
  auto f = eig(matrix<Fermionic>());
  auto b = eig(matrix<BosonicAbelian>());
  expect_equal(f.eigenvalues, b.eigenvalues);
  expect_equal(f.eigenvectors, b.eigenvectors);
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
