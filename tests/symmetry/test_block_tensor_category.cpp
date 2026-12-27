#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_eigh.hpp>
#include <uni20/symmetry/block_tensor_join.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_svd.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace category_test
{
// The test factors share a two-label encoding. Only the fermionic factor is used for arithmetic.
enum class Factor
{
  fermion,
  twisted,
  multiple
};

template <Factor Kind> struct Charge
{
    bool odd;
    friend Charge operator+(Charge a, Charge b) { return {a.odd != b.odd}; }
    friend Charge dual(Charge q) { return q; }
    friend int degree(Charge) { return 1; }
    friend std::string to_string(Charge q) { return q.odd ? "1" : "0"; }
};
} // namespace category_test

namespace uni20::detail
{
template <category_test::Factor Kind> struct SymmetryFactorTraits<category_test::Charge<Kind>>
{
    using Q = category_test::Charge<Kind>;
    using Factor = category_test::Factor;
    static constexpr auto fusion_style =
        Kind == Factor::multiple ? symmetry::FusionStyle::multiplicity_free : symmetry::FusionStyle::unique;
    static constexpr auto braiding_style =
        Kind == Factor::fermion ? symmetry::BraidingStyle::fermionic : symmetry::BraidingStyle::bosonic;
    static constexpr bool has_trivial_associator = Kind != Factor::twisted;

    static constexpr auto type_name() -> std::string_view
    {
      if constexpr (Kind == Factor::fermion) return "fZ2";
      if constexpr (Kind == Factor::twisted) return "Twisted";
      return "Multiple";
    }
    static constexpr auto packing_axis() -> ChargeAxis { return {2, ChargeSteps::nonnegative, 1}; }
    static constexpr auto encode(Q q) -> std::uint64_t { return q.odd; }
    static constexpr auto decode(std::uint64_t code) -> Q { return {code != 0}; }
};
} // namespace uni20::detail

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using category_test::Factor;

template <Factor Kind> void register_test_factor()
{
  // The registry retains its adapters for the lifetime of the process.
  static auto const* const registered =
      uni20::detail::register_symmetry_factor(new uni20::detail::SymmetryFactor<category_test::Charge<Kind>>);
  static_cast<void>(registered);
}

using F = FusionStyle;
using B = BraidingStyle;
using NoBraiding = Category<F::unique, B::none>;

static_assert([] {
  constexpr auto styles = std::array{F::unique, F::multiplicity_free, F::generic};
  constexpr F products[3][3] = {{F::unique, F::multiplicity_free, F::generic},
                                {F::multiplicity_free, F::multiplicity_free, F::generic},
                                {F::generic, F::generic, F::generic}};
  constexpr bool admission[3][3] = {{true, false, false}, {true, true, false}, {true, true, true}};
  for (std::size_t i = 0; i < styles.size(); ++i)
    for (std::size_t j = 0; j < styles.size(); ++j)
      if (product_style(styles[i], styles[j]) != products[i][j] || admits(styles[i], styles[j]) != admission[i][j])
        return false;
  return true;
}());

static_assert([] {
  constexpr auto styles = std::array{B::none, B::bosonic, B::fermionic, B::general};
  constexpr B products[4][4] = {{B::none, B::none, B::none, B::none},
                                {B::none, B::bosonic, B::fermionic, B::general},
                                {B::none, B::fermionic, B::fermionic, B::general},
                                {B::none, B::general, B::general, B::general}};
  constexpr bool admission[4][4] = {
      {true, true, true, true}, {false, true, false, false}, {false, true, true, false}, {false, true, true, true}};
  for (std::size_t i = 0; i < styles.size(); ++i)
    for (std::size_t j = 0; j < styles.size(); ++j)
      if (product_style(styles[i], styles[j]) != products[i][j] || admits(styles[i], styles[j]) != admission[i][j])
        return false;
  return true;
}());

template <class Cat>
using Matrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>, Cat>;
using DefaultMatrix = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
static_assert(std::same_as<DefaultMatrix, Matrix<BosonicAbelian>>);
static_assert(std::same_as<block_tensor_category_t<Matrix<NoBraiding> const&>, NoBraiding>);

template <class T, bool Enabled> consteval bool check_operations()
{
  static_assert(BlockTensorView<T>);
  constexpr bool bosonic = std::same_as<T, DefaultMatrix>;
  static_assert(PlanarBlockTensor<T> == Enabled);
  static_assert(BosonicAbelianBlockTensor<T> == bosonic);
  static_assert(requires(T& x) { as_block_tensor_view(x); } == Enabled);
  static_assert(requires(T& x) { permute<0, 1>(x); } == bosonic);
  static_assert(requires(T& x) { transpose(x); } == Enabled);
  static_assert(requires(T& x) { repartition<0>(x); } == Enabled);
  static_assert(requires(T& x) { repartition<MorphismSide::Domain, BoundaryEnd::Left>(x); } == Enabled);
  static_assert(requires(T& x) { adjoint(x); } == Enabled);
  static_assert(requires(T& x) { conj(x); } == Enabled);
  static_assert(requires(T& x) { contract(x, x); } == Enabled);
  static_assert(requires(T& x) { contract<1, 0>(x, x); } == Enabled);
  static_assert(requires(T& x) { x* x; } == Enabled);
  static_assert(requires(T& x) { contract_adjacent<1>(x, x); } == Enabled);
  static_assert(requires(T& x) { contract_adjacent<1, BoundaryEnd::Left>(x, x); } == Enabled);
  static_assert(requires(T& x) { tensor_product(x, x); } == Enabled);
  static_assert(requires(T& x) { trace<BoundaryEnd::Right>(x); } == Enabled);
  static_assert(requires(T& x) { precision_of(x); } == Enabled);
  static_assert(requires(T& x) { set_zero(x); } == Enabled);
  static_assert(requires(T& x) { scale(x, 1.0); } == Enabled);
  static_assert(requires(T& x) { add(x, x); } == Enabled);
  static_assert(requires(T& x) { inner_product(x, x); } == Enabled);
  static_assert(requires(T& x) { inner_product_host(x, x); } == Enabled);
  static_assert(requires(T& x) { norm(x); } == Enabled);
  static_assert(requires(T& x) { norm_host(x); } == Enabled);
  static_assert(requires(T& x) { block_svd(x); } == Enabled);
  static_assert(requires(T& x) { block_eigh(x); } == Enabled);
  static_assert(requires(T& x) { linalg::eigh(x); } == Enabled);
  static_assert(requires(T& x) { linalg::truncated_eigh(x); } == Enabled);
  static_assert(requires(T& x) { contract(x, x, x); } == Enabled);
  static_assert(requires(T& x) { add(x, x, x); } == Enabled);
  // The other tensor is bosonic, including when it serves as a fixed output.
  static_assert(requires(T& x, DefaultMatrix& a) { contract(a, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { contract(x, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { contract(x, a, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { contract_adjacent<1>(x, a, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { add(x, a, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { add(a, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { copy(x, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { assign_scale(a, 1.0, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { add_inplace(a, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { axpy(x, 1.0, a); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { inner_product(a, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { a* x; } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { tensor_product(a, x); } == bosonic);
  static_assert(requires(T& x, DefaultMatrix& a) { contract_adjacent<1, BoundaryEnd::Left>(x, a); } == bosonic);
  return true;
}
static_assert(check_operations<DefaultMatrix, true>());
static_assert(check_operations<Matrix<NoBraiding>, true>());
static_assert(check_operations<Matrix<Category<F::unique, B::fermionic>>, true>());
static_assert(check_operations<Matrix<Category<F::unique, B::general>>, true>());
static_assert(check_operations<Matrix<Category<F::multiplicity_free, B::bosonic>>, false>());

// Both tags admit FermionParity, but a shared runtime symmetry does not make them interchangeable.
template <class T, class U> consteval bool reject_mixed_categories()
{
  static_assert(!requires(T& x, U& y) { contract(x, y); });
  static_assert(!requires(T& x, U& y) { contract(x, y, y); });
  static_assert(!requires(T& x, U& y) { add(x, x, y); });
  static_assert(!requires(T& x, U& y) { inner_product(x, y); });
  return true;
}
static_assert(reject_mixed_categories<Matrix<NoBraiding>, Matrix<Category<F::unique, B::fermionic>>>());

using NoBraidingView = decltype(as_block_tensor_view(std::declval<Matrix<NoBraiding> const&>()));
static_assert(std::same_as<block_tensor_category_t<NoBraidingView>, NoBraiding>);
using NestedView = decltype(adjoint(transpose(permute<0, 1>(std::declval<DefaultMatrix&>()))));
static_assert(std::same_as<block_tensor_category_t<NestedView>, BosonicAbelian>);

template <class Cat, bool Enabled> consteval bool check_selection()
{
  using Svd = BlockSvdDecomposition<double, Codomain<BlockSpace>, Domain<BlockSpace>, SerialBlockExecution,
                                    ColumnMajorTensor<double, 2>, ColumnMajorTensor<double, 1>, void, Cat>;
  using Selection = BlockSvdSelection<double>;
  static_assert(requires(Svd const& s) { select_svd_states(s.spectrum()); } == Enabled);
  static_assert(requires(Svd const& s) { make_svd_selection(s.spectrum(), {}); } == Enabled);
  static_assert(requires(Svd const& s, Selection const& p) { complement_svd_selection(s.spectrum(), p); } == Enabled);
  static_assert(requires(Svd const& s) { s.left_null_space(); } == Enabled);
  static_assert(requires(Svd const& s) { s.right_null_space(); } == Enabled);
  static_assert(requires(Svd const& s, Selection const& p) { materialize_svd(s, p); } == Enabled);
  static_assert(requires(Svd const& s, Selection const& p) { materialize_left_singular_vectors(s, p); } == Enabled);
  static_assert(requires(Svd const& s, Selection const& p) { materialize_right_singular_vectors_adjoint(s, p); } ==
                Enabled);
  return true;
}
static_assert(check_selection<BosonicAbelian, true>());
static_assert(check_selection<NoBraiding, true>());
static_assert(check_selection<Category<F::unique, B::fermionic>, true>());
static_assert(check_selection<Category<F::multiplicity_free, B::bosonic>, false>());

template <class Cat> auto make_matrix(Symmetry sym) -> Matrix<Cat>
{
  BlockSpace const leg(sym, {{QNum::identity(sym), 2}}, "leg");
  return {sym, Codomain{leg}, Domain{leg}, {BlockKey<2>{{0, 0}}}};
}

TEST(BlockTensorCategory, BuiltinsSupplyBosonicAbelianStyles)
{
  for (auto sym : {Symmetry::trivial(), Symmetry{"N:U(1)"}, Symmetry{"P:Parity"}, Symmetry{"K:Z(3)"},
                   Symmetry{"N:U(1),P:Parity,K:Z(3)"}})
  {
    EXPECT_EQ(sym.fusion_style(), F::unique);
    EXPECT_EQ(sym.braiding_style(), B::bosonic);
    EXPECT_TRUE(sym.has_trivial_associator());
    EXPECT_EQ(make_matrix<NoBraiding>(sym).symmetry(), sym);
  }
}

TEST(BlockTensorCategory, FermionicFactorRequiresAdmission)
{
  register_test_factor<Factor::fermion>();
  Symmetry const fermion{"P:fZ2"};
  auto const map = join_legs(BlockSpace(fermion), BlockSpace(fermion));
  EXPECT_THROW((void)materialize_join<double>(map), std::invalid_argument);
  auto const stored = materialize_join<double, NoBraiding>(map);
  EXPECT_EQ(stored.symmetry(), fermion);
  EXPECT_EQ((Symmetry{"P:fZ2,N:U(1)"}.braiding_style()), B::fermionic);
  EXPECT_EQ((Symmetry{"N:U(1),P:fZ2"}.braiding_style()), B::fermionic);
  try
  {
    make_matrix<BosonicAbelian>(fermion);
    FAIL() << "A bosonic tensor accepted fermionic braiding";
  }
  catch (std::invalid_argument const& error)
  {
    EXPECT_STREQ(error.what(),
                 "symmetry 'P:fZ2' has fermionic braiding; this BlockTensor admits bosonic braiding only");
  }
  EXPECT_NO_THROW((make_matrix<Category<F::unique, B::fermionic>>(fermion)));
  EXPECT_NO_THROW((make_matrix<Category<F::unique, B::general>>(fermion)));
  EXPECT_NO_THROW(make_matrix<NoBraiding>(fermion));
}

TEST(BlockTensorCategory, ProductWithMultipleFusionOutputsRejectsUniqueFusion)
{
  register_test_factor<Factor::multiple>();
  Symmetry const sym{"N:U(1),X:Multiple"};
  EXPECT_EQ(sym.fusion_style(), F::multiplicity_free);
  EXPECT_THROW((void)join_legs(BlockSpace(sym), BlockSpace(sym)), std::invalid_argument);
  EXPECT_THROW(make_matrix<BosonicAbelian>(sym), std::invalid_argument);
}

template <F Fusion> void expect_associator_rejected(Symmetry sym)
{
  EXPECT_THROW((make_matrix<Category<Fusion, B::none>>(sym)), std::invalid_argument);
  EXPECT_THROW((make_matrix<Category<Fusion, B::bosonic>>(sym)), std::invalid_argument);
  EXPECT_THROW((make_matrix<Category<Fusion, B::fermionic>>(sym)), std::invalid_argument);
  EXPECT_THROW((make_matrix<Category<Fusion, B::general>>(sym)), std::invalid_argument);
}

TEST(BlockTensorCategory, NontrivialAssociatorRejectedInEveryCategory)
{
  register_test_factor<Factor::twisted>();
  Symmetry const sym{"X:Twisted,N:U(1)"};
  EXPECT_FALSE(sym.has_trivial_associator());
  EXPECT_THROW((void)join_legs(BlockSpace(sym), BlockSpace(sym)), std::invalid_argument);
  expect_associator_rejected<F::unique>(sym);
  expect_associator_rejected<F::multiplicity_free>(sym);
  expect_associator_rejected<F::generic>(sym);
}
} // namespace
