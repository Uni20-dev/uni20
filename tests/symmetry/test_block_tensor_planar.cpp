// Planar operations of BlockTensor, each checked against an explicit index sum on the dense
// picture of the tensor, in which every leg is the direct sum of its sectors.

#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>

#include "block_tensor_test_indices.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

namespace
{

// ---------------------------------------------------------------------------------------------
// The dense picture
// ---------------------------------------------------------------------------------------------

struct LegLayout
{
    std::vector<std::size_t> offsets; // dense offset of each key coordinate of the leg
    std::size_t dimension = 0;
    bool has_key = false;
    bool has_dense_axis = false;
};

auto layout_of(BlockSpace const& space) -> LegLayout
{
  LegLayout layout;
  layout.has_key = true;
  layout.has_dense_axis = true;
  for (auto const& sector : space)
  {
    layout.offsets.push_back(layout.dimension);
    layout.dimension += static_cast<std::size_t>(sector.dim);
  }
  return layout;
}

auto layout_of(LocalSpace const& space) -> LegLayout
{
  LegLayout layout;
  layout.has_key = true;
  for (std::size_t state = 0; state < space.size(); ++state)
    layout.offsets.push_back(layout.dimension++);
  return layout;
}

// A dual leg has the sectors of its underlying space, in the same order.
template <class SpaceType> auto layout_of(Dual<SpaceType> const& space) -> LegLayout { return layout_of(space.base()); }

template <std::size_t Leg, class Tensor> auto leg_layout(Tensor const& tensor) -> LegLayout
{
  constexpr std::size_t codomain_size = block_tensor_codomain_t<Tensor>::size();
  if constexpr (Leg < codomain_size)
    return layout_of(tensor.codomain().template space<Leg>());
  else
    return layout_of(tensor.domain().template space<Leg - codomain_size>());
}

template <class Tensor> auto leg_layouts(Tensor const& tensor) -> std::vector<LegLayout>
{
  return [&]<std::size_t... Leg>(std::index_sequence<Leg...>) {
    return std::vector<LegLayout>{leg_layout<Leg>(tensor)...};
  }(std::make_index_sequence<block_tensor_type_t<Tensor>::order()>{});
}

template <class T> class DenseArray {
  public:
    explicit DenseArray(std::vector<std::size_t> shape) : shape_(std::move(shape))
    {
      std::size_t size = 1;
      for (auto const extent : shape_)
        size *= extent;
      values_.assign(size, T{});
    }

    auto shape() const -> std::vector<std::size_t> const& { return shape_; }
    auto values() const -> std::vector<T> const& { return values_; }
    auto operator[](std::vector<std::size_t> const& index) -> T& { return values_[this->offset(index)]; }
    auto operator[](std::vector<std::size_t> const& index) const -> T const& { return values_[this->offset(index)]; }

  private:
    auto offset(std::vector<std::size_t> const& index) const -> std::size_t
    {
      std::size_t result = 0;
      for (std::size_t axis = 0; axis < shape_.size(); ++axis)
        result = result * shape_[axis] + index[axis];
      return result;
    }

    std::vector<std::size_t> shape_;
    std::vector<T> values_;
};

template <class Function> void for_each_dense_index(std::vector<std::size_t> const& shape, Function&& function)
{
  for (auto const extent : shape)
    if (extent == 0) return;
  std::vector<std::size_t> index(shape.size(), 0);
  while (true)
  {
    function(std::as_const(index));
    std::size_t axis = shape.size();
    while (true)
    {
      if (axis == 0) return;
      --axis;
      if (++index[axis] < shape[axis]) break;
      index[axis] = 0;
    }
  }
}

template <class Tensor> auto to_dense(Tensor const& tensor)
{
  using value_type = block_tensor_value_t<Tensor>;
  constexpr std::size_t order = block_tensor_type_t<Tensor>::order();
  auto const legs = leg_layouts(tensor);
  std::vector<std::size_t> shape;
  for (auto const& leg : legs)
    shape.push_back(leg.dimension);
  DenseArray<value_type> dense(shape);

  auto const keys = tensor.stored_keys();
  for (std::size_t ordinal = 0; ordinal < keys.size(); ++ordinal)
  {
    auto const block = tensor.block_by_ordinal(ordinal);
    auto const& key = keys[ordinal];
    test::for_each_block_index(block, [&](auto... within) {
      std::array<std::size_t, sizeof...(within)> const position{static_cast<std::size_t>(within)...};
      std::vector<std::size_t> index(order);
      std::size_t key_axis = 0;
      std::size_t dense_axis = 0;
      for (std::size_t leg = 0; leg < order; ++leg)
      {
        std::size_t const sector = legs[leg].has_key ? key.coordinate(key_axis++) : 0;
        std::size_t const offset = legs[leg].has_dense_axis ? position[dense_axis++] : 0;
        index[leg] = legs[leg].offsets[sector] + offset;
      }
      dense[index] = block[within...];
    });
  }
  return dense;
}

// The array whose axis f is axis source_axes[f] of the source.
template <class T> auto dense_permute(DenseArray<T> const& source, std::vector<std::size_t> const& source_axes)
{
  std::vector<std::size_t> shape;
  for (auto const axis : source_axes)
    shape.push_back(source.shape()[axis]);
  DenseArray<T> result(shape);
  std::vector<std::size_t> source_index(source_axes.size());
  for_each_dense_index(shape, [&](std::vector<std::size_t> const& index) {
    for (std::size_t axis = 0; axis < source_axes.size(); ++axis)
      source_index[source_axes[axis]] = index[axis];
    result[index] = source[source_index];
  });
  return result;
}

// Sum over the diagonal of two axes, which the result drops.
template <class T> auto dense_trace(DenseArray<T> const& source, std::size_t first, std::size_t second)
{
  std::vector<std::size_t> shape;
  for (std::size_t axis = 0; axis < source.shape().size(); ++axis)
    if (axis != first && axis != second) shape.push_back(source.shape()[axis]);
  DenseArray<T> result(shape);
  for_each_dense_index(source.shape(), [&](std::vector<std::size_t> const& index) {
    if (index[first] != index[second]) return;
    std::vector<std::size_t> reduced;
    for (std::size_t axis = 0; axis < index.size(); ++axis)
      if (axis != first && axis != second) reduced.push_back(index[axis]);
    result[reduced] += source[index];
  });
  return result;
}

struct OperandAxis
{
    int operand; // 0 for the left operand and 1 for the right
    std::size_t axis;
};

// Sum over the joined pairs of axes (left axis, right axis). `free` lists the axes of the result.
template <class T, class U>
auto dense_pair(DenseArray<T> const& left, DenseArray<U> const& right,
                std::vector<std::pair<std::size_t, std::size_t>> const& joined, std::vector<OperandAxis> const& free)
{
  using value_type = decltype(T{} * U{});
  std::vector<std::size_t> shape;
  for (auto const& axis : free)
    shape.push_back(axis.operand == 0 ? left.shape()[axis.axis] : right.shape()[axis.axis]);
  DenseArray<value_type> result(shape);
  std::vector<std::size_t> index(free.size());
  for_each_dense_index(left.shape(), [&](std::vector<std::size_t> const& l) {
    for_each_dense_index(right.shape(), [&](std::vector<std::size_t> const& r) {
      for (auto const& [left_axis, right_axis] : joined)
        if (l[left_axis] != r[right_axis]) return;
      for (std::size_t axis = 0; axis < free.size(); ++axis)
        index[axis] = free[axis].operand == 0 ? l[free[axis].axis] : r[free[axis].axis];
      result[index] += left[l] * right[r];
    });
  });
  return result;
}

template <class T> auto dense_norm(DenseArray<T> const& array) -> double
{
  double sum = 0;
  for (auto const& value : array.values())
    sum += std::norm(value);
  return std::sqrt(sum);
}

template <class T, class U> void expect_dense_near(DenseArray<T> const& actual, DenseArray<U> const& expected)
{
  ASSERT_EQ(actual.shape(), expected.shape());
  // A reference that is zero everywhere would pass for an empty result.
  ASSERT_GT(dense_norm(expected), 0.0);
  for (std::size_t i = 0; i < expected.values().size(); ++i)
    EXPECT_LE(std::abs(actual.values()[i] - expected.values()[i]), 1e-12) << "at flat index " << i;
}

// ---------------------------------------------------------------------------------------------
// Test tensors
// ---------------------------------------------------------------------------------------------

template <class Tensor> void fill_random(Tensor& tensor, std::mt19937& generator)
{
  using value_type = block_tensor_value_t<Tensor>;
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  for (std::size_t ordinal = 0; ordinal < tensor.stored_block_count(); ++ordinal)
  {
    auto block = tensor.block_by_ordinal(ordinal);
    test::for_each_block_index(block, [&](auto... within) {
      if constexpr (Complex<value_type>)
        block[within...] = value_type{distribution(generator), distribution(generator)};
      else
        block[within...] = distribution(generator);
    });
  }
}

// A tensor with random values in its legal blocks. A nonzero `omit_every` leaves out every such
// legal block, so that the operations meet blocks that are not stored.
template <class Value, class Storage = PackedSparseBlockStorage<>, class CodomainType, class DomainType>
auto random_tensor(Symmetry symmetry, CodomainType codomain, DomainType domain, std::mt19937& generator,
                   std::size_t omit_every = 0)
{
  using Tensor = BlockTensor<Value, CodomainType, DomainType, Storage>;
  using Key = typename Tensor::key_type;
  Tensor const structure(symmetry, codomain, domain, std::vector<Key>{});
  std::vector<Key> keys;
  std::size_t count = 0;
  for (auto const& key : structure.legal_block_keys())
  {
    if (omit_every == 0 || ++count % omit_every != 0) keys.push_back(key);
  }
  Tensor tensor(symmetry, std::move(codomain), std::move(domain), std::move(keys));
  fill_random(tensor, generator);
  return tensor;
}

// Whether a call is well formed. A requires-expression is only a soft failure inside a template.
template <class Tensor>
concept Transposable = requires(Tensor&& tensor) { transpose(std::forward<Tensor>(tensor)); };
template <class Tensor, std::size_t CodomainSize>
concept RepartitionableTo = requires(Tensor&& tensor) { repartition<CodomainSize>(std::forward<Tensor>(tensor)); };
template <class Tensor, MorphismSide Side, BoundaryEnd End, std::size_t Count>
concept Bendable = requires(Tensor&& tensor) { repartition<Side, End, Count>(std::forward<Tensor>(tensor)); };
template <class Tensor, BoundaryEnd End>
concept Traceable = requires(Tensor const& tensor) { trace<End>(tensor); };
template <class Left, class Right, std::size_t Count, BoundaryEnd End>
concept AdjacentContractible =
    requires(Left const& left, Right const& right) { contract_adjacent<Count, End>(left, right); };
template <class Left, class Right>
concept Composable = requires(Left const& left, Right const& right) { left* right; };

class BlockTensorPlanarTest : public ::testing::Test {
  protected:
    auto q(int charge) const -> QNum { return make_qnum(sym, {{"N", charge}}); }

    Symmetry sym{"N:U(1)"};
    BlockSpace a{sym, {{q(-1), 1}, {q(0), 2}, {q(1), 1}}, "a"};
    BlockSpace b{sym, {{q(0), 1}, {q(1), 2}}, "b"};
    BlockSpace c{sym, {{q(-1), 2}, {q(0), 1}, {q(1), 1}}, "c"};
    BlockSpace d{sym, {{q(-1), 1}, {q(0), 1}, {q(1), 2}}, "d"};
    BlockSpace e{sym, {{q(0), 2}, {q(1), 1}}, "e"};
    BlockSpace x{sym, {{q(-1), 1}, {q(0), 2}, {q(1), 2}}, "x"};
    BlockSpace y{sym, {{q(0), 1}, {q(1), 2}}, "y"};
    LocalSpace s{sym, {q(-1), q(0), q(0), q(1)}, "s"};
    std::mt19937 generator{20261211};
};

// ---------------------------------------------------------------------------------------------
// Moving the cut
// ---------------------------------------------------------------------------------------------

template <class View, class Dense> void expect_cut(View const& view, Dense const& source, std::vector<std::size_t> axes)
{
  expect_dense_near(to_dense(view), dense_permute(source, axes));
}

TEST_F(BlockTensorPlanarTest, BendsMoveCountedLegsAroundEitherEnd)
{
  auto t = random_tensor<double>(sym, Codomain{a, b, c}, Domain{d, e}, generator, 4);
  auto const dense = to_dense(t);

  // (a) <- (d, e, c̄, b̄)
  auto const out_right = repartition<MorphismSide::Codomain, BoundaryEnd::Right, 2>(t);
  EXPECT_EQ(out_right.codomain(), Codomain{a});
  EXPECT_EQ(out_right.domain(), Domain(d, e, dual(c), dual(b)));
  expect_cut(out_right, dense, {0, 3, 4, 2, 1});

  // (c) <- (b̄, ā, d, e)
  auto const out_left = repartition<MorphismSide::Codomain, BoundaryEnd::Left, 2>(t);
  EXPECT_EQ(out_left.codomain(), Codomain{c});
  EXPECT_EQ(out_left.domain(), Domain(dual(b), dual(a), d, e));
  expect_cut(out_left, dense, {2, 1, 0, 3, 4});

  // (d̄, a, b, c) <- (e)
  auto const in_left = repartition<MorphismSide::Domain, BoundaryEnd::Left, 1>(t);
  EXPECT_EQ(in_left.codomain(), Codomain(dual(d), a, b, c));
  EXPECT_EQ(in_left.domain(), Domain{e});
  expect_cut(in_left, dense, {3, 0, 1, 2, 4});

  // (ē, d̄, a, b, c) <- ()
  auto const in_left_all = repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(t);
  EXPECT_EQ(in_left_all.codomain(), Codomain(dual(e), dual(d), a, b, c));
  expect_cut(in_left_all, dense, {4, 3, 0, 1, 2});

  // (a, b, c, ē, d̄) <- ()
  auto const in_right_all = repartition<MorphismSide::Domain, BoundaryEnd::Right, 2>(t);
  EXPECT_EQ(in_right_all.codomain(), Codomain(a, b, c, dual(e), dual(d)));
  expect_cut(in_right_all, dense, {0, 1, 2, 4, 3});

  // No leg moves.
  auto const unmoved = repartition<MorphismSide::Codomain, BoundaryEnd::Left, 0>(t);
  EXPECT_EQ(unmoved.codomain(), t.codomain());
  EXPECT_EQ(unmoved.domain(), t.domain());
  expect_cut(unmoved, dense, {0, 1, 2, 3, 4});
}

TEST_F(BlockTensorPlanarTest, CountedBendIsTheSameViewAsRepeatedOneLegBends)
{
  auto t = random_tensor<double>(sym, Codomain{a, b, c}, Domain{d, e}, generator, 3);

  auto expect_same_view = [](auto const& counted, auto const& repeated) {
    static_assert(std::same_as<typename std::remove_cvref_t<decltype(counted)>::codomain_type,
                               typename std::remove_cvref_t<decltype(repeated)>::codomain_type>);
    static_assert(std::same_as<typename std::remove_cvref_t<decltype(counted)>::domain_type,
                               typename std::remove_cvref_t<decltype(repeated)>::domain_type>);
    EXPECT_EQ(counted.codomain(), repeated.codomain());
    EXPECT_EQ(counted.domain(), repeated.domain());
    ASSERT_TRUE(std::ranges::equal(counted.stored_keys(), repeated.stored_keys()));
    ASSERT_GT(counted.stored_block_count(), 0U);
    for (std::size_t ordinal = 0; ordinal < counted.stored_block_count(); ++ordinal)
    {
      auto const lhs = counted.block_by_ordinal(ordinal);
      auto const rhs = repeated.block_by_ordinal(ordinal);
      EXPECT_EQ(lhs.mdspan().data_handle(), rhs.mdspan().data_handle());
      for (std::size_t axis = 0; axis < lhs.rank(); ++axis)
      {
        EXPECT_EQ(lhs.extent(axis), rhs.extent(axis));
        EXPECT_EQ(lhs.stride(axis), rhs.stride(axis));
      }
    }
  };

  expect_same_view(repartition<MorphismSide::Codomain, BoundaryEnd::Right, 2>(t),
                   repartition<MorphismSide::Codomain, BoundaryEnd::Right>(
                       repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t)));
  expect_same_view(repartition<MorphismSide::Codomain, BoundaryEnd::Left, 2>(t),
                   repartition<MorphismSide::Codomain, BoundaryEnd::Left>(
                       repartition<MorphismSide::Codomain, BoundaryEnd::Left>(t)));
  expect_same_view(
      repartition<MorphismSide::Domain, BoundaryEnd::Right, 2>(t),
      repartition<MorphismSide::Domain, BoundaryEnd::Right>(repartition<MorphismSide::Domain, BoundaryEnd::Right>(t)));
  expect_same_view(
      repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(t),
      repartition<MorphismSide::Domain, BoundaryEnd::Left>(repartition<MorphismSide::Domain, BoundaryEnd::Left>(t)));
}

TEST_F(BlockTensorPlanarTest, RepartitionToACodomainSizeMovesLegsAroundTheRightEnd)
{
  auto t = random_tensor<double>(sym, Codomain{a, b, c}, Domain{d, e}, generator, 4);
  auto const dense = to_dense(t);

  // The codomain is a prefix of the cyclic word (a, b, c, ē, d̄).
  auto const none = repartition<0>(t);
  EXPECT_EQ(none.domain(), Domain(d, e, dual(c), dual(b), dual(a)));
  expect_cut(none, dense, {3, 4, 2, 1, 0});

  auto const two = repartition<2>(t);
  EXPECT_EQ(two.codomain(), Codomain(a, b));
  EXPECT_EQ(two.domain(), Domain(d, e, dual(c)));
  expect_cut(two, dense, {0, 1, 3, 4, 2});

  auto const three = repartition<3>(t);
  EXPECT_EQ(three.codomain(), t.codomain());
  EXPECT_EQ(three.domain(), t.domain());
  expect_cut(three, dense, {0, 1, 2, 3, 4});

  auto const four = repartition<4>(t);
  EXPECT_EQ(four.codomain(), Codomain(a, b, c, dual(e)));
  EXPECT_EQ(four.domain(), Domain{d});
  expect_cut(four, dense, {0, 1, 2, 4, 3});

  auto const all = repartition<5>(t);
  EXPECT_EQ(all.codomain(), Codomain(a, b, c, dual(e), dual(d)));
  expect_cut(all, dense, {0, 1, 2, 4, 3});

  // A cut of a cut is a cut of the tensor.
  auto const back = repartition<3>(repartition<1>(t));
  EXPECT_EQ(back.codomain(), t.codomain());
  EXPECT_EQ(back.domain(), t.domain());
  expect_cut(back, dense, {0, 1, 2, 3, 4});
}

TEST_F(BlockTensorPlanarTest, TransposeTurnsTheDiagramByHalfATurn)
{
  auto t = random_tensor<complex<double>>(sym, Codomain{a, b, c}, Domain{d, e}, generator, 4);
  auto const dense = to_dense(t);

  // (ē, d̄) <- (c̄, b̄, ā)
  auto turned = transpose(t);
  EXPECT_EQ(turned.codomain(), Codomain(dual(e), dual(d)));
  EXPECT_EQ(turned.domain(), Domain(dual(c), dual(b), dual(a)));
  expect_cut(turned, dense, {4, 3, 2, 1, 0});

  // Turning either way gives the same tensor: the inputs go around the left end and the outputs
  // around the right end, or the other way about.
  auto const one_way = repartition<MorphismSide::Codomain, BoundaryEnd::Right, 3>(
      repartition<MorphismSide::Domain, BoundaryEnd::Left, 2>(t));
  auto const other_way = repartition<MorphismSide::Codomain, BoundaryEnd::Left, 3>(
      repartition<MorphismSide::Domain, BoundaryEnd::Right, 2>(t));
  EXPECT_EQ(one_way.codomain(), turned.codomain());
  EXPECT_EQ(one_way.domain(), turned.domain());
  EXPECT_EQ(other_way.codomain(), turned.codomain());
  EXPECT_EQ(other_way.domain(), turned.domain());
  ASSERT_TRUE(std::ranges::equal(one_way.stored_keys(), turned.stored_keys()));
  ASSERT_TRUE(std::ranges::equal(other_way.stored_keys(), turned.stored_keys()));
  expect_cut(one_way, dense, {4, 3, 2, 1, 0});
  expect_cut(other_way, dense, {4, 3, 2, 1, 0});

  // A second half turn restores the tensor, with its own blocks.
  auto restored = transpose(transpose(t));
  static_assert(std::same_as<typename decltype(restored)::codomain_type, typename decltype(t)::codomain_type>);
  static_assert(std::same_as<typename decltype(restored)::domain_type, typename decltype(t)::domain_type>);
  EXPECT_EQ(restored.codomain(), t.codomain());
  EXPECT_EQ(restored.domain(), t.domain());
  ASSERT_TRUE(std::ranges::equal(restored.stored_keys(), t.stored_keys()));
  ASSERT_GT(t.stored_block_count(), 0U);
  for (std::size_t ordinal = 0; ordinal < t.stored_block_count(); ++ordinal)
    EXPECT_EQ(restored.block_by_ordinal(ordinal).mdspan().data_handle(),
              t.block_by_ordinal(ordinal).mdspan().data_handle());

  // The view aliases the payload: a write through it changes the tensor.
  auto block = turned.block_by_ordinal(0);
  test::for_each_block_index(block, [&](auto... within) { block[within...] = complex<double>{7.0, -3.0}; });
  expect_dense_near(to_dense(turned), dense_permute(to_dense(t), {4, 3, 2, 1, 0}));
  EXPECT_GT(dense_norm(to_dense(t)), dense_norm(dense));
}

TEST_F(BlockTensorPlanarTest, ALegThatCrossesTheCutTwiceIsItsUnderlyingSpace)
{
  auto t = random_tensor<double>(sym, Codomain(dual(a), b), Domain{c}, generator);
  auto const turned = transpose(t); // (c̄) <- (b̄, a)
  using Turned = std::remove_cvref_t<decltype(turned)>;
  static_assert(std::same_as<typename Turned::domain_type::template space_type<1>, BlockSpace>);
  static_assert(DualSpace<typename Turned::domain_type::template space_type<0>>);
  static_assert(DualSpace<typename Turned::codomain_type::template space_type<0>>);
  EXPECT_EQ(turned.codomain(), Codomain{dual(c)});
  EXPECT_EQ(turned.domain(), Domain(dual(b), a));
  expect_cut(turned, to_dense(t), {2, 1, 0});
}

TEST_F(BlockTensorPlanarTest, CutViewsRejectOwningTemporariesAndPreserveConstness)
{
  using Tensor = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using View = decltype(transpose(std::declval<Tensor&>()));

  // An lvalue and a temporary borrowed view are sources; an owning temporary is not.
  static_assert(Transposable<Tensor&> && Transposable<Tensor const&> && Transposable<View>);
  static_assert(!Transposable<Tensor>);
  static_assert(RepartitionableTo<Tensor&, 1> && RepartitionableTo<View, 1>);
  static_assert(!RepartitionableTo<Tensor, 1>);
  static_assert(Bendable<Tensor&, MorphismSide::Codomain, BoundaryEnd::Left, 2>);
  static_assert(Bendable<View, MorphismSide::Codomain, BoundaryEnd::Left, 1>);
  static_assert(!Bendable<Tensor, MorphismSide::Codomain, BoundaryEnd::Left, 2>);

  // No more legs than the side has.
  static_assert(Bendable<Tensor&, MorphismSide::Domain, BoundaryEnd::Right, 1>);
  static_assert(!Bendable<Tensor&, MorphismSide::Domain, BoundaryEnd::Right, 2>);
  static_assert(RepartitionableTo<Tensor&, 3>);
  static_assert(!RepartitionableTo<Tensor&, 4>);

  static_assert(MutableBlockTensorView<View>);
  static_assert(!MutableBlockTensorView<decltype(transpose(std::declval<Tensor const&>()))>);
  static_assert(BorrowedBlockTensorView<decltype(repartition<1>(std::declval<Tensor&>()))>);
}

// ---------------------------------------------------------------------------------------------
// Planar trace
// ---------------------------------------------------------------------------------------------

TEST_F(BlockTensorPlanarTest, RightTraceSumsTheLastOutputWithTheLastInput)
{
  auto const t = random_tensor<double>(sym, Codomain{a, b, x}, Domain{c, x}, generator, 5);
  auto const traced = trace<BoundaryEnd::Right>(t);
  static_assert(std::same_as<typename decltype(traced)::codomain_type, Codomain<BlockSpace, BlockSpace>>);
  static_assert(std::same_as<typename decltype(traced)::domain_type, Domain<BlockSpace>>);
  EXPECT_EQ(traced.codomain(), Codomain(a, b));
  EXPECT_EQ(traced.domain(), Domain{c});
  for (auto const& key : traced.stored_keys())
    EXPECT_TRUE(traced.is_legal(key));
  expect_dense_near(to_dense(traced), dense_trace(to_dense(t), 2, 4));
}

TEST_F(BlockTensorPlanarTest, LeftTraceSumsTheFirstOutputWithTheFirstInput)
{
  auto const t = random_tensor<complex<double>>(sym, Codomain{x, a}, Domain{x, b, c}, generator, 5);
  auto const traced = trace<BoundaryEnd::Left>(t);
  EXPECT_EQ(traced.codomain(), Codomain{a});
  EXPECT_EQ(traced.domain(), Domain(b, c));
  expect_dense_near(to_dense(traced), dense_trace(to_dense(t), 0, 2));
}

TEST_F(BlockTensorPlanarTest, TraceJoinsLegsWithoutADenseAxisAndDualLegs)
{
  // A LocalSpace leg selects a state and has no dense axis, so each contribution is a whole block.
  auto const local = random_tensor<double>(sym, Codomain{a, s}, Domain{b, s}, generator);
  expect_dense_near(to_dense(trace<BoundaryEnd::Right>(local)), dense_trace(to_dense(local), 1, 3));
  auto const local_left = random_tensor<double>(sym, Codomain{s, a}, Domain{s, b}, generator);
  expect_dense_near(to_dense(trace<BoundaryEnd::Left>(local_left)), dense_trace(to_dense(local_left), 0, 2));

  auto const dual_legs = random_tensor<double>(sym, Codomain(a, dual(x)), Domain(b, dual(x)), generator, 4);
  auto const traced = trace<BoundaryEnd::Right>(dual_legs);
  EXPECT_EQ(traced.codomain(), Codomain{a});
  expect_dense_near(to_dense(traced), dense_trace(to_dense(dual_legs), 1, 3));

  // The legs that remain have no dense axis, and the joined legs do. The transposed view is
  // (s̄, x̄) <- (s̄, x̄), whose right trace joins the same legs.
  auto const key_only = random_tensor<double>(sym, Codomain{x, s}, Domain{x, s}, generator, 5);
  auto const key_only_dense = to_dense(key_only);
  expect_dense_near(to_dense(trace<BoundaryEnd::Left>(key_only)), dense_trace(key_only_dense, 0, 2));
  expect_dense_near(to_dense(trace<BoundaryEnd::Right>(transpose(key_only))),
                    dense_trace(dense_permute(key_only_dense, {3, 2, 1, 0}), 1, 3));
}

TEST_F(BlockTensorPlanarTest, RepeatedTracesGiveTheFullTrace)
{
  auto const t = random_tensor<double>(sym, Codomain{a, x}, Domain{a, x}, generator);
  auto const dense = to_dense(t);
  double expected = 0;
  for_each_dense_index(dense.shape(), [&](std::vector<std::size_t> const& index) {
    if (index[0] == index[2] && index[1] == index[3]) expected += dense[index];
  });
  ASSERT_NE(expected, 0.0);

  auto const from_right = trace<BoundaryEnd::Right>(trace<BoundaryEnd::Right>(t));
  static_assert(std::remove_cvref_t<decltype(from_right)>::order() == 0);
  ASSERT_EQ(from_right.stored_block_count(), 1U);
  EXPECT_NEAR(from_right.block_by_ordinal(0)[], expected, 1e-12);

  auto const from_left = trace<BoundaryEnd::Left>(trace<BoundaryEnd::Left>(t));
  ASSERT_EQ(from_left.stored_block_count(), 1U);
  EXPECT_NEAR(from_left.block_by_ordinal(0)[], expected, 1e-12);

  auto const mixed = trace<BoundaryEnd::Left>(trace<BoundaryEnd::Right>(t));
  ASSERT_EQ(mixed.stored_block_count(), 1U);
  EXPECT_NEAR(mixed.block_by_ordinal(0)[], expected, 1e-12);
}

TEST_F(BlockTensorPlanarTest, TraceReadsViewsAndCommutesWithTransposeAndAdjoint)
{
  auto const t = random_tensor<complex<double>>(sym, Codomain{a, x}, Domain{b, x}, generator, 4);
  auto const traced = trace<BoundaryEnd::Right>(t); // (a) <- (b)

  // transpose(t) : (x̄, b̄) <- (x̄, ā), whose left trace is the transpose of the right trace of t.
  auto const of_transpose = trace<BoundaryEnd::Left>(transpose(t));
  EXPECT_EQ(of_transpose.codomain(), Codomain{dual(b)});
  EXPECT_EQ(of_transpose.domain(), Domain{dual(a)});
  expect_dense_near(to_dense(of_transpose), to_dense(transpose(traced)));

  // adjoint(t) : (b, x) <- (a, x), whose blocks are read through a conjugating accessor.
  auto const of_adjoint = trace<BoundaryEnd::Right>(adjoint(t));
  EXPECT_EQ(of_adjoint.codomain(), Codomain{b});
  EXPECT_EQ(of_adjoint.domain(), Domain{a});
  expect_dense_near(to_dense(of_adjoint), to_dense(adjoint(traced)));
}

TEST_F(BlockTensorPlanarTest, TraceIntoCompleteStorageZerosBlocksWithNoContribution)
{
  using Key = BlockKey<4>;
  using Source =
      BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  // One stored block: a and c in their charge-zero sectors and both joined legs in sector 1.
  auto const zero_of = [&](BlockSpace const& space) {
    for (std::size_t sector = 0; sector < space.size(); ++sector)
      if (space[sector].q == q(0)) return sector;
    throw std::logic_error("space has no charge-zero sector");
  };
  Key const key{{zero_of(a), 1, zero_of(c), 1}};
  Source t(sym, Codomain{a, x}, Domain{c, x}, {key});
  fill_random(t, generator);

  auto const traced = trace<BoundaryEnd::Right, PackedCompleteBlockStorage<>>(t);
  EXPECT_TRUE(traced.has_all_legal_blocks());
  EXPECT_GT(traced.stored_block_count(), 1U);
  expect_dense_near(to_dense(traced), dense_trace(to_dense(t), 1, 3));

  auto const sparse = trace<BoundaryEnd::Right>(t);
  EXPECT_EQ(sparse.stored_block_count(), 1U);
}

// A leg may be empty: a BlockSpace with no sectors, or a LocalSpace with no states. A tensor with
// such a leg has no legal block, and every operation still returns a tensor over the right legs.
TEST_F(BlockTensorPlanarTest, EmptyLegsGiveTensorsWithNoBlocks)
{
  BlockSpace const none(sym, "none");
  LocalSpace const no_states(sym, "no states");
  auto const dim = [](auto const& space) { return layout_of(space).dimension; };
  auto const shape_of = [](auto const& tensor) { return to_dense(tensor).shape(); };
  using Shape = std::vector<std::size_t>;

  auto t = random_tensor<double>(sym, Codomain{a, none}, Domain{c, none}, generator);
  auto u = random_tensor<double>(sym, Codomain{no_states, x}, Domain{no_states, x}, generator);
  EXPECT_EQ(t.stored_block_count(), 0U);
  EXPECT_EQ(u.stored_block_count(), 0U);

  // Moving the cut.
  auto const bent = repartition<MorphismSide::Domain, BoundaryEnd::Right>(t); // (a, none, none*) <- (c)
  EXPECT_TRUE(bent.stored_keys().empty());
  EXPECT_EQ(shape_of(bent), (Shape{dim(a), 0, 0, dim(c)}));
  auto const turned = transpose(u); // (x*, no_states*) <- (x*, no_states*)
  EXPECT_TRUE(turned.stored_keys().empty());
  EXPECT_EQ(shape_of(turned), (Shape{dim(x), 0, dim(x), 0}));

  // The joined legs are empty, so no source block exists: the sparse result has no block and a
  // complete result holds only zeros.
  auto const traced = trace<BoundaryEnd::Right>(t); // (a) <- (c)
  EXPECT_EQ(traced.stored_block_count(), 0U);
  EXPECT_EQ(shape_of(traced), (Shape{dim(a), dim(c)}));
  auto const complete = trace<BoundaryEnd::Right, PackedCompleteBlockStorage<>>(t);
  EXPECT_TRUE(complete.has_all_legal_blocks());
  EXPECT_GT(complete.stored_block_count(), 0U);
  EXPECT_EQ(dense_norm(to_dense(complete)), 0.0);
  auto const over_states = trace<BoundaryEnd::Left, PackedCompleteBlockStorage<>>(u); // (x) <- (x)
  EXPECT_GT(over_states.stored_block_count(), 0U);
  EXPECT_EQ(dense_norm(to_dense(over_states)), 0.0);

  // Another leg is empty, so the result has an empty leg too.
  auto const beside_empty = trace<BoundaryEnd::Right>(u); // (no_states) <- (no_states)
  EXPECT_EQ(beside_empty.stored_block_count(), 0U);
  EXPECT_EQ(shape_of(beside_empty), (Shape{0, 0}));

  // The full trace of a map on the zero space is the number zero.
  auto v = random_tensor<double>(sym, Codomain{none}, Domain{none}, generator);
  EXPECT_EQ(trace<BoundaryEnd::Right>(v).stored_block_count(), 0U);
  auto const number = trace<BoundaryEnd::Left, PackedCompleteBlockStorage<>>(v);
  ASSERT_EQ(number.stored_block_count(), 1U);
  EXPECT_EQ((number.block(BlockKey<0>{})[]), 0.0);

  // Pairings over an empty leg, and beside one.
  auto const left = random_tensor<double>(sym, Codomain{a}, Domain{none, d}, generator);  // (a) <- (none, d)
  auto const right = random_tensor<double>(sym, Codomain{e, none}, Domain{c}, generator); // (e, none) <- (c)
  auto const other_hand = contract_adjacent<1, BoundaryEnd::Left>(left, right);           // (e, a) <- (c, d)
  EXPECT_EQ(other_hand.stored_block_count(), 0U);
  EXPECT_EQ(shape_of(other_hand), (Shape{dim(e), dim(a), dim(c), dim(d)}));
  auto const filled = contract_adjacent<1, BoundaryEnd::Left, PackedCompleteBlockStorage<>>(left, right);
  EXPECT_TRUE(filled.has_all_legal_blocks());
  EXPECT_GT(filled.stored_block_count(), 0U);
  EXPECT_EQ(dense_norm(to_dense(filled)), 0.0);

  auto const map = random_tensor<double>(sym, Codomain{a}, Domain{c}, generator);
  auto const beside = tensor_product(v, map); // (none, a) <- (none, c)
  EXPECT_EQ(beside.stored_block_count(), 0U);
  EXPECT_EQ(shape_of(beside), (Shape{0, dim(a), 0, dim(c)}));
  auto const lower = random_tensor<double>(sym, Codomain{none, d}, Domain{b}, generator);
  auto const composed = left * lower; // (a) <- (b)
  EXPECT_EQ(composed.stored_block_count(), 0U);
  EXPECT_EQ(shape_of(composed), (Shape{dim(a), dim(b)}));
}

TEST_F(BlockTensorPlanarTest, TraceRequiresEqualJoinedSpaces)
{
  BlockSpace relabelled = x;
  relabelled.set_label("other");
  auto const t = random_tensor<double>(sym, Codomain{a, x}, Domain{b, relabelled}, generator);
  EXPECT_THROW((trace<BoundaryEnd::Right>(t)), std::invalid_argument);

  using Square =
      BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  using Mixed = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, Dual<BlockSpace>>,
                            PackedSparseBlockStorage<>>;
  using NoInput = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<>, PackedSparseBlockStorage<>>;
  static_assert(Traceable<Square, BoundaryEnd::Right> && Traceable<Square, BoundaryEnd::Left>);
  // The joined legs must have one space type, and both must exist.
  static_assert(!Traceable<Mixed, BoundaryEnd::Right>);
  static_assert(Traceable<Mixed, BoundaryEnd::Left>);
  static_assert(!Traceable<NoInput, BoundaryEnd::Left>);
}

// ---------------------------------------------------------------------------------------------
// The other-hand pairing, the tensor product and composition
// ---------------------------------------------------------------------------------------------

TEST_F(BlockTensorPlanarTest, OtherHandPairingJoinsFirstInputsToLastOutputs)
{
  // L : (a, b) <- (x, c) and R : (d, x) <- (e) give (d, a, b) <- (e, c).
  auto const left = random_tensor<double>(sym, Codomain{a, b}, Domain{x, c}, generator, 5);
  auto const right = random_tensor<double>(sym, Codomain{d, x}, Domain{e}, generator, 4);
  auto const paired = contract_adjacent<1, BoundaryEnd::Left>(left, right);
  static_assert(std::same_as<typename decltype(paired)::codomain_type, Codomain<BlockSpace, BlockSpace, BlockSpace>>);
  static_assert(std::same_as<typename decltype(paired)::domain_type, Domain<BlockSpace, BlockSpace>>);
  EXPECT_EQ(paired.codomain(), Codomain(d, a, b));
  EXPECT_EQ(paired.domain(), Domain(e, c));
  for (auto const& key : paired.stored_keys())
    EXPECT_TRUE(paired.is_legal(key));
  expect_dense_near(to_dense(paired),
                    dense_pair(to_dense(left), to_dense(right), {{2, 1}}, {{1, 0}, {0, 0}, {0, 1}, {1, 2}, {0, 3}}));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingJoinsSeveralLegsAndPromotesScalars)
{
  // L : (a) <- (x, y, c) and R : (d, x, y) <- (e, b) give (d, a) <- (e, b, c).
  auto const left = random_tensor<complex<double>>(sym, Codomain{a}, Domain{x, y, c}, generator, 5);
  auto const right = random_tensor<double>(sym, Codomain{d, x, y}, Domain{e, b}, generator, 4);
  auto const paired = contract_adjacent<2, BoundaryEnd::Left>(left, right);
  static_assert(std::same_as<block_tensor_value_t<decltype(paired)>, complex<double>>);
  EXPECT_EQ(paired.codomain(), Codomain(d, a));
  EXPECT_EQ(paired.domain(), Domain(e, b, c));
  expect_dense_near(to_dense(paired), dense_pair(to_dense(left), to_dense(right), {{1, 1}, {2, 2}},
                                                 {{1, 0}, {0, 0}, {1, 3}, {1, 4}, {0, 3}}));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingJoinsLegsWithoutADenseAxis)
{
  // A LocalSpace leg selects a state and has no dense axis. One is joined here and two are free.
  // L : (a, u) <- (s, dual(c)) and R : (u, s) <- (b) give (u, a, u) <- (b, dual(c)).
  LocalSpace const u(sym, {q(0), q(1), q(1)}, "u");
  auto const left = random_tensor<complex<double>>(sym, Codomain{a, u}, Domain(s, dual(c)), generator, 4);
  auto const right = random_tensor<double>(sym, Codomain{u, s}, Domain{b}, generator, 3);
  auto const paired = contract_adjacent<1, BoundaryEnd::Left>(left, right);
  EXPECT_EQ(paired.codomain(), Codomain(u, a, u));
  EXPECT_EQ(paired.domain(), Domain(b, dual(c)));
  expect_dense_near(to_dense(paired),
                    dense_pair(to_dense(left), to_dense(right), {{2, 1}}, {{1, 0}, {0, 0}, {0, 1}, {1, 2}, {0, 3}}));

  auto const complete = contract_adjacent<1, BoundaryEnd::Left, PackedCompleteBlockStorage<>>(left, right);
  EXPECT_TRUE(complete.has_all_legal_blocks());
  expect_dense_near(to_dense(complete), to_dense(paired));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingWithNoFreeLegsOnTheSeamSideIsComposition)
{
  // With no free input of L and no free output of R the two pairings agree.
  auto const left = random_tensor<double>(sym, Codomain{a}, Domain{x, y}, generator);
  auto const right = random_tensor<double>(sym, Codomain{x, y}, Domain{c, d}, generator, 3);
  auto const other_hand = contract_adjacent<2, BoundaryEnd::Left>(left, right);
  auto const composed = contract(left, right);
  EXPECT_EQ(other_hand.codomain(), composed.codomain());
  EXPECT_EQ(other_hand.domain(), composed.domain());
  ASSERT_TRUE(std::ranges::equal(other_hand.stored_keys(), composed.stored_keys()));
  expect_dense_near(to_dense(other_hand), to_dense(composed));

  // The right-hand spelling is contract_adjacent<N>.
  auto const right_hand = contract_adjacent<2, BoundaryEnd::Right>(left, right);
  ASSERT_TRUE(std::ranges::equal(right_hand.stored_keys(), composed.stored_keys()));
  expect_dense_near(to_dense(right_hand), to_dense(composed));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingOfNoLegsPutsTheRightOperandOnTheLeft)
{
  // (id_B ⊗ L) ∘ (R ⊗ id_A) with nothing joined is R ⊗ L : (B, V) <- (C, A).
  auto const left = random_tensor<double>(sym, Codomain{a}, Domain{b}, generator);
  auto const right = random_tensor<double>(sym, Codomain{c}, Domain{d}, generator);
  auto const paired = contract_adjacent<0, BoundaryEnd::Left>(left, right);
  auto const product = tensor_product(right, left);
  EXPECT_EQ(paired.codomain(), Codomain(c, a));
  EXPECT_EQ(paired.domain(), Domain(d, b));
  EXPECT_EQ(paired.codomain(), product.codomain());
  EXPECT_EQ(paired.domain(), product.domain());
  ASSERT_TRUE(std::ranges::equal(paired.stored_keys(), product.stored_keys()));
  expect_dense_near(to_dense(paired), to_dense(product));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingReadsViewsAndFillsCompleteStorage)
{
  auto const lower = random_tensor<double>(sym, Codomain(c, dual(x)), Domain(a, b), generator, 4);
  auto const upper = random_tensor<double>(sym, Codomain{d}, Domain(e, dual(x)), generator, 3);
  auto const left = transpose(lower);                                              // (b̄, ā) <- (x, c̄)
  auto const right = repartition<MorphismSide::Domain, BoundaryEnd::Right>(upper); // (d, x) <- (e)
  EXPECT_EQ(left.domain(), Domain(x, dual(c)));
  EXPECT_EQ(right.codomain(), Codomain(d, x));

  // (d, b̄, ā) <- (e, c̄)
  auto const paired = contract_adjacent<1, BoundaryEnd::Left>(left, right);
  EXPECT_EQ(paired.codomain(), Codomain(d, dual(b), dual(a)));
  EXPECT_EQ(paired.domain(), Domain(e, dual(c)));
  expect_dense_near(to_dense(paired),
                    dense_pair(to_dense(left), to_dense(right), {{2, 1}}, {{1, 0}, {0, 0}, {0, 1}, {1, 2}, {0, 3}}));

  auto const complete = contract_adjacent<1, BoundaryEnd::Left, PackedCompleteBlockStorage<>>(left, right);
  EXPECT_TRUE(complete.has_all_legal_blocks());
  EXPECT_GE(complete.stored_block_count(), paired.stored_block_count());
  expect_dense_near(to_dense(complete), to_dense(paired));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingJoinsALatticeColumn)
{
  // The vertex T : (l, d) <- (u, r). The vertical bond joins the lower vertex's first input to
  // the upper vertex's last output: (l1, l2, d2) <- (u1, r1, r2).
  BlockSpace const horizontal(sym, {{q(-1), 1}, {q(0), 2}, {q(1), 1}}, "x");
  BlockSpace const vertical(sym, {{q(-1), 1}, {q(0), 1}, {q(1), 2}}, "y");
  auto const vertex =
      random_tensor<double>(sym, Codomain{horizontal, vertical}, Domain{vertical, horizontal}, generator, 6);
  auto const column = contract_adjacent<1, BoundaryEnd::Left>(vertex, vertex);
  EXPECT_EQ(column.codomain(), Codomain(horizontal, horizontal, vertical));
  EXPECT_EQ(column.domain(), Domain(vertical, horizontal, horizontal));
  auto const dense = to_dense(vertex);
  // lower = left operand with axes (l2, d2, u2, r2); upper = right operand with axes (l1, d1, u1, r1).
  expect_dense_near(to_dense(column),
                    dense_pair(dense, dense, {{2, 1}}, {{1, 0}, {0, 0}, {0, 1}, {1, 2}, {1, 3}, {0, 3}}));
}

TEST_F(BlockTensorPlanarTest, OtherHandPairingRequiresEqualJoinedSpaces)
{
  BlockSpace relabelled = x;
  relabelled.set_label("other");
  auto const left = random_tensor<double>(sym, Codomain{a}, Domain{x, c}, generator);
  auto const right = random_tensor<double>(sym, Codomain{d, relabelled}, Domain{e}, generator);
  EXPECT_THROW((contract_adjacent<1, BoundaryEnd::Left>(left, right)), std::invalid_argument);

  using Left = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  using Right = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  using DualRight =
      BlockTensor<double, Codomain<BlockSpace, Dual<BlockSpace>>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  static_assert(AdjacentContractible<Left, Right, 1, BoundaryEnd::Left>);
  static_assert(AdjacentContractible<Left, Right, 2, BoundaryEnd::Left>);
  static_assert(AdjacentContractible<Left, Right, 2, BoundaryEnd::Right>);
  // The joined legs must have one space type, and there must be enough of them.
  static_assert(!AdjacentContractible<Left, DualRight, 1, BoundaryEnd::Left>);
  static_assert(!AdjacentContractible<Left, Right, 3, BoundaryEnd::Left>);
  static_assert(!AdjacentContractible<Left, Left, 2, BoundaryEnd::Left>);
}

TEST_F(BlockTensorPlanarTest, TensorProductPlacesOperandsSideBySide)
{
  // L : (a) <- (b, c) and R : (d, x) <- (e) give (a, d, x) <- (b, c, e).
  auto const left = random_tensor<complex<double>>(sym, Codomain{a}, Domain{b, c}, generator, 3);
  auto const right = random_tensor<double>(sym, Codomain{d, x}, Domain{e}, generator, 4);
  auto const product = tensor_product(left, right);
  EXPECT_EQ(product.codomain(), Codomain(a, d, x));
  EXPECT_EQ(product.domain(), Domain(b, c, e));
  for (auto const& key : product.stored_keys())
    EXPECT_TRUE(product.is_legal(key));
  expect_dense_near(to_dense(product),
                    dense_pair(to_dense(left), to_dense(right), {}, {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 2}, {1, 2}}));

  // It is contract_adjacent<0>.
  auto const adjacent = contract_adjacent<0>(left, right);
  ASSERT_TRUE(std::ranges::equal(adjacent.stored_keys(), product.stored_keys()));
  expect_dense_near(to_dense(adjacent), to_dense(product));
}

TEST_F(BlockTensorPlanarTest, StarComposesMaps)
{
  auto const left = random_tensor<double>(sym, Codomain{a, b}, Domain{x, y}, generator, 4);
  auto const right = random_tensor<double>(sym, Codomain{x, y}, Domain{c}, generator, 3);
  auto const composed = left * right;
  auto const reference = contract(left, right);
  static_assert(std::same_as<decltype(composed), decltype(reference)>);
  EXPECT_EQ(composed.codomain(), Codomain(a, b));
  EXPECT_EQ(composed.domain(), Domain{c});
  ASSERT_TRUE(std::ranges::equal(composed.stored_keys(), reference.stored_keys()));
  expect_dense_near(to_dense(composed),
                    dense_pair(to_dense(left), to_dense(right), {{2, 0}, {3, 1}}, {{0, 0}, {0, 1}, {1, 2}}));
  for (std::size_t ordinal = 0; ordinal < reference.stored_block_count(); ++ordinal)
  {
    auto const lhs = composed.block_by_ordinal(ordinal);
    auto const rhs = reference.block_by_ordinal(ordinal);
    test::for_each_block_index(rhs, [&](auto... within) { EXPECT_EQ((lhs[within...]), (rhs[within...])); });
  }

  // Views compose too: the transpose of a composition composes the transposes in reverse.
  auto const turned = transpose(right) * transpose(left); // (c̄) <- (b̄, ā)
  expect_dense_near(to_dense(turned), to_dense(transpose(reference)));

  using Map = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<>>;
  static_assert(Composable<Map, Map>);
  static_assert(Composable<decltype(left), decltype(right)>);
  // Composition needs as many inputs on the left as outputs on the right.
  static_assert(!Composable<decltype(left), Map>);
}

} // namespace
