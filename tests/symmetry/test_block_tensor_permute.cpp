#include <uni20/symmetry/block_tensor_mapped_view.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/tensor/permute.hpp>

#include <gtest/gtest.h>

#include <array>
#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

using namespace uni20;
using namespace uni20::symmetry;

template <class Tensor>
concept CanSwapTwoAxesAsRvalue = requires(Tensor&& tensor) { permute<1, 0>(std::forward<Tensor>(tensor)); };

template <class Storage> class BlockTensorPermutationTest : public ::testing::Test {};

using PermutationStorageTypes = ::testing::Types<SeparateSparseBlockStorage<>, PackedSparseBlockStorage<>>;
TYPED_TEST_SUITE(BlockTensorPermutationTest, PermutationStorageTypes);

TYPED_TEST(BlockTensorPermutationTest, PermutesBoundaryTypesLabelsAndDenseAxesWithoutMovingPayload)
{
  Symmetry const sym{"N:U(1)"};
  auto const q1 = make_qnum(sym, {{"N", 1}});
  auto const q2 = make_qnum(sym, {{"N", 2}});
  BlockSpace const left(sym, {{q1, 2}}, "left");
  BlockSpace const right(sym, {{q2, 3}}, "right");
  QNumSpace const output_left(q2, "output-left");
  QNumSpace const output_right(q1, "output-right");

  using Tensor = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<QNumSpace, QNumSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key{{0, 0}};
  Tensor tensor(sym, Codomain{left, right}, Domain{output_left, output_right}, {key});
  auto source = tensor.block(key);
  source[1, 2] = 12.0;

  auto view = permute<1, 0, 3, 2>(tensor);
  using View = decltype(view);
  static_assert(BorrowedBlockTensorView<View>);
  static_assert(std::same_as<typename View::codomain_type, Codomain<BlockSpace, BlockSpace>>);
  static_assert(std::same_as<typename View::domain_type, Domain<QNumSpace, QNumSpace>>);
  static_assert(!requires(Tensor& candidate) { permute<2, 1, 0, 3>(candidate); });

  EXPECT_EQ(view.codomain().template space<0>().label(), "right");
  EXPECT_EQ(view.codomain().template space<1>().label(), "left");
  EXPECT_EQ(view.domain().template space<0>().label(), "output-right");
  EXPECT_EQ(view.domain().template space<1>().label(), "output-left");
  EXPECT_TRUE(view.is_legal(key));

  auto block = view.block(key);
  EXPECT_EQ(block.mdspan().data_handle(), source.mdspan().data_handle());
  EXPECT_EQ(block.extent(0), 3);
  EXPECT_EQ(block.extent(1), 2);
  EXPECT_EQ(block.stride(0), source.stride(1));
  EXPECT_EQ(block.stride(1), source.stride(0));
  EXPECT_DOUBLE_EQ((block[2, 1]), 12.0);

  auto restored = permute<1, 0, 3, 2>(view);
  static_assert(std::same_as<typename decltype(restored)::codomain_type, typename Tensor::codomain_type>);
  static_assert(std::same_as<typename decltype(restored)::domain_type, typename Tensor::domain_type>);
  EXPECT_EQ(restored.codomain(), tensor.codomain());
  EXPECT_EQ(restored.domain(), tensor.domain());
  EXPECT_EQ(restored.block(key).mdspan().data_handle(), source.mdspan().data_handle());
}

TYPED_TEST(BlockTensorPermutationTest, ResortsLogicalKeysWhileKeepingPhysicalBindings)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const codomain_left(sym, {q0}, "codomain-left");
  LocalSpace const codomain_right(sym, {q0, q0}, "codomain-right");
  LocalSpace const domain_left(sym, {q0, q0}, "domain-left");
  LocalSpace const domain_right(sym, {q0}, "domain-right");

  using Tensor = BlockTensor<double, Codomain<LocalSpace, LocalSpace>, Domain<LocalSpace, LocalSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const first_source{{0, 0, 1, 0}};
  Key const second_source{{0, 1, 0, 0}};
  Tensor tensor(sym, Codomain{codomain_left, codomain_right}, Domain{domain_left, domain_right},
                {first_source, second_source});
  tensor.block(first_source)[] = 10.0;
  tensor.block(second_source)[] = 20.0;
  auto* const first_address = tensor.block(first_source).mdspan().data_handle();
  auto* const second_address = tensor.block(second_source).mdspan().data_handle();

  auto view = permute<1, 0, 3, 2>(tensor);
  Key const first_view{{0, 0, 0, 1}};
  Key const second_view{{1, 0, 0, 0}};
  ASSERT_EQ(view.stored_keys().size(), 2);
  EXPECT_EQ(view.stored_keys()[0], first_view);
  EXPECT_EQ(view.stored_keys()[1], second_view);
  EXPECT_EQ(view.block(first_view).mdspan().data_handle(), first_address);
  EXPECT_EQ(view.block(second_view).mdspan().data_handle(), second_address);
  EXPECT_DOUBLE_EQ(view.block(first_view)[], 10.0);
  EXPECT_DOUBLE_EQ(view.block(second_view)[], 20.0);
}

TYPED_TEST(BlockTensorPermutationTest, TensorUnitPermutationIsIdentityView)
{
  Symmetry const sym{"N:U(1)"};
  using Tensor = BlockTensor<double, Codomain<>, Domain<>, TypeParam>;
  using Key = typename Tensor::key_type;
  Tensor tensor(sym, Codomain<>{}, Domain<>{}, {Key{}});
  tensor.block(Key{})[] = 3.0;

  auto view = permute<>(tensor);
  static_assert(decltype(view)::order() == 0);
  EXPECT_EQ(view.codomain(), tensor.codomain());
  EXPECT_EQ(view.domain(), tensor.domain());
  EXPECT_EQ(view.block(Key{}).mdspan().data_handle(), tensor.block(Key{}).mdspan().data_handle());
  EXPECT_DOUBLE_EQ(view.block(Key{})[], 3.0);
}

TYPED_TEST(BlockTensorPermutationTest, MaterializesBorrowedIdentityMetadataWithoutCopyingPayload)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  BlockSpace const rows(sym, {{q0, 2}}, "rows");
  BlockSpace const columns(sym, {{q0, 3}}, "columns");
  using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const key{{0, 0}};
  Tensor tensor(sym, Codomain{rows}, Domain{columns}, {key});
  tensor.block(key)[1, 2] = 7.0;

  auto view = as_block_tensor_view(std::as_const(tensor));
  static_assert(BorrowedBlockTensorView<decltype(view)>);
  static_assert(!MutableBlockTensorView<decltype(view)>);
  EXPECT_EQ(view.codomain(), tensor.codomain());
  EXPECT_EQ(view.domain(), tensor.domain());
  ASSERT_EQ(view.stored_keys().size(), tensor.stored_keys().size());
  EXPECT_EQ(view.stored_keys()[0], tensor.stored_keys()[0]);
  EXPECT_EQ(view.block(key).mdspan().data_handle(), tensor.block(key).mdspan().data_handle());
  EXPECT_DOUBLE_EQ((view.block(key)[1, 2]), 7.0);

  tensor.block(key)[1, 2] = 11.0;
  EXPECT_DOUBLE_EQ((view.block(key)[1, 2]), 11.0);
}

TYPED_TEST(BlockTensorPermutationTest, PermutationAndRepartitionBendAnInteriorFactorExplicitly)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  LocalSpace const left(sym, {q0}, "left");
  LocalSpace const moved(sym, {q0, q0}, "moved");
  LocalSpace const right(sym, {q0}, "right");
  LocalSpace const output(sym, {q0}, "output");

  using Tensor = BlockTensor<double, Codomain<LocalSpace, LocalSpace, LocalSpace>, Domain<LocalSpace>, TypeParam>;
  using Key = typename Tensor::key_type;
  Key const source_key{{0, 1, 0, 0}};
  Tensor tensor(sym, Codomain{left, moved, right}, Domain{output}, {source_key});
  tensor.block(source_key)[] = 6.0;
  auto* const address = tensor.block(source_key).mdspan().data_handle();

  auto bent = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(permute<0, 2, 1, 3>(tensor));
  using Bent = decltype(bent);
  static_assert(BorrowedBlockTensorView<Bent>);
  static_assert(std::same_as<typename Bent::codomain_type, Codomain<LocalSpace, LocalSpace>>);
  static_assert(std::same_as<typename Bent::domain_type, Domain<LocalSpace, Dual<LocalSpace>>>);
  Key const bent_key{{0, 0, 0, 1}};
  EXPECT_EQ(bent.codomain().template space<0>().label(), "left");
  EXPECT_EQ(bent.codomain().template space<1>().label(), "right");
  EXPECT_EQ(bent.domain().template space<0>().label(), "output");
  EXPECT_EQ(bent.domain().template space<1>().label(), "moved");
  EXPECT_EQ(bent.block(bent_key).mdspan().data_handle(), address);
  bent.block(bent_key)[] = 7.0;
  EXPECT_DOUBLE_EQ(tensor.block(source_key)[], 7.0);

  auto restored = permute<0, 2, 1, 3>(repartition<MorphismSide::Domain, BoundaryEnd::Right>(bent));
  EXPECT_EQ(restored.codomain(), tensor.codomain());
  EXPECT_EQ(restored.domain(), tensor.domain());
  EXPECT_EQ(restored.block(source_key).mdspan().data_handle(), address);
  EXPECT_DOUBLE_EQ(restored.block(source_key)[], 7.0);
}

TEST(BlockTensorPermutationTest, AsyncMdspecPermutationPreservesEpochIdentityAndPermutesMapping)
{
  Symmetry const sym{"N:U(1)"};
  auto const q0 = QNum::identity(sym);
  BlockSpace const first(sym, {{q0, 2}}, "first");
  BlockSpace const second(sym, {{q0, 3}}, "second");
  using Tensor = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<>, AsyncSeparateSparseBlockStorage<>>;
  using Key = typename Tensor::key_type;
  static_assert(!CanSwapTwoAxesAsRvalue<Tensor>);
  Key const key{{0, 0}};
  Tensor tensor(sym, Codomain{first, second}, Domain<>{}, {key});
  auto source = tensor.block(key);

  auto view = permute<1, 0>(permute<1, 0>(permute<1, 0>(tensor)));
  auto block = view.block(key);
  static_assert(MutableRankedTensorView<decltype(block), 2>);
  static_assert(!ImmediateTensorView<decltype(block)>);
  EXPECT_EQ(block.extent(0), 3);
  EXPECT_EQ(block.extent(1), 2);
  EXPECT_EQ(block.stride(0), source.stride(1));
  EXPECT_EQ(block.stride(1), source.stride(0));
  EXPECT_EQ(&mdspec_of(block).data_descriptor().async_block(), &tensor.async_block(key));
}

TEST(BlockTensorPermutationTest, IdentityViewPreservesCompressedDiagonalMapping)
{
  Symmetry const sym{"N:U(1)"};
  BlockSpace const space(sym, {{QNum::identity(sym), 3}}, "diagonal");
  using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  Tensor::key_type const key{{0, 0}};
  Tensor tensor(sym, Codomain{space}, Domain{space}, {key});
  tensor.diagonal_values(key)[1] = 7.0;
  auto view = [&] {
    auto temporary = as_block_tensor_view(std::as_const(tensor));
    return as_block_tensor_view(temporary);
  }();
  static_assert(DiagonalBlockTensorView<decltype(view)>);
  static_assert(!MutableBlockTensorView<decltype(view)>);
  auto block = view.block(key);
  auto values = diagonal_components(mdspec_of(block));
  EXPECT_EQ(values.data_handle(), tensor.diagonal_values(key).data());
  EXPECT_EQ(values.extent(0), 3);
  EXPECT_DOUBLE_EQ(values[1], 7.0);
  EXPECT_DOUBLE_EQ((view.block(key)[0, 1]), 0.0);
}

TEST(BlockTensorPermutationTest, AsyncRankZeroPermutationPreservesScalarEpochIdentity)
{
  Symmetry const sym{"N:U(1)"};
  using Tensor = BlockTensor<double, Codomain<>, Domain<>, AsyncSeparateSparseBlockStorage<>>;
  Tensor::key_type const key{};
  Tensor tensor(sym, Codomain<>{}, Domain<>{}, {key});

  auto view = permute<>(tensor);
  auto block = view.block(key);
  static_assert(MutableRankedTensorView<decltype(block), 0>);
  static_assert(!ImmediateTensorView<decltype(block)>);
  EXPECT_EQ(&mdspec_of(block).data_descriptor().async_block(), &tensor.async_block(key));
}

#if UNI20_HAS_MPREAL
namespace
{
// A parent-backed block reporting its owner's default only through
// default_precision_if_set(), with no precision_source() or base(). The
// in-tree conjugation and reshape views follow the same convention.
struct OwnerDefault
{
    std::optional<Precision> value;
};

struct ParentBackedBlock
{
    using storage_policy = HostStorage;
    using element_type = mpreal;
    using extents_type = uni20::dextents<index_type, 2>;
    using borrowed_tensor_view_tag = void;

    OwnerDefault const* owner;
    mpreal* data;

    auto mdspan() { return uni20::mdspan<mpreal, extents_type, uni20::layout_left>{data, extents_type{2, 3}}; }
    auto mdspan() const
    {
      return uni20::mdspan<mpreal const, extents_type, uni20::layout_left>{data, extents_type{2, 3}};
    }
    auto extents() const { return extents_type{2, 3}; }
    auto extent(std::size_t axis) const { return extents().extent(axis); }
    static auto backend_selector() { return HostStorage::backend_selector(); }
    std::optional<Precision> default_precision_if_set() const { return owner->value; }
};
} // namespace

TEST(BlockTensorPermuteTest, PermutedViewsBindPrecisionOnlyToObjectsThatOutliveThem)
{
  auto const p = Precision::bits(128);
  OwnerDefault owner{p};
  std::vector<mpreal> payload(6, mpreal(0, p));
  ParentBackedBlock block{&owner, payload.data()};
  ASSERT_EQ(block.default_precision_if_set(), p);

  // A tensor lvalue outlives the view that borrows it, so the view reads its default.
  auto lvalue_view = uni20::permute<1, 0>(block);
  EXPECT_EQ(lvalue_view.default_precision_if_set(), p);

  // A borrowed temporary and the by-value block of a BlockTensor permutation
  // die before the view, so their addresses are not bound and no default is reported.
  auto temporary_view = uni20::permute<1, 0>(ParentBackedBlock{&owner, payload.data()});
  EXPECT_FALSE(temporary_view.default_precision_if_set().has_value());
  auto block_view = detail::permute_block<std::array<std::size_t, 2>{1, 0}>(block);
  EXPECT_FALSE(block_view.default_precision_if_set().has_value());
  auto read_only_view = detail::make_read_only_block_view(block);
  EXPECT_FALSE(read_only_view.default_precision_if_set().has_value());
}
#endif
