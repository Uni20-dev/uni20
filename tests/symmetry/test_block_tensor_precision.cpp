#include "../numerics/precision_cases.hpp"
#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_pairs.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>

using namespace uni20;
using namespace uni20::symmetry;
using namespace uni20::test;

namespace
{
template <class S, class Storage = PackedSparseBlockStorage<>>
using Matrix = BlockTensor<S, Codomain<BlockSpace>, Domain<BlockSpace>, Storage>;

struct Spaces
{
    Symmetry sym{"N:U(1)"};
    QNum q0 = QNum::identity(sym);
    BlockSpace one{sym, {{q0, 1}}, "one"};
    BlockSpace two{sym, {{q0, 1}, {make_qnum(sym, {{"N", 1}}), 1}}, "two"};
    BlockKey<2> k00{{0, 0}}, k01{{0, 1}}, k10{{1, 0}}, k11{{1, 1}};
};

TEST(BlockTensorPrecisionCoverage, ConfiguredCases)
{
  testing::Test::RecordProperty("runtime_metadata_and_exact",
                                UNI20_HAS_MPREAL ? "supported" : "unavailable: MPFR disabled");
  testing::Test::RecordProperty("finite_real_complex_128_256",
                                UNI20_HAS_MPLAPACK_MPREAL
                                    ? "supported: tiled CPU GEMM for real, MPLAPACK GEMM for complex"
                                    : "unavailable: MPLAPACK MPFR disabled");
  testing::Test::RecordProperty("finite_crossed_and_diagonal", UNI20_HAS_MPREAL
                                                                   ? "supported: tiled and reference CPU kernels"
                                                                   : "unavailable: MPFR disabled");
}

TEST(BlockTensorPrecision, FixedPromotionRequiresMarkedSource)
{
  Spaces g;
  Matrix<float> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  Matrix<double> b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
  a.block(g.k00)[0, 0] = 2;
  b.block(g.k00)[0, 0] = 3. + 0x1p-40;
  auto out = contract<1, 0>(assume_exact(a), b);
  static_assert(std::same_as<typename decltype(out)::value_type, double>);
  EXPECT_EQ((out.block(g.k00)[0, 0]), 6. + 0x1p-39);
  contract_adjacent<1>(out, assume_exact(a), b);
  EXPECT_EQ((out.block(g.k00)[0, 0]), 6. + 0x1p-39);
  EXPECT_THROW((contract<1, 0>(out, assume_exact(a), b, Precision::bits(128))), std::invalid_argument);
  EXPECT_EQ((out.block(g.k00)[0, 0]), 6. + 0x1p-39);
  EXPECT_THROW((Matrix<double>(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::bits(128))),
               std::invalid_argument);
}

TEST(BlockTensorPrecision, FixedTraceAndOtherHandPairingRequireNativePrecision)
{
  Spaces g;
  Matrix<double> a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11});
  a.block(g.k00)[0, 0] = 2;
  a.block(g.k11)[0, 0] = 3;
  BlockKey<0> const scalar{};
  EXPECT_EQ((trace<BoundaryEnd::Right>(a).block(scalar)[]), 5);
  EXPECT_EQ((trace<BoundaryEnd::Left>(a, native_precision<double>()).block(scalar)[]), 5);
  EXPECT_THROW((trace<BoundaryEnd::Right>(a, Precision::bits(128))), std::invalid_argument);
  EXPECT_THROW((contract_adjacent<1, BoundaryEnd::Left>(a, a, Precision::bits(128))), std::invalid_argument);
  EXPECT_THROW((tensor_product(a, a, Precision::bits(128))), std::invalid_argument);
}

#if UNI20_HAS_MPREAL
template <class T>
concept WritablePrecisionDefault = requires(T& tensor, Precision p) { tensor.default_precision(p); };

// What an operation does first with an owning output: give it the operation precision. Values held
// at another precision are discarded.
template <class Tensor> void take_as_output(Tensor& tensor, Precision p)
{
  detail::declare_block_output_precision(tensor, p);
}

TEST(BlockTensorPrecision, OwnerDefaultsSurviveViewsCopiesAndAllocation)
{
  Spaces g;
  auto const p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class Storage>() {
    using M = Matrix<mpreal, Storage>;
    M a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    EXPECT_EQ(precision_of(a), p);
    EXPECT_EQ((mpreal(a.block(g.k00)[0, 0]).precision()), p);
    EXPECT_EQ((a.block(g.k00)[0, 0]), 0);
    a.block(g.k00)[0, 0] = mpreal{7, p};
    // Every stored element has the tensor's precision and keeps it, whatever the storage policy.
    EXPECT_EQ((mpreal(a.block(g.k00)[0, 0]).precision()), p);
    EXPECT_THROW((a.block(g.k00)[0, 0] = mpreal{7, q}), std::invalid_argument);
    a.block(g.k00)[0, 0] = mpreal{7};
    EXPECT_EQ((mpreal(a.block(g.k00)[0, 0]).precision()), p);
    auto block = a.block(g.k00);
    auto mapped = permute<0, 1>(permute<0, 1>(a));
    auto read_only = std::as_const(mapped).block(g.k00);
    // Neither a view nor the owner has a setter: an operation changes the owner.
    static_assert(!WritablePrecisionDefault<decltype(block)>);
    static_assert(!WritablePrecisionDefault<decltype(mapped)>);
    static_assert(!WritablePrecisionDefault<M>);
    take_as_output(a, q);
    EXPECT_EQ(precision_of(block), q);
    EXPECT_EQ(precision_of(mapped), q);
    EXPECT_EQ(precision_of(read_only), q);
    EXPECT_FALSE((mpreal(block[0, 0]).initialized()));
    a.block(g.k00)[0, 0] = mpreal{7};
    EXPECT_EQ((mpreal(block[0, 0]).precision()), q);
    M copy = a;
    take_as_output(a, p);
    EXPECT_EQ(precision_of(copy), q);
    EXPECT_EQ((mpreal(copy.block(g.k00)[0, 0]).precision()), q);
    EXPECT_EQ(precision_of(mapped), p);
    M moved = std::move(copy);
    EXPECT_EQ(precision_of(moved), q);
    M empty(g.sym, Codomain{g.one}, Domain{g.one}, std::vector<BlockKey<2>>{}, p);
    EXPECT_EQ(precision_of(empty), p);
    M unset(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    EXPECT_FALSE((mpreal(unset.block(g.k00)[0, 0]).initialized()));
    EXPECT_EQ(precision_of(unset), p);
  };
  check.template operator()<PackedSparseBlockStorage<>>();
  check.template operator()<SeparateSparseBlockStorage<>>();
  check.template operator()<PackedDiagonalBlockStorage<>>();
  using Flat = BlockTensor<mpreal, Codomain<BlockSpace, BlockSpace>, Domain<>, PackedSparseBlockStorage<>>;
  Flat flat(g.sym, Codomain{g.one, g.one}, Domain<>{}, {g.k00}, p);
  auto transposed = permute<1, 0>(flat);
  auto nested = permute<1, 0>(permute<1, 0>(flat));
  take_as_output(flat, q);
  EXPECT_EQ(precision_of(transposed.block(g.k00)), q);
  EXPECT_EQ(precision_of(std::as_const(nested).block(g.k00)), q);
  Matrix<mpreal, PackedCompleteBlockStorage<>> complete(g.sym, Codomain{g.two}, Domain{g.two}, p);
  EXPECT_EQ(complete.stored_block_count(), 2);
  EXPECT_EQ((complete.block(g.k11)[0, 0].precision()), p);
  Matrix<mpreal> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, q);
  auto zeros = a.allocate_like();
  auto unset = a.allocate_like(uninitialized);
  EXPECT_EQ(precision_of(zeros), q);
  EXPECT_EQ((zeros.block(g.k00)[0, 0].precision()), q);
  EXPECT_EQ((zeros.block(g.k00)[0, 0]), 0);
  EXPECT_EQ(precision_of(unset), q);
  EXPECT_FALSE((mpreal(unset.block(g.k00)[0, 0]).initialized()));
}

TEST(BlockTensorPrecision, ExactContractionAndExplicitPrecisionForMissingDefaults)
{
  Spaces g;
  auto check = [&]<class S>() {
    Matrix<S> a(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    Matrix<S> b(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00});
    a.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    b.block(g.k00)[0, 0] = S{exact_rational("3/7")};
    EXPECT_THROW((contract<1, 0>(a, b)), std::logic_error);
    auto out = contract<1, 0>(a, b, Precision::exact());
    EXPECT_EQ((out.block(g.k00)[0, 0]), S{exact_rational("1/7")});
    EXPECT_TRUE((out.block(g.k00)[0, 0].is_exact()));
    EXPECT_EQ(precision_of(out), Precision::exact());
    // Exact tensors need no request.
    Matrix<S> exact_a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::exact());
    Matrix<S> exact_b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::exact());
    exact_a.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    exact_b.block(g.k00)[0, 0] = S{exact_rational("3/7")};
    contract_adjacent<1>(out, exact_a, exact_b);
    EXPECT_EQ((out.block(g.k00)[0, 0]), S{exact_rational("1/7")});
    EXPECT_TRUE((out.block(g.k00)[0, 0].is_exact()));
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, MixedRealBlockNeedsAnExplicitMarkToWiden)
{
  using Z = complex<mpreal>;
  Spaces g;
  auto const low = Precision::bits(64), p = Precision::bits(128);
  Matrix<mpreal> a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, low);
  Matrix<Z> b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
  a.block(g.k00)[0, 0] = mpreal(2, low);
  b.block(g.k00)[0, 0] = Z("5", "2", p);
  EXPECT_THROW((void)contract_adjacent<1>(a, b, p), std::invalid_argument);
  EXPECT_THROW((void)contract_adjacent<1>(b, a, p), std::invalid_argument);
  auto check = [&](auto const& result, Precision expected) {
    EXPECT_EQ(precision_of(result), expected);
    EXPECT_EQ((result.block(g.k00)[0, 0]), Z("10", "4", expected));
  };
  check(contract_adjacent<1>(a, b, low), low);
  check(contract_adjacent<1>(b, a, low), low);
  check(contract_adjacent<1>(assume_exact(a), b), p);
  check(contract_adjacent<1>(b, assume_exact(a), p), p);
}

TEST(BlockTensorPrecision, DefaultSelectorContractsCrossedBlockAxes)
{
  Spaces g;
  auto const p = Precision::bits(256);
  auto leg = [&](std::size_t n) { return BlockSpace(g.sym, {{g.q0, n}}); };
  auto check = [&]<class S>() {
    using Site =
        BlockTensor<S, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
    BlockKey<4> key{};
    Site a(g.sym, Codomain{leg(2), leg(3)}, Domain{leg(4), leg(5)}, {key}, p);
    Site b(g.sym, Codomain{leg(5), leg(4)}, Domain{leg(2), leg(3)}, {key}, p);
    auto left = a.block(key);
    auto right = b.block(key);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 4; ++k)
          for (int l = 0; l < 5; ++l)
          {
            left[i, j, k, l] = S{1 + i + 2 * j + 3 * k + 5 * l};
            right[l, k, i, j] = S{1 + l + 2 * k + 3 * i + 5 * j};
          }

    auto result = contract_pairs<AxisPair{2, 1}, AxisPair{3, 0}>(a, b, p);
    ASSERT_EQ(result.stored_block_count(), 1u);
    EXPECT_EQ(precision_of(result), p);
    auto block = result.block(key);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 3; ++j)
        for (int x = 0; x < 2; ++x)
          for (int y = 0; y < 3; ++y)
          {
            int sum = 0;
            for (int k = 0; k < 4; ++k)
              for (int l = 0; l < 5; ++l)
                sum += (1 + i + 2 * j + 3 * k + 5 * l) * (1 + l + 2 * k + 3 * x + 5 * y);
            EXPECT_EQ((block[i, j, x, y]), S{sum});
            EXPECT_EQ(precision_of(block[i, j, x, y]), p);
          }
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, DiagonalComponentsRoundBeforeMultiplication)
{
  Spaces g;
  auto const p = Precision::bits(113), q = Precision::bits(256);
  auto check = [&]<class S>() {
    using Diag = Matrix<S, PackedDiagonalBlockStorage<>>;
    Diag a(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, q);
    Diag low(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::bits(53));
    EXPECT_THROW((void)contract_adjacent<1>(a, low, p), std::invalid_argument);
    Diag b(g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    auto left = a.block(g.k00);
    auto right = b.block(g.k00);
    auto x = diagonal_components(left.mdspan());
    auto y = diagonal_components(right.mdspan());
    x[0] = S{exact_rational("1/3")};
    y[0] = S{3};
    auto result = contract_adjacent<1>(a, b, p);
    S const value = result.block(g.k00)[0, 0];
    EXPECT_EQ(value, S{1});
    EXPECT_EQ(precision_of(value), p);
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, IrregularTraceRoundsOnlyMatchingCoordinates)
{
  Spaces g;
  IrregularSpace const leg(g.sym, {{g.q0, 2}, {g.q0, 3}});
  auto const p = Precision::bits(128), q = Precision::bits(256);
  using Map = BlockTensor<mpreal, Codomain<IrregularSpace>, Domain<IrregularSpace>, PackedCompleteBlockStorage<>>;
  Map a(g.sym, Codomain{leg}, Domain{leg}, q);
  auto const third = exact_rational("1/3"), seventh = exact_rational("1/7");
  a.block(g.k00)[1, 1] = mpreal{third};
  a.block(g.k11)[2, 2] = mpreal{seventh};
  a.block(g.k01)[0, 0] = mpreal{42};
  auto const copied = a;
  EXPECT_EQ(precision_of(copied), q);
  auto const result = trace<BoundaryEnd::Right>(copied, p);
  EXPECT_EQ(precision_of(result), p);
  EXPECT_EQ(result.block(BlockKey<0>{})[], third.at(q).at(p) + seventh.at(q).at(p));
}

TEST(BlockTensorPrecision, TraceConvertsEveryContributionToTheOperationPrecision)
{
  Spaces g;
  auto const p = Precision::bits(128), q = Precision::bits(256);
  BlockKey<0> const scalar{};
  auto const third = exact_rational("1/3"), seventh = exact_rational("1/7");
  auto check = [&]<class S>() {
    // Every entry has the precision of its tensor, q: the exact values are rounded into it. The
    // joined legs select two sectors, so the two entries are in different blocks.
    Matrix<S> a(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, q);
    a.block(g.k00)[0, 0] = S{third};
    a.block(g.k11)[0, 0] = S{seventh};
    auto out = trace<BoundaryEnd::Right>(a);
    S const value = out.block(scalar)[];
    EXPECT_EQ(precision_of(out), q);
    EXPECT_EQ(precision_of(value), q);
    EXPECT_EQ(value, S{third.at(q) + seventh.at(q)});

    // An explicit request converts each contribution before it is summed.
    auto low = trace<BoundaryEnd::Left>(a, p);
    S const low_value = low.block(scalar)[];
    EXPECT_EQ(precision_of(low), p);
    EXPECT_EQ(precision_of(low_value), p);
    EXPECT_EQ(low_value, S{third.at(q).at(p) + seventh.at(q).at(p)});

    // The two entries on the diagonal of one block.
    BlockSpace wide(g.sym, {{g.q0, 2}}, "wide");
    Matrix<S> b(uninitialized, g.sym, Codomain{wide}, Domain{wide}, {g.k00}, q);
    b.block(g.k00)[0, 0] = S{third};
    b.block(g.k00)[0, 1] = S{5};
    b.block(g.k00)[1, 0] = S{6};
    b.block(g.k00)[1, 1] = S{seventh};
    auto of_block = trace<BoundaryEnd::Right>(b);
    S const block_value = of_block.block(scalar)[];
    EXPECT_EQ(precision_of(block_value), q);
    EXPECT_EQ(block_value, S{third.at(q) + seventh.at(q)});

    // Only the joined diagonal is read and converted, so the entries off it may be unset.
    Matrix<S> c_diagonal(uninitialized, g.sym, Codomain{wide}, Domain{wide}, {g.k00}, q);
    c_diagonal.block(g.k00)[0, 0] = S{third};
    c_diagonal.block(g.k00)[1, 1] = S{seventh};
    auto of_diagonal = trace<BoundaryEnd::Left>(c_diagonal, p);
    S const diagonal_value = of_diagonal.block(scalar)[];
    EXPECT_EQ(precision_of(diagonal_value), p);
    EXPECT_EQ(diagonal_value, S{third.at(q).at(p) + seventh.at(q).at(p)});

    // Zeros of a complete result have the operation precision.
    using Wide =
        BlockTensor<S, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
    Wide c(uninitialized, g.sym, Codomain{g.two, g.two}, Domain{g.two, g.two}, {BlockKey<4>{{0, 0, 0, 0}}}, q);
    c.block(BlockKey<4>{{0, 0, 0, 0}})[0, 0, 0, 0] = S{third};
    auto complete = trace<BoundaryEnd::Right, PackedCompleteBlockStorage<>>(c);
    EXPECT_EQ(complete.stored_block_count(), 2);
    EXPECT_EQ((S(complete.block(g.k00)[0, 0])), S{third.at(q)});
    EXPECT_EQ((S(complete.block(g.k11)[0, 0])), S{0});
    EXPECT_EQ(precision_of(S(complete.block(g.k11)[0, 0])), q);

    // Joined legs with no sectors leave every legal result block without a contribution.
    BlockSpace const none(g.sym, "none");
    Matrix<S> e(uninitialized, g.sym, Codomain{none}, Domain{none}, std::vector<BlockKey<2>>{}, q);
    auto of_none = trace<BoundaryEnd::Right, PackedCompleteBlockStorage<>>(e);
    ASSERT_EQ(of_none.stored_block_count(), 1);
    EXPECT_EQ(precision_of(S(of_none.block(scalar)[])), q);
    EXPECT_EQ((S(of_none.block(scalar)[])), S{0});
    Wide f(uninitialized, g.sym, Codomain{g.two, none}, Domain{g.two, none}, std::vector<BlockKey<4>>{}, q);
    auto of_wide = trace<BoundaryEnd::Right, PackedCompleteBlockStorage<>>(f, p);
    ASSERT_EQ(of_wide.stored_block_count(), 2);
    EXPECT_EQ(precision_of(of_wide), p);
    EXPECT_EQ(precision_of(S(of_wide.block(g.k00)[0, 0])), p);
    EXPECT_EQ(precision_of(S(of_wide.block(g.k11)[0, 0])), p);
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

// A joined leg may have a dense axis of no extent. BlockTensor cannot build that case yet: DenseSpace
// is not a leg type so far, and a BlockSpace sector has positive dimension. So this calls the block
// kernel of the trace directly. A sum over no terms is an exact zero; the result must still have the
// operation precision.
TEST(BlockTensorPrecision, TraceKernelGivesTheOperationPrecisionForAnEmptyJoinedAxis)
{
  auto const p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class S>() {
    using Wide =
        BlockTensor<S, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
    using traits = detail::PlanarTraceTraits<Wide, BoundaryEnd::Right>;
    static_assert(traits::codomain_dense_axis == 1 && traits::domain_dense_axis == 3);
    ColumnMajorTensor<S, 4> source(2, 0, 2, 0, q); // the joined axes have no extent
    DenseMatrix<S> output(uninitialized, 2, 2, p); // the trace gives its result the operation precision

    // The first contribution initializes the block.
    detail::accumulate_planar_trace_block<traits>(output, source, true, p);
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t j = 0; j < 2; ++j)
      {
        S const value = output[i, j];
        EXPECT_EQ(precision_of(value), p);
        EXPECT_EQ(value, S{0});
      }

    // A later one is added to it.
    output[0, 1] = S{mpreal{5, p}};
    detail::accumulate_planar_trace_block<traits>(output, source, false, p);
    EXPECT_EQ(precision_of(S(output[0, 1])), p);
    EXPECT_EQ((S(output[0, 1])), (S{mpreal{5, p}}));
    EXPECT_EQ(precision_of(S(output[1, 0])), p);

    // Exact mode keeps exact arithmetic.
    DenseMatrix<S> exact_output(uninitialized, 2, 2, Precision::exact());
    ColumnMajorTensor<S, 4> exact_source(2, 0, 2, 0, Precision::exact());
    detail::accumulate_planar_trace_block<traits>(exact_output, exact_source, true, Precision::exact());
    EXPECT_EQ(precision_of(S(exact_output[1, 1])), Precision::exact());
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, CutViewsFollowTheOwnerAndPairingsResolveOnePrecision)
{
  Spaces g;
  auto const p = Precision::bits(128), q = Precision::bits(256);
  auto check = [&]<class S>() {
    Matrix<S> a(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    Matrix<S> b(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, p);
    a.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    b.block(g.k00)[0, 0] = S{exact_rational("3/7")};

    // A cut is a view of its owner's values and has its owner's precision. It follows the owner
    // when an operation takes the owner as its output at another precision.
    auto turned = transpose(a);
    auto bent = repartition<2>(a);
    auto counted = repartition<MorphismSide::Codomain, BoundaryEnd::Left, 1>(a);
    static_assert(!WritablePrecisionDefault<decltype(turned)>);
    EXPECT_EQ(precision_of(turned), p);
    take_as_output(a, q);
    EXPECT_EQ(precision_of(turned), q);
    EXPECT_EQ(precision_of(bent), q);
    EXPECT_EQ(precision_of(counted), q);
    EXPECT_EQ(precision_of(transpose(transpose(a))), q);
    a.block(g.k00)[0, 0] = S{exact_rational("1/3")};

    // The pairings resolve one precision like every contraction: differing finite precisions
    // need an explicit choice.
    EXPECT_THROW((contract_adjacent<1, BoundaryEnd::Left>(a, b)), std::invalid_argument);
    EXPECT_THROW((tensor_product(a, b)), std::invalid_argument);

    // Exact tensors give exact results.
    Matrix<S> exact_a(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::exact());
    Matrix<S> exact_b(uninitialized, g.sym, Codomain{g.one}, Domain{g.one}, {g.k00}, Precision::exact());
    exact_a.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    exact_b.block(g.k00)[0, 0] = S{exact_rational("3/7")};
    auto paired = contract_adjacent<1, BoundaryEnd::Left>(exact_a, exact_b);
    EXPECT_EQ((paired.block(g.k00)[0, 0]), S{exact_rational("1/7")});
    EXPECT_TRUE((paired.block(g.k00)[0, 0].is_exact()));
    EXPECT_EQ(precision_of(paired), Precision::exact());
    auto product = tensor_product(exact_a, exact_b);
    EXPECT_EQ((product.block(BlockKey<4>{{0, 0, 0, 0}})[0, 0, 0, 0]), S{exact_rational("1/7")});
    EXPECT_EQ(precision_of(product), Precision::exact());
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, ExactTraceAndExplicitPrecisionForMissingDefaults)
{
  Spaces g;
  BlockKey<0> const scalar{};
  auto check = [&]<class S>() {
    Matrix<S> a(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11});
    a.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    a.block(g.k11)[0, 0] = S{exact_rational("3/7")};
    EXPECT_THROW((trace<BoundaryEnd::Right>(a)), std::logic_error);
    auto out = trace<BoundaryEnd::Right>(a, Precision::exact());
    EXPECT_EQ((out.block(scalar)[]), S{exact_rational("16/21")});
    EXPECT_TRUE((out.block(scalar)[].is_exact()));
    EXPECT_EQ(precision_of(out), Precision::exact());
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}

TEST(BlockTensorPrecision, SumHasThePrecisionOfItsInputs)
{
  Spaces g;
  auto const p = Precision::bits(256), q = Precision::bits(128);
  mpreal const third("1/3", p), seventh("1/7", p);
  auto check = [&]<class S, class Storage>() {
    using M = Matrix<S, Storage>;
    M a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
    M b(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00}, p);
    a.block(g.k00)[0, 0] = S{third};
    a.block(g.k11)[0, 0] = S{seventh};
    b.block(g.k00)[0, 0] = S{seventh};
    auto expect_sum = [&](auto const& sum, mpreal const& shared) {
      EXPECT_EQ(precision_of(sum), p);
      EXPECT_EQ((S(sum.block(g.k00)[0, 0])), S{shared});
      EXPECT_EQ((S(sum.block(g.k11)[0, 0])), S{seventh});
      EXPECT_EQ((S(sum.block(g.k00)[0, 0]).precision()), p);
      EXPECT_EQ((S(sum.block(g.k11)[0, 0]).precision()), p);
      // The sum is an ordinary operand of a contraction, which needs a precision.
      EXPECT_EQ(precision_of(contract(sum, a)), p);
    };
    expect_sum(add(a, b), third + seventh);
    expect_sum(add(b, a), third + seventh);
    expect_sum(add(permute<0, 1>(a), b), third + seventh);

    // An exact operand takes the precision of the other one, in the blocks that only it stores too.
    M exact(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, Precision::exact());
    exact.block(g.k00)[0, 0] = S{exact_rational("1/3")};
    exact.block(g.k11)[0, 0] = S{exact_rational("1/7")};
    expect_sum(add(exact, b), exact_rational("1/3") + seventh);
    expect_sum(add(b, exact), exact_rational("1/3") + seventh);
    auto const all_exact = add(exact, exact);
    EXPECT_EQ(precision_of(all_exact), Precision::exact());
    EXPECT_EQ((S(all_exact.block(g.k00)[0, 0])), S{exact_rational("2/3")});

    // Two finite precisions have no common one, whether or not the operands share a block.
    M low(g.sym, Codomain{g.two}, Domain{g.two}, {g.k11}, q);
    low.block(g.k11)[0, 0] = S{1};
    EXPECT_THROW((void)add(a, low), std::invalid_argument);
    EXPECT_THROW((void)add(b, low), std::invalid_argument);

    // Operands without a precision give a sum without one.
    M unlabelled(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00});
    unlabelled.block(g.k00)[0, 0] = S{third};
    auto const sum = add(unlabelled, unlabelled);
    EXPECT_FALSE(sum.default_precision_if_set().has_value());
    EXPECT_EQ((S(sum.block(g.k00)[0, 0])), S{mpreal(2 * third)});
    EXPECT_FALSE(add(b, unlabelled).default_precision_if_set().has_value());
  };
  check.template operator()<mpreal, PackedSparseBlockStorage<>>();
  check.template operator()<mpreal, SeparateSparseBlockStorage<>>();
  check.template operator()<mpreal, PackedDiagonalBlockStorage<>>();
  check.template operator()<complex<mpreal>, PackedSparseBlockStorage<>>();
}

TEST(BlockTensorPrecision, AsyncSumHasThePrecisionOfItsInputs)
{
  Spaces g;
  auto const p = Precision::bits(256);
  mpreal const third("1/3", p), seventh("1/7", p);
  using M = Matrix<mpreal, AsyncSeparateSparseBlockStorage<>>;
  M a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
  M b(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00}, p);
  a.async_block(g.k00).unsafe_value_ref()[0, 0] = third;
  a.async_block(g.k11).unsafe_value_ref()[0, 0] = seventh;
  b.async_block(g.k00).unsafe_value_ref()[0, 0] = seventh;
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto sum = add(a, b);
  EXPECT_EQ(precision_of(sum), p);
  auto const& shared = sum.async_block(g.k00).get_wait(scheduler);
  EXPECT_EQ((shared[0, 0]), third + seventh);
  EXPECT_EQ(shared.default_precision(), p);
  auto const& single = sum.async_block(g.k11).get_wait(scheduler);
  EXPECT_EQ((single[0, 0]), seventh);
  EXPECT_EQ(single.default_precision(), p);
}

TEST(BlockTensorPrecision, ReductionsHaveThePrecisionOfTheirInputs)
{
  Spaces g;
  auto const p = Precision::bits(256);
  mpreal const third("1/3", p);
  auto check = [&]<class S>() {
    Matrix<S> a(g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, p);
    a.block(g.k00)[0, 0] = S{mpreal(3 * third)};
    a.block(g.k11)[0, 0] = S{mpreal(4 * third)};
    mpreal const bound = ldexp(mpreal(1, p), -250);
    mpreal const magnitude = norm_host(a);
    EXPECT_EQ(magnitude.precision(), p);
    EXPECT_LE(abs(mpreal(magnitude - 5 * third)), bound);
    auto const norm_tensor = norm(a);
    EXPECT_EQ(precision_of(norm_tensor), p);
    EXPECT_EQ(norm_tensor[], magnitude);
    auto const product = inner_product(a, a);
    EXPECT_EQ(precision_of(product), p);
    EXPECT_EQ(product[], inner_product_host(a, a));

    // Without a stored block both are zero, at the precision of the tensor.
    Matrix<S> empty(g.sym, Codomain{g.two}, Domain{g.two}, std::vector<BlockKey<2>>{}, p);
    EXPECT_EQ(norm(empty)[], 0);
    EXPECT_EQ(precision_of(norm(empty)), p);
    EXPECT_EQ(inner_product(empty, a)[], S{0});
    EXPECT_EQ(precision_of(inner_product(empty, a)), p);
  };
  check.template operator()<mpreal>();
  check.template operator()<complex<mpreal>>();
}
#endif

#if UNI20_HAS_MPLAPACK_MPREAL
using Cases = testing::Types<PrecisionCase<PrecisionKind::mp128, false>, PrecisionCase<PrecisionKind::mp128, true>,
                             PrecisionCase<PrecisionKind::mp256, false>, PrecisionCase<PrecisionKind::mp256, true>>;
template <class C> class MpfrBlockContraction : public PrecisionTest<C> {};
TYPED_TEST_SUITE(MpfrBlockContraction, Cases);

template <class C> struct ProductCount
{
    int calls = 0;
    linalg::dispatch_diagnostics::scoped_sink sink{[this](auto const& event) {
      if (event.operation == "gemm")
      {
        ASSERT_TRUE(event.succeeded());
        ASSERT_TRUE(event.selected_backend());
        EXPECT_EQ(*event.selected_backend(), C::is_complex ? "blas" : "cpu_tiling");
        ++calls;
      }
    }};
};

TYPED_TEST(MpfrBlockContraction, SparseWorklistAccumulatesAtOnePrecision)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  Spaces g;
  auto const p = C::precision();
  auto const q = Precision::bits(32);
  S const first = C::scalar(C::real(1) + C::gap(), C::gap());
  S const expected = C::scalar(C::real(3) + C::gap(), C::gap());
  auto check = [&]<class Storage>() {
    using M = Matrix<S, Storage>;
    // Repeated local basis states are distinct legal worklist contributions;
    // BlockSpace sectors themselves have unique charges.
    LocalSpace repeated(g.sym, {g.q0, g.q0}, "repeated");
    using Left = BlockTensor<S, Codomain<BlockSpace>, Domain<LocalSpace, BlockSpace>, Storage>;
    using Right = BlockTensor<S, Codomain<LocalSpace, BlockSpace>, Domain<BlockSpace>, Storage>;
    BlockKey<3> k000{{0, 0, 0}}, k010{{0, 1, 0}}, k100{{1, 0, 0}};
    Left a(g.sym, Codomain{g.two}, Domain{repeated, g.one}, {k000, k010}, p);
    Right b(g.sym, Codomain{repeated, g.one}, Domain{g.two}, {k000, k100}, p);
    a.block(k000)[0, 0] = first;
    a.block(k010)[0, 0] = C::scalar(2);
    b.block(k000)[0, 0] = C::scalar(1);
    b.block(k100)[0, 0] = C::scalar(1);
    ProductCount<C> count;
    auto result = contract_adjacent<2>(a, b);
    EXPECT_EQ(result.stored_block_count(), 1);
    EXPECT_EQ((result.block(g.k00)[0, 0]), expected);
    C::expect_precision(S(result.block(g.k00)[0, 0]));
    EXPECT_EQ(precision_of(result), p);
    EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
    M fixed(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, q);
    contract_adjacent<2>(fixed, a, b);
    EXPECT_EQ((fixed.block(g.k00)[0, 0]), expected);
    EXPECT_EQ((fixed.block(g.k11)[0, 0]), S{0});
    EXPECT_EQ((fixed.block(g.k11)[0, 0].precision()), p);
    EXPECT_EQ(precision_of(fixed), p);
    auto complete = contract_adjacent<2, PackedCompleteBlockStorage<>>(a, b);
    EXPECT_EQ(complete.stored_block_count(), 2);
    EXPECT_EQ((complete.block(g.k00)[0, 0]), expected);
    EXPECT_EQ((complete.block(g.k11)[0, 0]), S{0});
    EXPECT_EQ((complete.block(g.k11)[0, 0].precision()), p);
    EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 6 : 0);

    // Operands at different precisions need a request.
    Right low(g.sym, Codomain{repeated, g.one}, Domain{g.two}, {k000, k100}, q);
    low.block(k000)[0, 0] = S{1};
    low.block(k100)[0, 0] = S{1};
    fixed.block(g.k11)[0, 0] = S{7};
    EXPECT_THROW((contract_adjacent<2>(fixed, a, low)), std::invalid_argument);
    EXPECT_THROW((contract_adjacent<2>(fixed, a, low, p)), std::invalid_argument);
    EXPECT_EQ((fixed.block(g.k11)[0, 0]), S{7});
    // A mapped output cannot change the precision of its owner, so nothing is written at q.
    auto mapped = permute<0, 1>(fixed);
    EXPECT_THROW((contract_adjacent<2>(mapped, a, b, q)), std::invalid_argument);
    EXPECT_EQ((fixed.block(g.k11)[0, 0]), S{7});
    EXPECT_EQ(precision_of(fixed), p);
    // At its owner's precision it is an ordinary output.
    contract_adjacent<2>(mapped, a, b);
    EXPECT_EQ((fixed.block(g.k00)[0, 0]), expected);
    EXPECT_EQ((fixed.block(g.k00)[0, 0].precision()), p);
    EXPECT_EQ((fixed.block(g.k11)[0, 0]), S{0});
    EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 8 : 0);
  };
  check.template operator()<PackedSparseBlockStorage<>>();
  check.template operator()<SeparateSparseBlockStorage<>>();
}

template <class Tensor> async::AsyncTask publish(async::WriteBuffer<Tensor> output, Tensor value)
{
  co_await output = std::move(value);
}

TYPED_TEST(MpfrBlockContraction, AsyncBlocksCaptureLogicalPrecisionAndAwaitValues)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using M = Matrix<S, AsyncSeparateSparseBlockStorage<>>;
  Spaces g;
  auto const p = C::precision(), q = Precision::bits(32);
  M a(uninitialized, g.sym, Codomain{g.two}, Domain{g.one}, {g.k00}, p);
  M b(g.sym, Codomain{g.one}, Domain{g.two}, {g.k00}, p);
  b.async_block(g.k00).unsafe_value_ref()[0, 0] = C::scalar(1);
  auto first = C::matrix(1, 1);
  first[0, 0] = C::scalar(C::real(1) + C::gap(), C::gap());
  S const expected = C::scalar(C::real(1) + C::gap(), C::gap());
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto first_write = a.async_block(g.k00).write();
  ProductCount<C> count;
  auto out = contract<1, 0>(a, b);
  scheduler.schedule(publish(std::move(first_write), std::move(first)));
  auto const& value = out.async_block(g.k00).get_wait(scheduler);
  EXPECT_EQ((value[0, 0]), expected);
  EXPECT_EQ(value.default_precision(), p);
  EXPECT_EQ(precision_of(out), p);
  EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 1 : 0);
  contract<1, 0>(out, a, b, q);
  auto const& rounded = out.async_block(g.k00).get_wait(scheduler);
  EXPECT_EQ((rounded[0, 0]), expected.at(q));
  EXPECT_EQ(precision_of(out), q);
  EXPECT_EQ((rounded[0, 0].precision()), q);
  EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 2 : 0);
  M fixed(uninitialized, g.sym, Codomain{g.two}, Domain{g.two}, {g.k00, g.k11}, q);
  contract<1, 0>(fixed, a, b, p);
  auto const& zero = fixed.async_block(g.k11).get_wait(scheduler);
  EXPECT_EQ((zero[0, 0]), S{0});
  EXPECT_EQ((zero[0, 0].precision()), p);
  EXPECT_EQ(zero.default_precision(), p);
  EXPECT_EQ((fixed.async_block(g.k00).get_wait(scheduler)[0, 0]), expected);
  EXPECT_EQ(count.calls, UNI20_ENABLE_DISPATCH_DIAGNOSTICS ? 3 : 0);
}
#endif
} // namespace
