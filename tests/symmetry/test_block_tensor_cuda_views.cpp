#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_join.hpp>
#include <uni20/symmetry/block_tensor_permute.hpp>
#include <uni20/symmetry/block_tensor_repartition.hpp>
#include <uni20/symmetry/block_tensor_trace.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/cuda_access.hpp>

#include <array>
#include <cstdint>

#include <bit>
#include <cstdint>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;
using Storage = PackedSparseBlockStorage<CudaStorage>;

template <class CategoryType, class StorageType>
using TransferMatrix =
    BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedSparseBlockStorage<StorageType>, CategoryType>;

template <class CategoryType>
concept Uploadable = requires(TransferMatrix<CategoryType, HostStorage> const& input,
                              uni20::cuda::DeviceResources& resources) { to_device(input, resources); };

template <class CategoryType>
concept Downloadable = requires(TransferMatrix<CategoryType, CudaStorage> const& input) { to_host(input); };

using NoBraiding = Category<FusionStyle::unique, BraidingStyle::none>;
static_assert(Uploadable<BosonicAbelian> && Downloadable<BosonicAbelian>);
static_assert(Uploadable<NoBraiding> && Downloadable<NoBraiding>);
using Multiple = Category<FusionStyle::multiplicity_free, BraidingStyle::bosonic>;
static_assert(!Uploadable<Multiple> && !Downloadable<Multiple>);

class BlockTensorCudaViews : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int n = 0;
      if (cudaGetDeviceCount(&n) != cudaSuccess || !n) GTEST_SKIP() << "CUDA device unavailable";
    }
};

TEST_F(BlockTensorCudaViews, JoinAndSplitPaddedBlocksOnTheSameDevice)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  // The first block has 3^4 doubles, leaving a gap before the next 64-byte boundary.
  BlockSpace leg(sym, {{QNum::identity(sym), 3}, {make_qnum(sym, {{"N", 1}}), 1}});
  using Padded = PackedSparseBlockStorage<CudaStorage, 64>;
  using Host =
      BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedSparseBlockStorage<>>;
  BlockKey<4> const first{{0, 0, 0, 0}}, second{{0, 1, 1, 0}};
  Host source(sym, Codomain{leg, leg}, Domain{leg, leg}, {first, second});
  std::uint64_t bits = 0x7ff8000000000000ULL;
  for (auto key : source.stored_keys())
  {
    auto block = source.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = std::bit_cast<double>(++bits); });
  }
  source.block(second)[1, 0, 0, 1] = -0.0;

  auto const u = join_legs(leg, leg);
  auto device = to_device(source, resources);
  auto inputs = contract<Padded>(device, adjoint(u));
  auto both = contract<Padded>(u, inputs);
  auto outputs = contract<Padded>(both, u);
  auto result = contract(adjoint(u), outputs);
  static_assert(std::same_as<typename decltype(result)::storage_policy, Storage>);
  EXPECT_TRUE(inputs.storage().has_padding());
  EXPECT_TRUE(both.storage().has_padding());
  EXPECT_TRUE(outputs.storage().has_padding());
  EXPECT_EQ(&result.allocation_context(), &resources);

  auto back = to_host(result);
  ASSERT_EQ(back.stored_block_count(), 5u);
  ASSERT_TRUE(back.contains(first));
  ASSERT_TRUE(back.contains(second));
  for (auto key : back.stored_keys())
  {
    auto block = back.block(key);
    test::for_each_block_index(block, [&](auto... i) {
      auto const expected = source.contains(key) ? source.block(key)[i...] : 0.0;
      EXPECT_EQ(std::bit_cast<std::uint64_t>(block[i...]), std::bit_cast<std::uint64_t>(expected));
    });
  }
}

TEST_F(BlockTensorCudaViews, PackedDiagonalTransfersOnlyStoredComponents)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  auto zero = QNum::identity(sym);
  auto one = make_qnum(sym, {{"N", 1}});
  auto two = make_qnum(sym, {{"N", 2}});
  BlockSpace rows(sym, {{zero, 5}, {one, 2}, {two, 1}}, "rows");
  BlockSpace cols(sym, {{zero, 3}, {one, 2}, {two, 7}}, "cols");
  using Diagonal = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  BlockKey<2> first{{0, 0}}, absent{{1, 1}}, last{{2, 2}};
  Diagonal host(sym, Codomain{rows}, Domain{cols}, {last, first});
  host.diagonal_values(first)[1] = {2, -3};
  host.diagonal_values(last)[0] = {-4, 5};

  auto device = to_device(host, resources);
  static_assert(DiagonalBlockTensorView<decltype(device)> && !ImmediateBlockTensorView<decltype(device)>);
  auto block = device.block(first);
  static_assert(MutableDiagonalMdspecLike<decltype(block.mdspec())>);
  static_assert(CudaAccessibleMdspec<decltype(block.mdspec())> && !HostAccessibleMdspec<decltype(block.mdspec())>);
  static_assert(!MutableMdspecLike<decltype(std::as_const(block).mdspec())>);
  EXPECT_EQ(&device.allocation_context(), &resources);
  EXPECT_EQ(device.storage().buffer().size(), 4u);
  EXPECT_EQ(device.diagonal_values(first).extent(0), 3);
  EXPECT_EQ(device.diagonal_values(last).extent(0), 1);
  EXPECT_FALSE(device.find_block(absent));
  auto copy = to_host(device);
  static_assert(std::same_as<decltype(copy), Diagonal>);
  EXPECT_EQ(copy.codomain(), host.codomain());
  EXPECT_EQ(copy.domain(), host.domain());
  EXPECT_TRUE(std::ranges::equal(copy.stored_keys(), host.stored_keys()));
  for (auto key : host.stored_keys())
    EXPECT_TRUE(std::ranges::equal(copy.diagonal_values(key), host.diagonal_values(key)));

  Diagonal empty(sym, Codomain{rows}, Domain{cols}, {});
  auto no_blocks = to_device(empty, resources);
  EXPECT_EQ(no_blocks.storage().buffer().size(), 0u);
  EXPECT_TRUE(to_host(no_blocks).stored_keys().empty());
}

TEST_F(BlockTensorCudaViews, PackedDiagonalScalesRectangularBlocksAndAccumulates)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  auto zero = QNum::identity(sym);
  BlockSpace rows(sym, {{zero, 3}}, "rows");
  BlockSpace cols(sym, {{zero, 2}}, "cols");
  BlockKey<2> key{{0, 0}};
  using Diagonal = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  Diagonal host(sym, Codomain{rows}, Domain{cols}, {key});
  host.diagonal_values(key)[0] = {1, -2};
  host.diagonal_values(key)[1] = {3, 4};
  auto device = to_device(host, resources);
  auto diagonal = device.block(key);
  DenseMatrix<cdouble> input(4, 2), initial(3, 4);
  for (index_type i = 0; i < 4; ++i)
  {
    input[i, 0] = cdouble{double(i), 2};
    input[i, 1] = cdouble{1, -double(i)};
    for (index_type j = 0; j < 3; ++j)
      initial[j, i] = cdouble{double(i + j), -1};
  }
  auto dense = to_device(input, resources);
  auto out = to_device(initial, resources);
  // Contract the last axis of both inputs. The third output row has no product term.
  constexpr std::array<std::pair<std::size_t, std::size_t>, 1> axes{{{1, 1}}};
  linalg::contract(out, 2., diagonal, dense, axes, -1.);
  auto result = to_host(out);
  for (index_type i = 0; i < 4; ++i)
  {
    for (index_type j = 0; j < 2; ++j)
      EXPECT_EQ((result[j, i]), (2. * host.diagonal_values(key)[j] * input[i, j] - initial[j, i]));
    EXPECT_EQ((result[2, i]), (-initial[2, i]));
  }
}

TEST_F(BlockTensorCudaViews, RectangularDiagonalOuterProductsAndReductionsMatchHost)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  auto zero = QNum::identity(sym);
  BlockSpace rows(sym, {{zero, 3}}, "rows");
  BlockSpace cols(sym, {{zero, 2}}, "cols");
  BlockKey<2> key{};
  using Real = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  using ComplexMap = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace>, PackedDiagonalBlockStorage<>>;
  Real d(sym, Codomain{rows}, Domain{cols}, {key});
  ComplexMap e(sym, Codomain{cols}, Domain{rows}, {key});
  d.diagonal_values(key)[0] = 2;
  d.diagonal_values(key)[1] = -3;
  e.diagonal_values(key)[0] = {1, 2};
  e.diagonal_values(key)[1] = {4, -3};
  Tensor<cdouble, 3> m(2, 4, 3);
  test::for_each_block_index(m,
                             [&](auto i, auto j, auto k) { m[i, j, k] = cdouble(1 + i + 2 * j + 7 * k, 3 * i - j); });
  auto a = to_device(d, resources);
  auto b = to_device(e, resources);
  auto c = to_device(m, resources);

  auto check = [&](auto out, auto const& left, auto const& right, auto const& gpu_left, auto const& gpu_right,
                   auto axes) {
    using Coefficients = std::pair<cdouble, cdouble>;
    for (auto const& [alpha, beta] :
         {Coefficients{{2, -1}, {}}, Coefficients{{2, -1}, {-1, 2}}, Coefficients{{}, {-1, 2}}})
    {
      fill(out, cdouble{7, -4});
      auto device = to_device(out, resources);
      linalg::contract(out, alpha, left, right, axes, beta);
      linalg::contract(device, alpha, gpu_left, gpu_right, axes, beta);
      auto result = to_host(device);
      test::for_each_block_index(out, [&](auto... i) { EXPECT_EQ((result[i...]), (out[i...])); });
    }
  };
  using Pair = std::pair<std::size_t, std::size_t>;
  constexpr std::array<Pair, 0> outer{};
  constexpr std::array<Pair, 2> crossed{{{0, 1}, {1, 0}}};
  check(Tensor<cdouble, 4>(3, 2, 2, 3), d.block(key), e.block(key), a.block(key), b.block(key), outer);
  check(Tensor<cdouble, 4>(2, 3, 3, 2), e.block(key), d.block(key), b.block(key), a.block(key), outer);
  check(Tensor<cdouble, 0>(extents<index_type>{}), d.block(key), e.block(key), a.block(key), b.block(key), crossed);
  check(Tensor<cdouble, 0>(extents<index_type>{}), e.block(key), d.block(key), b.block(key), a.block(key), crossed);
  check(Tensor<cdouble, 5>(3, 2, 2, 4, 3), d.block(key), m, a.block(key), c, outer);
  check(Tensor<cdouble, 5>(2, 4, 3, 3, 2), m, d.block(key), c, a.block(key), outer);
  // Pair the first and last axes of m. The middle axis remains free.
  check(Tensor<cdouble, 1>(4), d.block(key), m, a.block(key), c, std::array<Pair, 2>{{{0, 2}, {1, 0}}});
  check(Tensor<cdouble, 1>(4), m, d.block(key), c, a.block(key), std::array<Pair, 2>{{{2, 0}, {0, 1}}});
}

TEST_F(BlockTensorCudaViews, PackedTransferPreservesOccurrencesAndBitsAcrossPadding)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  auto zero = QNum::identity(sym);
  BlockSpace leg(sym, {{zero, 3}, {make_qnum(sym, {{"N", 1}}), 2}}, "leg");
  using Host = BlockTensor<double, Codomain<BlockSpace, BlockSpace>, Domain<BlockSpace, BlockSpace>,
                           PackedSparseBlockStorage<HostStorage, 64>>;
  using Key = BlockKey<4>;
  Host source(sym, Codomain{leg, leg}, Domain{leg, leg}, {Key{{1, 0, 0, 1}}, Key{{0, 0, 0, 0}}});
  ASSERT_TRUE(source.storage().has_padding());
  std::uint64_t bits = 0x7ff8000000000000ULL;
  for (auto key : source.stored_keys())
  {
    auto block = source.block(key);
    test::for_each_block_index(block, [&](auto... i) { block[i...] = std::bit_cast<double>(++bits); });
  }
  source.block(Key{{0, 0, 0, 0}})[0, 0, 0, 0] = -0.0;
  auto device = to_device(source, resources);
  EXPECT_EQ(&device.allocation_context(), &resources);
  EXPECT_FALSE(device.contains(Key{{1, 1, 1, 1}}));
  auto result = to_host(device);
  EXPECT_EQ(result.symmetry(), sym);
  EXPECT_EQ(result.codomain(), source.codomain());
  EXPECT_EQ(result.domain(), source.domain());
  ASSERT_TRUE(std::ranges::equal(result.stored_keys(), source.stored_keys()));
  for (auto key : source.stored_keys())
  {
    auto block = result.block(key);
    auto reference = source.block(key);
    test::for_each_block_index(block, [&](auto... i) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(block[i...]), std::bit_cast<std::uint64_t>(reference[i...]));
    });
  }
}

TEST_F(BlockTensorCudaViews, TransferPreservesEmptyContextAndCompleteScalar)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  using Empty = BlockTensor<double, Codomain<>, Domain<>, PackedSparseBlockStorage<>>;
  Empty empty(sym, Codomain{}, Domain{}, std::vector<BlockKey<0>>{});
  auto device = to_device(empty, resources);
  EXPECT_EQ(&device.allocation_context(), &resources);
  EXPECT_EQ(to_host(device).stored_block_count(), 0U);

  using ScalarTensor = BlockTensor<cdouble, Codomain<>, Domain<>, PackedCompleteBlockStorage<>>;
  ScalarTensor source(sym, Codomain{}, Domain{});
  source.block(BlockKey<0>{})[] = cdouble(3, -4);
  auto scalar = to_device(source, resources);
  auto result = to_host(scalar);
  static_assert(std::same_as<decltype(result), ScalarTensor>);
  EXPECT_EQ(result.block(BlockKey<0>{})[], cdouble(3, -4));
}

template <class D, class C>
auto seed(uni20::cuda::DeviceResources& resources, Symmetry sym, D codomain, C domain,
          std::vector<BlockKey<D::size() + C::size()>> keys, double next)
{
  using Host = BlockTensor<double, D, C, PackedSparseBlockStorage<>>;
  using Device = BlockTensor<double, D, C, Storage>;
  Host host(sym, codomain, domain, keys);
  Device device(uninitialized, sym, codomain, domain, std::move(keys), resources);
  for (auto key : host.stored_keys())
  {
    auto source = host.block(key);
    test::for_each_block_index(source, [&](auto... i) { source[i...] = ++next; });
    auto target = device.block(key);
    copy(target, source);
  }
  return device;
}

template <class View> auto materialize_on_device(View const& view)
{
  using Tensor = BlockTensor<double, typename View::codomain_type, typename View::domain_type, Storage>;
  auto keys = view.stored_keys();
  Tensor result(uninitialized, view.symmetry(), view.codomain(), view.domain(), {keys.begin(), keys.end()},
                view.allocation_context());
  for (auto key : keys)
  {
    auto target = result.block(key);
    auto source = view.block(key);
    copy(target, source);
  }
  return result;
}

void expect_device_alias(auto mapped, auto original)
{
  auto m = mdspec_of(mapped).data_descriptor();
  auto s = mdspec_of(original).data_descriptor();
  EXPECT_EQ(&m.buffer(), &s.buffer());
  EXPECT_EQ(m.element_offset(), s.element_offset());
}

void expect_device_result(auto const& result, auto const& reference)
{
  static_assert(std::same_as<typename std::remove_cvref_t<decltype(result)>::storage_policy, Storage>);
  EXPECT_EQ(&result.allocation_context(), &reference.allocation_context());
  EXPECT_EQ(result.codomain(), reference.codomain());
  EXPECT_EQ(result.domain(), reference.domain());
  ASSERT_TRUE(std::ranges::equal(result.stored_keys(), reference.stored_keys()));
  ASSERT_GT(result.stored_block_count(), 0U);
  for (auto key : reference.stored_keys())
  {
    auto out = to_host(result.block(key));
    auto ref = to_host(reference.block(key));
    ASSERT_EQ(out.extents(), ref.extents());
    test::for_each_block_index(ref, [&](auto... i) { EXPECT_EQ((out[i...]), (ref[i...])); });
  }
}

// The host tensor with the boundary, stored keys and values of a device tensor.
template <class DeviceTensor> auto host_twin(DeviceTensor const& device)
{
  using Host = BlockTensor<double, typename DeviceTensor::codomain_type, typename DeviceTensor::domain_type,
                           PackedSparseBlockStorage<>>;
  auto keys = device.stored_keys();
  Host host(device.symmetry(), device.codomain(), device.domain(), {keys.begin(), keys.end()});
  for (auto key : keys)
  {
    auto source = to_host(device.block(key));
    auto target = host.block(key);
    test::for_each_block_index(target, [&](auto... i) { target[i...] = source[i...]; });
  }
  return host;
}

// A device result against the same operation on the host. The seeded values are small integers,
// so both are exact.
void expect_matches_host(auto const& result, auto const& host, auto const& source)
{
  static_assert(std::same_as<typename std::remove_cvref_t<decltype(result)>::storage_policy, Storage>);
  EXPECT_EQ(&result.allocation_context(), &source.allocation_context());
  EXPECT_EQ(result.codomain(), host.codomain());
  EXPECT_EQ(result.domain(), host.domain());
  ASSERT_TRUE(std::ranges::equal(result.stored_keys(), host.stored_keys()));
  ASSERT_GT(host.stored_block_count(), 0U);
  for (auto key : host.stored_keys())
  {
    auto out = to_host(result.block(key));
    auto ref = host.block(key);
    test::for_each_block_index(ref, [&](auto... i) { EXPECT_EQ((out[i...]), (ref[i...])); });
  }
}

TEST_F(BlockTensorCudaViews, JoinAndSplitConjugatedDeviceViews)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  auto const zero = QNum::identity(sym), one = make_qnum(sym, {{"N", 1}});
  // Both (0,1) and (1,0) contribute to the same joined block.
  BlockSpace a(sym, {{zero, 2}, {one, 1}}, "a");
  BlockSpace b(sym, {{zero, 3}, {one, 2}}, "b");
  BlockSpace v(sym, {{one, 2}}, "v");
  using Host = BlockTensor<cdouble, Codomain<BlockSpace>, Domain<BlockSpace, BlockSpace>, PackedCompleteBlockStorage<>>;
  Host host(sym, Codomain{v}, Domain{a, b});
  double next = 0;
  for (auto key : host.stored_keys())
  {
    auto block = host.block(key);
    test::for_each_block_index(block, [&](auto... i) {
      ++next;
      block[i...] = cdouble(next, -2 * next);
    });
  }

  auto const u = join_legs(a, b);
  auto const host_joined = contract(host, adjoint(u));
  auto const t = to_device(host, resources);
  auto const joined = to_device(host_joined, resources);
  expect_matches_host(contract(u, adjoint(t)), adjoint(host_joined), t);
  expect_matches_host(contract(adjoint(u), adjoint(joined)), adjoint(host), joined);
}

TEST_F(BlockTensorCudaViews, IndependentCudaLeafAllocationsRespectBaseAlignment)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  RecordProperty("memory_pools_supported", resources.device().capabilities().memory_pools_supported);
  // SeparateSparseBlockStorage requires immediate access. Exercise the
  // independent CUDA allocations directly, keeping all three buffers live.
  auto allocate = [&](std::size_t n) {
    return CudaStorage::make_storage<double>(resources, n, StorageInitialization::Zero);
  };
  auto blocks = std::array{allocate(1), allocate(9), allocate(257)};
  static_assert(CudaStorage::allocation_alignment >= 16);
  for (auto const& block : blocks)
  {
    auto access = block.blocking_read_access();
    ASSERT_NE(access.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(access.data()) % CudaStorage::allocation_alignment, 0U);
  }
}

TEST_F(BlockTensorCudaViews, PackedBlockAlignmentIsInBytes)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 1}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using Key = BlockKey<2>;
  auto check = [&]<class Policy>(std::size_t second_offset) {
    using Tensor = BlockTensor<double, Codomain<BlockSpace>, Domain<BlockSpace>, Policy>;
    Tensor tensor(sym, Codomain{leg}, Domain{leg}, {Key{{0, 0}}, Key{{1, 1}}}, resources);
    auto address = [&](Key key) {
      auto const block = tensor.block(key);
      auto lease = acquire_cuda_read_access_sync(block.mdspec());
      return reinterpret_cast<std::uintptr_t>(lease.mdspan().data_handle());
    };
    auto const base = address(Key{{0, 0}});
    ASSERT_NE(base, 0U);
    EXPECT_EQ(base % CudaStorage::allocation_alignment, 0U);
    EXPECT_EQ(address(Key{{1, 1}}) - base, second_offset);
  };
  check.template operator()<Storage>(8);
  check.template operator()<PackedSparseBlockStorage<CudaStorage, 8>>(8);
  check.template operator()<PackedSparseBlockStorage<CudaStorage, 16>>(16);
}

TEST_F(BlockTensorCudaViews, PlanarTraceSumsDeviceBlocksAtEitherEnd)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using K = BlockKey<4>;
  // Each result block of either trace has two contributions, one for each sector of the joined
  // legs, and two stored blocks contribute to neither trace.
  auto t =
      seed(resources, sym, Codomain{leg, leg}, Domain{leg, leg},
           {K{{0, 0, 0, 0}}, K{{0, 1, 0, 1}}, K{{1, 0, 1, 0}}, K{{1, 1, 1, 1}}, K{{0, 1, 1, 0}}, K{{1, 0, 0, 1}}}, 0);
  auto const host = host_twin(t);

  auto right = trace<BoundaryEnd::Right>(t);
  EXPECT_EQ(right.stored_block_count(), 2U);
  expect_matches_host(right, trace<BoundaryEnd::Right>(host), t);

  auto left = trace<BoundaryEnd::Left>(t);
  EXPECT_EQ(left.stored_block_count(), 2U);
  expect_matches_host(left, trace<BoundaryEnd::Left>(host), t);

  // A view is traced in place: transpose(t) is (leḡ, leḡ) <- (leḡ, leḡ).
  auto const turned = transpose(t);
  auto of_view = trace<BoundaryEnd::Left>(turned);
  expect_matches_host(of_view, trace<BoundaryEnd::Left>(transpose(host)), t);

  // The full trace is a scalar tensor on the device.
  auto full = trace<BoundaryEnd::Right>(right);
  expect_matches_host(full, trace<BoundaryEnd::Right>(trace<BoundaryEnd::Right>(host)), t);
}

TEST_F(BlockTensorCudaViews, OtherHandPairingAndTensorProductContractOnTheDevice)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using K = BlockKey<3>;
  // L : (v) <- (x, a) and R : (b, x) <- (c).
  auto tree = seed(resources, sym, Codomain{leg}, Domain{leg, leg}, {K{{0, 0, 0}}, K{{1, 0, 1}}, K{{1, 1, 0}}}, 0);
  auto fork = seed(resources, sym, Codomain{leg, leg}, Domain{leg}, {K{{0, 0, 0}}, K{{0, 1, 1}}, K{{1, 0, 1}}}, 20);
  auto const host_tree = host_twin(tree);
  auto const host_fork = host_twin(fork);

  // (b, v) <- (c, a)
  auto paired = contract_adjacent<1, BoundaryEnd::Left>(tree, fork);
  expect_matches_host(paired, contract_adjacent<1, BoundaryEnd::Left>(host_tree, host_fork), tree);

  // Views of device tensors pair too: transpose(fork) is (leḡ) <- (leḡ, leḡ).
  auto const turned = transpose(fork);
  auto const host_turned = transpose(host_fork);
  auto of_views = contract_adjacent<1, BoundaryEnd::Left>(turned, transpose(tree));
  expect_matches_host(of_views, contract_adjacent<1, BoundaryEnd::Left>(host_turned, transpose(host_tree)), tree);

  // Free legs on both sides of both operands: (v, b, x) <- (x, a, c).
  auto product = tensor_product(tree, fork);
  expect_matches_host(product, tensor_product(host_tree, host_fork), tree);
}

TEST_F(BlockTensorCudaViews, NoncontiguousPermutationsContractIntoReturningAndFixedOutputs)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  using K = BlockKey<3>;
  auto tree = seed(resources, sym, Codomain{leg}, Domain{leg, leg}, {K{{0, 0, 0}}, K{{1, 0, 1}}, K{{1, 1, 0}}}, 0);
  auto fork = seed(resources, sym, Codomain{leg, leg}, Domain{leg}, {K{{0, 0, 0}}, K{{0, 1, 1}}, K{{1, 0, 1}}}, 20);
  auto left = permute<0, 2, 1>(tree);
  auto right = permute<1, 0, 2>(fork);
  expect_device_alias(left.block(K{{1, 1, 0}}), tree.block(K{{1, 0, 1}}));
  expect_device_alias(right.block(K{{1, 0, 1}}), fork.block(K{{0, 1, 1}}));
  auto expected = contract<2, 0>(materialize_on_device(left), materialize_on_device(right));
  auto out = contract<2, 0>(left, right);
  expect_device_result(out, expected);
  for (auto key : out.stored_keys())
    fill(out.block(key), -123.0);
  contract<2, 0>(out, left, right);
  expect_device_result(out, expected);
}

TEST_F(BlockTensorCudaViews, HotrgGramContractsBothBendPermuteBendViews)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(0), .stream_count = 2});
  Symmetry sym{"N:U(1)"};
  BlockSpace leg(sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 3}}, "leg");
  auto d = dual(leg);
  using K = BlockKey<4>;
  auto upper =
      seed(resources, sym, Codomain{leg, d}, Domain{leg, d}, {K{{0, 0, 0, 0}}, K{{0, 1, 0, 1}}, K{{1, 1, 1, 1}}}, 0);
  auto lower = seed(resources, sym, Codomain{leg, leg}, Domain{leg, leg},
                    {K{{0, 0, 0, 0}}, K{{1, 0, 1, 0}}, K{{1, 1, 1, 1}}}, 10);
  auto bend = [](auto const& t) {
    auto first = repartition<MorphismSide::Codomain, BoundaryEnd::Right>(t);
    return repartition<MorphismSide::Domain, BoundaryEnd::Right>(permute<0, 3, 2, 1>(first));
  };
  auto left = bend(upper);
  auto right = bend(lower);
  expect_device_alias(left.block(K{{0, 0, 1, 1}}), upper.block(K{{0, 1, 0, 1}}));
  auto reference = contract_adjacent<2>(materialize_on_device(left), materialize_on_device(right));
  auto out = contract_adjacent<2>(left, right);
  expect_device_result(out, reference);
  for (auto key : out.stored_keys())
    fill(out.block(key), -123.0);
  contract_adjacent<2>(out, left, right);
  expect_device_result(out, reference);
}
} // namespace
