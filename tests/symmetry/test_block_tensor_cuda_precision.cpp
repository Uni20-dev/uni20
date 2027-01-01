#include "block_tensor_test_indices.hpp"
#include <gtest/gtest.h>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/symmetry/block_tensor_adjoint.hpp>
#include <uni20/symmetry/block_tensor_contract.hpp>
#include <uni20/symmetry/block_tensor_linear.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>
#include <uni20/symmetry/u1.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/precision.hpp>
#include <uni20/tensor/tensor.hpp>

namespace
{
using namespace uni20;
using namespace uni20::symmetry;

template <class S, class Storage = PackedSparseBlockStorage<>>
using Matrix = BlockTensor<S, Codomain<BlockSpace>, Domain<BlockSpace>, Storage>;
template <class S> using DeviceMatrix = Matrix<S, PackedSparseBlockStorage<CudaStorage>>;

template <class S, class T>
concept CanConvert = requires(T const& input) { at_precision<S>(input); };
template <class A, class B>
concept CanContract = requires(A const& a, B const& b) { contract(a, b); };
template <class A, class B>
concept CanAdd = requires(A const& a, B const& b) { add(a, b); };
template <class O, class A, class B>
concept CanWriteContract = requires(O& out, A const& a, B const& b) { contract(out, a, b); };

static_assert(!CanConvert<double, CudaMatrix<float>>);
static_assert(!CanConvert<double, DeviceMatrix<float>>);
static_assert(!CanConvert<cdouble, DeviceMatrix<cfloat>>);
static_assert(!CanConvert<double, DeviceMatrix<cdouble>>);
static_assert(!CanContract<DeviceMatrix<float>, DeviceMatrix<double>>);
static_assert(!CanWriteContract<DeviceMatrix<double>, DeviceMatrix<float>, DeviceMatrix<double>>);

class CudaBlockPrecision : public ::testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
      ordinal = count - 1;
    }
    int ordinal = 0;
    Symmetry sym{"N:U(1)"};
    BlockSpace leg{sym, {{QNum::identity(sym), 2}, {make_qnum(sym, {{"N", 1}}), 1}}, "leg"};
    BlockKey<2> first{{0, 0}}, last{{1, 1}};
};

void expect_equal(auto const& device, auto const& reference)
{
  auto const actual = to_host(device);
  EXPECT_EQ(actual.symmetry(), reference.symmetry());
  EXPECT_EQ(actual.codomain(), reference.codomain());
  EXPECT_EQ(actual.domain(), reference.domain());
  ASSERT_TRUE(std::ranges::equal(actual.stored_keys(), reference.stored_keys()));
  for (auto key : reference.stored_keys())
  {
    auto a = actual.block(key);
    auto b = reference.block(key);
    ASSERT_EQ(a.extents(), b.extents());
    using S = block_tensor_value_t<decltype(actual)>;
    test::for_each_block_index(a, [&](auto... i) { EXPECT_EQ(S(a[i...]), S(b[i...])); });
  }
}

TEST_F(CudaBlockPrecision, DenseConversionUsesTheDescriptorAndOriginalResources)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  DenseMatrix<cdouble> host(2, 3);
  host[0, 2] = {1. + 0x1p-24, 2. + 0x1p-22};
  host[1, 0] = {-3., -5.};
  auto device = to_device(host, resources);
  auto narrow = at_precision<cfloat>(conj(device));
  auto raised = at_precision<cdouble>(assume_exact(narrow), native_precision<cdouble>());
  auto result = at_precision(raised, native_precision<cdouble>());
  static_assert(std::same_as<tensor_storage_policy_t<decltype(result)>, CudaStorage>);
  EXPECT_EQ(&result.storage().resources(), &resources);
  auto actual = to_host(result);
  auto expected = at_precision<cfloat>(conj(host));
  EXPECT_EQ((actual[0, 2]), (cdouble(expected[0, 2])));
  EXPECT_EQ((actual[1, 0]), (cdouble(expected[1, 0])));
  EXPECT_THROW((void)at_precision<cfloat>(device, native_precision<cdouble>()), std::invalid_argument);
}

TEST_F(CudaBlockPrecision, ConversionReadsReversedDeviceViews)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  Tensor<double, 1> host(9);
  for (index_type i = 0; i < 9; ++i)
    host[i] = i + 0x1p-25;
  auto const backing = to_device(host, resources);
  auto view = [&]<std::size_t N>(std::array<index_type, N> shape, std::array<index_type, N> strides) {
    auto base = mdspec_of(backing);
    using Base = decltype(base);
    using E = dextents<index_type, N>;
    using Spec = mdspec<typename Base::element_type, E, layout_signed_stride, typename Base::accessor_type,
                        typename Base::data_descriptor_type>;
    Spec spec{base.data_descriptor().offset_by(1), typename Spec::mapping_type{E(shape), strides}, base.accessor()};
    return MdspecTensorView<Spec, Spec, CudaStorage>{spec, spec};
  };
  auto vector = to_host(at_precision<float>(view(std::array<index_type, 1>{4}, {-1})));
  for (index_type i = 0; i < 4; ++i)
    EXPECT_EQ(vector[i], static_cast<float>(host[4 - i]));
  auto matrix = to_host(at_precision<float>(view(std::array<index_type, 2>{2, 3}, {-4, 1})));
  for (index_type i = 0; i < 2; ++i)
    for (index_type j = 0; j < 3; ++j)
      EXPECT_EQ((matrix[i, j]), static_cast<float>(host[5 - 4 * i + j]));
}

TEST_F(CudaBlockPrecision, PackedConversionAndProductsMatchHost)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  Matrix<float> x(sym, Codomain{leg}, Domain{leg}, {first, last});
  Matrix<double> y(sym, Codomain{leg}, Domain{leg}, {first, last});
  x.block(first)[0, 1] = 3;
  x.block(last)[0, 0] = -1;
  y.block(first)[1, 0] = 1. + 0x1p-24;
  y.block(last)[0, 0] = 1. + 0x1p-40;
  auto a = to_device(x, resources);
  auto b = to_device(y, resources);
  auto marked = assume_exact(a);
  static_assert(!MutableBlockTensorView<decltype(marked)>);
  auto wide = at_precision<double>(marked);
  EXPECT_EQ(&wide.allocation_context(), &resources);
  auto reference = at_precision<double>(assume_exact(x));
  expect_equal(wide, reference);
  expect_equal(at_precision<double>(adjoint(assume_exact(a))), adjoint(reference));
  expect_equal(at_precision<double>(assume_exact(adjoint(a))), adjoint(reference));
  expect_equal(contract(adjoint(assume_exact(a)), wide), contract(adjoint(reference), reference));
  expect_equal(at_precision<float>(b), at_precision<float>(y));
  auto double_out = contract(marked, b);
  EXPECT_EQ(&double_out.allocation_context(), &resources);
  auto expected = contract(assume_exact(x), y);
  expect_equal(double_out, expected);
  fill(double_out.block(first), 17.);
  contract(double_out, assume_exact(a), b);
  expect_equal(double_out, expected);
  auto float_out = contract(a, at_precision<float>(b));
  auto rounded = contract(x, at_precision<float>(y));
  expect_equal(float_out, rounded);
  fill(float_out.block(first), 17.f);
  contract(float_out, a, b);
  expect_equal(float_out, rounded);
  EXPECT_THROW(contract(b, assume_exact(a), b), std::invalid_argument);

  Matrix<float> empty(sym, Codomain{leg}, Domain{leg}, {});
  auto none = to_device(empty, resources);
  auto converted = at_precision<double>(assume_exact(none));
  EXPECT_EQ(&converted.allocation_context(), &resources);
  expect_equal(converted, at_precision<double>(assume_exact(empty)));
  expect_equal(contract(assume_exact(none), b), contract(assume_exact(empty), y));
}

TEST_F(CudaBlockPrecision, LinearOperationsReadMarkedInputsAtTheirOwnPrecision)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  Matrix<double> x(sym, Codomain{leg}, Domain{leg}, {first, last});
  Matrix<double> y(sym, Codomain{leg}, Domain{leg}, {first});
  x.block(first)[0, 1] = 3.;
  x.block(last)[0, 0] = -1.;
  y.block(first)[0, 1] = -2.;
  auto a = to_device(x, resources);
  auto b = to_device(y, resources);
  auto marked = assume_exact(a);
  static_assert(!CanAdd<decltype(marked), DeviceMatrix<float>>);
  auto out = add(marked, b);
  EXPECT_EQ(&out.allocation_context(), &resources);
  auto expected = add(x, y);
  expect_equal(out, expected);
  add_inplace(out, marked);
  add_inplace(expected, x);
  expect_equal(out, expected);
  axpy(out, 2., assume_exact(b));
  axpy(expected, 2., y);
  expect_equal(out, expected);
  assign_scale(out, -2., marked);
  assign_scale(expected, -2., x);
  expect_equal(out, expected);
  copy(out, assume_exact(b));
  copy(expected, y);
  expect_equal(out, expected);
  EXPECT_EQ(inner_product_host(marked, a), inner_product_host(x, x));
  EXPECT_EQ(inner_product(b, marked)[], inner_product(y, x)[]);
  EXPECT_EQ(norm_host(marked), norm_host(a));
  auto transposed = adjoint(marked);
  expect_equal(add(transposed, b), add(adjoint(x), y));
  EXPECT_EQ(inner_product_host(transposed, a), inner_product_host(adjoint(x), x));
  EXPECT_EQ(norm_host(transposed), norm_host(adjoint(a)));
}

TEST_F(CudaBlockPrecision, AlignedPayloadOffsetsChangeWithElementSize)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  using Padded = Matrix<double, PackedSparseBlockStorage<CudaStorage, 64>>;
  Padded input(uninitialized, sym, Codomain{leg}, Domain{leg}, {first, last}, resources);
  fill(input.block(first), 2. + 0x1p-40);
  fill(input.block(last), -7.);
  auto rounded = at_precision<float>(input);
  ASSERT_NE(input.storage().offsets()[1], rounded.storage().offsets()[1]);
  auto host = to_host(input);
  auto expected = at_precision<float>(host);
  expect_equal(rounded, expected);
  // A whole-buffer reduction also reads the gaps between the payloads.
  EXPECT_EQ(inner_product_host(rounded, rounded), inner_product_host(expected, expected));
  EXPECT_EQ(&rounded.allocation_context(), &resources);
  EXPECT_TRUE(rounded.storage().has_padding());
}

TEST_F(CudaBlockPrecision, AdjointAndComplexProductsKeepDiagonalStorage)
{
  uni20::cuda::DeviceResources resources({.device = uni20::cuda::Device::get(ordinal), .stream_count = 2});
  Matrix<cfloat, PackedDiagonalBlockStorage<>> x(sym, Codomain{leg}, Domain{leg}, {first, last});
  x.diagonal_values(first)[0] = {2.f, 3.f};
  x.diagonal_values(first)[1] = {-1.f, 4.f};
  x.diagonal_values(last)[0] = {0.f, 5.f};
  auto a = to_device(x, resources);
  auto marked = assume_exact(a);
  static_assert(DiagonalBlockTensorView<decltype(marked)>);
  auto wide = at_precision<cdouble>(marked);
  auto dagger = at_precision<cdouble>(assume_exact(adjoint(a)));
  static_assert(DiagonalBlockTensorView<decltype(dagger)>);
  EXPECT_EQ(dagger.storage().buffer().size(), 3u);
  auto reference = at_precision<cdouble>(assume_exact(x));
  expect_equal(wide, reference);
  expect_equal(dagger, adjoint(reference));
  auto marked_dagger = at_precision<cdouble>(adjoint(assume_exact(a)));
  static_assert(DiagonalBlockTensorView<decltype(marked_dagger)>);
  EXPECT_EQ(marked_dagger.storage().buffer().size(), 3u);
  expect_equal(marked_dagger, adjoint(reference));
  expect_equal(contract(marked, dagger), contract(reference, adjoint(reference)));
  Matrix<double> y(sym, Codomain{leg}, Domain{leg}, {first});
  y.block(first)[0, 1] = 1. + 0x1p-40;
  auto b = to_device(y, resources);
  expect_equal(contract(marked, b), contract(assume_exact(x), y));
}
} // namespace
