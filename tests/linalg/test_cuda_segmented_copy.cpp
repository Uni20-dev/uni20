#include <uni20/linalg/backends/cuda/segmented_copy.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace
{
using namespace uni20;
using uni20::linalg::detail::cuda_reference::SegmentedCopy;

template <class Base, class Mapping> auto piece(Base base, Mapping map, std::size_t offset)
{
  using Spec = mdspec<typename Base::element_type, typename Mapping::extents_type, typename Mapping::layout_type,
                      typename Base::accessor_type, typename Base::data_descriptor_type>;
  return Spec{base.data_descriptor().offset_by(offset), map, base.accessor()};
}

class CudaSegmentedCopy : public testing::Test {
  protected:
    void SetUp() override
    {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
    }
};

TEST_F(CudaSegmentedCopy, RaggedPackAndUnpackAcrossStreams)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 2});
  auto& resources = runtime.device_resources(0);
  using Shape = dextents<index_type, 2>;
  using Map = layout_signed_stride::mapping<Shape>;
  Map const in_map{Shape{37, 63}, std::array<index_type, 2>{-2, 81}};
  Map const packed_map{Shape{37, 63}, std::array<index_type, 2>{63, 1}};
  Map const out_map{Shape{37, 63}, std::array<index_type, 2>{1, -42}};
  Tensor<double, 1> input(6000), initial(4000);
  for (index_type i = 0; i < input.extent(0); ++i)
    input[i] = i % 5 == 0 ? std::bit_cast<double>(0x7ff0000000000012ULL + i) : i % 7 == 0 ? -0.0 : double(i + 1);
  for (index_type i = 0; i < initial.extent(0); ++i)
    initial[i] = -9.;
  auto expected = initial;
  for (int i = 0; i < 37; i++)
    for (int j = 0; j < 63; j++)
      expected[5 + out_map(i, j)] = input[3 + in_map(i, j)];
  auto result = to_device(initial, 0);
  {
    auto source = to_device(input, 0);
    CudaTensor<double, 1> packed(resources, 4000);
    auto first = resources.streams().acquire();
    auto second = resources.streams().acquire();
    SegmentedCopy<double> pack, unpack;
    auto out = piece(packed.mdspec(), packed_map, 7);
    auto src = piece(source.mdspec(), in_map, 3);
    auto dst = piece(result.mdspec(), out_map, 5);
    ASSERT_TRUE(pack.try_append(out, src));
    ASSERT_TRUE(unpack.try_append(dst, out));
    using One = layout_right::mapping<dextents<index_type, 1>>;
    One const single{dextents<index_type, 1>{1}};
    One const empty{dextents<index_type, 1>{0}};
    ASSERT_FALSE(pack.try_append(piece(packed.mdspec(), empty, 0), piece(source.mdspec(), single, 0)));
    ASSERT_TRUE(pack.try_append(piece(packed.mdspec(), empty, 0), piece(source.mdspec(), empty, 0)));
    // Cross two chunks with tiny segments sharing both source and destination buffers.
    for (int i = 0; i < 1200; ++i)
    {
      auto tmp = piece(packed.mdspec(), single, 2400 + i);
      ASSERT_TRUE(pack.try_append(tmp, piece(source.mdspec(), single, 500 + i)));
      ASSERT_TRUE(unpack.try_append(piece(result.mdspec(), single, 2700 + i), tmp));
      expected[2700 + i] = input[500 + i];
    }
    ASSERT_EQ(pack.size(), 37 * 63 + 1200);
    std::move(pack).enqueue(first);
    std::move(unpack).enqueue(second);
    // Source, intermediate, descriptor lists and stream leases die before the host read.
  }
  auto actual = to_host(result);
  EXPECT_EQ(std::memcmp(&actual[0], &expected[0], expected.size() * sizeof(double)), 0);
}

TEST_F(CudaSegmentedCopy, DisjointPiecesOfOneBufferUseOneWriteLease)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<std::uint16_t, 1> host(9);
  for (index_type i = 0; i < 9; ++i)
    host[i] = static_cast<std::uint16_t>(i + 10);
  auto device = to_device(host, 0);
  using Map = layout_right::mapping<dextents<index_type, 1>>;
  auto part = [&](index_type n, std::size_t offset) {
    return piece(device.mdspec(), Map{dextents<index_type, 1>{n}}, offset);
  };
  SegmentedCopy<std::uint16_t> empty;
  ASSERT_TRUE(empty.try_append(part(0, 9), part(0, 0)));
  EXPECT_EQ(empty.size(), 0U);
  std::move(empty).enqueue({});
  SegmentedCopy<std::uint16_t> op;
  ASSERT_TRUE(op.try_append(part(2, 6), part(2, 1)));
  ASSERT_TRUE(op.try_append(part(1, 5), part(1, 0)));
  std::move(op).enqueue(runtime.device_resources(0).streams().acquire());
  auto actual = to_host(device);
  for (index_type i = 0; i < 9; ++i)
    EXPECT_EQ(actual[i], host[i >= 5 && i < 8 ? i - 5 : i]);
}

TEST_F(CudaSegmentedCopy, ScalarAndElevenUnmergeableAxes)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  constexpr std::size_t rank = 11;
  using Shape = dextents<index_type, rank>;
  using Map = layout_stride::mapping<Shape>;
  std::array<index_type, rank> extents, src_strides, dst_strides;
  extents.fill(2);
  for (std::size_t i = 0; i < rank; ++i)
  {
    src_strides[i] = 1 << (rank - i - 1);
    dst_strides[i] = 1 << i;
  }
  using Record = std::array<std::uint64_t, 5>;
  Tensor<Record, 1> host(2049);
  for (int i = 0; i < 2049; ++i)
    for (int j = 0; j < 5; ++j)
      host[i][j] = 10 * i + j;
  auto input = to_device(host, 0);
  CudaTensor<Record, 1> result(uninitialized, resources, 2049);
  SegmentedCopy<Record> op;
  using ScalarMap = layout_stride::mapping<dextents<index_type, 0>>;
  ScalarMap const scalar{dextents<index_type, 0>{}, std::array<index_type, 0>{}};
  ASSERT_TRUE(op.try_append(piece(result.mdspec(), scalar, 2048), piece(input.mdspec(), scalar, 0)));
  ASSERT_TRUE(op.try_append(piece(result.mdspec(), Map{Shape{extents}, dst_strides}, 0),
                            piece(input.mdspec(), Map{Shape{extents}, src_strides}, 1)));
  std::move(op).enqueue(resources.streams().acquire());
  auto actual = to_host(result);
  EXPECT_EQ(actual[2048], host[0]);
  for (int i = 0; i < 2048; ++i)
  {
    unsigned reversed = 0;
    for (unsigned bit = 0; bit < rank; ++bit)
      reversed = (reversed << 1) | ((i >> bit) & 1);
    ASSERT_EQ(actual[i], host[1 + reversed]);
  }
}

template <class R> class CudaSegmentedComplex : public CudaSegmentedCopy {};
using Reals = testing::Types<float, double, long double
#if UNI20_HAS_FLOAT128
                             ,
                             uni20::float128
#endif
                             >;
TYPED_TEST_SUITE(CudaSegmentedComplex, Reals);

TYPED_TEST(CudaSegmentedComplex, MixedIdentityAndConjugatingAccessors)
{
  using R = TypeParam;
  using S = uni20::complex<R>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& resources = runtime.device_resources(0);
  Tensor<S, 1> input(4);
  input[0] = S{R(1), R(-2)};
  input[1] = S{R(3), -R(0)};
  input[2] = S{R(-7), R(8)};
  input[3] = S{R(-4), R(9)};
  auto device = to_device(input, 0);
  auto view = uni20::conj(device);
  CudaTensor<S, 1> result(resources, 8);
  using M = layout_right::mapping<dextents<index_type, 1>>;
  M const map{dextents<index_type, 1>{4}};
  SegmentedCopy<S> op;
  ASSERT_TRUE(op.try_append(piece(result.mdspec(), map, 0), device.mdspec()));
  ASSERT_TRUE(op.try_append(piece(result.mdspec(), map, 4), view.mdspec()));
  std::move(op).enqueue(resources.streams().acquire());
  auto actual = to_host(result);
  EXPECT_EQ(std::memcmp(&actual[0], &input[0], 4 * sizeof(S)), 0);
  for (int i = 0; i < 4; ++i)
    EXPECT_TRUE(actual[4 + i] == uni20::conj(input[i]));
  if constexpr (std::same_as<R, float> || std::same_as<R, double>)
  {
    EXPECT_FALSE(std::signbit(actual[5].imag()));
  }
}
} // namespace
