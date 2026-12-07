#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/mdspan/layout_signed_stride.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/transform.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using Shape = dextents<index_type, 3>;
using Mapping = layout_signed_stride::mapping<Shape>;

template <class Base, class Map> auto mapped_spec(Base base, Map map, std::size_t offset)
{
  using Spec = mdspec<typename Base::element_type, typename Map::extents_type, typename Map::layout_type,
                      typename Base::accessor_type, typename Base::data_descriptor_type>;
  return Spec{base.data_descriptor().offset_by(offset), map, base.accessor()};
}

template <class S> class CudaTiledPermutation : public testing::Test {
  protected:
    void SetUp() override
    {
      if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) GTEST_SKIP() << "CUDA device unavailable";
    }
    int devices = 0;
};
using Scalars = testing::Types<float, double, cfloat, cdouble>;
TYPED_TEST_SUITE(CudaTiledPermutation, Scalars);

TEST(CudaTiledPacking, PartialGroupsAndDefaultCrossover)
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  for (index_type width : {3, 7, 12, 24})
  {
    Tensor<double, 3> host(width, 5, 13);
    for (index_type i = 0; i < host.size(); ++i)
      (&host[0, 0, 0])[i] = static_cast<double>(i + 1);
    auto input = to_device(host, 0);
    auto view = permute<0, 2, 1>(input);
    Tensor<double, 3, CudaStorage> output(uninitialized, view.extents());
    for (bool use_default : {true, false})
    {
      std::vector<dispatch_diagnostics::event> events;
      {
        dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
        if (use_default)
          copy(output, view);
        else
          copy(CudaTilingBackend{}, output, view);
      }
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
      ASSERT_EQ(events.size(), 1U);
      EXPECT_EQ(events.front().selected_backend(), use_default ? CudaReferenceBackend::name : CudaTilingBackend::name);
#endif
      auto got = to_host(output);
      for (index_type i = 0; i < width; ++i)
        for (index_type j = 0; j < 5; ++j)
          for (index_type k = 0; k < 13; ++k)
            ASSERT_EQ((got[i, k, j]), (host[i, j, k]));
    }
  }
}

TYPED_TEST(CudaTiledPermutation, SignedOffsetTilesPreserveRepresentationsAndPadding)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  using W = std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint64_t>;
  constexpr W snan = sizeof(W) == 4 ? W(0x7f80012bU) : W(0x7ff000000000012bULL);
  std::array<W, 5> patterns{snan, std::bit_cast<W>(R{-0.}), std::bit_cast<W>(std::numeric_limits<R>::infinity()),
                            std::bit_cast<W>(R{-3.5}), std::bit_cast<W>(-std::numeric_limits<R>::infinity())};
  int device = this->devices > 1 ? 1 : 0;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {device}});
  using Strides = std::array<index_type, 3>;
  auto compare = [&](char const* name, Shape shape, Strides src_strides, Strides dst_strides) {
    SCOPED_TRACE(name);
    Mapping src_map{shape, src_strides}, dst_map{shape, dst_strides};
    // Back the last row or column with guard storage so misaddressed edge tiles can be compared.
    auto const guard = std::max(shape.extent(0), shape.extent(1));
    Tensor<S, 1> a(3 + src_map.required_span_size() + guard), initial(5 + dst_map.required_span_size() + guard);
    for (index_type i = 0; i < a.extent(0); ++i)
    {
      std::array<W, sizeof(S) / sizeof(W)> repr{};
      for (std::size_t j = 0; j < repr.size(); ++j)
        repr[j] = patterns[(i + 2 * j) % patterns.size()];
      std::memcpy(static_cast<void*>(&a[i]), repr.data(), sizeof(S));
    }
    fill(initial, S{19});
    auto expected = initial;
    mdspan<S const, Shape, layout_signed_stride> hs(&a[3], src_map);
    mdspan<S, Shape, layout_signed_stride> hd(&expected[5], dst_map);
    copy(CpuTilingBackend{}, hd, hs);
    auto source = to_device(a, device);
    auto in = mapped_spec(std::as_const(source).mdspec(), src_map, 3);
    auto check = [&](auto op) {
      auto output = to_device(initial, device);
      auto out = mapped_spec(output.mdspec(), dst_map, 5);
      dispatch_kernel(CudaTilingBackend{}, op, out, in);
      auto result = to_host(output);
      ASSERT_EQ(std::memcmp(&result[0], &expected[0], result.size() * sizeof(S)), 0);
    };
    check(copy_op{});
    check(transform_op{scale{R{1}}});
    check(transform_inplace_op{axpby{S{1}, S{0}}});
  };
  compare("partial signed planes", Shape{37, 35, 3}, {40, -1, 1501}, {-1, 42, -1503});
  compare("packed rectangle", Shape{128, 256, 1}, {256, 1, 0}, {1, 128, 0});
  compare("partial output-fast axis", Shape{63, 128, 1}, {128, 1, 0}, {1, 63, 0});
  compare("partial input-fast axis", Shape{64, 127, 1}, {127, 1, 0}, {1, 64, 0});
  compare("padded outer planes", Shape{64, 128, 3}, {128, 1, 8192 + 32}, {1, 64, 8192 + 64});
  compare("one reversed axis", Shape{128, 256, 1}, {256, -1, 0}, {1, 128, 0});
}

template <class Word> using CudaTiledFieldCopy = CudaTiledPermutation<Word>;
using WordTypes = testing::Types<std::uint32_t, std::uint64_t>;
TYPED_TEST_SUITE(CudaTiledFieldCopy, WordTypes);

TYPED_TEST(CudaTiledFieldCopy, TransposesEveryWordOfEachElement)
{
  using Word = TypeParam;
  using Record = std::array<Word, 3>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  constexpr index_type rows = 64, cols = 128;
  Tensor<Record, 2> input(cols, rows), initial(rows, cols);
  for (index_type i = 0; i < rows; ++i)
    for (index_type j = 0; j < cols; ++j)
    {
      Word n = static_cast<Word>(3 * (i * cols + j));
      input[j, i] = {n + 1, n + 2, n + 3};
      initial[i, j] = {};
    }
  auto source = to_device(input, 0), output = to_device(initial, 0);
  copy(CudaTilingBackend{}, output, permute<1, 0>(source));
  auto result = to_host(output);
  for (index_type i = 0; i < rows; ++i)
    for (index_type j = 0; j < cols; ++j)
      ASSERT_EQ((result[i, j]), (input[j, i])) << i << ", " << j;
}

TYPED_TEST(CudaTiledPermutation, WeightedSignedTilesMatchIndexedResults)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  Shape shape{37, 35, 3};
  // Reversing the remaining slow axis also tests signed outer-plan lowering.
  Mapping src_map{shape, {-41, 1, -1561}}, dst_map{shape, {1, -39, 1471}};
  Tensor<S, 1> a(src_map.required_span_size() + 4), initial(dst_map.required_span_size() + 5);
  for (index_type i = 0; i < a.extent(0); ++i)
  {
    if constexpr (Complex<S>)
      a[i] = S{R(i % 47 - 8), R(i % 31 - 3)};
    else
      a[i] = R(i % 47 - 8);
  }
  fill(initial, S{7});
  auto source = to_device(a, 0);
  auto in = mapped_spec(std::as_const(source).mdspec(), src_map, 1);
  auto check = [&](auto alpha, auto beta) {
    auto expected = initial;
    auto output = to_device(initial, 0);
    auto out = mapped_spec(output.mdspec(), dst_map, 2);
    mdspan<S const, Shape, layout_signed_stride> hs(&a[1], src_map);
    mdspan<S, Shape, layout_signed_stride> hd(&expected[2], dst_map);
    auto op = axpby{alpha, beta};
    transform_inplace(CpuReferenceBackend{}, hd, op, hs);
    dispatch_kernel(CudaTilingBackend{}, transform_inplace_op{op}, out, in);
    auto got = to_host(output);
    for (index_type i = 0; i < expected.extent(0); ++i)
      ASSERT_EQ(got[i], expected[i]) << i;
  };
  check(R{2}, R{0});
  check(R{-2}, R{1});
  check(R{3}, R{-2});
  if constexpr (Complex<S>) check(S{2, -1}, S{-3, 2});
}

TEST(CudaTiledHighRank, ReversedOuterSlicesUseTheirLogicalOrigin)
{
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) GTEST_SKIP() << "CUDA device unavailable";
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  // Reversing the axis order keeps all eleven axes distinct: two tile axes,
  // eight device-plan axes and one host-loop axis with a negative input stride.
  constexpr int rank = 11;
  using Extents = dextents<index_type, rank>;
  using Map = layout_signed_stride::mapping<Extents>;
  std::array<index_type, rank> extents, src_strides, dst_strides;
  extents.fill(2);
  for (int i = 0; i < rank; ++i)
  {
    src_strides[i] = 1 << (rank - 1 - i);
    dst_strides[i] = 1 << i;
  }
  src_strides[rank - 2] = -2;
  Tensor<int, 1> host(1 << rank);
  for (index_type i = 0; i < host.extent(0); ++i)
    host[i] = static_cast<int>(i);
  auto input = to_device(host, 0);
  CudaTensor<int, 1> output(runtime.device_resources(0), host.extent(0));
  auto src = mapped_spec(std::as_const(input).mdspec(), Map{Extents(extents), src_strides}, 0);
  auto dst = mapped_spec(output.mdspec(), Map{Extents(extents), dst_strides}, 0);
  dispatch_kernel(CudaTilingBackend{}, copy_op{}, dst, src);
  auto result = to_host(output);
  for (int i = 0; i < host.extent(0); ++i)
  {
    int source = 2;
    for (int axis = 0; axis < rank; ++axis)
      if (i & (1 << axis)) source += static_cast<int>(src_strides[axis]);
    ASSERT_EQ(result[i], host[source]) << i;
  }
}

TYPED_TEST(CudaTiledPermutation, RankZeroAndZeroExtent)
{
  using S = TypeParam;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  auto& device = runtime.device_resources(0);
  CudaTensor<S, 0> a(device, extents<index_type>{}), b(device, extents<index_type>{});
  fill(a, S{5});
  copy(CudaTilingBackend{}, b, a);
  EXPECT_EQ(to_host(b)[], S{5});
  transform_inplace(CudaTilingBackend{}, b, axpby{S{3}, S{-1}}, a);
  EXPECT_EQ(to_host(b)[], S{10});
  CudaMatrix<S> empty(device, 0, 17), target(device, 17, 0);
  auto view = permute<1, 0>(empty);
  copy(CudaTilingBackend{}, target, view);
  assign_transform(CudaTilingBackend{}, target, scale{make_real_t<S>{2}}, view);
  EXPECT_EQ(target.size(), 0U);
}
TYPED_TEST(CudaTiledPermutation, PackedRectanglesPreserveOperandOrderAndReadTheOldOutput)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  // Test both grouped blocks and a rectangular grid with fewer than four tiles on a side.
  for (index_type rows : {64, 256})
  {
    constexpr index_type columns = 128;
    DenseMatrix<S> host(columns, rows), host_a(rows, columns), host_b(rows, columns), initial(rows, columns);
    for (index_type i = 0; i < rows; ++i)
      for (index_type j = 0; j < columns; ++j)
      {
        if constexpr (Complex<S>)
          host[j, i] = S{R(j - 3 * i), R(i + 1)};
        else
          host[j, i] = R(j - 3 * i);
        host_a[i, j] = S{R(i + 2 * j + 1)};
        host_b[i, j] = S{R(3 * i - j + 2)};
        initial[i, j] = S{R(i * columns + j)};
      }
    auto source = to_device(host, 0);
    auto transposed = permute<1, 0>(source);
    auto a = to_device(host_a, 0), b = to_device(host_b, 0), out = to_device(initial, 0);
    auto verify = [](auto const& output, auto expected) {
      auto result = to_host(output);
      for (index_type i = 0; i < result.extent(0); ++i)
        for (index_type j = 0; j < result.extent(1); ++j)
          ASSERT_EQ((result[i, j]), expected(i, j)) << "at (" << i << ", " << j << ')';
    };
    transform_inplace(CudaTilingBackend{}, out, axpby{R{2}, R{-3}}, transposed);
    verify(out, [&](auto i, auto j) { return R{2} * host[j, i] - R{3} * initial[i, j]; });
    assign_transform(CudaTilingBackend{}, out, multiply_add{}, transposed, a, b);
    verify(out, [&](auto i, auto j) { return host[j, i] * host_a[i, j] + host_b[i, j]; });
    assign_transform(CudaTilingBackend{}, out, multiply_add{}, b, transposed, a);
    verify(out, [&](auto i, auto j) { return host_b[i, j] * host[j, i] + host_a[i, j]; });
    assign_transform(CudaTilingBackend{}, out, multiply_add{}, a, b, transposed);
    verify(out, [&](auto i, auto j) { return host_a[i, j] * host_b[i, j] + host[j, i]; });

    // Two transposed inputs require the general kernel even when every tile is full.
    CudaMatrix<S> reverse_out(runtime.device_resources(0), columns, rows);
    assign_transform(CudaTilingBackend{}, reverse_out, multiply_add{}, permute<1, 0>(a), source, permute<1, 0>(b));
    verify(reverse_out, [&](auto i, auto j) { return host_a[j, i] * host[i, j] + host_b[j, i]; });
  }
}

TYPED_TEST(CudaTiledPermutation, FullTilesRespectEachOperandsPitch)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  using E = dextents<index_type, 2>;
  using Map = layout_stride::mapping<E>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  constexpr index_type rows = 64, cols = 128, padding = 32;
  E const shape{rows, cols};
  Tensor<S, 1> host((rows + padding) * cols);
  for (index_type i = 0; i < host.extent(0); ++i)
  {
    if constexpr (Complex<S>)
      host[i] = S{R(i % 251 - 100), R(i % 47 - 20)};
    else
      host[i] = R(i % 251 - 100);
  }
  auto storage = to_device(host, 0);
  auto input = std::as_const(storage).mdspec();

  // Only x is transposed. Give exactly one operand a pitch in each run.
  using Pitches = std::array<index_type, 4>;
  for (auto [out_pitch, x_pitch, y_pitch, z_pitch] :
       {Pitches{rows + padding, cols, rows, rows}, Pitches{rows, cols + padding, rows, rows},
        Pitches{rows, cols, rows + padding, rows}, Pitches{rows, cols, rows, rows + padding}})
  {
    SCOPED_TRACE(::testing::Message() << "pitches (out, x, y, z): " << out_pitch << ", " << x_pitch << ", " << y_pitch
                                      << ", " << z_pitch);
    auto x = mapped_spec(input, Map{shape, std::array{x_pitch, index_type{1}}}, 0);
    auto y = mapped_spec(input, Map{shape, std::array{index_type{1}, y_pitch}}, 0);
    auto z = mapped_spec(input, Map{shape, std::array{index_type{1}, z_pitch}}, 0);
    auto check = [&](auto op, auto expected_at, auto&... inputs) {
      Tensor<S, 1> expected(out_pitch * cols);
      fill(expected, S{-101});
      auto output = to_device(expected, 0);
      auto out = mapped_spec(output.mdspec(), Map{shape, std::array{index_type{1}, out_pitch}}, 0);
      dispatch_kernel(CudaTilingBackend{}, op, out, inputs...);
      for (index_type j = 0; j < cols; ++j)
        for (index_type i = 0; i < rows; ++i)
          expected[i + j * out_pitch] = expected_at(i, j);
      auto got = to_host(output);
      for (index_type k = 0; k < expected.extent(0); ++k)
        ASSERT_EQ(got[k], expected[k]) << "physical output offset " << k;
    };
    if (y_pitch == rows && z_pitch == rows) check(copy_op{}, [&](auto i, auto j) { return host[i * x_pitch + j]; }, x);
    check(
        transform_op{multiply_add{}},
        [&](auto i, auto j) { return host[i * x_pitch + j] * host[i + j * y_pitch] + host[i + j * z_pitch]; }, x, y, z);
  }
}

TYPED_TEST(CudaTiledPermutation, MultiplyAddStagesOneOfTwoMismatchedInputs)
{
  using S = TypeParam;
  using R = make_real_t<S>;
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}});
  constexpr index_type n = 37;
  Tensor<S, 3> a(n, n, n), b(n, n, n);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
      for (index_type k = 0; k < n; ++k)
      {
        if constexpr (Complex<S>)
        {
          a[i, j, k] = S{R(i - j), R(k)};
          b[i, j, k] = S{R(k - j), R(i)};
        }
        else
        {
          a[i, j, k] = S(i - j + 2 * k);
          b[i, j, k] = S(3 * k - j + i);
        }
      }
  auto x = to_device(a, 0), y = to_device(b, 0);
  CudaTensor<S, 3> out(runtime.device_resources(0), n, n, n);
  assign_transform(CudaTilingBackend{}, out, multiply_add{}, x, permute<1, 2, 0>(y), permute<2, 0, 1>(x));
  auto got = to_host(out);
  for (index_type i = 0; i < n; ++i)
    for (index_type j = 0; j < n; ++j)
      for (index_type k = 0; k < n; ++k)
        ASSERT_EQ((got[i, j, k]), (a[i, j, k] * b[k, i, j] + a[j, k, i]));
  assign_transform(CudaTilingBackend{}, out, multiply_add{}, x, x, y);
  got = to_host(out);
  EXPECT_EQ((got[1, 3, 5]), (a[1, 3, 5] * a[1, 3, 5] + b[1, 3, 5]));
}
} // namespace
