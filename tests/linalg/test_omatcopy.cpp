#include <uni20/linalg/dispatch_diagnostics.hpp>
#include <uni20/mdspan/conjugate_accessor.hpp>
#include <uni20/storage/host_storage.hpp>
#include <uni20/tensor/copy.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace
{
using namespace uni20;
using namespace uni20::linalg;
using Shape = dextents<index_type, 2>;
using Mapping = layout_stride::mapping<Shape>;

template <class S> auto view(S* data, Mapping map) { return mdspan<S, Shape, layout_stride>(data, map); }

template <class S> void check_copy_and_transpose(bool exact_copy, bool exact_transpose)
{
  using R = make_real_t<S>;
  using Word = std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint64_t>;
  Word const snan = static_cast<Word>(sizeof(R) == 4 ? 0xff800123ULL : 0xfff0000000000123ULL);
  Word const inf = static_cast<Word>(sizeof(R) == 4 ? 0x7f800000ULL : 0x7ff0000000000000ULL);
  std::array<Word, 5> const words{snan, inf, std::bit_cast<Word>(R(-0.0)), std::bit_cast<Word>(R(2)), 0};
  Shape const extents(7, 11);
  for (bool row_input : {false, true})
    for (bool row_output : {false, true})
      for (int step : {1, 2})
        for (int pad : {0, 3})
        {
          SCOPED_TRACE(testing::Message()
                       << "row major input=" << row_input << ", output=" << row_output << ", pad=" << pad);
          Mapping a(extents, row_input ? std::array<index_type, 2>{11 * step + pad, step}
                                       : std::array<index_type, 2>{step, 7 * step + pad});
          Mapping b(extents, row_output ? std::array<index_type, 2>{11 * step + pad, step}
                                        : std::array<index_type, 2>{step, 7 * step + pad});
          std::vector<S> input(a.required_span_size()), output(b.required_span_size(), S(17));
          auto expected = output;
          for (int i = 0; i < 7; ++i)
            for (int j = 0; j < 11; ++j)
            {
              std::array<Word, sizeof(S) / sizeof(Word)> bits;
              bits[0] = words[i % words.size()];
              if constexpr (is_complex_v<S>) bits[1] = words[j % words.size()];
              input[a(i, j)] = std::bit_cast<S>(bits);
              expected[b(i, j)] = input[a(i, j)];
            }
          auto src = view(std::as_const(input).data(), a);
          auto dst = view(output.data(), b);
          bool const exact = row_input == row_output ? exact_copy : exact_transpose;
          bool const supported_layout = UNI20_HAS_BLIS_COPYM || (!pad && step == 1);
          if constexpr (probe_dispatch_kernel_types<BlasBackend, copy_op, decltype(dst), decltype(src)>() !=
                        KernelTypeAcceptance::no)
          {
            if (!exact || !supported_layout)
            {
              EXPECT_EQ(try_kernel(BlasBackend{}, copy_op{}, dst, src),
                        supported_layout ? KernelAttempt::failed_correctness_probe : KernelAttempt::unsupported_layout);
              EXPECT_TRUE(std::ranges::all_of(output, [](S value) { return value == S(17); }));
            }
          }
          std::vector<dispatch_diagnostics::event> events;
          dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
          copy(select_backend_for_storage<HostStorage>(copy_op{}), dst, src);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
          ASSERT_EQ(events.size(), 1U);
          EXPECT_EQ(events.front().selected_backend(),
                    (exact && supported_layout) ? BlasBackend::name : CpuTilingBackend::name);
#endif
          EXPECT_EQ(std::memcmp(output.data(), expected.data(), output.size() * sizeof(S)), 0);
        }
}

TEST(OmatcopyTest, RectangularDispatchPreservesRepresentationsAndPadding)
{
  check_copy_and_transpose<float>(UNI20_EXACT_SMATCOPY_N, UNI20_EXACT_SMATCOPY_T);
  check_copy_and_transpose<double>(UNI20_EXACT_DMATCOPY_N, UNI20_EXACT_DMATCOPY_T);
  check_copy_and_transpose<cfloat>(UNI20_EXACT_CMATCOPY_N, UNI20_EXACT_CMATCOPY_T);
  check_copy_and_transpose<cdouble>(UNI20_EXACT_ZMATCOPY_N, UNI20_EXACT_ZMATCOPY_T);
}

TEST(OmatcopyTest, ExtentLimitAppliesToEitherAxis)
{
  constexpr index_type limit = UNI20_OMATCOPY_MAX_EXTENT;
  for (auto dims : {Shape{limit, 7}, Shape{7, limit}, Shape{limit + 1, 7}, Shape{7, limit + 1}})
  {
    index_type const m = dims.extent(0), n = dims.extent(1);
    Mapping a(dims, std::array<index_type, 2>{1, m}), b(dims, std::array<index_type, 2>{n, 1});
    std::vector<double> input(m * n), output(m * n, 17);
    auto src = view(std::as_const(input).data(), a);
    auto dst = view(output.data(), b);
    [[maybe_unused]] bool const in_range = m <= limit && n <= limit;
#if !UNI20_HAS_BLIS_COPYM && (UNI20_EXACT_DMATCOPY_N || UNI20_EXACT_DMATCOPY_T)
    if (!in_range)
    {
      EXPECT_EQ(try_kernel(BlasBackend{}, copy_op{}, dst, src), KernelAttempt::unsupported_shape);
      EXPECT_TRUE(std::ranges::all_of(output, [](double x) { return x == 17; }));
    }
#endif
    std::vector<dispatch_diagnostics::event> events;
    dispatch_diagnostics::scoped_sink capture([&](auto const& e) { events.push_back(e); });
    copy(select_backend_for_storage<HostStorage>(copy_op{}), dst, src);
#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
    ASSERT_EQ(events.size(), 1U);
    EXPECT_EQ(events.front().selected_backend(), ((UNI20_HAS_BLIS_COPYM || in_range) && UNI20_EXACT_DMATCOPY_T)
                                                     ? BlasBackend::name
                                                     : CpuTilingBackend::name);
#endif
    EXPECT_TRUE(std::ranges::all_of(output, [](double x) { return x == 0; }));
  }
}

TEST(OmatcopyTest, SemanticAccessorUsesIndexedCopy)
{
  DenseMatrix<cdouble, RowMajor> a(2, 3);
  DenseMatrix<cdouble> b(2, 3);
  a[1, 2] = cdouble{4, -5};
  auto src = conj(a.mdspan());
  auto dst = b.mdspan();
  static_assert(probe_dispatch_kernel_types<BlasBackend, copy_op, decltype(dst), decltype(src)>() ==
                KernelTypeAcceptance::no);
  copy(select_backend_for_storage<HostStorage>(copy_op{}), dst, src);
  EXPECT_EQ((b[1, 2]), (cdouble{4, 5}));
}

TEST(OmatcopyTest, SelfCopyUsesIndexedFallback)
{
  DenseMatrix<double> a(3, 5);
  a[2, 4] = -7;
  auto src = std::as_const(a).mdspan();
  auto dst = a.mdspan();
#if UNI20_EXACT_DMATCOPY_N
  EXPECT_EQ(try_kernel(BlasBackend{}, copy_op{}, dst, src), KernelAttempt::unsupported_instance);
#endif
  copy(select_backend_for_storage<HostStorage>(copy_op{}), dst, src);
  EXPECT_EQ((a[2, 4]), -7);
}

TEST(OmatcopyTest, NonUnitStridesDeclineWithoutWriting)
{
  Shape const dims(3, 5);
  Mapping a(dims, std::array<index_type, 2>{2, 9}), b(dims, std::array<index_type, 2>{1, 3});
  std::array<double, 42> input{};
  auto src = view(std::as_const(input).data(), a);
  std::array<double, 15> output;
  output.fill(77);
  auto dst = view(output.data(), b);
#if !UNI20_HAS_BLIS_COPYM && (UNI20_EXACT_DMATCOPY_N || UNI20_EXACT_DMATCOPY_T)
  EXPECT_EQ(try_kernel(BlasBackend{}, copy_op{}, dst, src), KernelAttempt::unsupported_layout);
  for (double value : output)
    EXPECT_EQ(value, 77);
#endif
  copy(select_backend_for_storage<HostStorage>(copy_op{}), dst, src);
  for (double value : output)
    EXPECT_EQ(value, 0);
}
} // namespace
