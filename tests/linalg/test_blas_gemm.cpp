#include <uni20/core/types.hpp>
#include <uni20/linalg/blas/gemm.hpp>
#include <uni20/mdspan/mdspan.hpp>

#include <gtest/gtest.h>

#include <array>
#include <initializer_list>
#include <utility>
#include <vector>

namespace
{
using uni20::linalg::KernelAttempt;

using extents_2d = uni20::dextents<uni20::index_type, 2>;

template <class Scalar> struct ValueTransformAccessor
{
    using element_type = Scalar;
    using data_handle_type = Scalar*;
    using reference = Scalar;
    using offset_policy = ValueTransformAccessor;
    using offset_type = std::size_t;

    constexpr data_handle_type offset(data_handle_type ptr, std::size_t offset) const { return ptr + offset; }

    constexpr reference access(data_handle_type ptr, std::size_t offset) const { return Scalar{2} * ptr[offset]; }
};

template <class Scalar>
using value_transform_mdspan = uni20::mdspan<Scalar, extents_2d, uni20::layout_left, ValueTransformAccessor<Scalar>>;

template <class Span> void fill_matrix(Span span, std::initializer_list<double> values)
{
  auto it = values.begin();
  for (uni20::index_type row = 0; row < static_cast<uni20::index_type>(span.extent(0)); ++row)
  {
    for (uni20::index_type col = 0; col < static_cast<uni20::index_type>(span.extent(1)); ++col)
    {
      span[row, col] = *it;
      ++it;
    }
  }
}

template <class Output, class Scalar, class Lhs, class Rhs>
concept can_call_try_gemm = requires(Output&& output, Lhs&& lhs, Rhs&& rhs) {
  uni20::linalg::blas::try_gemm(std::forward<Output>(output), Scalar{}, std::forward<Lhs>(lhs), std::forward<Rhs>(rhs),
                                Scalar{});
};
} // namespace

TEST(BlasGemmTest, MultipliesColumnMajorMdspans)
{
  std::vector<double> a_storage(6);
  std::vector<double> b_storage(6);
  std::vector<double> c_storage(4);

  uni20::mdspan<double, extents_2d, uni20::layout_left> a(a_storage.data(), 2, 3);
  uni20::mdspan<double, extents_2d, uni20::layout_left> b(b_storage.data(), 3, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_left> c(c_storage.data(), 2, 2);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(b, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 0.0), KernelAttempt::success);

  EXPECT_DOUBLE_EQ((c[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 64.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 139.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 154.0);
}

// BLAS receives one set of dimensions, so only the wrapper can report operands that disagree.
TEST(BlasGemmDeathTest, CheckedWrapperRejectsMismatchedDimensions)
{
  std::vector<double> storage(9);
  uni20::mdspan<double, extents_2d, uni20::layout_left> square(storage.data(), 2, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_left> wide(storage.data(), 2, 3);
  uni20::mdspan<double, extents_2d, uni20::layout_left> tall(storage.data(), 3, 2);

  EXPECT_DEATH(uni20::linalg::blas::gemm(square, 1.0, wide, square, 0.0), "lhs.extent\\(1\\)");
  EXPECT_DEATH(uni20::linalg::blas::gemm(tall, 1.0, square, square, 0.0), "output.extent\\(0\\)");
  EXPECT_DEATH(uni20::linalg::blas::gemm(wide, 1.0, square, square, 0.0), "output.extent\\(1\\)");
}

TEST(BlasGemmTest, RewritesRowMajorOutput)
{
  std::vector<double> a_storage(6);
  std::vector<double> b_storage(6);
  std::vector<double> c_storage(4);

  uni20::mdspan<double, extents_2d, uni20::layout_right> a(a_storage.data(), 2, 3);
  uni20::mdspan<double, extents_2d, uni20::layout_right> b(b_storage.data(), 3, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_right> c(c_storage.data(), 2, 2);

  fill_matrix(a, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(b, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  uni20::linalg::blas::gemm(c, 1.0, a, b, 0.0);

  EXPECT_DOUBLE_EQ((c[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 64.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 139.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 154.0);
}

TEST(BlasGemmTest, HandlesTransposedMdspanView)
{
  std::vector<double> a_storage(6);
  std::vector<double> b_storage(6);
  std::vector<double> c_storage(4);

  uni20::mdspan<double, extents_2d, uni20::layout_left> a_base(a_storage.data(), 3, 2);
  uni20::layout_stride::mapping<extents_2d> a_transposed_mapping(extents_2d{2, 3},
                                                                 std::array<uni20::index_type, 2>{3, 1});
  uni20::mdspan<double, extents_2d, uni20::layout_stride> a(a_storage.data(), a_transposed_mapping);
  uni20::mdspan<double, extents_2d, uni20::layout_left> b(b_storage.data(), 3, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_left> c(c_storage.data(), 2, 2);

  fill_matrix(a_base, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(b, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 0.0), KernelAttempt::success);

  EXPECT_DOUBLE_EQ((c[0, 0]), 89.0);
  EXPECT_DOUBLE_EQ((c[0, 1]), 98.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 116.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 128.0);
}

TEST(BlasGemmTest, NormalizesUnobservedSingletonProviderColumnStride)
{
  std::vector<double> a_storage(3);
  std::vector<double> b_storage(1, 4.0);
  std::vector<double> c_storage(3);

  uni20::layout_stride::mapping<extents_2d> vector_mapping(extents_2d{3, 1}, std::array<uni20::index_type, 2>{1, 0});
  uni20::mdspan<double, extents_2d, uni20::layout_stride> a(a_storage.data(), vector_mapping);
  uni20::mdspan<double, extents_2d, uni20::layout_left> b(b_storage.data(), 1, 1);
  uni20::mdspan<double, extents_2d, uni20::layout_stride> c(c_storage.data(), vector_mapping);

  fill_matrix(a, {1.0, 2.0, 3.0});

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 0.0), KernelAttempt::success);

  EXPECT_DOUBLE_EQ((c[0, 0]), 4.0);
  EXPECT_DOUBLE_EQ((c[1, 0]), 8.0);
  EXPECT_DOUBLE_EQ((c[2, 0]), 12.0);
}

TEST(BlasGemmTest, TryDeclinesUnsupportedStridePattern)
{
  std::vector<double> a_storage(16);
  std::vector<double> b_storage(4, 1.0);
  std::vector<double> c_storage(4, 7.0);

  uni20::layout_stride::mapping<extents_2d> bad_mapping(extents_2d{2, 2}, std::array<uni20::index_type, 2>{2, 5});
  uni20::mdspan<double, extents_2d, uni20::layout_stride> a(a_storage.data(), bad_mapping);
  uni20::mdspan<double, extents_2d, uni20::layout_left> b(b_storage.data(), 2, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_left> c(c_storage.data(), 2, 2);

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 0.0), KernelAttempt::unsupported_layout);
  EXPECT_DOUBLE_EQ((c[0, 0]), 7.0);
  EXPECT_DOUBLE_EQ((c[1, 1]), 7.0);
}

TEST(BlasGemmTest, EmptyOutputSucceedsBeforeOperandStaging)
{
  std::vector<double> empty_storage;
  std::vector<double> rhs_storage(6);

  uni20::mdspan<double, extents_2d, uni20::layout_right> a(empty_storage.data(), 0, 3);
  uni20::mdspan<double, extents_2d, uni20::layout_right> b(rhs_storage.data(), 3, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_right> c(empty_storage.data(), 0, 2);

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 0.0), KernelAttempt::success);
}

TEST(BlasGemmTest, TryDeclinesZeroInnerExtentBeforeOperandStaging)
{
  std::vector<double> empty_storage;
  std::vector<double> c_storage{1.0, 2.0, 3.0, 4.0};

  uni20::mdspan<double, extents_2d, uni20::layout_right> a(empty_storage.data(), 2, 0);
  uni20::mdspan<double, extents_2d, uni20::layout_right> b(empty_storage.data(), 0, 2);
  uni20::mdspan<double, extents_2d, uni20::layout_right> c(c_storage.data(), 2, 2);

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, a, b, 3.0), KernelAttempt::unsupported_instance);
  EXPECT_EQ(c_storage, (std::vector<double>{1.0, 2.0, 3.0, 4.0}));
}

TEST(BlasGemmTest, AcceptsRealConjIdentityView)
{
  std::vector<double> a_storage(1, 3.0);
  std::vector<double> b_storage(1, 4.0);
  std::vector<double> c_storage(1);

  uni20::mdspan<double, extents_2d, uni20::layout_left> a(a_storage.data(), 1, 1);
  uni20::mdspan<double, extents_2d, uni20::layout_left> b(b_storage.data(), 1, 1);
  uni20::mdspan<double, extents_2d, uni20::layout_left> c(c_storage.data(), 1, 1);

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, 1.0, uni20::conj(a), b, 0.0), KernelAttempt::success);
  EXPECT_DOUBLE_EQ((c[0, 0]), 12.0);
}

TEST(BlasGemmTest, ConjugatingMdspanIsReadableOnly)
{
  using Complex = uni20::complex<double>;
  using Span = uni20::mdspan<Complex, extents_2d, uni20::layout_left>;
  using ConjugatingSpan = decltype(uni20::conj(std::declval<Span&>()));

  static_assert(can_call_try_gemm<Span&, Complex, ConjugatingSpan, Span&>);
  static_assert(!can_call_try_gemm<ConjugatingSpan, Complex, Span&, Span&>);
  static_assert(uni20::MdspanLike<value_transform_mdspan<Complex>>);
  static_assert(!can_call_try_gemm<Span&, Complex, value_transform_mdspan<Complex>&, Span&>);
}

TEST(BlasGemmTest, ConjugationOnlyUsesTheProbedEntryPointOrDeclinesBeforeWriting)
{
  auto check = []<class S, class Layout>(bool supported) {
    namespace blas = uni20::linalg::blas;
    using Span = uni20::mdspan<S, extents_2d, Layout>;
    std::array<S, 6> left;
    std::array<S, 12> right;
    std::array<S, 8> result;
    Span a(left.data(), 2, 3), b(right.data(), 3, 4), c(result.data(), 2, 4);
    for (int i = 0; i < 6; ++i)
      left[i] = S(i - 1, 3 - i);
    for (int i = 0; i < 12; ++i)
      right[i] = S(2 - i, i + 1);
    auto run = [&](auto lhs, auto rhs) {
      for (S beta : {S{}, S{1, -1}})
      {
        S const initial{-5, 2}, alpha{2, 1};
        result.fill(initial);
        auto const expected = supported ? KernelAttempt::success : KernelAttempt::unsupported_transform;
        EXPECT_EQ(blas::probe_gemm<S>(c, lhs, rhs), expected);
        EXPECT_EQ(blas::try_gemm(c, alpha, lhs, rhs, beta), expected);
        for (int i = 0; i < 2; ++i)
          for (int j = 0; j < 4; ++j)
          {
            S sum{};
            for (int k = 0; k < 3; ++k)
              sum += static_cast<S>(lhs[i, k]) * static_cast<S>(rhs[k, j]);
            EXPECT_EQ((c[i, j]), supported ? alpha * sum + beta * initial : initial);
          }
      }
    };
    run(uni20::conj(a), b);
    run(a, uni20::conj(b));
    run(uni20::conj(a), uni20::conj(b));
  };
  check.operator()<uni20::cfloat, uni20::layout_left>(UNI20_HAS_CGEMM_CONJ_NO_TRANS);
  check.operator()<uni20::cfloat, uni20::layout_right>(UNI20_HAS_CGEMM_CONJ_NO_TRANS);
  check.operator()<uni20::cdouble, uni20::layout_left>(UNI20_HAS_ZGEMM_CONJ_NO_TRANS);
  check.operator()<uni20::cdouble, uni20::layout_right>(UNI20_HAS_ZGEMM_CONJ_NO_TRANS);
}

TEST(BlasGemmTest, UsesConjugateTransposedMdspanInput)
{
  using Complex = uni20::complex<double>;

  std::vector<Complex> a_storage{Complex{2.0, 1.0}, Complex{3.0, 2.0}};
  std::vector<Complex> b_storage{Complex{4.0, 0.0}, Complex{5.0, 0.0}};
  std::vector<Complex> c_storage(1);

  uni20::layout_stride::mapping<extents_2d> a_transposed_mapping(extents_2d{1, 2},
                                                                 std::array<uni20::index_type, 2>{2, 1});
  uni20::mdspan<Complex, extents_2d, uni20::layout_stride> a_transposed(a_storage.data(), a_transposed_mapping);
  uni20::mdspan<Complex, extents_2d, uni20::layout_left> b(b_storage.data(), 2, 1);
  uni20::mdspan<Complex, extents_2d, uni20::layout_left> c(c_storage.data(), 1, 1);

  EXPECT_EQ(uni20::linalg::blas::try_gemm(c, Complex{1.0, 0.0}, uni20::conj(a_transposed), b, Complex{0.0, 0.0}),
            KernelAttempt::success);
  EXPECT_DOUBLE_EQ((c[0, 0]).real(), 23.0);
  EXPECT_DOUBLE_EQ((c[0, 0]).imag(), -14.0);
}
