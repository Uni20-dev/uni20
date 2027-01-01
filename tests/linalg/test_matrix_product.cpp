#include <uni20/config.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/ops/matrix_product.hpp>
#include <uni20/tensor/reshape.hpp>
#include <uni20/tensor/tensor.hpp>

#include <gtest/gtest.h>

#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
template <class Matrix, class Scalar> void fill_matrix(Matrix& matrix, std::initializer_list<Scalar> values)
{
  auto value = values.begin();
  for (uni20::index_type row = 0; row < matrix.rows(); ++row)
  {
    for (uni20::index_type col = 0; col < matrix.cols(); ++col)
    {
      matrix[row, col] = *value;
      ++value;
    }
  }
}

class ErrorModeGuard {
  public:
    ErrorModeGuard() : previous_(tracer::get_formatting_options().errors_abort())
    {
      tracer::get_formatting_options().set_errors_abort(false);
    }

    ~ErrorModeGuard() { tracer::get_formatting_options().set_errors_abort(previous_); }

  private:
    bool previous_;
};

template <class Scalar> void check_reference_product()
{
  uni20::DenseMatrix<Scalar> lhs(2, 3);
  uni20::DenseMatrix<Scalar, uni20::RowMajor> rhs(3, 2);
  uni20::DenseMatrix<Scalar> output;
  fill_matrix(lhs, {Scalar{1}, Scalar{2}, Scalar{3}, Scalar{4}, Scalar{5}, Scalar{6}});
  fill_matrix(rhs, {Scalar{7}, Scalar{8}, Scalar{9}, Scalar{10}, Scalar{11}, Scalar{12}});

  uni20::linalg::assign_product(output, lhs, rhs);

  EXPECT_EQ(output.rows(), 2);
  EXPECT_EQ(output.cols(), 2);
  EXPECT_TRUE((output[0, 0] == Scalar{58}));
  EXPECT_TRUE((output[0, 1] == Scalar{64}));
  EXPECT_TRUE((output[1, 0] == Scalar{139}));
  EXPECT_TRUE((output[1, 1] == Scalar{154}));
}
} // namespace

TEST(MatrixProductTest, AssignProductResizesAndUsesDefaultSelector)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });

  check_reference_product<double>();

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1);
  EXPECT_EQ(events[0].operation, "gemm");
  EXPECT_TRUE(events[0].succeeded());
  EXPECT_TRUE(events[0].selected_backend().has_value());
#endif
}

TEST(MatrixProductTest, AssignProductRetainsMatchingOutputStorage)
{
  uni20::DenseMatrix<double> lhs(2, 2);
  uni20::DenseMatrix<double> rhs(2, 2);
  uni20::DenseMatrix<double> output(2, 2);
  fill_matrix(lhs, {1.0, 0.0, 0.0, 1.0});
  fill_matrix(rhs, {1.0, 2.0, 3.0, 4.0});
  auto* const original_handle = output.mutable_handle();

  uni20::linalg::assign_product(output, lhs, rhs, 2.0);

  EXPECT_EQ(output.mutable_handle(), original_handle);
  EXPECT_DOUBLE_EQ((output[0, 0]), 2.0);
  EXPECT_DOUBLE_EQ((output[1, 1]), 8.0);
}

TEST(MatrixProductTest, GemmWithZeroBetaRetainsFixedOutputDispatchIdentity)
{
  namespace diagnostics = uni20::linalg::dispatch_diagnostics;
  std::vector<diagnostics::event> events;
  diagnostics::scoped_sink capture([&](diagnostics::event const& event) { events.push_back(event); });
  uni20::DenseMatrix<double> lhs(1, 1);
  uni20::DenseMatrix<double> rhs(1, 1);
  uni20::DenseMatrix<double> output(1, 1);
  lhs[0, 0] = 2.0;
  rhs[0, 0] = 3.0;

  uni20::linalg::gemm(output, 1, lhs, rhs, 0);

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 1);
  EXPECT_EQ(events[0].operation, "gemm");
#endif
  EXPECT_DOUBLE_EQ((output[0, 0]), 6.0);
}

TEST(MatrixProductTest, GemmConvertsCoefficientsToTheOutputScalar)
{
  auto check = []<class Scalar>() {
    uni20::DenseMatrix<Scalar> lhs(1, 1), rhs(1, 1), output(1, 1);
    lhs[0, 0] = Scalar{2};
    rhs[0, 0] = Scalar{3};
    output[0, 0] = Scalar{4};

    uni20::linalg::gemm(output, 2, lhs, rhs, uni20::assume_exact(0.5f));
    EXPECT_EQ((output[0, 0]), Scalar{14});

    uni20::linalg::gemm(uni20::linalg::CpuReferenceBackend{}, output, uni20::assume_exact(0.5f), lhs, rhs, 2);
    EXPECT_EQ((output[0, 0]), Scalar{31});
  };
  check.operator()<float>();
  check.operator()<double>();
  check.operator()<long double>();
  check.operator()<uni20::complex<float>>();
  check.operator()<uni20::complex<double>>();
  check.operator()<uni20::complex<long double>>();
}

TEST(MatrixProductTest, AddProductUsesFixedOutputAndExistingValues)
{
  uni20::DenseMatrix<double> lhs(2, 2);
  uni20::DenseMatrix<double> rhs(2, 2);
  uni20::DenseMatrix<double, uni20::RowMajor> output(2, 2);
  fill_matrix(lhs, {1.0, 2.0, 3.0, 4.0});
  fill_matrix(rhs, {5.0, 6.0, 7.0, 8.0});
  fill_matrix(output, {10.0, 20.0, 30.0, 40.0});

  uni20::linalg::add_product(output, lhs, rhs, 0.5);

  EXPECT_DOUBLE_EQ((output[0, 0]), 19.5);
  EXPECT_DOUBLE_EQ((output[0, 1]), 31.0);
  EXPECT_DOUBLE_EQ((output[1, 0]), 51.5);
  EXPECT_DOUBLE_EQ((output[1, 1]), 65.0);
}

TEST(MatrixProductTest, ExplicitCpuSelectorSupportsMixedLayoutsAndResize)
{
  uni20::DenseMatrix<double, uni20::RowMajor> lhs(2, 3);
  uni20::DenseMatrix<double> rhs(3, 2);
  uni20::DenseMatrix<double, uni20::RowMajor> output(1, 1);
  fill_matrix(lhs, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(rhs, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});

  uni20::linalg::assign_product(uni20::linalg::CpuReferenceBackend{}, output, lhs, rhs);

  EXPECT_EQ(output.mapping().stride(0), 2);
  EXPECT_EQ(output.mapping().stride(1), 1);
  EXPECT_DOUBLE_EQ((output[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((output[1, 1]), 154.0);
}

TEST(MatrixProductTest, AssignProductWritesThroughFixedShapeView)
{
  uni20::DenseMatrix<double> lhs(2, 3);
  uni20::DenseMatrix<double> rhs(3, 2);
  uni20::DenseMatrix<double> parent(1, 4);
  fill_matrix(lhs, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
  fill_matrix(rhs, {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
  auto output_view = uni20::reshape_view(parent, 2, 2);
  uni20::linalg::assign_product(uni20::linalg::CpuReferenceBackend{}, output_view, lhs, rhs);
  EXPECT_DOUBLE_EQ((parent[0, 0]), 58.0);
  EXPECT_DOUBLE_EQ((parent[0, 1]), 139.0);
  EXPECT_DOUBLE_EQ((parent[0, 2]), 64.0);
  EXPECT_DOUBLE_EQ((parent[0, 3]), 154.0);
}

namespace
{
template <class S, class A> void check_assignment_dispatch(A const& lhs, uni20::DenseMatrix<S> const& rhs, S expected)
{
  using namespace uni20::linalg;
  auto const n = rhs.rows();
  uni20::DenseMatrix<S> reference(n, n), fresh, matching(n, n), resized(1, 1);
  matching[0, 0] = S{17};
  resized[0, 0] = S{2};

  std::vector<dispatch_diagnostics::event> events;
  dispatch_diagnostics::scoped_sink capture([&](auto const& event) { events.push_back(event); });
  gemm(reference, S{2}, lhs, rhs, S{});
  add_product(reference, lhs, rhs, S{2});
  assign_product(fresh, lhs, rhs, S{2});
  assign_product(matching, lhs, rhs, S{2});
  assign_product(resized, lhs, rhs, resized[0, 0]);

#if UNI20_ENABLE_DISPATCH_DIAGNOSTICS
  ASSERT_EQ(events.size(), 5);
  ASSERT_TRUE(events.front().selected_backend());
  for (auto const& event : events)
  {
    EXPECT_EQ(event.operation, "gemm");
    EXPECT_EQ(event.selected_backend(), events.front().selected_backend());
  }
#endif
  for (auto const* output : {&fresh, &matching, &resized})
  {
    ASSERT_EQ(output->rows(), n);
    ASSERT_EQ(output->cols(), n);
    EXPECT_EQ(((*output)[0, 0]), expected);
    for (uni20::index_type i = 0; i < n; ++i)
      for (uni20::index_type j = 0; j < n; ++j)
        EXPECT_EQ((S{2} * (*output)[i, j]), (reference[i, j]));
  }
}
} // namespace

TEST(MatrixProductTest, StridedAssignmentUsesGemmSelector)
{
  using namespace uni20;
  StridedTensor<double, 2> a(dextents<index_type, 2>{8, 8}, {2, 16});
  DenseMatrix<double> b(8, 8);
  a[0, 1] = 3;
  b[1, 0] = 5;
  check_assignment_dispatch(a, b, 30.);
}

TEST(MatrixProductTest, MixedAssignmentUsesOutputArithmeticAndGemmSelector)
{
  uni20::DenseMatrix<float> a(8, 8);
  uni20::DenseMatrix<double> b(8, 8);
  a[0, 1] = 3;
  b[1, 0] = 1.0 + 0x1p-40;
  check_assignment_dispatch(uni20::assume_exact(a), b, 6.0 * (1.0 + 0x1p-40));
}

TEST(MatrixProductTest, ConjugatedAssignmentUsesGemmSelector)
{
  using S = uni20::complex<double>;
  uni20::DenseMatrix<S> a(8, 8), b(8, 8);
  a[0, 1] = S{2, 1};
  b[1, 0] = S{3, 1};
  check_assignment_dispatch(uni20::conj(a), b, S{14, -2});
}

TEST(MatrixProductTest, AlphaZeroDoesNotReadProductOperands)
{
  double const nan = std::numeric_limits<double>::quiet_NaN();
  uni20::DenseMatrix<double> lhs(1, 1);
  uni20::DenseMatrix<double> rhs(1, 1);
  uni20::DenseMatrix<double> output(1, 1);
  lhs[0, 0] = nan;
  rhs[0, 0] = nan;
  output[0, 0] = 7.0;

  uni20::linalg::add_product(uni20::linalg::CpuReferenceBackend{}, output, lhs, rhs, 0.0);
  EXPECT_DOUBLE_EQ((output[0, 0]), 7.0);

  uni20::linalg::assign_product(uni20::linalg::CpuReferenceBackend{}, output, lhs, rhs, 0.0);
  EXPECT_DOUBLE_EQ((output[0, 0]), 0.0);
}

TEST(MatrixProductTest, EmptyInnerDimensionProducesZeroMatrix)
{
  uni20::DenseMatrix<double> lhs(2, 0);
  uni20::DenseMatrix<double> rhs(0, 3);
  uni20::DenseMatrix<double> output;

  uni20::linalg::assign_product(uni20::linalg::CpuReferenceBackend{}, output, lhs, rhs);

  EXPECT_EQ(output.rows(), 2);
  EXPECT_EQ(output.cols(), 3);
  for (uni20::index_type row = 0; row < output.rows(); ++row)
  {
    for (uni20::index_type col = 0; col < output.cols(); ++col)
    {
      EXPECT_DOUBLE_EQ((output[row, col]), 0.0);
    }
  }
}

TEST(MatrixProductTest, AddProductRejectsShapeMismatchWithoutResize)
{
  uni20::DenseMatrix<double> lhs(2, 2);
  uni20::DenseMatrix<double> rhs(2, 2);
  uni20::DenseMatrix<double> output(1, 1);
  ErrorModeGuard const error_mode;

  EXPECT_THROW(uni20::linalg::add_product(output, lhs, rhs), std::runtime_error);
  EXPECT_EQ(output.rows(), 1);
  EXPECT_EQ(output.cols(), 1);
}

TEST(MatrixProductTest, RejectsObviousSameObjectAliasingBeforeResize)
{
  uni20::DenseMatrix<double> lhs(2, 2);
  uni20::DenseMatrix<double> rhs(2, 2);
  ErrorModeGuard const error_mode;

  EXPECT_THROW(uni20::linalg::assign_product(lhs, lhs, rhs), std::runtime_error);
  EXPECT_EQ(lhs.rows(), 2);
  EXPECT_EQ(lhs.cols(), 2);
}

#if UNI20_HAS_FLOAT128
TEST(MatrixProductTest, ConfiguredFloat128UsesTensorProductFrontEnd) { check_reference_product<uni20::float128>(); }
#endif
