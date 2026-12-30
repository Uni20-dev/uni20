#include <uni20/krylov/dense_host_vector.hpp>
#include <uni20/krylov/symmetric_lanczos.hpp>
#include <uni20/tensor/tensor.hpp>

#include "krylov_precision.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

TEST(KrylovCoverage, RegisteredProbesMatchDeclaredMatrix)
{
  uni20::test::record_krylov_matrix();
}

template <class S> class VectorOnlyOps {
  public:
    explicit VectorOnlyOps(std::size_t dimension) : dimension_(dimension) {}

    [[nodiscard]] std::size_t problem_dimension() const noexcept { return dimension_; }

    [[nodiscard]] std::size_t vector_dimension(uni20::krylov::DenseHostVector<S> const& x) const noexcept
    {
      return x.values.size();
    }

    [[nodiscard]] uni20::krylov::DenseHostVector<S> allocate_like(uni20::krylov::DenseHostVector<S> const& x)
    {
      return uni20::krylov::DenseHostVector<S>{std::vector<S>(x.values.size())};
    }

    void copy(uni20::krylov::DenseHostVector<S>& dst, uni20::krylov::DenseHostVector<S> const& src)
    {
      dst.values = src.values;
    }

    void axpy(uni20::krylov::DenseHostVector<S>& y, S alpha, uni20::krylov::DenseHostVector<S> const& x)
    {
      for (std::size_t i = 0; i < y.values.size(); ++i)
      {
        y.values[i] += alpha * x.values[i];
      }
    }

    void scal(uni20::krylov::DenseHostVector<S>& x, S alpha)
    {
      for (S& value : x.values)
      {
        value *= alpha;
      }
    }

    void set_zero(uni20::krylov::DenseHostVector<S>& x)
    {
      for (S& value : x.values)
      {
        value = S{};
      }
    }

    [[nodiscard]] S inner_product(uni20::krylov::DenseHostVector<S> const& x,
                                  uni20::krylov::DenseHostVector<S> const& y)
    {
      S result = S{};
      for (std::size_t i = 0; i < x.values.size(); ++i)
      {
        result += uni20::conj(x.values[i]) * y.values[i];
      }
      return result;
    }

  private:
    std::size_t dimension_ = 0;
};

static_assert(uni20::krylov::KrylovVectorOps<VectorOnlyOps<double>, uni20::krylov::DenseHostVector<double>, double>);
static_assert(!uni20::krylov::KrylovOperator<VectorOnlyOps<double>, uni20::krylov::DenseHostVector<double>>);
static_assert(
    !uni20::krylov::KrylovMatrixFreeOperator<VectorOnlyOps<double>, uni20::krylov::DenseHostVector<double>, double>);

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, DenseHostOpsUseDeclaredOperations, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;

  DenseHostVectorOps<S> ops(3, {
                                   C::scalar(2),
                                   C::scalar(0),
                                   C::scalar(0),
                                   C::scalar(0),
                                   C::scalar(3),
                                   C::scalar(0),
                                   C::scalar(0),
                                   C::scalar(0),
                                   C::scalar(5),
                               });

  DenseHostVector<S> x{{C::scalar(1), C::scalar(2), C::scalar(3)}};
  auto y = ops.allocate_like(x);

  EXPECT_EQ(ops.problem_dimension(), 3);
  EXPECT_EQ(ops.vector_dimension(x), 3);

  ops.set_zero(y);
  ops.matvec(y, x);
  EXPECT_TRUE(y.values == (std::vector<S>{C::scalar(2), C::scalar(6), C::scalar(15)}));

  ops.axpy(y, C::scalar(-1), x);
  EXPECT_TRUE(y.values == (std::vector<S>{C::scalar(1), C::scalar(4), C::scalar(12)}));

  ops.scal(y, C::scalar(C::real(1) / C::real(2), C::real(0)));
  EXPECT_TRUE(y.values == (std::vector<S>{C::scalar(C::real(1) / C::real(2), C::real(0)), C::scalar(2), C::scalar(6)}));

  expect_equal(ops.inner_product(x, y), C::scalar(C::real(45) / C::real(2), C::real(0)));
  expect_error_at_most(ops.norm(x), uni20::math::sqrt(C::real(14)), C::real(8) * C::epsilon());
  expect_error_at_most(uni20::krylov::norm_or_inner_product<S>(ops, x), uni20::math::sqrt(C::real(14)),
                       C::real(8) * C::epsilon());

  auto z = ops.allocate_like(x);
  ops.copy(z, y);
  EXPECT_TRUE(z.values == y.values);

  EXPECT_EQ(ops.allocation_count(), 2);
  EXPECT_EQ(ops.copy_count(), 1);
  EXPECT_EQ(ops.axpy_count(), 1);
  EXPECT_EQ(ops.scal_count(), 1);
  EXPECT_EQ(ops.set_zero_count(), 1);
  EXPECT_EQ(ops.inner_product_count(), 1);
  EXPECT_EQ(ops.norm_count(), 2);
  EXPECT_EQ(ops.matvec_count(), 1);
}

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, NormHelperFallsBackToInnerProduct, KrylovCases::All)
{
  using C = TypeParam;
  using S = typename C::scalar_type;
  VectorOnlyOps<S> ops(3);
  uni20::krylov::DenseHostVector<S> x{{C::scalar(2), C::scalar(-3), C::scalar(6)}};

  static_assert(!uni20::krylov::KrylovNorm<VectorOnlyOps<S>, uni20::krylov::DenseHostVector<S>, S>);
  expect_equal(uni20::krylov::norm_or_inner_product<S>(ops, x), C::real(7));
}

TEST(KrylovMatrixFreeInterface, NonsymmetricDefaultsUseRealFirstPolicy)
{
  uni20::krylov::NonsymmetricEigenParams<double> params;

  EXPECT_EQ(params.eigenvalue_count, 1);
  EXPECT_EQ(params.spectrum, uni20::krylov::SpectrumPart::LargestMagnitude);
  EXPECT_EQ(params.real_policy, uni20::krylov::RealNonsymmetricPolicy::RequireRealEigenpairs);
  EXPECT_EQ(params.complex_pair_tolerance, 0.0);

  uni20::krylov::NonsymmetricEigenResult<double, uni20::krylov::DenseHostVector<double>> result;
  EXPECT_EQ(result.status, uni20::krylov::NonsymmetricStatus::Converged);
}

TEST(KrylovMatrixFreeInterface, ComputesSymmetricDefaultRestartDimensions)
{
  uni20::krylov::SymmetricEigenParams<double> params;
  params.eigenvalue_count = 4;

  EXPECT_EQ(uni20::krylov::default_symmetric_krylov_dimension(params.eigenvalue_count, 512), 20);
  EXPECT_EQ(uni20::krylov::effective_symmetric_krylov_dimension(params, 512), 20);
  EXPECT_EQ(uni20::krylov::effective_symmetric_retained_ritz_count(params, 20), 4);

  params.eigenvalue_count = 12;
  EXPECT_EQ(uni20::krylov::effective_symmetric_krylov_dimension(params, 512), 25);

  params.eigenvalue_count = 4;
  params.krylov_dimension = 18;
  params.retained_ritz_count = 6;
  EXPECT_EQ(uni20::krylov::effective_symmetric_krylov_dimension(params, 512), 18);
  EXPECT_EQ(uni20::krylov::effective_symmetric_retained_ritz_count(params, 18), 6);
}

TEST(KrylovMatrixFreeInterface, ComputesNonsymmetricDefaultRestartDimensions)
{
  uni20::krylov::NonsymmetricEigenParams<double> params;
  params.eigenvalue_count = 4;

  EXPECT_EQ(uni20::krylov::default_nonsymmetric_krylov_dimension(params.eigenvalue_count, 512), 32);
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_krylov_dimension(params, 512), 32);
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_retained_ritz_count(params, 32), 8);

  params.eigenvalue_count = 1;
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_krylov_dimension(params, 512), 20);
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_retained_ritz_count(params, 20), 5);

  params.krylov_dimension = 12;
  params.retained_ritz_count = 3;
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_krylov_dimension(params, 512), 12);
  EXPECT_EQ(uni20::krylov::effective_nonsymmetric_retained_ritz_count(params, 12), 3);
}

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, ClassifiesRealArnoldiRitzRealityWithScaleAwareTolerance,
                         KrylovCases::Complex)
{
  using C = TypeParam;
  using uni20::krylov::RitzReality;
  auto const tol = C::real(32) * C::epsilon();
  auto classify = [&](int multiple) {
    return uni20::krylov::classify_ritz_reality(C::scalar(C::real(2), C::real(multiple) * tol), tol, C::real(2));
  };
  EXPECT_EQ(classify(1), RitzReality::Real);
  EXPECT_EQ(classify(5), RitzReality::Ambiguous);
  EXPECT_EQ(classify(50), RitzReality::Complex);
}

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, RitzRealityDefaultToleranceScalesWithPrecision,
                         KrylovCases::Complex)
{
  using C = TypeParam;
  using uni20::krylov::RitzReality;
  auto const tolerance = uni20::krylov::default_complex_pair_tolerance(C::real(1));
  C::expect_precision(tolerance);
  expect_equal(tolerance, uni20::math::sqrt(C::epsilon()));
  auto classify = [&](auto imaginary) {
    return uni20::krylov::classify_ritz_reality(C::scalar(C::real(1), imaginary));
  };
  EXPECT_EQ(classify(tolerance / C::real(2)), RitzReality::Real);
  EXPECT_EQ(classify(C::real(5) * tolerance), RitzReality::Ambiguous);
  EXPECT_EQ(classify(C::real(20) * tolerance), RitzReality::Complex);
}

template <typename Scalar> class CountingMetricOps {
  public:
    explicit CountingMetricOps(std::size_t dimension) : dimension_(dimension) {}

    [[nodiscard]] int metric_inner_product_count() const noexcept { return metric_inner_product_count_; }

    [[nodiscard]] Scalar metric_inner_product(uni20::krylov::DenseHostVector<Scalar> const& x,
                                              uni20::krylov::DenseHostVector<Scalar> const& y)
    {
      if (x.values.size() != dimension_ || y.values.size() != dimension_)
      {
        throw std::invalid_argument("metric test vectors have the wrong size");
      }
      ++metric_inner_product_count_;
      Scalar result{};
      for (std::size_t i = 0; i < dimension_; ++i)
      {
        result += x.values[i] * y.values[i];
      }
      return result;
    }

  private:
    std::size_t dimension_ = 0;
    int metric_inner_product_count_ = 0;
};

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, MetricInnerProductCustomizationBypassesDefaultBApply,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Scalar> op_ops(3, {
                                           Scalar{2},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{3},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{5},
                                       });
  DenseHostVectorOps<Scalar> b_ops(3, {
                                          Scalar{1},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{1},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{1},
                                      });
  CountingMetricOps<Scalar> metric_ops(3);
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{1}, Scalar{1}}};

  uni20::krylov::SymmetricEigenParams<Scalar> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 3;
  params.spectrum = uni20::krylov::SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<Scalar> options;
  options.transform = SymmetricSpectralTransform::GeneralizedInverse;
  auto result = uni20::krylov::symmetric_lanczos_restarted_generalized_transformed<Scalar>(op_ops, b_ops, metric_ops,
                                                                                           initial, params, options);

  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  expect_error_at_most(result.eigenvalues[0], R{5}, R{64} * C::epsilon());
  EXPECT_GT(metric_ops.metric_inner_product_count(), 0);
  EXPECT_EQ(b_ops.matvec_count(), 0);
}

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, GeneralizedMetricFallbackAppliesBIntoScratch,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using Scalar = typename C::scalar_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::DenseHostVectorOps;
  using uni20::krylov::SymmetricSpectralTransform;
  using uni20::krylov::SymmetricSpectralTransformOptions;

  DenseHostVectorOps<Scalar> op_ops(3, {
                                           Scalar{2},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{3},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{0},
                                           Scalar{5},
                                       });
  DenseHostVectorOps<Scalar> b_ops(3, {
                                          Scalar{1},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{1},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{0},
                                          Scalar{1},
                                      });
  DenseHostVector<Scalar> initial{{Scalar{1}, Scalar{1}, Scalar{1}}};

  uni20::krylov::SymmetricEigenParams<Scalar> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 3;
  params.spectrum = uni20::krylov::SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  SymmetricSpectralTransformOptions<Scalar> options;
  options.transform = SymmetricSpectralTransform::GeneralizedInverse;
  auto result = uni20::krylov::symmetric_lanczos_restarted_generalized_transformed<Scalar>(op_ops, b_ops, initial,
                                                                                           params, options);

  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  expect_error_at_most(result.eigenvalues[0], R{5}, R{64} * C::epsilon());
  EXPECT_GT(b_ops.matvec_count(), 0);
}

template <class R> class NestedSolveMatvecOps {
  public:
    NestedSolveMatvecOps(std::size_t dimension, std::vector<R> matrix)
        : dimension_(dimension), matrix_(std::move(matrix))
    {
      if (matrix_.size() != dimension_ * dimension_)
      {
        throw std::invalid_argument("nested-solve test matrix has the wrong size");
      }
    }

    [[nodiscard]] std::size_t problem_dimension() const noexcept { return dimension_; }

    [[nodiscard]] std::size_t vector_dimension(uni20::krylov::DenseHostVector<R> const& x) const noexcept
    {
      return x.values.size();
    }

    [[nodiscard]] int matvec_count() const noexcept { return matvec_count_; }
    [[nodiscard]] bool nested_solve_ran() const noexcept { return nested_solve_ran_; }

    [[nodiscard]] uni20::krylov::DenseHostVector<R> allocate_like(uni20::krylov::DenseHostVector<R> const& x)
    {
      return uni20::krylov::DenseHostVector<R>{std::vector<R>(x.values.size())};
    }

    void copy(uni20::krylov::DenseHostVector<R>& dst, uni20::krylov::DenseHostVector<R> const& src)
    {
      require_same_size(dst, src);
      dst.values = src.values;
    }

    void axpy(uni20::krylov::DenseHostVector<R>& y, R alpha, uni20::krylov::DenseHostVector<R> const& x)
    {
      require_same_size(y, x);
      for (std::size_t i = 0; i < y.values.size(); ++i)
      {
        y.values[i] += alpha * x.values[i];
      }
    }

    void scal(uni20::krylov::DenseHostVector<R>& x, R alpha)
    {
      for (R& value : x.values)
      {
        value *= alpha;
      }
    }

    void set_zero(uni20::krylov::DenseHostVector<R>& x)
    {
      for (R& value : x.values)
      {
        value = R{0};
      }
    }

    [[nodiscard]] R inner_product(uni20::krylov::DenseHostVector<R> const& x,
                                  uni20::krylov::DenseHostVector<R> const& y)
    {
      require_same_size(x, y);
      R result = R{0};
      for (std::size_t i = 0; i < x.values.size(); ++i)
      {
        result += x.values[i] * y.values[i];
      }
      return result;
    }

    void matvec(uni20::krylov::DenseHostVector<R>& y, uni20::krylov::DenseHostVector<R> const& x)
    {
      if (!nested_solve_ran_)
      {
        nested_solve_ran_ = true;
        uni20::krylov::DenseHostVectorOps<R> inner_ops(3, {
                                                              R{2},
                                                              R{0},
                                                              R{0},
                                                              R{0},
                                                              R{3},
                                                              R{0},
                                                              R{0},
                                                              R{0},
                                                              R{5},
                                                          });
        uni20::krylov::DenseHostVector<R> inner_initial{{R{1}, R{1}, R{1}}};
        uni20::krylov::SymmetricEigenParams<R> inner_params;
        inner_params.eigenvalue_count = 1;
        inner_params.krylov_dimension = 3;
        inner_params.spectrum = uni20::krylov::SpectrumPart::LargestAlgebraic;
        inner_params.compute_eigenvectors = false;

        auto inner_result = uni20::krylov::symmetric_lanczos_standard<R>(inner_ops, inner_initial, inner_params);
        if (inner_result.status != 0 || inner_result.eigenvalues.empty() ||
            uni20::math::abs(inner_result.eigenvalues[0] - R{5}) > R{64} * uni20::numeric_limits<R>::epsilon())
        {
          throw std::runtime_error("nested native Krylov solve failed");
        }
      }

      if (x.values.size() != dimension_ || y.values.size() != dimension_)
      {
        throw std::invalid_argument("nested-solve test matvec vector has the wrong size");
      }

      ++matvec_count_;
      for (std::size_t row = 0; row < dimension_; ++row)
      {
        R value = R{0};
        for (std::size_t col = 0; col < dimension_; ++col)
        {
          value += matrix_[row * dimension_ + col] * x.values[col];
        }
        y.values[row] = value;
      }
    }

  private:
    static void require_same_size(uni20::krylov::DenseHostVector<R> const& lhs,
                                  uni20::krylov::DenseHostVector<R> const& rhs)
    {
      if (lhs.values.size() != rhs.values.size())
      {
        throw std::invalid_argument("nested-solve test vectors have different sizes");
      }
    }

    std::size_t dimension_ = 0;
    std::vector<R> matrix_;
    int matvec_count_ = 0;
    bool nested_solve_ran_ = false;
};

static_assert(uni20::krylov::KrylovMatrixFreeOperator<NestedSolveMatvecOps<double>,
                                                      uni20::krylov::DenseHostVector<double>, double>);

UNI20_PRECISION_TEST_FOR(KrylovMatrixFreeInterface, NativeSolveCanBeReenteredFromMatvecCallback,
                         KrylovCases::ProjectedReal)
{
  using C = TypeParam;
  using R = typename C::real_type;
  using uni20::krylov::DenseHostVector;
  using uni20::krylov::SpectrumPart;
  using uni20::krylov::SymmetricEigenParams;

  NestedSolveMatvecOps<R> ops(4, {
                                     R{1},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{2},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{4},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{0},
                                     R{8},
                                 });
  DenseHostVector<R> initial{{R{1}, R{1}, R{1}, R{1}}};

  SymmetricEigenParams<R> params;
  params.eigenvalue_count = 1;
  params.krylov_dimension = 4;
  params.spectrum = SpectrumPart::LargestAlgebraic;
  params.compute_eigenvectors = false;

  auto result = uni20::krylov::symmetric_lanczos_standard<R>(ops, initial, params);

  ASSERT_EQ(result.status, 0);
  ASSERT_EQ(result.eigenvalues.size(), 1);
  expect_error_at_most(result.eigenvalues[0], R{8}, R{64} * C::epsilon());
  EXPECT_TRUE(ops.nested_solve_ran());
  EXPECT_EQ(ops.matvec_count(), 4);
}

} // namespace

#if UNI20_HAS_MPREAL
TEST(KrylovMatrixFreeInterface, RitzRealityUsesRuntimePrecision)
{
  using namespace uni20;
  using krylov::classify_ritz_reality;
  using krylov::RitzReality;
  for (auto p : {Precision::bits(80), Precision::bits(256)})
  {
    mpreal const one(1, p);
    auto tol = sqrt(epsilon(p));
    EXPECT_EQ(classify_ritz_reality(complex<mpreal>(one, tol / 2)), RitzReality::Real);
    EXPECT_EQ(classify_ritz_reality(complex<mpreal>(one, 5 * tol)), RitzReality::Ambiguous);
    EXPECT_EQ(classify_ritz_reality(complex<mpreal>(one, 20 * tol)), RitzReality::Complex);
    EXPECT_EQ(classify_ritz_reality(complex<mpreal>(1), tol), RitzReality::Real);
    EXPECT_EQ(classify_ritz_reality(complex<mpreal>(mpreal{1}, mpreal{1}), tol), RitzReality::Complex);
  }
  auto low = Precision::bits(80), high = Precision::bits(256);
  complex<mpreal> theta(mpreal(1, high), mpreal("1e-20", high));
  EXPECT_EQ(classify_ritz_reality(theta), RitzReality::Complex);
  EXPECT_EQ(classify_ritz_reality(theta.at(low)), RitzReality::Real);
  EXPECT_THROW(classify_ritz_reality(complex<mpreal>(1)), std::logic_error);

  // An exact Ritz value taken from an exact tensor is classified like any exact value.
  DenseMatrix<complex<mpreal>> ritz(1, 2, Precision::exact());
  ritz[0, 0] = complex<mpreal>(1);
  ritz[0, 1] = complex<mpreal>(mpreal{2}, mpreal{1});
  auto tol = mpreal("1/16", low);
  EXPECT_EQ(classify_ritz_reality(ritz[0, 0], tol), RitzReality::Real);
  EXPECT_EQ(classify_ritz_reality(ritz[0, 1], tol), RitzReality::Ambiguous); // 1 <= 10 * sqrt(5) / 16
}
#endif
