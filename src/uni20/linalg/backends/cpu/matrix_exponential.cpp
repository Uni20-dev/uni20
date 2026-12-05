#include <uni20/core/math.hpp>
#include <uni20/linalg/backends/cpu/matrix_exponential.hpp>
#include <uni20/linalg/detail/matrix_exponential.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace uni20::linalg::backends::cpu
{
namespace detail
{

template <typename Scalar> uni20::make_real_t<Scalar> entry_abs_log2_upper_bound(Scalar const& value)
{
  using Real = uni20::make_real_t<Scalar>;

  if constexpr (uni20::Complex<Scalar>)
  {
    Real const real = uni20::math::abs(value.real());
    Real const imag = uni20::math::abs(value.imag());
    if (!uni20::isfinite(real) || !uni20::isfinite(imag))
    {
      throw std::overflow_error("matrix_exponential requires finite matrix entries");
    }

    Real const component = std::max(real, imag);
    if (component == Real{})
    {
      return -uni20::numeric_limits<Real>::infinity();
    }

    Real const real_scaled = real / component;
    Real const imag_scaled = imag / component;
    Real const factor = uni20::math::sqrt(real_scaled * real_scaled + imag_scaled * imag_scaled);
    return uni20::math::log2(component) + uni20::math::log2(factor);
  }
  else
  {
    Real const magnitude = uni20::math::abs(value);
    if (!uni20::isfinite(magnitude))
    {
      throw std::overflow_error("matrix_exponential requires finite matrix entries");
    }
    if (magnitude == Real{})
    {
      return -uni20::numeric_limits<Real>::infinity();
    }
    return uni20::math::log2(magnitude);
  }
}

template <typename Scalar>
uni20::make_real_t<Scalar> matrix_max_abs_log2_upper_bound(uni20::DenseMatrix<Scalar> const& mat)
{
  using Real = uni20::make_real_t<Scalar>;

  Real result = -uni20::numeric_limits<Real>::infinity();
  for (uni20::index_type col = 0; col < mat.cols(); ++col)
    for (uni20::index_type row = 0; row < mat.rows(); ++row)
      result = std::max(result, entry_abs_log2_upper_bound(mat[row, col]));
  return result;
}

template <typename Scalar> bool has_real_entries(uni20::DenseMatrix<Scalar> const& A)
{
  if constexpr (!uni20::Complex<Scalar>)
  {
    return true;
  }
  else
  {
    using Real = uni20::make_real_t<Scalar>;
    for (uni20::index_type col = 0; col < A.cols(); ++col)
      for (uni20::index_type row = 0; row < A.rows(); ++row)
        if (A[row, col].imag() != Real{}) return false;
    return true;
  }
}

template <typename OutputScalar, typename Coefficient> struct scaled_cast
{
    Coefficient coefficient;

    template <typename InputScalar> [[nodiscard]] UNI20_HOST_DEVICE OutputScalar operator()(InputScalar value) const
    {
      return static_cast<OutputScalar>(value) * static_cast<OutputScalar>(coefficient);
    }
};

template <typename OutputScalar, typename InputScalar, typename Coefficient>
uni20::DenseMatrix<OutputScalar> scale_to_output(uni20::DenseMatrix<InputScalar> const& matrix,
                                                 Coefficient const& coefficient)
{
  uni20::DenseMatrix<OutputScalar> result;
  uni20::assign_transform(result, scaled_cast<OutputScalar, Coefficient>{coefficient}, matrix);
  return result;
}

template <typename Scalar> uni20::make_real_t<Scalar> real_value(Scalar const& value)
{
  if constexpr (uni20::Complex<Scalar>)
  {
    return value.real();
  }
  else
  {
    return value;
  }
}

template <typename Scalar> void validate_finite_entries(uni20::DenseMatrix<Scalar> const& A)
{
  for (uni20::index_type col = 0; col < A.cols(); ++col)
  {
    for (uni20::index_type row = 0; row < A.rows(); ++row)
    {
      if constexpr (uni20::Complex<Scalar>)
      {
        if (!uni20::isfinite(A[row, col].real()) || !uni20::isfinite(A[row, col].imag()))
          throw std::overflow_error("matrix_exponential requires finite matrix entries");
      }
      else if (!uni20::isfinite(A[row, col]))
      {
        throw std::overflow_error("matrix_exponential requires finite matrix entries");
      }
    }
  }
}

template <typename Scalar>
bool try_real_skew_symmetric_2x2_matrix_exponential(uni20::DenseMatrix<Scalar> const& A,
                                                    uni20::DenseMatrix<Scalar>& result)
{
  using Real = uni20::make_real_t<Scalar>;

  if (A.rows() != 2 || A.cols() != 2 || !has_real_entries(A) || A[0, 0] != Scalar{} || A[1, 1] != Scalar{} ||
      A[0, 1] != -A[1, 0])
  {
    return false;
  }

  // Evaluate the rotation at the original angle. Repeated squaring amplifies
  // both radial and phase errors; projecting back to an orthogonal matrix
  // after each squaring would only address the radial error.
  Real const theta = real_value(A[1, 0]);
  Real const cosine = uni20::math::cos(theta);
  Real const sine = uni20::math::sin(theta);
  result = uni20::DenseMatrix<Scalar>(2, 2);
  result[0, 0] = Scalar(cosine);
  result[0, 1] = Scalar(-sine);
  result[1, 0] = Scalar(sine);
  result[1, 1] = Scalar(cosine);
  return true;
}

template <typename Scalar>
bool try_real_skew_symmetric_3x3_matrix_exponential(uni20::DenseMatrix<Scalar> const& A,
                                                    uni20::DenseMatrix<Scalar>& result)
{
  using Real = uni20::make_real_t<Scalar>;

  if (A.rows() != 3 || A.cols() != 3 || !has_real_entries(A))
  {
    return false;
  }

  if (A[0, 0] != Scalar{} || A[1, 1] != Scalar{} || A[2, 2] != Scalar{} || A[0, 1] != -A[1, 0] || A[0, 2] != -A[2, 0] ||
      A[1, 2] != -A[2, 1])
  {
    return false;
  }

  Real const x = -real_value(A[1, 2]);
  Real const y = real_value(A[0, 2]);
  Real const z = -real_value(A[0, 1]);
  Real const max_component = std::max({uni20::math::abs(x), uni20::math::abs(y), uni20::math::abs(z)});
  if (max_component == Real{})
  {
    result = linalg::detail::expm::make_identity(A);
    return true;
  }
  if (!uni20::isfinite(max_component))
  {
    throw std::overflow_error("matrix_exponential requires finite matrix entries");
  }

  Real const x_scaled = x / max_component;
  Real const y_scaled = y / max_component;
  Real const z_scaled = z / max_component;
  Real const norm_scaled = uni20::math::sqrt(x_scaled * x_scaled + y_scaled * y_scaled + z_scaled * z_scaled);
  Real const theta = max_component * norm_scaled;
  if (!uni20::isfinite(theta))
  {
    return false;
  }

  Real const ux = x_scaled / norm_scaled;
  Real const uy = y_scaled / norm_scaled;
  Real const uz = z_scaled / norm_scaled;
  uni20::DenseMatrix<Scalar> K(3, 3);
  uni20::fill(K, Scalar{});
  K[0, 1] = Scalar(-uz);
  K[0, 2] = Scalar(uy);
  K[1, 0] = Scalar(uz);
  K[1, 2] = Scalar(-ux);
  K[2, 0] = Scalar(-uy);
  K[2, 1] = Scalar(ux);

  Real const half_theta = theta / Real{2};
  Real const sin_half_theta = uni20::math::sin(half_theta);
  Real const sine = uni20::math::sin(theta);
  Real const one_minus_cosine = Real{2} * sin_half_theta * sin_half_theta;
  uni20::DenseMatrix<Scalar> const K2 = linalg::detail::expm::multiply(K, K);
  result = linalg::detail::expm::make_identity(A);
  uni20::transform_inplace(result, linalg::add_scaled{sine}, K);
  uni20::transform_inplace(result, linalg::add_scaled{one_minus_cosine}, K2);
  return true;
}

template <uni20::RealOrComplex Scalar>
uni20::DenseMatrix<Scalar> matrix_exponential_scaled(uni20::DenseMatrix<Scalar> A)
{
  if (A.rows() != A.cols())
  {
    throw std::invalid_argument("matrix_exponential requires a square matrix");
  }

  if (A.rows() == 0)
  {
    return uni20::DenseMatrix<Scalar>();
  }

  detail::validate_finite_entries(A);

  uni20::DenseMatrix<Scalar> skew_symmetric_result;
  if (detail::try_real_skew_symmetric_2x2_matrix_exponential(A, skew_symmetric_result) ||
      detail::try_real_skew_symmetric_3x3_matrix_exponential(A, skew_symmetric_result))
  {
    return skew_symmetric_result;
  }

  return linalg::detail::expm::exponential(std::move(A), matrix_max_abs_log2_upper_bound<Scalar>);
}

} // namespace detail

template <uni20::RealOrComplex Scalar>
uni20::DenseMatrix<Scalar> matrix_exponential(uni20::DenseMatrix<Scalar> const& matrix, uni20::make_real_t<Scalar> t)
{
  return detail::matrix_exponential_scaled(detail::scale_to_output<Scalar>(matrix, t));
}

template <uni20::RealOrComplex Scalar>
uni20::DenseMatrix<uni20::complex<uni20::make_real_t<Scalar>>>
matrix_exponential(uni20::DenseMatrix<Scalar> const& matrix, uni20::complex<uni20::make_real_t<Scalar>> t)
{
  using OutputScalar = uni20::complex<uni20::make_real_t<Scalar>>;
  return detail::matrix_exponential_scaled(detail::scale_to_output<OutputScalar>(matrix, t));
}

template uni20::DenseMatrix<float> matrix_exponential(uni20::DenseMatrix<float> const&, float);
template uni20::DenseMatrix<double> matrix_exponential(uni20::DenseMatrix<double> const&, double);
template uni20::DenseMatrix<long double> matrix_exponential(uni20::DenseMatrix<long double> const&, long double);
template uni20::DenseMatrix<uni20::complex<float>> matrix_exponential(uni20::DenseMatrix<uni20::complex<float>> const&,
                                                                      float);
template uni20::DenseMatrix<uni20::complex<double>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<double>> const&, double);
template uni20::DenseMatrix<uni20::complex<long double>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<long double>> const&, long double);

template uni20::DenseMatrix<uni20::complex<float>> matrix_exponential(uni20::DenseMatrix<float> const&,
                                                                      uni20::complex<float>);
template uni20::DenseMatrix<uni20::complex<double>> matrix_exponential(uni20::DenseMatrix<double> const&,
                                                                       uni20::complex<double>);
template uni20::DenseMatrix<uni20::complex<long double>> matrix_exponential(uni20::DenseMatrix<long double> const&,
                                                                            uni20::complex<long double>);
template uni20::DenseMatrix<uni20::complex<float>> matrix_exponential(uni20::DenseMatrix<uni20::complex<float>> const&,
                                                                      uni20::complex<float>);
template uni20::DenseMatrix<uni20::complex<double>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<double>> const&, uni20::complex<double>);
template uni20::DenseMatrix<uni20::complex<long double>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<long double>> const&, uni20::complex<long double>);

#if UNI20_HAS_FLOAT128 && UNI20_FLOAT128_PROVIDER_MPLAPACK && defined(MPLAPACK_BINARY128_MODE) &&                      \
    (MPLAPACK_BINARY128_MODE != MPLAPACK_BINARY128_MODE_LDBL)
template uni20::DenseMatrix<mplapack_binary128_t> matrix_exponential(uni20::DenseMatrix<mplapack_binary128_t> const&,
                                                                     mplapack_binary128_t);
template uni20::DenseMatrix<uni20::complex<mplapack_binary128_t>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<mplapack_binary128_t>> const&, mplapack_binary128_t);
template uni20::DenseMatrix<uni20::complex<mplapack_binary128_t>>
matrix_exponential(uni20::DenseMatrix<mplapack_binary128_t> const&, uni20::complex<mplapack_binary128_t>);
template uni20::DenseMatrix<uni20::complex<mplapack_binary128_t>>
matrix_exponential(uni20::DenseMatrix<uni20::complex<mplapack_binary128_t>> const&,
                   uni20::complex<mplapack_binary128_t>);
#endif

} // namespace uni20::linalg::backends::cpu
