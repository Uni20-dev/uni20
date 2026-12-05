#include <uni20/linalg/backends/cuda/matrix_exponential.hpp>
#include <uni20/linalg/detail/matrix_exponential.hpp>

namespace uni20::linalg::detail::cuda_reference
{
template <class S> CudaMatrix<S> exponential_of_scaled_matrix(CudaMatrix<S> matrix)
{
  using R = make_real_t<S>;
  return expm::exponential(std::move(matrix), [](CudaMatrix<S> const& a) {
    R const magnitude = matrix_norm_host(a, MatrixNorm::MaxAbs);
    if (uni20::isfinite(magnitude)) return math::log2(magnitude);

    // A complex magnitude can overflow with two finite components. Halving
    // first distinguishes that input from an infinity or NaN in the matrix.
    auto half = expm::workspace(a);
    assign_transform(half, linalg::scale{R{0.5}}, a);
    auto scaled = matrix_norm_host(half, MatrixNorm::MaxAbs);
    if (!uni20::isfinite(scaled)) throw std::overflow_error("matrix_exponential requires finite matrix entries");
    return R{1} + math::log2(scaled);
  });
}

template CudaMatrix<float> exponential_of_scaled_matrix(CudaMatrix<float>);
template CudaMatrix<double> exponential_of_scaled_matrix(CudaMatrix<double>);
template CudaMatrix<cfloat> exponential_of_scaled_matrix(CudaMatrix<cfloat>);
template CudaMatrix<cdouble> exponential_of_scaled_matrix(CudaMatrix<cdouble>);
} // namespace uni20::linalg::detail::cuda_reference
