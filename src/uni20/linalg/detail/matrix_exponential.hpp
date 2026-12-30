#pragma once

#include <uni20/core/math.hpp>
#include <uni20/linalg/ops/gemm.hpp>
#include <uni20/linalg/ops/linear_solve.hpp>
#include <uni20/linalg/ops/lu.hpp>
#include <uni20/linalg/ops/matrix_norm.hpp>
#include <uni20/linalg/ops/matrix_set.hpp>
#include <uni20/tensor/allocate_like.hpp>
#include <uni20/tensor/copy_into.hpp>
#include <uni20/tensor/permute.hpp>
#include <uni20/tensor/transform.hpp>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace uni20::linalg::detail::expm
{
// Higham's backward-error bounds for Padé degrees 3, 5, 7, 9, 13 in that order.
// Keep the original binary64 decisions for float and double. For wider formats
// round the roots down at 64 and 113 bits. Each integer chunk and binary scale
// is exact in its target type. See docs/linalg/dense_operation_contracts.md.
template <class R> consteval std::array<R, 5> theta_bounds()
{
  constexpr int bits = numeric_limits<R>::digits();
  if constexpr (bits <= 53)
    return {R(1.495585217958292e-2), R(2.539398330063230e-1), R(9.504178996162932e-1), R(2.097847961257068),
            R(5.371920351148152)};
  else if constexpr (bits <= 64)
    return {R(0x8985ba275badd88eULL) * R(0x1p-71L), R(0xf2a641179376328cULL) * R(0x1p-67L),
            R(0x8d3c773e52575487ULL) * R(0x1p-64L), R(0xb020569ce5187500ULL) * R(0x1p-63L),
            R(0x80c99aae72b57124ULL) * R(0x1p-61L)};
  else
  {
    static_assert(bits <= 113);
    return {R(0xf5097b47b2729bdaULL) * R(0x1p-80L) + R(0x0fead8393e676ULL) * R(0x1p-129L),
            R(0x8209720197ef5947ULL) * R(0x1p-71L) + R(0x068273520726cULL) * R(0x1p-120L),
            R(0xc7cfae152c3f969aULL) * R(0x1p-68L) + R(0x02e3101b7bfd1ULL) * R(0x1p-117L),
            R(0xd5d0808a048b5343ULL) * R(0x1p-66L) + R(0x1b49b3ffba4c5ULL) * R(0x1p-115L),
            R(0x8c427cc59c056b60ULL) * R(0x1p-63L) + R(0x0a47a30a4c167ULL) * R(0x1p-112L)};
  }
}

template <typename Scalar, typename Integer> constexpr Scalar exact_integer(Integer value)
{
  return static_cast<Scalar>(value);
}

template <class Matrix> Matrix workspace(Matrix const& a)
{
  return make_tensor_like(uninitialized, a, a.extent(0), a.extent(1));
}

template <class Matrix> Matrix make_identity(Matrix const& a)
{
  using Scalar = tensor_element_t<Matrix>;
  auto result = workspace(a);
  set_matrix(result, Scalar{1}, Scalar{});
  return result;
}

template <class Matrix> Matrix multiply(Matrix const& lhs, Matrix const& rhs)
{
  using Scalar = tensor_element_t<Matrix>;
  auto result = workspace(lhs);
  linalg::gemm(result, Scalar{1}, lhs, rhs, Scalar{0});
  return result;
}

template <class Matrix, class Function> Matrix binary_transform(Matrix const& lhs, Matrix const& rhs, Function function)
{
  auto result = workspace(lhs);
  assign_transform(result, function, lhs, rhs);
  return result;
}

template <class Matrix> Matrix add(Matrix const& lhs, Matrix const& rhs)
{
  return binary_transform(lhs, rhs, linalg::add{});
}

template <class Matrix>
Matrix linear_combination(Matrix const& like,
                          std::initializer_list<std::pair<Matrix const*, tensor_element_t<Matrix>>> terms)
{
  auto result = workspace(like);
  auto term = terms.begin();
  assign_transform(result, linalg::scale{term->second}, *term->first);
  for (++term; term != terms.end(); ++term)
    transform_inplace(result, linalg::add_scaled{term->second}, *term->first);
  return result;
}

template <class Factor> bool has_row_swaps(Factor const& factor)
{
  auto const pivots = [&] {
    if constexpr (requires { factor.pivots(); })
      return factor.pivots();
    else
      return factor.pivots_host();
  }();
  for (std::size_t i = 0; i < pivots.size(); ++i)
    if (pivots[i] != i) return true;
  return false;
}

template <class Matrix> void solve_graded_pade_system(Matrix const& denominator, Matrix& update)
{
  using Real = make_real_t<tensor_element_t<Matrix>>;
  LuOptions<Real> const options{.retain_norms = false};
  auto left = lu_factor(denominator, options);
  if (has_row_swaps(left))
  {
    // D = V-U and B = 2U commute. Solving D^T Z = B^T avoids pivot-induced
    // fill on graded inputs when the other orientation needs no row swaps.
    auto right = lu_factor_with_info(permute<1, 0>(denominator), options);
    if (right.factor && !has_row_swaps(*right.factor))
    {
      auto transposed_update = workspace(update);
      copy(transposed_update, permute<1, 0>(update));
      lu_solve_inplace(*right.factor, transposed_update);
      copy(update, permute<1, 0>(transposed_update));
      return;
    }
  }
  lu_solve_inplace(left, update);
}

template <class Matrix> Matrix solve_pade(Matrix const& U, Matrix const& V, bool choose_orientation = false)
{
  using S = tensor_element_t<Matrix>;
  Matrix denominator = binary_transform(V, U, linalg::subtract{});
  auto update = workspace(U);
  assign_transform(update, linalg::scale{S{2}}, U);
  if (choose_orientation)
    solve_graded_pade_system(denominator, update);
  else
    solve_inplace(denominator, update);
  // For strictly upper triangular input, LU needs no row swaps and the solved
  // update has an exactly zero diagonal. Adding I preserves the unit diagonal.
  auto result = make_identity(U);
  transform_inplace(result, linalg::add{}, update);
  return result;
}

template <class Matrix> Matrix pade3(Matrix const& A)
{
  using Scalar = tensor_element_t<Matrix>;
  std::array<Scalar, 4> const b{exact_integer<Scalar>(120), exact_integer<Scalar>(60), exact_integer<Scalar>(12),
                                exact_integer<Scalar>(1)};
  Matrix const identity = make_identity(A);
  Matrix const A2 = multiply(A, A);

  Matrix const tmp = linear_combination(A, {{&A2, b[3]}, {&identity, b[1]}});
  Matrix const U = multiply(A, tmp);

  Matrix const V = linear_combination(A, {{&A2, b[2]}, {&identity, b[0]}});

  return solve_pade(U, V);
}

template <class Matrix> Matrix pade5(Matrix const& A)
{
  using Scalar = tensor_element_t<Matrix>;
  std::array<Scalar, 6> const b{exact_integer<Scalar>(30240), exact_integer<Scalar>(15120), exact_integer<Scalar>(3360),
                                exact_integer<Scalar>(420),   exact_integer<Scalar>(30),    exact_integer<Scalar>(1)};
  Matrix const identity = make_identity(A);
  Matrix const A2 = multiply(A, A);
  Matrix const A4 = multiply(A2, A2);

  Matrix const tmp = linear_combination(A, {{&A4, b[5]}, {&A2, b[3]}, {&identity, b[1]}});
  Matrix const U = multiply(A, tmp);

  Matrix const V = linear_combination(A, {{&A4, b[4]}, {&A2, b[2]}, {&identity, b[0]}});

  return solve_pade(U, V);
}

template <class Matrix> Matrix pade7(Matrix const& A)
{
  using Scalar = tensor_element_t<Matrix>;
  std::array<Scalar, 8> const b{exact_integer<Scalar>(17297280), exact_integer<Scalar>(8648640),
                                exact_integer<Scalar>(1995840),  exact_integer<Scalar>(277200),
                                exact_integer<Scalar>(25200),    exact_integer<Scalar>(1512),
                                exact_integer<Scalar>(56),       exact_integer<Scalar>(1)};
  Matrix const identity = make_identity(A);
  Matrix const A2 = multiply(A, A);
  Matrix const A4 = multiply(A2, A2);
  Matrix const A6 = multiply(A4, A2);

  Matrix const tmp = linear_combination(A, {{&A6, b[7]}, {&A4, b[5]}, {&A2, b[3]}, {&identity, b[1]}});
  Matrix const U = multiply(A, tmp);

  Matrix const V = linear_combination(A, {{&A6, b[6]}, {&A4, b[4]}, {&A2, b[2]}, {&identity, b[0]}});

  return solve_pade(U, V);
}

template <class Matrix> Matrix pade9(Matrix const& A)
{
  using Scalar = tensor_element_t<Matrix>;
  std::array<Scalar, 10> const b{exact_integer<Scalar>(17643225600LL),
                                 exact_integer<Scalar>(8821612800LL),
                                 exact_integer<Scalar>(2075673600),
                                 exact_integer<Scalar>(302702400),
                                 exact_integer<Scalar>(30270240),
                                 exact_integer<Scalar>(2162160),
                                 exact_integer<Scalar>(110880),
                                 exact_integer<Scalar>(3960),
                                 exact_integer<Scalar>(90),
                                 exact_integer<Scalar>(1)};
  Matrix const identity = make_identity(A);
  Matrix const A2 = multiply(A, A);
  Matrix const A4 = multiply(A2, A2);
  Matrix const A6 = multiply(A4, A2);
  Matrix const A8 = multiply(A6, A2);

  Matrix const tmp = linear_combination(A, {{&A8, b[9]}, {&A6, b[7]}, {&A4, b[5]}, {&A2, b[3]}, {&identity, b[1]}});
  Matrix const U = multiply(A, tmp);

  Matrix const V = linear_combination(A, {{&A8, b[8]}, {&A6, b[6]}, {&A4, b[4]}, {&A2, b[2]}, {&identity, b[0]}});

  return solve_pade(U, V);
}

template <class Matrix> Matrix pade13(Matrix const& A, Matrix const& A2, Matrix const& A4, Matrix const& A6)
{
  using Scalar = tensor_element_t<Matrix>;
  std::array<Scalar, 14> const b{exact_integer<Scalar>(64764752532480000LL),
                                 exact_integer<Scalar>(32382376266240000LL),
                                 exact_integer<Scalar>(7771770303897600LL),
                                 exact_integer<Scalar>(1187353796428800LL),
                                 exact_integer<Scalar>(129060195264000LL),
                                 exact_integer<Scalar>(10559470521600LL),
                                 exact_integer<Scalar>(670442572800LL),
                                 exact_integer<Scalar>(33522128640LL),
                                 exact_integer<Scalar>(1323241920),
                                 exact_integer<Scalar>(40840800),
                                 exact_integer<Scalar>(960960),
                                 exact_integer<Scalar>(16380),
                                 exact_integer<Scalar>(182),
                                 exact_integer<Scalar>(1)};

  Matrix const identity = make_identity(A);

  Matrix const first = linear_combination(A, {{&A6, b[13]}, {&A4, b[11]}, {&A2, b[9]}});
  Matrix tmp = multiply(A6, first);
  Matrix const second = linear_combination(A, {{&A6, b[7]}, {&A4, b[5]}, {&A2, b[3]}, {&identity, b[1]}});
  tmp = add(tmp, second);
  Matrix const U = multiply(A, tmp);

  Matrix const third = linear_combination(A, {{&A6, b[12]}, {&A4, b[10]}, {&A2, b[8]}});
  Matrix V = multiply(A6, third);
  Matrix const fourth = linear_combination(A, {{&A6, b[6]}, {&A4, b[4]}, {&A2, b[2]}, {&identity, b[0]}});
  V = add(V, fourth);

  return solve_pade(U, V, true);
}

template <class Matrix> int compute_scaling_exponent(Matrix const& A4, Matrix const& A6, MatrixNorm norm)
{
  using Real = make_real_t<tensor_element_t<Matrix>>;

  Real const norm4 = matrix_norm_host(A4, norm);
  Real const norm6 = matrix_norm_host(A6, norm);
  if (!uni20::isfinite(norm4) || !uni20::isfinite(norm6))
  {
    throw std::overflow_error("matrix powers overflowed while computing matrix_exponential scaling");
  }

  Real const d4 = uni20::math::pow(norm4, Real{0.25});
  Real const d6 = uni20::math::pow(norm6, Real{1} / Real{6});
  Real const eta = std::max(d4, d6);
  if (eta == Real{})
  {
    return 0;
  }

  Real const ratio = eta / theta_bounds<Real>().back();
  if (ratio <= Real{1})
  {
    return 0;
  }

  Real const exponent = uni20::math::log2(ratio);
  if (exponent <= Real{})
  {
    return 0;
  }
  return static_cast<int>(uni20::math::ceil(exponent));
}

// For lower triangular A, exp(A) = exp(A^T)^T lets the Padé solve work
// on an upper triangular denominator without row swaps.
template <class Matrix> bool transpose_if_lower_triangular(Matrix& A)
{
  using S = tensor_element_t<Matrix>;
  auto scratch = workspace(A);
  copy(scratch, A);
  set_matrix(scratch, S{}, S{}, MatrixRegion::Lower);
  if (matrix_norm_host(scratch, MatrixNorm::MaxAbs) != make_real_t<S>{}) return false;

  copy(scratch, permute<1, 0>(A));
  A = std::move(scratch);
  return true;
}

// Bound the sixth power before forming it, even when the one-norm itself overflows.
template <class Matrix, class Log2MaxEntry> Matrix exponential(Matrix A, Log2MaxEntry log2_max_entry)
{
  using Real = make_real_t<tensor_element_t<Matrix>>;
  Real const normA = matrix_norm_host(A, MatrixNorm::One);
  if (normA == Real{}) return make_identity(A);
  constexpr auto theta = theta_bounds<Real>();
  if (normA <= theta[0]) return pade3(A);
  if (normA <= theta[1]) return pade5(A);
  if (normA <= theta[2]) return pade7(A);
  if (normA <= theta[3]) return pade9(A);

  Real const dimension = static_cast<Real>(A.extent(0));
  Real const safe_power_log2 = Real{-1} + math::log2(numeric_limits<Real>::max()) / Real{6} - math::log2(dimension);
  int prescaling = 0;
  // The one-norm bounds every entry. On ordinary inputs it already proves powers fit.
  if (!uni20::isfinite(normA) || math::log2(normA) > safe_power_log2)
  {
    Real const excess = log2_max_entry(A) - safe_power_log2;
    if (excess > Real{}) prescaling = static_cast<int>(math::ceil(excess));
  }
  bool const transposed = transpose_if_lower_triangular(A);
  if (prescaling) transform_inplace(A, linalg::scale{math::ldexp(Real{1}, -prescaling)});

  auto A2 = multiply(A, A);
  auto A4 = multiply(A2, A2);
  auto A6 = multiply(A4, A2);
  // The infinity-norm of each transposed power equals the one-norm of the original power.
  int const additional = compute_scaling_exponent(A4, A6, transposed ? MatrixNorm::Infinity : MatrixNorm::One);
  if (additional)
  {
    auto rescale = [&](auto& power, int degree) {
      transform_inplace(power, linalg::scale{math::ldexp(Real{1}, -additional * degree)});
    };
    rescale(A, 1);
    rescale(A2, 2);
    rescale(A4, 4);
    rescale(A6, 6);
  }
  auto result = pade13(A, A2, A4, A6);
  // The scaled input is dead after Padé evaluation. Reuse its allocation for squaring.
  using S = tensor_element_t<Matrix>;
  for (int k = 0; k < prescaling + additional; ++k)
  {
    linalg::gemm(A, S{1}, result, result, S{0});
    std::swap(A, result);
  }
  if (transposed)
  {
    copy(A, permute<1, 0>(result));
    return A;
  }
  return result;
}
} // namespace uni20::linalg::detail::expm
