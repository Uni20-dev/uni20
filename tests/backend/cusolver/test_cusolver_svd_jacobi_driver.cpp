#include <uni20/async/debug_scheduler.hpp>
#include <uni20/linalg/async/svd.hpp>
#include <uni20/linalg/backends/cusolver/jacobi.hpp>
#include <uni20/linalg/backends/cusolver/svd.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/ops/truncated_svd.hpp>
#include <uni20/linalg/svd_errors.hpp>
#include <uni20/storage/cuda_storage.hpp>
#include <uni20/tensor/copy.hpp>
#include <uni20/tensor/tensor.hpp>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>

namespace
{
using namespace uni20;
using linalg::SvdDriver;
using linalg::SvdVectorExtent;

constexpr auto j = SvdDriver::Jacobi;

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

class CusolverSvdJacobiDriver : public testing::Test {
  protected:
    void SetUp() override
    {
      int devices = 0;
      if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
    }

    // A refused or failed decomposition fails its test instead of aborting the executable.
    ErrorModeGuard const throwing_;
};

template <class Scalar> Scalar full_rank_element(index_type n)
{
  auto part = [](index_type k) { return static_cast<double>((k * 7919 + 13) % 104729) / 104729.0 - 0.5; };
  using Real = make_real_t<Scalar>;
  if constexpr (Complex<Scalar>)
    return Scalar(static_cast<Real>(part(n)), static_cast<Real>(part(n + 1000)));
  else
    return static_cast<Real>(part(n));
}

// The index formula alone has rank three at real 6 x 4, 4 x 6 and 5 x 5. With the unit diagonal the matrices of these
// three shapes, the ones compared against the default driver, are well conditioned with distinct singular values.
template <class Scalar> DenseMatrix<Scalar> full_rank_matrix(index_type rows, index_type cols)
{
  DenseMatrix<Scalar> result(rows, cols);
  for (index_type col = 0; col < cols; ++col)
    for (index_type row = 0; row < rows; ++row)
      result[row, col] = full_rank_element<Scalar>(row + rows * col) + Scalar(row == col ? 1 : 0);
  return result;
}

// Largest deviation of the columns of `u` from orthonormality.
template <class Matrix> double column_orthonormality_error(Matrix const& u)
{
  double error = 0;
  for (index_type a = 0; a < u.extent(1); ++a)
    for (index_type b = 0; b < u.extent(1); ++b)
    {
      tensor_element_t<Matrix> sum{};
      for (index_type row = 0; row < u.extent(0); ++row)
        sum += uni20::conj(u[row, a]) * u[row, b];
      error = std::max(error, static_cast<double>(std::abs(sum - tensor_element_t<Matrix>(a == b ? 1 : 0))));
    }
  return error;
}

// Largest deviation of the rows of `vh` from orthonormality.
template <class Matrix> double row_orthonormality_error(Matrix const& vh)
{
  double error = 0;
  for (index_type a = 0; a < vh.extent(0); ++a)
    for (index_type b = 0; b < vh.extent(0); ++b)
    {
      tensor_element_t<Matrix> sum{};
      for (index_type col = 0; col < vh.extent(1); ++col)
        sum += vh[a, col] * uni20::conj(vh[b, col]);
      error = std::max(error, static_cast<double>(std::abs(sum - tensor_element_t<Matrix>(a == b ? 1 : 0))));
    }
  return error;
}

template <class Matrix, class U, class S, class Vh>
double relative_reconstruction_error(Matrix const& input, U const& u, S const& s, Vh const& vh)
{
  double error = 0, norm = 0;
  for (index_type row = 0; row < input.extent(0); ++row)
    for (index_type col = 0; col < input.extent(1); ++col)
    {
      tensor_element_t<Matrix> sum{};
      for (index_type k = 0; k < s.extent(0); ++k)
        sum += u[row, k] * s[k] * vh[k, col];
      error += std::pow(static_cast<double>(std::abs(sum - input[row, col])), 2);
      norm += std::pow(static_cast<double>(std::abs(input[row, col])), 2);
    }
  return std::sqrt(error / norm);
}

template <class Values> void expect_same_values(Values const& actual, Values const& expected, double tolerance)
{
  ASSERT_EQ(actual.extent(0), expected.extent(0));
  for (index_type k = 0; k < expected.extent(0); ++k)
    EXPECT_NEAR(actual[k], expected[k], tolerance * expected[k]) << "singular value " << k;
}

// The spectra are not degenerate, so each singular vector agrees up to a phase. The overlap of every column pair
// also fixes the column space.
template <class Matrix> void expect_same_columns(Matrix const& actual, Matrix const& expected, double tolerance)
{
  ASSERT_EQ(actual.extent(0), expected.extent(0));
  ASSERT_EQ(actual.extent(1), expected.extent(1));
  for (index_type a = 0; a < expected.extent(1); ++a)
    for (index_type b = 0; b < expected.extent(1); ++b)
    {
      tensor_element_t<Matrix> overlap{};
      for (index_type row = 0; row < expected.extent(0); ++row)
        overlap += uni20::conj(expected[row, a]) * actual[row, b];
      EXPECT_NEAR(std::abs(overlap), a == b ? 1.0 : 0.0, tolerance) << "columns " << a << ", " << b;
    }
}

template <class Matrix> void expect_same_rows(Matrix const& actual, Matrix const& expected, double tolerance)
{
  ASSERT_EQ(actual.extent(0), expected.extent(0));
  ASSERT_EQ(actual.extent(1), expected.extent(1));
  for (index_type a = 0; a < expected.extent(0); ++a)
    for (index_type b = 0; b < expected.extent(0); ++b)
    {
      tensor_element_t<Matrix> overlap{};
      for (index_type col = 0; col < expected.extent(1); ++col)
        overlap += actual[b, col] * uni20::conj(expected[a, col]);
      EXPECT_NEAR(std::abs(overlap), a == b ? 1.0 : 0.0, tolerance) << "rows " << a << ", " << b;
    }
}

template <class Tensor> int device_of(Tensor const& tensor) { return tensor.storage().device().ordinal(); }

template <class Scalar>
void expect_matches_default(uni20::cuda::DeviceResources& resources, index_type rows, index_type cols)
{
  SCOPED_TRACE(testing::Message() << rows << " x " << cols << (Complex<Scalar> ? " complex" : " real"));
  auto const input = full_rank_matrix<Scalar>(rows, cols);
  auto const matrix = to_device(input, resources);
  int const device = device_of(matrix);

  auto const reference = linalg::svd(matrix);
  auto const factors = linalg::svd(matrix, {.driver = j});
  EXPECT_EQ(device_of(factors.left_singular_vectors), device);
  EXPECT_EQ(device_of(factors.singular_values), device);
  EXPECT_EQ(device_of(factors.right_singular_vectors_adjoint), device);
  auto const u = to_host(factors.left_singular_vectors);
  auto const s = to_host(factors.singular_values);
  auto const vh = to_host(factors.right_singular_vectors_adjoint);
  expect_same_values(s, to_host(reference.singular_values), 1e-12);
  EXPECT_LE(relative_reconstruction_error(input, u, s, vh), 1e-12);
  EXPECT_LE(column_orthonormality_error(u), 1e-12);
  EXPECT_LE(row_orthonormality_error(vh), 1e-12);

  auto const cut_reference = linalg::truncated_svd(matrix, {.maximum_retained_extent = 2});
  auto const cut = linalg::truncated_svd(matrix, {.maximum_retained_extent = 2}, {.driver = j});
  EXPECT_EQ(cut.truncation.retained_rank, 2u);
  EXPECT_EQ(cut.singular_values.extent(0), 2);
  EXPECT_NEAR(cut.truncation.discarded_weight, cut_reference.truncation.discarded_weight, 1e-12);
  EXPECT_EQ(device_of(cut.left_singular_vectors), device);
  EXPECT_EQ(device_of(cut.singular_values), device);
  EXPECT_EQ(device_of(cut.right_singular_vectors_adjoint), device);

  auto const left_reference = linalg::svd_left(matrix);
  auto const left = linalg::svd_left(matrix, SvdVectorExtent::Reduced, j);
  EXPECT_EQ(device_of(left.left_singular_vectors), device);
  EXPECT_EQ(device_of(left.singular_values), device);
  expect_same_values(to_host(left.singular_values), to_host(left_reference.singular_values), 1e-12);
  expect_same_columns(to_host(left.left_singular_vectors), to_host(left_reference.left_singular_vectors), 1e-10);

  auto const right_reference = linalg::svd_right(matrix);
  auto const right = linalg::svd_right(matrix, SvdVectorExtent::Reduced, j);
  EXPECT_EQ(device_of(right.singular_values), device);
  EXPECT_EQ(device_of(right.right_singular_vectors_adjoint), device);
  expect_same_values(to_host(right.singular_values), to_host(right_reference.singular_values), 1e-12);
  expect_same_rows(to_host(right.right_singular_vectors_adjoint),
                   to_host(right_reference.right_singular_vectors_adjoint), 1e-10);

  auto const preserved = to_host(matrix);
  for (index_type row = 0; row < rows; ++row)
    for (index_type col = 0; col < cols; ++col)
      EXPECT_EQ((preserved[row, col]), (input[row, col]));
}

TEST_F(CusolverSvdJacobiDriver, MatchesDefault)
{
  // One stream: the kernel may not hold a lease while the solver acquires its own.
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  for (auto [rows, cols] : {std::pair{6, 4}, std::pair{4, 6}, std::pair{5, 5}})
  {
    expect_matches_default<double>(resources, rows, cols);
    expect_matches_default<uni20::complex<double>>(resources, rows, cols);
  }
}

TEST_F(CusolverSvdJacobiDriver, GroupedCutMatchesDefault)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);

  using Scalar = uni20::complex<double>;
  Tensor<Scalar, 4> input(2, 3, 2, 3);
  index_type n = 0;
  for (index_type d = 0; d < 3; ++d)
    for (index_type c = 0; c < 2; ++c)
      for (index_type b = 0; b < 3; ++b)
        for (index_type a = 0; a < 2; ++a)
          input[a, b, c, d] = full_rank_element<Scalar>(n++);
  auto const tensor = to_device(input, resources);

  auto const reference = linalg::svd(tensor, std::array{0, 2}, std::array{1, 3});
  auto const factors = linalg::svd(tensor, std::array{0, 2}, std::array{1, 3}, {.driver = j});
  EXPECT_EQ(device_of(factors.left_singular_vectors), 0);
  EXPECT_EQ(device_of(factors.singular_values), 0);
  EXPECT_EQ(device_of(factors.right_singular_vectors_adjoint), 0);
  auto const u = to_host(factors.left_singular_vectors);
  auto const s = to_host(factors.singular_values);
  auto const vh = to_host(factors.right_singular_vectors_adjoint);
  expect_same_values(s, to_host(reference.singular_values), 1e-12);

  double error = 0, norm = 0;
  for (index_type a = 0; a < 2; ++a)
    for (index_type b = 0; b < 3; ++b)
      for (index_type c = 0; c < 2; ++c)
        for (index_type d = 0; d < 3; ++d)
        {
          Scalar sum{};
          for (index_type k = 0; k < s.extent(0); ++k)
            sum += u[a, c, k] * s[k] * vh[k, b, d];
          error += std::norm(sum - input[a, b, c, d]);
          norm += std::norm(input[a, b, c, d]);
        }
  EXPECT_LE(std::sqrt(error / norm), 1e-12);
}

TEST_F(CusolverSvdJacobiDriver, RefusesFullOnTheLongSide)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  auto const m64 = to_device(full_rank_matrix<double>(6, 4), resources);
  auto const m46 = to_device(full_rank_matrix<double>(4, 6), resources);
  auto const full = SvdVectorExtent::Full;

  auto expect_refusal = [](char const* name, auto const& call) {
    SCOPED_TRACE(name);
    try
    {
      call();
      FAIL() << "a factor larger than the economy size was computed";
    }
    catch (linalg::SvdDriverDispatchError const& error)
    {
      EXPECT_EQ(error.driver(), j);
      EXPECT_NE(std::string(error.what()).find("Jacobi"), std::string::npos) << error.what();
    }
  };
  expect_refusal("svd 6 x 4", [&] { (void)linalg::svd(m64, {.left = full, .driver = j}); });
  expect_refusal("svd 4 x 6", [&] { (void)linalg::svd(m46, {.right = full, .driver = j}); });
  expect_refusal("svd_left 6 x 4", [&] { (void)linalg::svd_left(m64, full, j); });
  expect_refusal("svd_right 4 x 6", [&] { (void)linalg::svd_right(m46, full, j); });
}

TEST_F(CusolverSvdJacobiDriver, RunsFullOfTheEconomySize)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  using Scalar = uni20::complex<double>;
  auto const h64 = full_rank_matrix<Scalar>(6, 4), h46 = full_rank_matrix<Scalar>(4, 6);
  auto const h55 = full_rank_matrix<Scalar>(5, 5);
  auto const m64 = to_device(h64, resources), m46 = to_device(h46, resources), m55 = to_device(h55, resources);
  auto const full = SvdVectorExtent::Full;

  auto expect_left = [&](auto const& matrix) {
    auto const reference = linalg::svd_left(matrix, full), left = linalg::svd_left(matrix, full, j);
    expect_same_values(to_host(left.singular_values), to_host(reference.singular_values), 1e-12);
    expect_same_columns(to_host(left.left_singular_vectors), to_host(reference.left_singular_vectors), 1e-10);
  };
  auto expect_right = [&](auto const& matrix) {
    auto const reference = linalg::svd_right(matrix, full), right = linalg::svd_right(matrix, full, j);
    expect_same_values(to_host(right.singular_values), to_host(reference.singular_values), 1e-12);
    expect_same_rows(to_host(right.right_singular_vectors_adjoint), to_host(reference.right_singular_vectors_adjoint),
                     1e-10);
  };
  auto expect_both = [&](auto const& input, auto const& matrix, linalg::SvdOptions options) {
    auto const factors = linalg::svd(matrix, options);
    EXPECT_LE(relative_reconstruction_error(input, to_host(factors.left_singular_vectors),
                                            to_host(factors.singular_values),
                                            to_host(factors.right_singular_vectors_adjoint)),
              1e-12);
  };
  expect_left(m46);
  expect_right(m64);
  expect_left(m55);
  expect_right(m55);
  expect_both(h64, m64, {.right = full, .driver = j});
  expect_both(h46, m46, {.left = full, .driver = j});
  expect_both(h55, m55, {.left = full, .right = full, .driver = j});
}

TEST_F(CusolverSvdJacobiDriver, EmptyInputReturnsEmptyFactors)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  CudaMatrix<double> const matrix(runtime.device_resources(0), 0, 3);

  auto const factors = linalg::svd(matrix, {.driver = j});
  EXPECT_EQ(factors.singular_values.extent(0), 0);
  EXPECT_EQ(factors.left_singular_vectors.extent(0), 0);
  EXPECT_EQ(factors.left_singular_vectors.extent(1), 0);
  EXPECT_EQ(factors.right_singular_vectors_adjoint.extent(0), 0);
  EXPECT_EQ(factors.right_singular_vectors_adjoint.extent(1), 3);
  EXPECT_EQ(linalg::svd_left(matrix, SvdVectorExtent::Reduced, j).singular_values.extent(0), 0);
  EXPECT_EQ(linalg::svd_right(matrix, SvdVectorExtent::Reduced, j).singular_values.extent(0), 0);

  // No solver runs, so a Full factor larger than the reduced one is not refused.
  CudaMatrix<double> const tall(runtime.device_resources(0), 3, 0);
  auto const full = SvdVectorExtent::Full;
  auto expect_identity = [](auto const& device_factor) {
    auto const factor = to_host(device_factor);
    ASSERT_EQ(factor.extent(0), 3);
    ASSERT_EQ(factor.extent(1), 3);
    for (index_type row = 0; row < 3; ++row)
      for (index_type col = 0; col < 3; ++col)
        EXPECT_EQ((factor[row, col]), row == col ? 1.0 : 0.0) << row << ", " << col;
  };
  expect_identity(linalg::svd(matrix, {.right = full, .driver = j}).right_singular_vectors_adjoint);
  expect_identity(linalg::svd(tall, {.left = full, .driver = j}).left_singular_vectors);
  expect_identity(linalg::svd_right(matrix, full, j).right_singular_vectors_adjoint);
  expect_identity(linalg::svd_left(tall, full, j).left_singular_vectors);
}

TEST_F(CusolverSvdJacobiDriver, AsyncOneSidedMatchesSynchronous)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  async::DebugScheduler scheduler;
  async::ScopedScheduler scoped(&scheduler);
  auto const reduced = SvdVectorExtent::Reduced;
  using Matrix = CudaMatrix<double>;

  for (auto [rows, cols] : {std::pair{6, 4}, std::pair{4, 6}})
  {
    SCOPED_TRACE(testing::Message() << rows << " x " << cols);
    Matrix matrix(resources, rows, cols);
    copy(matrix, full_rank_matrix<double>(rows, cols));
    auto const left_reference = linalg::svd_left(matrix, reduced, j);
    auto const right_reference = linalg::svd_right(matrix, reduced, j);
    async::Async<Matrix> const input = std::move(matrix);

    auto left = linalg::svd_left(input, reduced, j);
    expect_same_values(to_host(left.singular_values.get_wait(scheduler)), to_host(left_reference.singular_values),
                       1e-12);
    expect_same_columns(to_host(left.left_singular_vectors.get_wait(scheduler)),
                        to_host(left_reference.left_singular_vectors), 1e-10);
    auto right = linalg::svd_right(input, reduced, j);
    expect_same_values(to_host(right.singular_values.get_wait(scheduler)), to_host(right_reference.singular_values),
                       1e-12);
    expect_same_rows(to_host(right.right_singular_vectors_adjoint.get_wait(scheduler)),
                     to_host(right_reference.right_singular_vectors_adjoint), 1e-10);
  }
}

TEST_F(CusolverSvdJacobiDriver, NonConvergenceRaisesWithReport)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  constexpr int n = 32;
  using Factor = CudaMatrix<double, ColumnMajor>;
  Factor work(uninitialized, resources, n, n), left(uninitialized, resources, n, n),
      right(uninitialized, resources, n, n);
  CudaTensor<double, 1> values(uninitialized, resources, n);
  copy(work, full_rank_matrix<double>(n, n));

  namespace backend = linalg::detail::cusolver_backend;
  auto const convergence = backend::execute_gesvdj(n, n, {.tolerance = 1e-14, .maximum_sweeps = 1}, work.storage(),
                                                   values.storage(), left.storage(), right.storage());
  ASSERT_FALSE(convergence.converged);
  try
  {
    backend::require_jacobi_convergence(convergence);
    FAIL() << "a decomposition that did not converge was accepted";
  }
  catch (linalg::JacobiNotConvergedError const& error)
  {
    EXPECT_EQ(error.convergence().sweeps, 1);
    EXPECT_EQ(error.convergence().residual, convergence.residual);
    EXPECT_NE(std::string(error.what()).find("1 sweeps"), std::string::npos) << error.what();
  }
  EXPECT_NO_THROW(backend::require_jacobi_convergence({.converged = true}));
}

// On the cuSOLVER versions tested, a NaN in the matrix makes the solver stop at its sweep limit.
TEST_F(CusolverSvdJacobiDriver, NonConvergenceLeavesDispatchWithOutputsUnchanged)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  auto input = full_rank_matrix<double>(6, 4);
  auto const valid = to_device(input, resources);
  input[1, 1] = std::numeric_limits<double>::quiet_NaN();
  auto matrix = to_device(input, resources);
  auto left = to_device(full_rank_matrix<double>(6, 4), resources);
  auto right = to_device(full_rank_matrix<double>(4, 4), resources);
  Tensor<double, 1> values_before(4);
  std::fill_n(values_before.storage().data(), 4, 23.0);
  auto values = to_device(values_before, resources);
  auto const left_before = to_host(left), right_before = to_host(right);
  auto const allocations = resources.live_allocation_count();

  EXPECT_THROW(linalg::singular_value_decomposition(values, left, right, matrix, {.driver = j}),
               linalg::JacobiNotConvergedError);
  EXPECT_EQ(resources.live_allocation_count(), allocations);
  auto const left_after = to_host(left), right_after = to_host(right);
  auto const values_after = to_host(values);
  for (index_type col = 0; col < 4; ++col)
  {
    EXPECT_EQ(values_after[col], values_before[col]);
    for (index_type row = 0; row < 6; ++row)
      EXPECT_EQ((left_after[row, col]), (left_before[row, col]));
    for (index_type row = 0; row < 4; ++row)
      EXPECT_EQ((right_after[row, col]), (right_before[row, col]));
  }
  EXPECT_THROW((void)linalg::svd_left(matrix, SvdVectorExtent::Reduced, j), linalg::JacobiNotConvergedError);
  // The only stream and the solver handle are usable again.
  EXPECT_NO_THROW((void)linalg::svd(valid, {.driver = j}));
}

// A column-major view with an element offset and a pitch into a flat buffer.
template <class Tensor>
auto pitched_view(Tensor& storage, index_type rows, index_type cols, index_type ld, std::size_t offset)
{
  auto base = storage.mdspec();
  using Base = decltype(base);
  using Extents = dextents<index_type, 2>;
  using Mapping = layout_stride::mapping<Extents>;
  using View = mdspec<typename Base::element_type, Extents, layout_stride, typename Base::accessor_type,
                      typename Base::data_descriptor_type>;
  return View{base.data_descriptor().offset_by(offset), Mapping{Extents{rows, cols}, std::array<index_type, 2>{1, ld}},
              base.accessor()};
}

template <class Scalar> void expect_pitched_operands(uni20::cuda::DeviceResources& resources)
{
  SCOPED_TRACE(testing::Message() << (Complex<Scalar> ? "complex, " : "real, ") << sizeof(Scalar) << " bytes");
  using Real = make_real_t<Scalar>;
  constexpr index_type rows = 4, cols = 3, ld = 6;
  constexpr std::size_t offset = 2;
  double const tolerance = 100.0 * static_cast<double>(std::numeric_limits<Real>::epsilon());
  auto const input = full_rank_matrix<Scalar>(rows, cols);

  // The shorter allocation ends at the last logical element of the 4 x 3 view, without its final padding.
  for (index_type capacity : {index_type(offset) + ld * cols, index_type(offset) + ld * (cols - 1) + rows})
  {
    SCOPED_TRACE(testing::Message() << capacity << " elements");
    Tensor<Scalar, 1> matrix_seed(capacity);
    std::fill_n(matrix_seed.storage().data(), capacity, Scalar(17));
    auto position = [](index_type row, index_type col) { return index_type(offset) + ld * col + row; };
    for (index_type col = 0; col < cols; ++col)
      for (index_type row = 0; row < rows; ++row)
        matrix_seed[position(row, col)] = input[row, col];
    // NaN inside the factor, since an output's previous contents do not enter the result; the sentinel outside it.
    auto factor_seed = [&](index_type factor_rows) {
      Tensor<Scalar, 1> seed(capacity);
      std::fill_n(seed.storage().data(), capacity, Scalar(19));
      for (index_type col = 0; col < cols; ++col)
        for (index_type row = 0; row < factor_rows; ++row)
          seed[position(row, col)] = Scalar(std::numeric_limits<Real>::quiet_NaN());
      return seed;
    };
    auto work = to_device(matrix_seed, resources);
    auto left = to_device(factor_seed(rows), resources), right = to_device(factor_seed(cols), resources);
    auto left_only = to_device(factor_seed(rows), resources), right_only = to_device(factor_seed(cols), resources);
    CudaTensor<Real, 1> values(resources, cols), left_values(resources, cols), right_values(resources, cols);
    auto a = pitched_view(work, rows, cols, ld, offset);
    auto u = pitched_view(left, rows, cols, ld, offset), u_only = pitched_view(left_only, rows, cols, ld, offset);
    auto vh = pitched_view(right, cols, cols, ld, offset), vh_only = pitched_view(right_only, cols, cols, ld, offset);
    auto s = values.mdspec(), s_left = left_values.mdspec(), s_right = right_values.mdspec();
    linalg::CusolverBackend const backend{};
    ASSERT_EQ(try_kernel(backend, linalg::svd_op{.driver = j}, s, u, vh, a), linalg::KernelAttempt::success);
    ASSERT_EQ(try_kernel(backend, linalg::svd_left_op{.driver = j}, s_left, u_only, a), linalg::KernelAttempt::success);
    ASSERT_EQ(try_kernel(backend, linalg::svd_right_op{.driver = j}, s_right, vh_only, a),
              linalg::KernelAttempt::success);

    auto unpack = [&](auto const& device_buffer, index_type factor_rows) {
      auto const flat = to_host(device_buffer);
      DenseMatrix<Scalar> result(factor_rows, cols);
      for (index_type k = 0; k < capacity; ++k)
      {
        index_type const local = k - index_type(offset);
        if (local >= 0 && local / ld < cols && local % ld < factor_rows)
        {
          result[local % ld, local / ld] = flat[k];
        }
        else
        {
          EXPECT_EQ(flat[k], Scalar(19)) << "padding element " << k;
        }
      }
      return result;
    };
    auto const hu = unpack(left, rows), hvh = unpack(right, cols);
    auto const hs = to_host(values);
    EXPECT_LE(relative_reconstruction_error(input, hu, hs, hvh), tolerance);
    EXPECT_LE(column_orthonormality_error(hu), tolerance);
    EXPECT_LE(row_orthonormality_error(hvh), tolerance);
    expect_same_values(to_host(left_values), hs, tolerance);
    expect_same_values(to_host(right_values), hs, tolerance);
    expect_same_columns(unpack(left_only, rows), hu, tolerance);
    expect_same_rows(unpack(right_only, cols), hvh, tolerance);
    auto const matrix_after = to_host(work);
    for (index_type k = 0; k < capacity; ++k)
      EXPECT_EQ(matrix_after[k], matrix_seed[k]) << "matrix element " << k;
  }
}

TEST_F(CusolverSvdJacobiDriver, KernelsHonourOffsetsAndPreservePadding)
{
  auto runtime = uni20::cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  auto& resources = runtime.device_resources(0);
  expect_pitched_operands<float>(resources);
  expect_pitched_operands<double>(resources);
  expect_pitched_operands<uni20::cfloat>(resources);
  expect_pitched_operands<uni20::cdouble>(resources);
}

} // namespace
