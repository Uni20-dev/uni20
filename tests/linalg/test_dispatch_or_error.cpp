#include <uni20/common/trace.hpp>
#include <uni20/core/types.hpp>
#include <uni20/linalg/dispatch_error.hpp>
#include <uni20/linalg/ops/svd.hpp>
#include <uni20/linalg/precision.hpp>
#include <uni20/tensor/tensor.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <concepts>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

namespace
{
using matrix_type = uni20::DenseMatrix<double>;
using vector_type = uni20::Tensor<double, 1>;

struct DecliningBackend
{
    static constexpr std::string_view name = "declining_svd";
};

template <class Operation>
concept DecliningSvdOperation = std::same_as<std::remove_cvref_t<Operation>, uni20::linalg::svd_op>;

template <DecliningSvdOperation Operation, class... Args>
consteval auto kernel_accepts_types(DecliningBackend const&, Operation const&, Args&...)
{
  return uni20::linalg::kernel_types_maybe;
}

template <class Operation, class... Args>
uni20::linalg::KernelAttempt try_kernel(DecliningBackend, Operation const&, Args&&...)
{
  return uni20::linalg::KernelAttempt::unsupported_layout;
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

matrix_type make_matrix()
{
  matrix_type matrix(3, 2);
  matrix[0, 0] = 3.0;
  matrix[0, 1] = 1.0;
  matrix[1, 0] = -2.0;
  matrix[1, 1] = 4.0;
  matrix[2, 0] = 0.5;
  matrix[2, 1] = -1.0;
  return matrix;
}

// The outputs and descriptors of one `svd_op` call, built as `detail::dispatch_svd` builds them.
struct SvdArguments
{
    matrix_type matrix = make_matrix();
    vector_type singular_values;
    matrix_type left;
    matrix_type right_adjoint;
    uni20::linalg::svd_op operation =
        uni20::linalg::detail::prepare_svd(singular_values, left, right_adjoint, matrix, {});
    uni20::Precision precision = precision_of(matrix);

    template <class Dispatch> auto apply(Dispatch&& dispatch)
    {
      auto value_descriptor = uni20::mdspec_of(singular_values);
      auto left_descriptor = uni20::mdspec_of(left);
      auto right_descriptor = uni20::mdspec_of(right_adjoint);
      auto matrix_descriptor = uni20::mdspec_of(matrix);
      return dispatch(operation, precision, value_descriptor, left_descriptor, right_descriptor, matrix_descriptor);
    }
};

template <class Selector> std::optional<uni20::linalg::KernelDispatchError> svd_or_error(Selector const& selector)
{
  SvdArguments arguments;
  return arguments.apply([&](auto const& operation, uni20::Precision p, auto&... descriptors) {
    return uni20::linalg::detail::dispatch_at_precision_or_error<double>(selector, operation, p, descriptors...);
  });
}
} // namespace

TEST(DispatchOrError, ReturnsNoValueWhenABackendRuns)
{
  SvdArguments arguments;
  auto const error = arguments.apply([](auto const& operation, uni20::Precision p, auto&... descriptors) {
    return uni20::linalg::detail::dispatch_at_precision_or_error<double>(uni20::linalg::LapackBackend{}, operation, p,
                                                                         descriptors...);
  });
  EXPECT_FALSE(error.has_value());

  auto const expected = uni20::linalg::svd(make_matrix());
  ASSERT_EQ(arguments.singular_values.extent(0), 2);
  for (uni20::index_type index = 0; index < 2; ++index)
  {
    double const value = expected.singular_values[index];
    EXPECT_NEAR(arguments.singular_values[index], value, 1.0e-14 * std::abs(value));
  }
}

TEST(DispatchOrError, ReturnsTheDeclinedWalkWithoutRaising)
{
  auto const error = svd_or_error(DecliningBackend{});
  ASSERT_TRUE(error.has_value());
  EXPECT_EQ(error->failure(), uni20::linalg::KernelDispatchFailure::all_candidates_declined);
  EXPECT_EQ(error->operation(), "svd");
  EXPECT_FALSE(error->backend_attempts().empty());
}

TEST(DispatchOrError, RaisingFormRaisesTheSameError)
{
  auto const returned = svd_or_error(DecliningBackend{});
  ASSERT_TRUE(returned.has_value());

  ErrorModeGuard const guard;
  SvdArguments arguments;
  try
  {
    arguments.apply([](auto const& operation, uni20::Precision p, auto&... descriptors) {
      uni20::linalg::detail::dispatch_at_precision<double>(DecliningBackend{}, operation, p, descriptors...);
    });
    FAIL() << "expected KernelDispatchError";
  }
  catch (uni20::linalg::KernelDispatchError const& error)
  {
    EXPECT_STREQ(error.what(), returned->what());
    EXPECT_EQ(error.operation(), returned->operation());
    EXPECT_EQ(error.failure(), returned->failure());
    EXPECT_EQ(error.backend_attempts().size(), returned->backend_attempts().size());
  }
}
