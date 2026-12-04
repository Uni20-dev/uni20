// Keep this as the first include to exercise standalone CUDA task registration.
#include <uni20/linalg/async/matrix_set.hpp>

#include "cuda_async_header_test.hpp"

namespace uni20::test
{
TEST_F(CudaAsyncHeader, MatrixSetSuspendsUntilStreamIsAvailable)
{
  using Matrix = CudaMatrix<float>;
  using Out = decltype(mdspec_of(std::declval<Matrix&>()));
  static_assert(linalg::detail::backend_has_kernel_task_factory<linalg::CudaReferenceBackend, linalg::matrix_set_op,
                                                                Out, float, float>());

  auto runtime = cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  async::Async<Matrix> matrix = Matrix(2, 2);
  auto result = run_with_held_stream(matrix, [&] { linalg::set_matrix(matrix, 2.f, -1.f); });
  EXPECT_EQ((result[0, 0]), 2.f);
  EXPECT_EQ((result[0, 1]), -1.f);
}
} // namespace uni20::test
