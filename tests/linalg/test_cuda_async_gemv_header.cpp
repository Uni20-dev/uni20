// Keep this as the first include to exercise standalone CUDA task registration.
#include <uni20/linalg/async/gemv.hpp>

#include "cuda_async_header_test.hpp"

namespace uni20::test
{
TEST_F(CudaAsyncHeader, GemvSuspendsUntilStreamIsAvailable)
{
  using Vector = CudaTensor<float, 1>;
  using Matrix = CudaMatrix<float>;
  using Out = decltype(mdspec_of(std::declval<Vector&>()));
  static_assert(
      linalg::detail::backend_has_kernel_task_factory<linalg::CudaReferenceBackend, linalg::gemv_op, Out, float,
                                                      tensor_mdspec_t<Matrix>, tensor_mdspec_t<Vector>, float>());

  auto runtime = cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  DenseMatrix<float> matrix(1, 2);
  matrix[0, 0] = 2.f;
  matrix[0, 1] = 3.f;
  Tensor<float, 1> input(2);
  input[0] = 4.f;
  input[1] = -1.f;
  async::Async<Matrix> a = to_device(matrix, 0);
  async::Async<Vector> x = to_device(input, 0), y = Vector(1);
  auto result = run_with_held_stream(y, [&] { linalg::gemv(linalg::CudaReferenceBackend{}, y, 1.f, a, x, 0.f); });
  EXPECT_EQ(result[0], 5.f);
}
} // namespace uni20::test
