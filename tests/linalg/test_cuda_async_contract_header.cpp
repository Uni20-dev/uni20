// Keep this as the first include to exercise standalone CUDA task registration.
#include <uni20/linalg/async/contract.hpp>

#include "cuda_async_header_test.hpp"

namespace uni20::test
{
TEST_F(CudaAsyncHeader, ContractSuspendsUntilStreamIsAvailable)
{
  using Vector = CudaTensor<float, 1>;
  using Scalar = ScalarTensor<float, CudaStorage>;
  using Out = decltype(mdspec_of(std::declval<Scalar&>()));
  static_assert(
      linalg::detail::backend_has_kernel_task_factory<linalg::CudaReferenceBackend, linalg::contract_op<1, 1, 1>, Out,
                                                      float, tensor_mdspec_t<Vector>, tensor_mdspec_t<Vector>,
                                                      float>());

  auto runtime = cuda::initialize({.device_ordinals = {0}, .streams_per_device = 1});
  Tensor<float, 1> values(2);
  values[0] = 3.f;
  values[1] = 4.f;
  async::Async<Vector> input = to_device(values, 0);
  async::Async<Scalar> output = Scalar(uninitialized);
  auto axes = linalg::make_contraction_axes<1, 1>(std::array<std::pair<std::size_t, std::size_t>, 1>{{{0, 0}}});
  auto result = run_with_held_stream(
      output, [&] { linalg::contract(linalg::CudaReferenceBackend{}, output, 1.f, input, input, axes, 0.f); });
  EXPECT_EQ(result[], 25.f);
}
} // namespace uni20::test
