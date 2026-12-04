#include "elementwise_arithmetic.hpp"
#include "elementwise_kernel.cuh"

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
template <class S> struct ComplexInput
{
    S const* data;
    bool conjugated;
    __device__ auto load(std::size_t offset) const
    {
      auto value = cuda::CudaPointerAccessor<S const>{}.access(data, offset);
      return conjugated ? cuda::CudaConjugate{}(value) : value;
    }
};

template <class F> auto device_function(F op) { return op; }
template <class T> auto device_function(scale<T> op) { return scale{to_cuda_execution_value(op.factor)}; }
template <class T> auto device_function(add_scaled<T> op) { return add_scaled{to_cuda_execution_value(op.factor)}; }
template <class T> auto device_function(axpby<T> op)
{
  return axpby{to_cuda_execution_value(op.alpha), to_cuda_execution_value(op.beta)};
}
} // namespace

template <bool ReadsOutput, class S, std::size_t N, class F, class Plan>
void enqueue_conjugating_transform(S* output, std::array<S const*, N> const& inputs,
                                   std::array<bool, N> const& conjugated, F function, Plan const& plan,
                                   cudaStream_t stream, int device)
{
  [&]<std::size_t... K>(std::index_sequence<K...>) {
    launch_elementwise_kernel<ReadsOutput>(
        plan, device_function(function), ElementwiseOperand{output, cuda::CudaPointerAccessor<S>{}}, stream, device,
        "launch CUDA conjugating arithmetic", ComplexInput<S>{inputs[K], conjugated[K]}...);
  }(std::make_index_sequence<N>{});
}

#define UNI20_CONJUGATING_OP(READS, S, N, F, WIDTH)                                                                    \
  template void enqueue_conjugating_transform<READS>(                                                                  \
      S*, std::array<S const*, N> const&, std::array<bool, N> const&, F,                                               \
      StridedElementwisePlan##WIDTH<1 + N, elementwise_arithmetic_maximum_rank> const&, cudaStream_t, int)
#define UNI20_CONJUGATING_WIDTHS(READS, S, N, F)                                                                       \
  UNI20_CONJUGATING_OP(READS, S, N, F, 32);                                                                            \
  UNI20_CONJUGATING_OP(READS, S, N, F, 64)
#define UNI20_CONJUGATING_SCALARS(READS, N, F)                                                                         \
  UNI20_CONJUGATING_WIDTHS(READS, cfloat, N, F);                                                                       \
  UNI20_CONJUGATING_WIDTHS(READS, cdouble, N, F)
UNI20_CONJUGATING_SCALARS(false, 1, negate);
UNI20_CONJUGATING_SCALARS(false, 1, square);
UNI20_CONJUGATING_SCALARS(false, 1, reciprocal);
UNI20_CONJUGATING_SCALARS(false, 2, add);
UNI20_CONJUGATING_SCALARS(false, 2, subtract);
UNI20_CONJUGATING_SCALARS(false, 2, multiply);
UNI20_CONJUGATING_SCALARS(false, 2, divide);
UNI20_CONJUGATING_SCALARS(false, 3, multiply_add);
UNI20_CONJUGATING_SCALARS(true, 1, add);
UNI20_CONJUGATING_SCALARS(true, 1, subtract);
UNI20_CONJUGATING_SCALARS(true, 1, multiply);
UNI20_CONJUGATING_SCALARS(true, 1, divide);
UNI20_CONJUGATING_WIDTHS(false, cfloat, 1, scale<float>);
UNI20_CONJUGATING_WIDTHS(false, cfloat, 1, scale<cfloat>);
UNI20_CONJUGATING_WIDTHS(false, cdouble, 1, scale<double>);
UNI20_CONJUGATING_WIDTHS(false, cdouble, 1, scale<cdouble>);
UNI20_CONJUGATING_WIDTHS(true, cfloat, 1, add_scaled<float>);
UNI20_CONJUGATING_WIDTHS(true, cfloat, 1, add_scaled<cfloat>);
UNI20_CONJUGATING_WIDTHS(true, cdouble, 1, add_scaled<double>);
UNI20_CONJUGATING_WIDTHS(true, cdouble, 1, add_scaled<cdouble>);
UNI20_CONJUGATING_WIDTHS(true, cfloat, 1, axpby<float>);
UNI20_CONJUGATING_WIDTHS(true, cfloat, 1, axpby<cfloat>);
UNI20_CONJUGATING_WIDTHS(true, cdouble, 1, axpby<double>);
UNI20_CONJUGATING_WIDTHS(true, cdouble, 1, axpby<cdouble>);
#undef UNI20_CONJUGATING_SCALARS
#undef UNI20_CONJUGATING_WIDTHS
#undef UNI20_CONJUGATING_OP
} // namespace uni20::linalg::detail::cuda_reference
