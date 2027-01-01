/**
 * \file elementwise_conversion.cu
 * \ingroup linalg
 * \brief CUDA precision conversion through the elementwise copy plan.
 */

#include "elementwise_copy.hpp"
#include "elementwise_kernel.cuh"
#include <uni20/core/scalar_concepts.hpp>

namespace uni20::linalg::detail::cuda_reference
{
namespace
{
template <class To> struct ConvertElement
{
    template <class Value> __device__ auto operator()(Value value) const
    {
      if constexpr (uni20::is_complex_v<To>)
      {
        using R = uni20::make_real_t<To>;
        using C = ::cuda::std::complex<R>;
        if constexpr (requires { value.real(); })
          return C(static_cast<R>(value.real()), static_cast<R>(value.imag()));
        else
          return C(static_cast<R>(value));
      }
      else
        return static_cast<To>(value);
    }
};
} // namespace

template <class To, class From>
void enqueue_elementwise_conversion(To* output, From const* input, LoweredElementwiseCopyPlan const& plan,
                                    ElementwiseCopyTransform transform, cudaStream_t stream, int device)
{
  auto launch = [&](auto accessor) {
    plan.visit([&](auto const& concrete) {
      launch_elementwise_kernel<false>(concrete, ConvertElement<To>{},
                                       ElementwiseOperand{output, uni20::cuda::CudaPointerAccessor<To>{}}, stream,
                                       device, "launch CUDA precision conversion", ElementwiseOperand{input, accessor});
    });
  };
  if constexpr (uni20::is_complex_v<From>)
    if (transform == ElementwiseCopyTransform::conjugate)
      return launch(uni20::cuda::CudaConjugatingPointerAccessor<uni20::make_real_t<From>>{});
  launch(uni20::cuda::CudaPointerAccessor<From const>{});
}

#define UNI20_CONVERSION(To, From)                                                                                     \
  template void enqueue_elementwise_conversion(To*, From const*, LoweredElementwiseCopyPlan const&,                    \
                                               ElementwiseCopyTransform, cudaStream_t, int)
UNI20_CONVERSION(float, float);
UNI20_CONVERSION(float, double);
UNI20_CONVERSION(double, float);
UNI20_CONVERSION(double, double);
UNI20_CONVERSION(cfloat, float);
UNI20_CONVERSION(cfloat, double);
UNI20_CONVERSION(cdouble, float);
UNI20_CONVERSION(cdouble, double);
UNI20_CONVERSION(cfloat, cfloat);
UNI20_CONVERSION(cfloat, cdouble);
UNI20_CONVERSION(cdouble, cfloat);
UNI20_CONVERSION(cdouble, cdouble);
#undef UNI20_CONVERSION
} // namespace uni20::linalg::detail::cuda_reference
