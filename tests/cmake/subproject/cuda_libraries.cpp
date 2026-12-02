// Check the vendor link requirements separately from the host application's Uni20 includes.
#include <uni20/config.hpp>

#include <cuda_runtime_api.h>
#if UNI20_BACKEND_CUBLAS
#include <cublas_v2.h>
#endif
#if UNI20_BACKEND_CUSOLVER
#include <cusolver_common.h>
#endif

int main()
{
  if (!cudaGetErrorString(cudaSuccess)) return 1;
#if UNI20_BACKEND_CUBLAS
  int blas_major = 0;
  if (cublasGetProperty(MAJOR_VERSION, &blas_major) != CUBLAS_STATUS_SUCCESS || blas_major <= 0) return 1;
#endif
#if UNI20_BACKEND_CUSOLVER
  int solver_major = 0;
  if (cusolverGetProperty(MAJOR_VERSION, &solver_major) != CUSOLVER_STATUS_SUCCESS || solver_major <= 0) return 1;
#endif
  return 0;
}
