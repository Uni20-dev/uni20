#pragma once

#include <uni20/backend/cuda/cuda_error.hpp>

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

namespace uni20::test
{

// Resolve the CUDA 12.0 driver ABI through cudart so test discovery also works without a driver.
template <class Function> [[nodiscard]] Function cuda_driver_entry_point(char const* symbol)
{
  void* function = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
  uni20::cuda::check(cudaGetDriverEntryPointByVersion(symbol, &function, 12000, cudaEnableDefault, &status), symbol);
#else
  uni20::cuda::check(cudaGetDriverEntryPoint(symbol, &function, cudaEnableDefault, &status), symbol);
#endif
  if (status != cudaDriverEntryPointSuccess || function == nullptr)
  {
    throw std::runtime_error(std::string("CUDA driver entry point unavailable: ") + symbol);
  }
  return reinterpret_cast<Function>(function);
}

} // namespace uni20::test
