// hotrg_cuda.hpp -- the CUDA runs of the programs on the block engine abelian_hotrg.hpp: whether this build
// and this machine have a device to run on, and the upload of a model's vertex to it.
//
// The engine works on the storage of the tensor it is given, so a program that uploads its vertex runs the whole
// flow, and the rings of two and three tensors, on the device.
#pragma once

#include <uni20/config.hpp>

// The engine takes its contractions from cuTENSOR and cuBLAS and the factorization of the Gram from cuSOLVER.
#if UNI20_BACKEND_CUDA && UNI20_BACKEND_CUBLAS && UNI20_BACKEND_CUSOLVER && UNI20_BACKEND_CUTENSOR
#define UNI20_EXAMPLE_HOTRG_CUDA 1
#else
#define UNI20_EXAMPLE_HOTRG_CUDA 0
#endif

#if UNI20_EXAMPLE_HOTRG_CUDA
#include <uni20/backend/cuda/cuda_error.hpp>
#include <uni20/backend/cuda/runtime.hpp>
#include <uni20/symmetry/block_tensor_transfer.hpp>

#include <utility>
#endif

#include <stdexcept>
#include <string_view>

namespace uni20::examples::hotrg_cuda
{
/// \brief Check the --precision and --cuda-device of a CUDA run, before any output is opened.
/// \throws std::invalid_argument If the engine does not run in this precision on a device, if the build lacks one
///         of the providers, or if the ordinal is not visible.
/// \return False if the machine has no CUDA device; the programs then exit with status 77.
[[nodiscard]] inline bool device_present(std::string_view precision, [[maybe_unused]] int device)
{
  if (precision != "fp32" && precision != "fp64") throw std::invalid_argument("CUDA execution supports fp32 and fp64");
#if UNI20_EXAMPLE_HOTRG_CUDA
  int count = 0;
  auto const status = cudaGetDeviceCount(&count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count))
    return false;
  uni20::cuda::check(status, "cudaGetDeviceCount");
  if (device >= count) throw std::invalid_argument("--cuda-device is not visible");
  return true;
#else
  throw std::invalid_argument("CUDA execution requires CUDA, cuBLAS, cuSOLVER and cuTENSOR in this build");
#endif
}

#if UNI20_EXAMPLE_HOTRG_CUDA
/// \brief The CUDA runtime of one run, on one device, which is the current device while the session lives.
class session {
  public:
    explicit session(int device)
        : runtime_(uni20::cuda::initialize(
              {.device_ordinals = {device}, .default_device = device, .streams_per_device = 4})),
          selected_(device)
    {}

    /// \brief The tensor of a host vertex on the device, with the log prefactor of the vertex.
    /// \param host An abelian_hotrg::scaled_vertex in host storage.
    template <class Vertex> [[nodiscard]] auto upload(Vertex const& host) const
    {
      return std::pair{uni20::to_device(host.tensor, runtime_.device_resources(selected_.device())),
                       host.log_prefactor};
    }

  private:
    uni20::cuda::Runtime runtime_;
    uni20::cuda::ScopedDevice selected_;
};
#endif
} // namespace uni20::examples::hotrg_cuda
