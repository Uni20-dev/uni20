#include <uni20/backend/cublas/cublas_error.hpp>
#include <uni20/backend/cublas/execution.hpp>
#include <uni20/backend/cuda/cuda_error.hpp>
#include <utility>

namespace uni20::cublas
{
HandleSlot::HandleSlot(int device) : device_(device)
{
  cuda::ScopedDevice guard(device_);
  check(cublasCreate(&handle_), "cublasCreate", device_);
}

HandleSlot::HandleSlot(HandleSlot&& other) noexcept
    : device_(std::exchange(other.device_, -1)), handle_(std::exchange(other.handle_, nullptr))
{}

HandleSlot& HandleSlot::operator=(HandleSlot&& other) noexcept
{
  if (this != &other)
  {
    this->reset();
    device_ = std::exchange(other.device_, -1);
    handle_ = std::exchange(other.handle_, nullptr);
  }
  return *this;
}

HandleSlot::~HandleSlot() { this->reset(); }

void HandleSlot::bind(cuda::Stream const& stream)
{
  DEBUG_PRECONDITION(handle_ != nullptr);
  CHECK_EQUAL(device_, stream.device());
  cuda::ScopedDevice guard(device_);
  check(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode", device_);
  check(cublasSetStream(handle_, stream.native_handle()), "cublasSetStream", device_);
}

void HandleSlot::reset() noexcept
{
  if (handle_ == nullptr || cuda::detail::fatal_error_latched(device_)) return;
  try
  {
    cuda::ScopedDevice guard(device_);
    cublasStatus_t const status = cublasDestroy(handle_);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
      cuda::detail::check_provider_context("cublasDestroy", device_);
      PANIC("cuBLAS cleanup operation failed", "cublasDestroy", device_, status_name(status));
    }
  }
  catch (...)
  {
    PANIC("CUDA device selection failed while destroying a cuBLAS handle", device_);
  }
  handle_ = nullptr;
  device_ = -1;
}

} // namespace uni20::cublas
