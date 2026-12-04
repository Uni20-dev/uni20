#pragma once

#include <utility>

#include <uni20/backend/cuda/task_awaiters.hpp>
#include <uni20/linalg/async/kernel_task.hpp>
#include <uni20/linalg/backends/cuda/product_output_task.hpp>
#if UNI20_BACKEND_CUBLAS
#include <uni20/backend/cublas/task_awaiters.hpp>
#endif
#if UNI20_BACKEND_CUSOLVER
#include <uni20/backend/cusolver/task_awaiters.hpp>
#endif

namespace uni20::linalg
{
namespace detail
{
inline auto await_execution_lease(cuda::StreamPool& pool) { return cuda::acquire_stream(pool); }
template <class Pool> auto await_execution_lease(Pool& pool) { return acquire_execution(pool); }

// Own the submitter in the child frame while the pool wait suspends.
template <class Pool, class Submit> async::CudaTask co_submit_kernel(Pool& pool, Submit submit)
{
  co_await cuda::set_device(pool.device());
  auto lease = co_await await_execution_lease(pool);
  submit(lease);
}

struct DeferredKernelAdmission
{
    using result_type = KernelTaskAttempt<async::CudaTask>;
    static result_type complete(KernelAttempt result) { return result_type{result}; }

    template <class Pool, class Submit> result_type operator()(Pool& pool, Submit submit) const
    {
      auto task = co_submit_kernel(pool, std::move(submit));
      async::cuda_promise(task.handle()).bind_device(pool.device());
      return result_type{std::move(task)};
    }
};
} // namespace detail

/// \brief Create a device-bound task for a kernel with a prepared execution lease.
template <class Backend, class Op, class... Args>
auto try_make_kernel_task(Backend const& backend, Op const& op, Args&&... args)
    -> decltype(prepare_kernel(detail::DeferredKernelAdmission{}, backend, op, std::forward<Args>(args)...))
{
  return prepare_kernel(detail::DeferredKernelAdmission{}, backend, op, std::forward<Args>(args)...);
}
} // namespace uni20::linalg
