# test_cuda_peer_kernel.cu is listed in SOURCES so the combined uni20_tests also links it.
add_test_module(cuda_runtime GPU
  SOURCES test_cuda_buffer.cpp test_cuda_runtime.cpp test_cuda_task_awaiters.cpp test_cuda_tensor.cpp
          test_debug_cuda_scheduler.cpp test_cuda_storage_types.cpp test_cuda_peer_kernel.cu test_sincospi.cu
  LIBS uni20_common uni20_async uni20_backend_cuda
)
set_target_properties(uni20_cuda_runtime_tests PROPERTIES
  CUDA_STANDARD 20
  CUDA_STANDARD_REQUIRED ON
)

# Inject host allocation failure only in this executable, on the calling test thread.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(uni20_cuda_runtime_tests PRIVATE test_cuda_reader_ledger.cpp)
  target_link_options(uni20_cuda_runtime_tests PRIVATE "LINKER:--wrap=_Znwm" "LINKER:--wrap=cudaStreamSynchronize")
endif()

add_test_module(cuda_tbb_scheduler GPU
  SOURCES test_tbb_cuda_scheduler.cpp
  LIBS uni20_common uni20_async uni20_backend_cuda uni20_tbb
)

# Interpose the native calls only in the dedicated runtime executable. Other tests and consumers
# link the unmodified CUDA runtime.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(uni20_cuda_runtime_tests PRIVATE test_cuda_completion_failures.cpp)
  foreach(call IN ITEMS cudaEventCreateWithFlags cudaEventRecord cudaMallocAsync cudaFreeAsync cudaEventDestroy)
    target_link_options(uni20_cuda_runtime_tests PRIVATE "LINKER:--wrap=${call}")
  endforeach()
endif()
