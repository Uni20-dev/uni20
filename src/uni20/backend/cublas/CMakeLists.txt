if(NOT TARGET CUDA::cublas)
  message(FATAL_ERROR "cuBLAS backend requested but the cuBLAS library is not available.")
endif()

# cuSOLVER least squares also uses a cuBLAS handle on the solver stream.
add_library(uni20_cublas_handle STATIC handle.cpp cublas_error.cpp)
target_link_libraries(uni20_cublas_handle PUBLIC uni20_backend_cuda CUDA::cublas)
if(NOT UNI20_BACKEND_CUBLAS)
  return()
endif()

add_library(uni20_backend_cublas STATIC
    execution.cpp
    gemm_batch.cpp
    gemm_batch_pointers.cu
)
set_target_properties(uni20_backend_cublas PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(uni20_backend_cublas PUBLIC uni20_cublas_handle)
