if(NOT TARGET CUDA::cublas)
  message(FATAL_ERROR "cuBLAS backend requested but the cuBLAS library is not available.")
endif()

add_library(uni20_backend_cublas STATIC
    cublas_error.cpp
    execution.cpp
    gemm_batch.cpp
    gemm_batch_pointers.cu
)
set_target_properties(uni20_backend_cublas PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_link_libraries(uni20_backend_cublas PUBLIC uni20_backend_cuda CUDA::cublas)
