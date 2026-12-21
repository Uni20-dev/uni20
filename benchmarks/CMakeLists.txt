# benchmarks/CMakeLists.txt
add_compile_options(${UNI20_PRIVATE_UNDEF_OPTIONS})

# Create a benchmark executable.
add_executable(uni20_benchmarks
#    benchmark_dummy.cpp
    benchmark_async_access.cpp
    benchmark_coroutine_overhead.cpp
    benchmark_linalg_dispatch.cpp
    benchmark_tiled_permutation.cpp
    benchmark_tensor_tbb_scaling.cpp
)

target_link_libraries(uni20_benchmarks
    PRIVATE uni20_common
            benchmark::benchmark
            uni20_tbb
            uni20_async
            uni20_linalg
)

# Disable TRACE for benchmark builds
target_compile_definitions(uni20_benchmarks PRIVATE TRACE_DISABLE=1)

add_custom_target(run_benchmarks
    COMMAND uni20_benchmarks
    DEPENDS uni20_benchmarks
)

if(TARGET uni20_backend_blas)
  add_executable(uni20_blas_batch_benchmarks
      benchmark_blas_gemm_batch.cpp
      benchmark_block_sector_batch.cpp
  )
  target_link_libraries(uni20_blas_batch_benchmarks PRIVATE uni20_linalg uni20_symmetry uni20_async uni20_tbb benchmark::benchmark_main)
endif()

if(UNI20_HAS_MPREAL)
  add_executable(uni20_symbol_benchmarks benchmark_symmetry_symbols.cpp)
  target_link_libraries(uni20_symbol_benchmarks PRIVATE uni20_symmetry benchmark::benchmark_main)
endif()

add_subdirectory(task_accounting)

if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas)
  add_executable(uni20_cutensor_benchmarks benchmark_cutensor_contraction.cpp)
  target_link_libraries(uni20_cutensor_benchmarks PRIVATE uni20_linalg benchmark::benchmark_main)
endif()

if(TARGET uni20_backend_cuda)
  add_executable(uni20_cuda_tiled_bandwidth benchmark_cuda_tiled_bandwidth.cu)
  set_target_properties(uni20_cuda_tiled_bandwidth PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(uni20_cuda_tiled_bandwidth PRIVATE uni20_linalg)

  add_executable(uni20_cuda_completion_benchmarks benchmark_cuda_completion.cpp)
  target_link_libraries(uni20_cuda_completion_benchmarks PRIVATE uni20_backend_cuda benchmark::benchmark_main)
endif()
