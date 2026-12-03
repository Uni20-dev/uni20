# benchmarks/CMakeLists.txt

# Create a benchmark executable.
add_executable(uni20_benchmarks
#    benchmark_dummy.cpp
    benchmark_async_access.cpp
    benchmark_coroutine_overhead.cpp
    benchmark_linalg_dispatch.cpp
    benchmark_tensor_tbb_scaling.cpp
)

target_link_libraries(uni20_benchmarks
    PRIVATE uni20_common
            benchmark::benchmark
            TBB::tbb
            uni20_async
            uni20_linalg
)

# Disable TRACE for benchmark builds
target_compile_definitions(uni20_benchmarks PRIVATE TRACE_DISABLE=1)

add_custom_target(run_benchmarks
    COMMAND uni20_benchmarks
    DEPENDS uni20_benchmarks
)

add_subdirectory(task_accounting)

if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas)
  add_executable(uni20_cutensor_benchmarks benchmark_cutensor_contraction.cpp)
  target_link_libraries(uni20_cutensor_benchmarks PRIVATE uni20_linalg benchmark::benchmark_main)
endif()
