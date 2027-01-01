add_library(uni20_linalg STATIC
    backends/cpu/matrix_exponential.cpp
    backends/cpu/tiled_permutation.cpp
    dispatch_diagnostics.cpp
    dispatch_profile.cpp
)

# A benchmark executable may inline all of dispatch and pull no objects from the
# linalg archive. Carry its one-time capability diagnostic to the final link.
if(NOT UNI20_ENABLE_DISPATCH_DIAGNOSTICS)
  add_library(uni20_dispatch_profile_startup OBJECT dispatch_profile_startup.cpp)
  set_target_properties(uni20_dispatch_profile_startup PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(uni20_linalg INTERFACE
      uni20_dispatch_profile_startup
      $<TARGET_OBJECTS:uni20_dispatch_profile_startup>
  )
endif()

if(UNI20_HAS_EXACT_OMATCOPY)
  target_sources(uni20_linalg PRIVATE backends/blas/copy.cpp)
endif()

if(UNI20_BACKEND_BLAS OR UNI20_HAS_MPLAPACK_FLOAT80 OR UNI20_HAS_MPLAPACK_MPREAL)
  target_sources(uni20_linalg PRIVATE blas/gemm.cpp)
endif()

if(UNI20_BACKEND_BLAS)
  target_sources(uni20_linalg PRIVATE backends/blas/gemm_batch.cpp backends/looped_gemm/blas.cpp)
endif()

if(TARGET uni20_backend_cuda)
  target_sources(uni20_linalg PRIVATE
      backends/cuda/conjugating_transform.cu
      backends/cuda/coordinate_transform.cu
      backends/cuda/elementwise.cu
      backends/cuda/elementwise_conversion.cu
      backends/cuda/segmented_copy.cu
      backends/cuda/segmented_copy.cpp
      backends/cuda/tiled_permutation.cu
      backends/cuda/contract.cu
      backends/cuda/condition_probe.cu
      backends/cuda/matrix.cu
      backends/cuda/gemm.cu
      backends/cuda/random_fill.cu
      backends/cuda/reduction.cu
  )
  set_target_properties(uni20_linalg PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
  )
endif()

if(TARGET uni20_backend_cusolver)
  target_sources(uni20_linalg PRIVATE
      backends/cuda/matrix_exponential.cpp
      backends/cusolver/qr_upper.cu
      backends/cusolver/lu_checks.cu
      backends/cusolver/eigenvectors.cu
  )
endif()

target_include_directories(uni20_linalg
    PUBLIC
        ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(uni20_linalg
    PUBLIC
        uni20_backend
        uni20_core
        uni20_common
    PRIVATE
        uni20_async
)
