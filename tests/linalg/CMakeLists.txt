add_test_module(contraction_precision SOURCES test_contraction_precision.cpp LIBS uni20_linalg uni20_async uni20_tbb)

if(UNI20_HAS_MPREAL)
  add_test_module(cpu_runtime_lu SOURCES test_cpu_runtime_lu.cpp LIBS uni20_linalg uni20_async uni20_tbb)
endif()

if(UNI20_BACKEND_BLAS OR UNI20_BACKEND_CUBLAS)
  add_test_module(packed_contraction SOURCES test_packed_contraction.cpp LIBS uni20_linalg)
endif()

add_test_module(gemm_batch SOURCES test_gemm_batch.cpp LIBS uni20_linalg)
add_test_module(omatcopy SOURCES test_omatcopy.cpp LIBS uni20_linalg)

add_test_module(lu_refine SOURCES test_lu_refine.cpp LIBS uni20_linalg)

add_test_module(randomized_nystrom SOURCES test_randomized_nystrom.cpp test_scale_columns.cpp LIBS uni20_linalg)

add_test_module(randomized_svd SOURCES test_randomized_svd.cpp test_randomized_svd_provider.cpp LIBS uni20_linalg)

add_test_module(rank_aware SOURCES test_rank_aware.cpp LIBS uni20_linalg)

add_test_module(least_squares SOURCES test_least_squares.cpp LIBS uni20_linalg)

add_test_module(linalg_decompositions SOURCES test_mpfr_decompositions.cpp LIBS uni20_linalg uni20_async uni20_tbb)

add_test_module(lu SOURCES test_lu.cpp LIBS uni20_linalg)

if(UNI20_HAS_MPLAPACK_FLOAT80)
  add_test_module(linalg_binary80 SOURCES test_mplapack_binary80.cpp test_binary80_decompositions.cpp LIBS uni20_linalg uni20_async)
endif()

if(UNI20_HAS_MPLAPACK_MPREAL)
  add_test_module(linalg_mpfr SOURCES test_mplapack_mpfr.cpp LIBS uni20_linalg uni20_async uni20_tbb)
endif()

add_test_module(matrix_exponential SOURCES cpu/test_matrix_exponential.cpp test_matrix_exponential.cpp LIBS uni20_linalg)

add_test_module(tiled_static_copy SOURCES test_tiled_static_copy.cpp LIBS uni20_linalg)
add_test_module(tiled_permutation SOURCES test_tiled_permutation.cpp test_tiled_permutation_semantics.cpp LIBS uni20_linalg uni20_async uni20_tbb)

add_test_module(linalg
  SOURCES
    test_async_dispatch.cpp
    test_async_fixed_output_ops.cpp
    test_async_initialization.cpp
    test_async_linear_solve.cpp
    test_async_matrix_product.cpp
    test_async_matrix_norm.cpp
    test_async_qr_lq.cpp
    test_async_self_adjoint_eigh.cpp
    test_async_svd.cpp
    test_async_truncated_svd.cpp
    test_async_tensor_reductions.cpp
    test_async_tensor_transform.cpp
    test_backend_selector.cpp
    test_cpu_tensor_dispatch.cpp
    test_cpu_strided_transform.cpp
    test_dispatch_diagnostics.cpp
    test_dense_ops_dispatch.cpp
    test_exact_matrix_product.cpp
    test_linalg_gemv_cpu.cpp
    test_linear_solve.cpp
    test_matrix_norm.cpp
    test_matrix_product.cpp
    test_mpfr_backend_dispatch.cpp
    test_qr_lq.cpp
    test_self_adjoint_eigh.cpp
    test_svd.cpp
    test_truncated_svd.cpp
    test_tensor_conjugate_inplace.cpp
    test_tensor_contraction.cpp
    test_tensor_copy.cpp
    test_tensor_generated.cpp
    test_tensor_reductions.cpp
    test_tensor_reshape.cpp
    test_tensor_transform.cpp
  LIBS uni20_linalg uni20_async
)

if(UNI20_BACKEND_BLAS)
  add_test_module(linalg_blas
    SOURCES
      test_blas_matrix_operands.cpp
      test_blas_vector_operands.cpp
      test_blas_gemm.cpp
      test_blas_gemv.cpp
      test_blas_tensor_contraction.cpp
      test_linalg_gemm_dispatch.cpp
      test_linalg_gemv_dispatch.cpp
    LIBS uni20_linalg uni20_backend_blas
  )
endif()

if(UNI20_HAS_MPLAPACK_FLOAT128)
  add_executable(uni20_linalg_mplapack_binary128_tests
    test_mplapack_binary128_cpu_ops.cpp
    "${PROJECT_SOURCE_DIR}/tests/uni20_tests_main.cpp"
  )
  target_link_libraries(uni20_linalg_mplapack_binary128_tests
    PRIVATE
      uni20_linalg
      mplapack::mplapack_binary128
      GTest::gtest
  )
  target_compile_definitions(uni20_linalg_mplapack_binary128_tests PRIVATE UNIT_TEST)
  gtest_discover_tests(uni20_linalg_mplapack_binary128_tests)
endif()

if(TARGET uni20_backend_cuda)
  add_test_module(cuda_empty_shapes SOURCES test_cuda_empty_shapes.cpp LIBS uni20_linalg uni20_async)
  add_test_module(cuda_tiled_permutation SOURCES test_cuda_tiled_permutation.cpp LIBS uni20_linalg uni20_backend_cuda)
  add_test_module(linalg_cuda
    SOURCES
      test_cuda_async_contract_header.cpp
      test_cuda_async_gemv_header.cpp
      test_cuda_async_matrix_set_header.cpp
      test_cuda_block_tensor.cpp
      test_cuda_conjugate_inplace.cpp
      test_cuda_copy.cpp
      test_cuda_kernel_admission.cpp
      test_cuda_reference_gemm.cpp
      test_cuda_reference_ops.cpp
      test_cuda_reductions.cpp
      test_cuda_coordinate_transform.cpp
      test_cuda_transform.cpp
      test_cuda_scalar_transform.cpp
    LIBS uni20_linalg uni20_async uni20_backend_cuda uni20_symmetry uni20_tbb
  )
  target_sources(uni20_linalg_cuda_tests PRIVATE test_cuda_descriptor_compile.cu)
  set_target_properties(uni20_linalg_cuda_tests PROPERTIES
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
  )

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Inject a real kernel fault at the reduction wait and open a stream gate
    # at the first pending query. Wrappers belong only to this executable.
    target_sources(uni20_linalg_cuda_tests PRIVATE test_cuda_fatal.cpp test_cuda_fatal_kernel.cu)
    if(TARGET uni20_backend_cutensornet)
      target_link_libraries(uni20_linalg_cuda_tests PRIVATE uni20_backend_cutensornet)
    endif()
    target_link_options(uni20_linalg_cuda_tests PRIVATE "LINKER:--wrap=cudaStreamSynchronize" "LINKER:--wrap=cudaEventQuery")
  endif()

  if(TARGET uni20_backend_cusolver)
    add_test_module(cuda_async_qr_lq
      SOURCES test_cuda_async_qr_lq.cpp
      LIBS uni20_linalg uni20_async uni20_backend_cuda
      DISCOVERY_ARGS PROPERTIES TIMEOUT 45
    )
  endif()

  # The work-matrix and public async-copy headers instantiate the same peer-copy dispatcher.
  # Link both orders so a blocking definition cannot hide behind the other translation unit.
  set(peer_copy_sources test_cuda_peer_copy_matrix_work.cpp test_cuda_peer_copy_async.cpp)
  foreach(first IN ITEMS matrix_work async_copy)
    add_test_module(cuda_peer_copy_${first}_first
      SOURCES ${peer_copy_sources}
      LIBS uni20_linalg uni20_async uni20_backend_cuda
      DISCOVERY_ARGS TEST_PREFIX "${first}_first." PROPERTIES TIMEOUT 60
    )
    set_target_properties(uni20_cuda_peer_copy_${first}_first_tests PROPERTIES UNITY_BUILD OFF)
    list(REVERSE peer_copy_sources)
  endforeach()

  # User copy-selector overrides change selection for every TU that sees them,
  # so they get their own executable.
  add_test_module(linalg_cuda_copy_override
    SOURCES test_cuda_copy_override.cpp
    LIBS uni20_linalg uni20_async uni20_backend_cuda uni20_tbb
  )
endif()
