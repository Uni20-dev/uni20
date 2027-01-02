set(_uni20_krylov_test_sources
    test_dense_linalg.cpp
    test_dense_subspace.cpp
    test_known_matrices.cpp
    test_krylov_exponential.cpp
    test_krylov_range.cpp
    test_early_convergence.cpp
    test_gmres.cpp
    test_gmres_diagnostics.cpp
    test_gmres_refinement.cpp
    test_matrix_free_interface.cpp
    test_nonsymmetric_arnoldi.cpp
    test_symmetric_lanczos.cpp
    test_tridiagonal.cpp)

add_test_module(krylov
  SOURCES
    ${_uni20_krylov_test_sources}
  LIBS
    uni20_krylov
)

target_compile_definitions(uni20_krylov_tests PRIVATE
    UNI20_KRYLOV_MATRIX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/matrix_market")

add_test_module(krylov_block_tensor
  SOURCES
    test_block_tensor_vector.cpp
    test_block_tensor_network_category.cpp
    test_dmrg_lanczos.cpp
    test_finite_environment_cache.cpp
    test_fixed_environment.cpp
    test_mpo_environment.cpp
    test_environment_products.cpp
    test_rabc_contraction.cpp
    test_two_site_density.cpp
    test_two_site_dmrg_slice.cpp
    test_two_site_dmrg_sweep.cpp
    test_two_site_split.cpp
  LIBS
    uni20_krylov
    uni20_symmetry
    uni20_tensor_network
    uni20_tbb
)

if(TARGET uni20_backend_cublas AND TARGET uni20_backend_cusolver)
  add_test_module(krylov_block_tensor_cuda GPU
    SOURCES
      test_cuda_environment_products.cpp
      test_cuda_rabc_contraction.cpp
      test_cuda_two_site_density.cpp
    LIBS
      uni20_tensor_network
      uni20_backend_cuda
      uni20_backend_cublas
      uni20_backend_cusolver
  )
endif()
