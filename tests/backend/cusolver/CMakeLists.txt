add_test_module(cusolver GPU
  SOURCES test_cusolver_svd.cpp test_cusolver_singular_values.cpp test_cusolver_eigh.cpp test_cusolver_jacobi.cpp
          test_cusolver_padded_matrices.cpp test_cusolver_solve.cpp test_cusolver_lq.cpp
          test_cusolver_general_eigen.cpp test_cusolver_least_squares.cpp test_cusolver_factor_scalars.cpp
          test_cusolver_svd_jacobi_driver.cpp
  LIBS uni20_async uni20_backend_cusolver uni20_linalg uni20_symmetry uni20_tbb
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Trace Uni20's host transfers only in this executable, leaving the shared test runner untouched.
  target_sources(uni20_cusolver_tests PRIVATE test_cusolver_svd_transfers.cpp)
  target_link_options(uni20_cusolver_tests PRIVATE "LINKER:--wrap=cudaMemcpy" "LINKER:--wrap=cudaMemcpyAsync"
                      "LINKER:--wrap=cudaMemcpy2D" "LINKER:--wrap=cudaMemcpy2DAsync")
endif()
