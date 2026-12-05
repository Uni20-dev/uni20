add_test_module(cusolver
  SOURCES test_cusolver_svd.cpp test_cusolver_singular_values.cpp test_cusolver_eigh.cpp test_cusolver_jacobi.cpp
          test_cusolver_padded_matrices.cpp test_cusolver_solve.cpp test_cusolver_lq.cpp
          test_cusolver_general_eigen.cpp test_cusolver_least_squares.cpp test_cusolver_factor_scalars.cpp
  LIBS uni20_async uni20_backend_cusolver uni20_linalg uni20_symmetry uni20_tbb
)
