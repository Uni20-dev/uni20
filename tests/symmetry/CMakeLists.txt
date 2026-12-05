# tests/symmetry/CMakeLists.txt

if(TARGET uni20_backend_cuda)
  add_test_module(block_tensor_cuda_pairs
    SOURCES test_block_tensor_cuda_pairs.cpp
    LIBS uni20_symmetry
  )
endif()

add_test_module(block_tensor_precision
  SOURCES test_block_tensor_precision.cpp
  LIBS uni20_symmetry uni20_linalg uni20_async uni20_tbb
)

add_test_module(symmetry
  SOURCES test_qnum.cpp test_u1.cpp test_block_space.cpp test_space.cpp test_morphism_boundary.cpp
          test_block_tensor.cpp
          test_block_tensor_high_order.cpp
          test_block_tensor_pairs.cpp
          test_block_tensor_linear.cpp
          test_block_tensor_svd.cpp
          test_block_tensor_svd_precision.cpp
          test_block_tensor_contract.cpp
          test_block_tensor_adjoint.cpp
          test_block_tensor_permute.cpp
          test_block_tensor_repartition.cpp
          test_dual_space.cpp
  LIBS uni20_common uni20_core uni20_symmetry
)

add_test_module(symmetry_tbb
  SOURCES test_block_tensor_tbb.cpp test_block_tensor_contract_views.cpp
  LIBS uni20_common uni20_core uni20_symmetry uni20_tbb
)

if(TARGET uni20_backend_cuda)
  add_test_module(block_tensor_cuda_views
    SOURCES test_block_tensor_cuda_views.cpp
    LIBS uni20_symmetry
  )
endif()
