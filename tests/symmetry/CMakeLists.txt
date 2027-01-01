# tests/symmetry/CMakeLists.txt

add_test_module(block_tensor_irregular
  SOURCES test_block_tensor_irregular.cpp test_block_tensor_irregular_factors.cpp test_block_tensor_irregular_join.cpp
  LIBS uni20_symmetry uni20_krylov uni20_linalg
)

add_test_module(block_tensor_conversion
  SOURCES test_block_tensor_conversion.cpp
  LIBS uni20_symmetry uni20_linalg uni20_async uni20_tbb
)

add_test_module(block_tensor_precision
  SOURCES test_block_tensor_precision.cpp
          test_block_tensor_async_precision.cpp
  LIBS uni20_symmetry uni20_linalg uni20_async uni20_tbb
)

add_test_module(symmetry_symbols
  SOURCES test_symmetry_symbols.cpp
  LIBS uni20_symmetry uni20_tbb
)

add_test_module(block_svd_maps SOURCES test_block_svd_maps.cpp LIBS uni20_symmetry uni20_linalg uni20_async uni20_tbb)
add_test_module(block_eigh_maps SOURCES test_block_eigh_maps.cpp LIBS uni20_symmetry uni20_linalg uni20_async uni20_tbb)

add_test_module(symmetry
  SOURCES test_qnum.cpp test_charge_packing.cpp test_u1.cpp test_zn.cpp test_parity.cpp test_block_space.cpp test_space.cpp
          test_morphism_boundary.cpp test_block_tensor.cpp
          test_block_tensor_category.cpp
          test_block_tensor_high_order.cpp
          test_block_tensor_linear.cpp
          test_block_tensor_svd.cpp
          test_block_tensor_eigh.cpp
          test_block_tensor_svd_precision.cpp
          test_block_tensor_contract.cpp
          test_block_tensor_join.cpp
          test_block_tensor_pieces.cpp
          test_block_tensor_adjoint.cpp
          test_block_tensor_permute.cpp
          test_block_tensor_repartition.cpp
          test_block_tensor_planar.cpp
          test_block_tensor_planar_categories.cpp
          test_block_tensor_pairs.cpp
          test_dual_space.cpp
  LIBS uni20_common uni20_core uni20_symmetry
)

# The factor registries must outlive static destruction. The check needs a process of its own,
# so that its exit handler is registered before the registries are first used.
add_executable(uni20_symmetry_late_lookup_test test_symmetry_late_lookup.cpp)
target_link_libraries(uni20_symmetry_late_lookup_test PRIVATE uni20_symmetry)
add_test(NAME SymmetryLifetime.FactorLookupDuringStaticDestruction COMMAND uni20_symmetry_late_lookup_test)

add_test_module(symmetry_tbb
  SOURCES test_block_tensor_tbb.cpp test_block_tensor_contract_views.cpp
  LIBS uni20_common uni20_core uni20_symmetry uni20_tbb
)

if(TARGET uni20_backend_cuda)
  add_test_module(block_tensor_irregular_cuda GPU
    SOURCES test_block_tensor_irregular_cuda.cpp
    LIBS uni20_symmetry uni20_krylov uni20_linalg
  )
  add_test_module(block_tensor_cuda_pairs GPU
    SOURCES test_block_tensor_cuda_pairs.cpp
    LIBS uni20_symmetry
  )
  add_test_module(block_tensor_cuda_precision GPU
    SOURCES test_block_tensor_cuda_precision.cpp
    LIBS uni20_symmetry uni20_linalg
  )
  add_test_module(block_tensor_cuda_views GPU
    SOURCES test_block_tensor_cuda_views.cpp test_block_tensor_cuda_padding.cpp test_block_tensor_cuda_diagonal.cpp
            test_block_tensor_planar_categories_cuda.cpp
    LIBS uni20_symmetry
  )
endif()

if(TARGET uni20_backend_cublas)
  add_test_module(cuda_block_contraction GPU
    SOURCES test_cuda_block_contraction.cpp
    LIBS uni20_symmetry
  )
  add_test_module(cuda_contraction_override GPU
    SOURCES test_cuda_contraction_override.cpp
    LIBS uni20_symmetry
  )
endif()

if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas)
  add_test_module(abelian_hotrg_cuda GPU
    SOURCES test_xy_hotrg_cuda.cpp test_zn_hotrg_cuda.cpp
    LIBS uni20_symmetry uni20_krylov uni20_linalg
  )
endif()

if(TARGET uni20_backend_cutensor AND TARGET uni20_backend_cublas AND TARGET uni20_backend_cusolver)
  add_test_module(abelian_trg_cuda GPU
    SOURCES test_abelian_trg_cuda.cpp
    LIBS uni20_symmetry uni20_krylov uni20_linalg
  )
endif()

if(TARGET uni20_backend_cusolver)
  add_test_module(cuda_sector_svd GPU
    SOURCES test_cuda_sector_svd.cpp test_cuda_graded_svd.cpp
    LIBS uni20_symmetry uni20_linalg
  )
  add_test_module(cuda_block_eigh GPU
    SOURCES test_cuda_block_eigh.cpp
    LIBS uni20_symmetry uni20_linalg
  )
endif()
