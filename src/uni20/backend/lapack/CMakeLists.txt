if(NOT TARGET LAPACK::LAPACK)
  find_package(LAPACK REQUIRED)
endif()

if(UNI20_BACKEND_BLAS)
  uni20_check_lapack_blas_provider()
endif()

add_library(uni20_backend_lapack INTERFACE)
target_link_libraries(uni20_backend_lapack INTERFACE uni20_core)

if(TARGET LAPACK::LAPACK)
  target_link_libraries(uni20_backend_lapack INTERFACE LAPACK::LAPACK)
else()
  target_link_libraries(uni20_backend_lapack INTERFACE ${LAPACK_LIBRARIES})
  if(LAPACK_LINKER_FLAGS)
    target_link_options(uni20_backend_lapack INTERFACE ${LAPACK_LINKER_FLAGS})
  endif()
endif()
