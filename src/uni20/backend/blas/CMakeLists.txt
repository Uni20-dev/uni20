add_library(uni20_interface_blas INTERFACE)
target_link_libraries(uni20_interface_blas INTERFACE BLAS::BLAS)

add_library(uni20_backend_blas STATIC
    blas_vendor.cpp
)

add_subdirectory(reference)
target_link_libraries(uni20_backend_blas PUBLIC uni20_common uni20_backend_blas_reference)

foreach(vendor IN ITEMS MKL OPENBLAS BLIS)
  if(UNI20_BACKEND_${vendor})
    string(TOLOWER "${vendor}" name)
    add_library(uni20_backend_${name} INTERFACE)
    target_link_libraries(uni20_backend_${name} INTERFACE uni20_interface_blas)
    if(UNI20_${vendor}_INCLUDE_DIR)
      target_include_directories(uni20_backend_${name} SYSTEM INTERFACE "${UNI20_${vendor}_INCLUDE_DIR}")
    endif()
    target_link_libraries(uni20_backend_blas PUBLIC uni20_backend_${name})
  endif()
endforeach()
if(UNI20_BACKEND_MKL AND UNI20_ILP64)
  target_compile_definitions(uni20_backend_mkl INTERFACE MKL_ILP64)
endif()
