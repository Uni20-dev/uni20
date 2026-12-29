# src/uni20/backend/CMakeLists.txt

add_library(uni20_backend INTERFACE)
target_link_libraries(uni20_backend INTERFACE uni20_common)

if(UNI20_DOCS_WEB)
  return()
endif()

add_subdirectory(lapack)
target_link_libraries(uni20_backend INTERFACE uni20_backend_lapack)

if(UNI20_HAS_MPLAPACK_MPREAL OR UNI20_HAS_MPLAPACK_FLOAT80)
  add_subdirectory(mplapack)
endif()
if(UNI20_HAS_MPLAPACK_FLOAT80)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_mplapack_binary80)
endif()
if(UNI20_HAS_MPLAPACK_MPREAL)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_mplapack_mpfr)
endif()

if(UNI20_BACKEND_BLAS)
  add_subdirectory(blas)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_blas)
endif()

if(UNI20_BACKEND_CUDA)
  add_subdirectory(cuda)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_cuda)
endif()

if(UNI20_BACKEND_CUBLAS OR UNI20_BACKEND_CUSOLVER)
  add_subdirectory(cublas)
endif()

if(UNI20_BACKEND_CUBLAS)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_cublas)
endif()

if(UNI20_BACKEND_CUSOLVER)
  add_subdirectory(cusolver)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_cusolver)
endif()

if(UNI20_BACKEND_CUTENSOR)
  add_subdirectory(cutensor)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_cutensor)
endif()

if(UNI20_BACKEND_CUTENSORNET)
  add_subdirectory(cutensornet)
  target_link_libraries(uni20_backend INTERFACE uni20_backend_cutensornet)
endif()

# Use the backend headers without adding providers to the final link.
# PIC lets dladdr see the provider instead of a trampoline in the executable.
add_library(uni20_loaded_libraries STATIC loaded_libraries.cpp)
set_target_properties(uni20_loaded_libraries PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(uni20_loaded_libraries PUBLIC uni20_common
  PRIVATE $<COMPILE_ONLY:uni20_backend> ${CMAKE_DL_LIBS})

# Mach-O requires explicit permission for unresolved weak imports. Limit it
# to the optional symbols referenced by this build of the collector.
if(APPLE)
  target_link_options(uni20_loaded_libraries INTERFACE "LINKER:-U,_TBB_runtime_version")
  if(UNI20_BACKEND_BLAS)
    target_link_options(uni20_loaded_libraries INTERFACE "LINKER:-U,_dgemm_")
    if(UNI20_DETECTED_BLAS_VENDOR STREQUAL "OpenBLAS")
      target_link_options(uni20_loaded_libraries INTERFACE "LINKER:-U,_openblas_get_config")
    elseif(UNI20_DETECTED_BLAS_VENDOR STREQUAL "MKL")
      target_link_options(uni20_loaded_libraries INTERFACE "LINKER:-U,_MKL_Get_Version_String")
    else()
      target_link_options(uni20_loaded_libraries INTERFACE "LINKER:-U,_bli_info_get_version_str")
    endif()
  endif()
endif()
