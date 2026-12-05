# The serial-call regression measures provider worker CPU on Linux.
if(TARGET uni20_backend_mkl AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  get_target_property(layer uni20_backend_mkl UNI20_MKL_THREADING_LAYER)
  if(layer STREQUAL "tbb_thread")
    set(threading_test test_blas_threading.cpp)
  endif()
elseif((TARGET uni20_backend_openblas OR TARGET uni20_backend_blis) AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(threading_test test_blas_threading.cpp)
endif()

add_test_module(reference_blas
  SOURCES test_reference_blas_gem.cpp test_reference_lapack.cpp test_vendor_backends.cpp ${threading_test}
  LIBS uni20_common uni20_backend_blas uni20_backend_lapack uni20_tbb
)
