find_package(CUDAToolkit REQUIRED)
find_path(CUTENSORNET_INCLUDE_DIR cutensornet.h
  HINTS "${CUTENSORNET_ROOT}" "${CUQUANTUM_ROOT}" ENV CUQUANTUM_ROOT
  PATH_SUFFIXES include "libcuquantum/${CUDAToolkit_VERSION_MAJOR}" REQUIRED)
find_library(CUTENSORNET_LIBRARY cutensornet
  HINTS "${CUTENSORNET_ROOT}" "${CUQUANTUM_ROOT}" ENV CUQUANTUM_ROOT
  PATH_SUFFIXES lib lib64 "libcuquantum/${CUDAToolkit_VERSION_MAJOR}" REQUIRED)
find_package(Threads REQUIRED)
add_library(uni20_backend_cutensornet STATIC execution.cpp decomposition.cpp)
target_include_directories(uni20_backend_cutensornet SYSTEM PUBLIC "${CUTENSORNET_INCLUDE_DIR}")
target_link_libraries(uni20_backend_cutensornet PUBLIC uni20_backend_cuda "${CUTENSORNET_LIBRARY}" Threads::Threads)
