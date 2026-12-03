# The recording provider exercises the ownership protocol on CPU-only builds.
find_package(Threads REQUIRED)
set(sources test_owner_thread.cpp)
set(libs uni20_common Threads::Threads)
if(TARGET uni20_backend_cutensornet)
  list(APPEND sources test_execution.cpp test_decomposition.cpp)
  list(APPEND libs uni20_backend_cutensornet uni20_async uni20_linalg)
endif()
add_test_module(cutensornet SOURCES ${sources} LIBS ${libs})
