# GCC's garbage collector frees memory that the compiler still uses while it
# compiles some Uni20 sources. The compile then ends in an internal compiler
# error, or it succeeds and writes an object whose LTO section cannot be read
# at link time. Which of these happens, if any, depends on when the collector
# runs, and so on details as remote as the length of the build path. No
# optimization option removes it. GCC 13 and 14 are affected. See
# https://github.com/Uni20-dev/uni20/issues/469.
#
# uni20_disable_gcc_collector(<source>...) switches the collector off for the
# given C++ sources when the compiler is GCC. The GCC manual describes
# ggc-min-heapsize, in kilobytes, as having no effect on code generation, and
# a very large value as effectively disabling collection. The compiler then
# uses more memory for these sources: about a third more for the largest.
function(uni20_disable_gcc_collector)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    return()
  endif()
  set(_uni20_collector_sources "")
  foreach(_uni20_collector_source IN LISTS ARGN)
    cmake_path(ABSOLUTE_PATH _uni20_collector_source BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
    list(APPEND _uni20_collector_sources "${_uni20_collector_source}")
  endforeach()
  # The combined test executable, created in tests/, compiles the same files.
  set_property(SOURCE ${_uni20_collector_sources}
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/tests"
    APPEND PROPERTY COMPILE_OPTIONS "--param=ggc-min-heapsize=67108864")
endfunction()
