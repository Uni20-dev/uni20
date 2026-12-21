# GCC's garbage collector frees memory that the compiler still uses while it
# compiles some Uni20 sources. The compile then ends in an internal compiler
# error, or it succeeds and writes an object whose LTO section cannot be read
# at link time. Which of these happens, if any, depends on when the collector
# runs, and so on details as remote as the length of the build path. No
# optimization option removes it. See
# https://github.com/Uni20-dev/uni20/issues/469.
#
# The failure moves from file to file with the build configuration and the
# path, so a list of affected files does not hold. This module therefore
# switches the collector off for the C++ sources of every target created after
# it is included, when the compiler is a GCC that is not known to be good.
#
# - Known to have the defect: GCC 13.3, 13.4 and 14.2. Ubuntu 24.04 ships 13.3
#   and 14.2.
# - Known good: GCC 14.3 (released 2025-05-23, the oldest), 15.2 and 16. None
#   showed the defect under sixty collection schedules.
# - Unknown: GCC 15.1, which was released before 14.3, and any 13.5.
#
# The remedy applies to GCC older than 14.3 and to 15.1. Narrow the condition
# when one of the unknown versions is shown to be good, and remove this module
# when Uni20 no longer supports an affected GCC.
#
# The GCC manual describes ggc-min-heapsize, in kilobytes, as having no effect
# on code generation, and a very large value as effectively disabling
# collection. The compiler then uses more memory for large sources: about a
# third more for tests/linalg/test_cuda_transform.cpp.
#
# CUDA sources are compiled through nvcc and are not covered. The defect has
# not been seen there.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14.3 OR
    (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15 AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15.2)))
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:--param=ggc-min-heapsize=67108864>")
  message(STATUS "GCC ${CMAKE_CXX_COMPILER_VERSION}: compiler garbage collection is off for Uni20's C++ sources")
endif()
