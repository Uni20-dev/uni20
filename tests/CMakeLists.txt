# tests/CMakeLists.txt
add_compile_options(${UNI20_PRIVATE_UNDEF_OPTIONS})

enable_testing()
include(GoogleTest)
add_subdirectory(cmake)
if(CMAKE_GENERATOR MATCHES "^(Ninja|.*Makefiles)")
  add_subdirectory(headers)
else()
  message(STATUS "First-include audit requires a CMake generator that exports compile_commands.json")
endif()
add_subdirectory(sanitizers)
add_subdirectory(docs)

# Add subdirectories that contribute source files
add_subdirectory(core)
add_subdirectory(random)
add_subdirectory(common)
if(UNI20_BUILD_CLI)
  add_subdirectory(cli)
endif()
add_subdirectory(symmetry)
add_subdirectory(mdspan)
add_subdirectory(tensor)
add_subdirectory(kernel)
add_subdirectory(backend)
add_subdirectory(async)
add_subdirectory(linalg)
add_subdirectory(krylov)
add_subdirectory(numerics)
add_subdirectory(models)

if(UNI20_BUILD_PYTHON)
  add_subdirectory(python)
endif()

# Retrieve accumulated combined test inputs
get_property(UNI20_COMBINED_TEST_SRCS GLOBAL PROPERTY UNI20_COMBINED_TEST_SRCS)
get_property(UNI20_COMBINED_TEST_LIBS GLOBAL PROPERTY UNI20_COMBINED_TEST_LIBS)

# Optionally build the combined test executable
if(UNI20_BUILD_COMBINED_TESTS AND UNI20_COMBINED_TEST_SRCS)
  add_executable(uni20_tests
    ${UNI20_COMBINED_TEST_SRCS}
    uni20_tests_main.cpp
  )
  target_link_libraries(uni20_tests PRIVATE ${UNI20_COMBINED_TEST_LIBS} GTest::gtest)
  target_compile_definitions(uni20_tests PRIVATE
    UNI20_TEST_DEATH_TEST_STYLE_THREADSAFE
    UNI20_KRYLOV_MATRIX_MARKET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/krylov/matrix_market")
  if(CMAKE_CUDA_COMPILER)
    # Test modules may contribute CUDA sources; their device code uses C++20.
    set_target_properties(uni20_tests PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
  # gtest_discover_tests(uni20_tests) # we do not nede to discover the tests here - the individial test modules already do this
elseif(UNI20_BUILD_COMBINED_TESTS)
  message(WARNING "UNI20_BUILD_COMBINED_TESTS is ON, but no test sources were registered.")
endif()
