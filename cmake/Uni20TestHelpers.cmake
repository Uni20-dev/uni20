# Clear any previously accumulated test source lists
set_property(GLOBAL PROPERTY UNI20_COMBINED_TEST_SRCS "")
set_property(GLOBAL PROPERTY UNI20_COMBINED_TEST_LIBS "")

# Tests that need a GPU carry the CTest label "gpu". The GPU option labels every test in the program.
# In other programs, CUDA builds label the tests with "Cuda" in their suite or test name.
function(add_test_module name)
  set(options NO_PRETTY_TYPES GPU)
  set(oneValueArgs)
  set(multiValueArgs SOURCES LIBS)
  cmake_parse_arguments(TESTMOD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  # Qualify sources with full paths for use in the combined executable
  set(ABS_SOURCES "")
  foreach(src IN LISTS TESTMOD_SOURCES)
    list(APPEND ABS_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
  endforeach()

  add_executable(uni20_${name}_tests
    ${ABS_SOURCES}
    "${PROJECT_SOURCE_DIR}/tests/uni20_tests_main.cpp"
  )
  target_link_libraries(uni20_${name}_tests PRIVATE ${TESTMOD_LIBS} GTest::gtest)
  target_compile_definitions(uni20_${name}_tests PRIVATE UNIT_TEST)
  # Listing the tests runs the program, which can take more than CMake's default of 5 s on a busy host.
  set(discovery_options DISCOVERY_TIMEOUT 60)
  if(TESTMOD_NO_PRETTY_TYPES)
    list(APPEND discovery_options NO_PRETTY_TYPES)
  endif()
  if(TESTMOD_GPU)
    gtest_discover_tests(uni20_${name}_tests ${discovery_options} PROPERTIES LABELS gpu)
  elseif(UNI20_BACKEND_CUDA)
    gtest_discover_tests(uni20_${name}_tests ${discovery_options} TEST_FILTER "*Cuda*"
      TEST_LIST uni20_${name}_gpu_tests PROPERTIES LABELS gpu)
    gtest_discover_tests(uni20_${name}_tests ${discovery_options} TEST_FILTER "-*Cuda*")
  else()
    gtest_discover_tests(uni20_${name}_tests ${discovery_options})
  endif()

  if(UNI20_BUILD_COMBINED_TESTS)
    set_property(GLOBAL APPEND PROPERTY UNI20_COMBINED_TEST_SRCS ${ABS_SOURCES})
    set_property(GLOBAL APPEND PROPERTY UNI20_COMBINED_TEST_LIBS ${TESTMOD_LIBS})
  endif()
endfunction()
