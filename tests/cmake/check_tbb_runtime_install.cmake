file(REMOVE_RECURSE "${test_binary_dir}")
execute_process(COMMAND "${CMAKE_COMMAND}" -G "${generator}"
  -S "${UNI20_SOURCE_DIR}/tests/cmake/tbb_fetchcontent" -B "${test_binary_dir}"
  "-DUNI20_SOURCE_DIR=${UNI20_SOURCE_DIR}" "-DCMAKE_CXX_COMPILER=${compiler}"
  -Dcase=source_subdir -DCMAKE_BUILD_TYPE=Debug -DCMAKE_INSTALL_LIBDIR=lib/numa-test
  COMMAND_ERROR_IS_FATAL ANY)

# Build only what a linked consumer needs. The install must also contain the
# plugins requested at runtime, even though no executable links them directly.
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${test_binary_dir}" --config Debug
  --target tbb tbbmalloc COMMAND_ERROR_IS_FATAL ANY)
set(stage "${test_binary_dir}/stage")
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${test_binary_dir}" --config Debug
  --prefix "${stage}" --component runtime COMMAND_ERROR_IS_FATAL ANY)
file(STRINGS "${test_binary_dir}/binding-names-Debug.txt" binding_names)
foreach(name IN LISTS binding_names)
  if(NOT EXISTS "${stage}/lib/numa-test/${name}")
    message(FATAL_ERROR "Runtime install is missing ${name}")
  endif()
endforeach()
